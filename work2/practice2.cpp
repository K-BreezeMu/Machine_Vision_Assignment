// Straight-edge detection demo (ASCII-only source, compiles under any code page)
// Pipeline: gray -> medianBlur -> 4x cubic upsample -> Gaussian -> Canny
//           -> Otsu plate mask -> HoughLinesP -> cluster by normal distance -> fitLine

#include <opencv2/opencv.hpp>
#include <opencv2/geometry.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static const cv::Scalar kYellow(0, 255, 255);   // BGR yellow
constexpr double kUp = 4.0;                     // working-resolution multiplier

static double lineAngleDeg(const cv::Vec4f& l) {
    double a = std::atan2((double)l[1], (double)l[0]) * 180.0 / CV_PI;
    if (a >  90.0) a -= 180.0;
    if (a < -90.0) a += 180.0;
    return a;
}

static void fitLinePts(const std::vector<cv::Point>& pts, cv::Vec4f& line) {
    std::vector<cv::Point2f> f;
    f.reserve(pts.size());
    for (const cv::Point& p : pts) f.emplace_back((float)p.x, (float)p.y);
    cv::fitLine(f, line, cv::DIST_L2, 0, 0.01, 0.01);
}

static double pointLineDist(cv::Point2f p, const cv::Vec4f& l) {
    return std::abs((p.x - l[2]) * l[1] - (p.y - l[3]) * l[0]);
}

// Draw the fitted line only between x0..x1 (working coords), f = work -> output scale
static void drawLineRange(cv::Mat& img, const cv::Vec4f& l, double x0, double x1,
                          double f, const cv::Scalar& color, int thick) {
    const double vx = l[0], vy = l[1], px = l[2], py = l[3];
    if (std::abs(vx) < 1e-9) return;
    const double t0 = (x0 - px) / vx, t1 = (x1 - px) / vx;
    cv::line(img,
             cv::Point(cvRound((px + t0 * vx) * f), cvRound((py + t0 * vy) * f)),
             cv::Point(cvRound((px + t1 * vx) * f), cvRound((py + t1 * vy) * f)),
             color, thick, cv::LINE_AA);
}

struct Seg2 {
    cv::Point2f a, b;
    double angDeg;   // normalized to [0, 180)
    double rho;      // signed normal distance (common theta per group)
    double len;
};

int main(int argc, char** argv) {
    const std::string path = (argc > 1) ? argv[1] : "source.jpg";
    cv::Mat src = cv::imread(path, cv::IMREAD_COLOR);
    if (src.empty()) { std::cout << "Failed to load image: " << path << "\n"; return -1; }
    std::cout << "Input: " << path << " (" << src.cols << "x" << src.rows << ")\n";

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    // Thresholds from the intensity median, then divided by the upscale factor
    int hist[256] = {0};
    for (int y = 0; y < gray.rows; ++y) {
        const uchar* p = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) hist[p[x]]++;
    }
    const long total = (long)gray.total();
    long acc = 0;
    int median = 0;
    for (int i = 0; i < 256; ++i) { acc += hist[i]; if (acc >= total / 2) { median = i; break; } }
    const double lo = std::max(10.0, 0.66 * median) / kUp;
    const double hi = std::min(255.0, 1.33 * median) / kUp;
    std::cout << "median " << median << " -> Canny(" << lo << ", " << hi << ") at " << kUp << "x\n";

    // Upsample first, then edge detection: NMS gets sub-native sampling and edges stay thin
    cv::Mat med, up, sm, edges;
    cv::medianBlur(gray, med, 3);                                    // kill JPEG block noise
    cv::resize(med, up, cv::Size(), kUp, kUp, cv::INTER_CUBIC);
    cv::GaussianBlur(up, sm, cv::Size(0, 0), 0.8 * kUp);             // sigma scales with kUp
    cv::Canny(sm, edges, lo, hi, 3, true);

    // Part mask (Otsu + largest outer contour, filled)
    cv::Mat bin;
    cv::threshold(sm, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(bin, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (cs.empty()) { std::cout << "No part contour found\n"; return 0; }

    const auto big = std::max_element(cs.begin(), cs.end(),
        [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
            return cv::contourArea(a) < cv::contourArea(b); });
    const cv::Rect box = cv::boundingRect(*big);

    cv::Mat plate(bin.size(), CV_8U, cv::Scalar(0));
    cv::drawContours(plate, std::vector<std::vector<cv::Point>>{ *big },
                     -1, cv::Scalar(255), cv::FILLED);

    // ---------- Image 2: the two long outer edges ----------
    cv::Mat d, e, band, edgeOuter;
    cv::dilate(plate, d, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9)));
    cv::erode (plate, e, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
    band = d - e;
    cv::bitwise_and(edges, band, edgeOuter);

    const int minLen = std::max(10, box.width / 4);
    const int maxGap = std::max(2,  box.height / 12);
    std::vector<cv::Vec4i> rawOuter;
    cv::HoughLinesP(edgeOuter, rawOuter, 1, CV_PI / 180.0,
                    std::max(12, minLen / 2), minLen, maxGap);

    struct Seg { cv::Point a, b; double midY, angle, len; };
    std::vector<Seg> hs;
    for (const cv::Vec4i& r : rawOuter) {
        Seg s{ cv::Point(r[0], r[1]), cv::Point(r[2], r[3]), 0.0, 0.0, 0.0 };
        const double dx = s.b.x - s.a.x, dy = s.b.y - s.a.y;
        s.len   = std::hypot(dx, dy);
        s.angle = std::atan2(dy, dx) * 180.0 / CV_PI;
        if (s.angle >  90.0) s.angle -= 180.0;
        if (s.angle < -90.0) s.angle += 180.0;
        if (std::abs(s.angle) > 15.0) continue;
        s.midY = (s.a.y + s.b.y) * 0.5;
        hs.push_back(s);
    }

    cv::Vec4f top, bot;
    bool haveLines = false;
    if (hs.size() >= 2) {
        std::vector<int> idx(hs.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int i, int j) { return hs[i].midY < hs[j].midY; });

        double gapMax = 0.0;
        int cut = -1;
        for (size_t i = 1; i < idx.size(); ++i) {
            const double g = hs[idx[i]].midY - hs[idx[i - 1]].midY;
            if (g > gapMax) { gapMax = g; cut = (int)i; }
        }
        if (cut > 0 && gapMax >= 0.2 * box.height) {
            std::vector<cv::Point> topPts, botPts;
            for (int i = 0; i < (int)idx.size(); ++i) {
                const Seg& s = hs[idx[i]];
                if (i < cut) { topPts.push_back(s.a); topPts.push_back(s.b); }
                else         { botPts.push_back(s.a); botPts.push_back(s.b); }
            }
            fitLinePts(topPts, top);
            fitLinePts(botPts, bot);
            haveLines = true;
        }
    }
    if (haveLines) {
        if (top[0] < 0) { top[0] = -top[0]; top[1] = -top[1]; }
        if (bot[0] < 0) { bot[0] = -bot[0]; bot[1] = -bot[1]; }
        if (top[3] > bot[3]) std::swap(top, bot);
        std::cout << "top " << lineAngleDeg(top) << " deg   bottom " << lineAngleDeg(bot)
                  << " deg   diff " << std::abs(lineAngleDeg(top) - lineAngleDeg(bot))
                  << " deg   gap "
                  << pointLineDist(cv::Point2f((float)bot[2], (float)bot[3]), top) / kUp
                  << " px\n";
    }

    // ---------- Image 3: every straight edge (slot edges included) ----------
    // The mask must be dilated, otherwise the edge sitting exactly on the outer
    // boundary gets cut away by the mask itself.
    cv::Mat plateD, edgeIn;
    cv::dilate(plate, plateD, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9)));
    cv::bitwise_and(edges, plateD, edgeIn);

    std::vector<cv::Vec4i> rawAll;
    cv::HoughLinesP(edgeIn, rawAll, 1, CV_PI / 180.0,
                    std::max(10, minLen / 3), minLen / 2, maxGap);

    std::vector<Seg2> hSegs, vSegs;
    for (const cv::Vec4i& r : rawAll) {
        Seg2 s{ cv::Point2f((float)r[0], (float)r[1]), cv::Point2f((float)r[2], (float)r[3]),
                0.0, 0.0, 0.0 };
        const double dx = s.b.x - s.a.x, dy = s.b.y - s.a.y;
        s.len = std::hypot(dx, dy);
        if (s.len < minLen / 2.0) continue;

        s.angDeg = std::atan2(dy, dx) * 180.0 / CV_PI;
        while (s.angDeg <   0.0) s.angDeg += 180.0;
        while (s.angDeg >= 180.0) s.angDeg -= 180.0;

        const double nearH = std::min(s.angDeg, 180.0 - s.angDeg);   // distance to horizontal
        const double nearV = std::abs(s.angDeg - 90.0);              // distance to vertical
        if (std::min(nearH, nearV) > 20.0) continue;                 // arc tangents dropped here

        if (nearH < nearV) hSegs.push_back(s);
        else               vSegs.push_back(s);
    }
    std::cout << "horizontal segs " << hSegs.size()
              << "   vertical segs " << vSegs.size() << "\n";

    std::vector<std::pair<cv::Point2f, cv::Point2f>> finalLines;
    std::vector<double> finalAng;

    auto clusterAndFit = [&](std::vector<Seg2>& g) {
        if (g.empty()) return;
        std::vector<double> angs;
        for (const Seg2& sg : g) angs.push_back(sg.angDeg);
        std::nth_element(angs.begin(), angs.begin() + (long)angs.size() / 2, angs.end());
        const double a0 = angs[angs.size() / 2];            // one common normal for the group
        const double th = (a0 + 90.0) * CV_PI / 180.0;
        for (Seg2& sg : g) sg.rho = sg.a.x * std::cos(th) + sg.a.y * std::sin(th);
        std::sort(g.begin(), g.end(), [](const Seg2& x, const Seg2& y) { return x.rho < y.rho; });

        size_t i = 0;
        while (i < g.size()) {
            double sumRho = g[i].rho;
            size_t n = 1, j = i + 1;
            for (; j < g.size(); ++j) {
                if (std::abs(g[j].rho - sumRho / (double)n) > 8.0) break;
                sumRho += g[j].rho;
                ++n;
            }
            std::vector<cv::Point> pts;
            double sumLen = 0.0;
            for (size_t k = i; k < j; ++k) {
                sumLen += g[k].len;
                pts.emplace_back(cvRound(g[k].a.x), cvRound(g[k].a.y));
                pts.emplace_back(cvRound(g[k].b.x), cvRound(g[k].b.y));
            }
            const double needLen = std::max(30.0, box.width * 0.15);   // >= 15% of plate width
            if (sumLen >= needLen && pts.size() >= 2) {
                cv::Vec4f l;
                fitLinePts(pts, l);
                const cv::Point2f v(l[0], l[1]), p0(l[2], l[3]);
                double tmin = 1e9, tmax = -1e9;
                for (const cv::Point2f& p : pts) {
                    const double t = (p.x - p0.x) * v.x + (p.y - p0.y) * v.y;
                    tmin = std::min(tmin, t);
                    tmax = std::max(tmax, t);
                }
                finalLines.emplace_back(p0 + v * (float)tmin, p0 + v * (float)tmax);
                finalAng.push_back(lineAngleDeg(l));
            }
            i = j;
        }
    };

    clusterAndFit(hSegs);
    clusterAndFit(vSegs);

    std::cout << "straight edges: " << finalLines.size();
    for (double a : finalAng) std::cout << "  " << a << " deg";
    std::cout << "\n";

    // ---------- Output ----------
    const double s = std::max(1.0, std::floor(800.0 / src.cols));
    const double f = 1.0 / kUp;

    cv::Mat draw = src.clone();
    if (haveLines) {
        const int inset = cvRound(0.04 * box.width);
        drawLineRange(draw, top, box.x + inset, box.x + box.width - 1 - inset, f, kYellow, 1);
        drawLineRange(draw, bot, box.x + inset, box.x + box.width - 1 - inset, f, kYellow, 1);
    }
    cv::Mat imgLines;
    cv::resize(draw, imgLines, cv::Size(), s, s, cv::INTER_LINEAR);

    cv::Mat edgeImg = src.clone();
    for (const auto& seg : finalLines)
        cv::line(edgeImg,
                 cv::Point(cvRound(seg.first.x * f),  cvRound(seg.first.y * f)),
                 cv::Point(cvRound(seg.second.x * f), cvRound(seg.second.y * f)),
                 kYellow, 1, cv::LINE_AA);
    cv::Mat imgEdges;
    cv::resize(edgeImg, imgEdges, cv::Size(), s, s, cv::INTER_LINEAR);

    cv::Mat imgCanny;
    cv::resize(edges, imgCanny, cv::Size(), s / kUp, s / kUp, cv::INTER_NEAREST);

    fs::path outDir = fs::path(path).parent_path();
    if (outDir.empty()) outDir = ".";

    const fs::path f1 = outDir / "01_canny.png";
    const fs::path f2 = outDir / "02_parallel_lines.png";
    const fs::path f3 = outDir / "03_straight_edges.png";

    bool ok = true;
    ok &= cv::imwrite(f1.string(), imgCanny);
    ok &= cv::imwrite(f2.string(), imgLines);
    ok &= cv::imwrite(f3.string(), imgEdges);
    std::cout << "saved to " << fs::absolute(outDir).string() << "\n";

    cv::imshow("1. canny", imgCanny);
    cv::imshow("2. lines", imgLines);
    cv::imshow("3. straight edges", imgEdges);
    std::cout << "Press any key to close the windows (close them before rebuilding).\n";
    cv::waitKey(0);
    cv::destroyAllWindows();

    return ok ? 0 : -1;
}
