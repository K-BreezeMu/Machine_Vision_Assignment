// Deskew demo: straighten photo scans whose frame is rotated.
// Steps: gray -> blur -> Canny -> HoughLinesP -> reject lines lying on the image
//        frame -> length-weighted angle histogram (mod 90) -> peak -> rotate.
// The empty corners are padded with the border colour sampled from the image edge.

#include <opencv2/opencv.hpp>
#include <opencv2/geometry.hpp>   // getRotationMatrix2D lives in the geometry module since OpenCV 5
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// median colour of a 4-pixel band just inside the frame
// (the outermost pixels are skipped: scans often have a darker or feathered edge)
static cv::Vec3b borderColor(const cv::Mat& bgr) {
    std::vector<uchar> b, g, r;
    b.reserve(4096); g.reserve(4096); r.reserve(4096);
    const int t = 3, w = 4;
    for (int y = 0; y < bgr.rows; ++y) {
        for (int k = 0; k < w; ++k) {
            if (y >= t + w && y < bgr.rows - t - w) {
                const cv::Vec3b& cl = bgr.at<cv::Vec3b>(y, t + k);
                const cv::Vec3b& cr = bgr.at<cv::Vec3b>(y, bgr.cols - 1 - t - k);
                b.push_back(cl[0]); g.push_back(cl[1]); r.push_back(cl[2]);
                b.push_back(cr[0]); g.push_back(cr[1]); r.push_back(cr[2]);
            } else {
                for (int x = t; x < bgr.cols - t; x += 3) {
                    const cv::Vec3b& c = bgr.at<cv::Vec3b>(y, x);
                    b.push_back(c[0]); g.push_back(c[1]); r.push_back(c[2]);
                }
            }
        }
    }
    auto med = [](std::vector<uchar>& v) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    return cv::Vec3b(med(b), med(g), med(r));
}

// Load a file and flatten any alpha channel onto a white background
static cv::Mat loadFlat(const std::string& path) {
    cv::Mat raw = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (raw.empty()) return raw;
    if (raw.channels() == 4) {
        std::vector<cv::Mat> ch;
        cv::split(raw, ch);
        cv::Mat maskBin, alpha;
        cv::threshold(ch[3], maskBin, 200, 255, cv::THRESH_BINARY);   // drop the feathered rim
        maskBin.convertTo(alpha, CV_32F, 1.0 / 255.0);
        std::vector<cv::Mat> fch, out(3);
        cv::Mat f;
        raw.convertTo(f, CV_32F);
        cv::split(f, fch);
        for (int c = 0; c < 3; ++c) {
            cv::Mat w(f.size(), CV_32F, cv::Scalar(255.0));
            out[c] = fch[c].mul(alpha) + w.mul(cv::Scalar(1.0) - alpha);
        }
        cv::Mat res;
        cv::merge(out, res);
        res.convertTo(res, CV_8U);
        // the cutout carries a 1-pixel dark rim; drop it so the deskewed border stays clean
        return res(cv::Rect(2, 2, res.cols - 4, res.rows - 4)).clone();
    }
    if (raw.channels() == 1) { cv::Mat c; cv::cvtColor(raw, c, cv::COLOR_GRAY2BGR); return c; }
    return raw;
}

// dominant tilt in degrees, in (-45, 45]; returns 0 if nothing reliable
static double estimateTilt(const cv::Mat& src, int& used) {
    cv::Mat gray, g, e;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, g, cv::Size(5, 5), 0);
    cv::Canny(g, e, 50, 150, 3, true);

    const int minLen = (int)(0.15 * std::max(src.cols, src.rows));
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(e, lines, 1, CV_PI / 180.0, 60, minLen, 8);

    std::vector<double> hist(181, 0.0);                 // -90..90, 1 deg bins
    const double margin = 0.02 * std::min(src.cols, src.rows);
    used = 0;
    for (const cv::Vec4i& l : lines) {
        // drop segments that run along the image frame: those are the scan border,
        // not the object, and they are perfectly axis aligned
        if (l[0] < margin && l[2] < margin) continue;
        if (l[0] > src.cols - 1 - margin && l[2] > src.cols - 1 - margin) continue;
        if (l[1] < margin && l[3] < margin) continue;
        if (l[1] > src.rows - 1 - margin && l[3] > src.rows - 1 - margin) continue;

        double a = std::atan2((double)(l[3] - l[1]), (double)(l[2] - l[0])) * 180.0 / CV_PI;
        while (a <= -90.0) a += 180.0;
        while (a >   90.0) a -= 180.0;
        if (a >  45.0) a -= 90.0;                       // fold to (-45, 45]
        if (a <= -45.0) a += 90.0;
        const double len = std::hypot((double)(l[2] - l[0]), (double)(l[3] - l[1]));
        hist[(int)std::lround(a) + 90] += len;
        ++used;
    }
    if (used == 0) return 0.0;

    int peak = 0;
    for (int i = 1; i < 181; ++i) if (hist[i] > hist[peak]) peak = i;

    // refine with +/- 2 deg around the peak (weighted mean)
    double num = 0.0, den = 0.0;
    for (int i = peak - 2; i <= peak + 2; ++i) {
        if (i < 0 || i > 180) continue;
        num += hist[i] * (i - 90);
        den += hist[i];
    }
    return den > 0.0 ? num / den : (peak - 90);
}

int main(int argc, char** argv) {
    std::cout.setf(std::ios::unitbuf);   // keep console output visible when the app is closed early
    std::vector<std::string> files;
    if (argc > 1) { for (int i = 1; i < argc; ++i) files.push_back(argv[i]); }
    else { files = { "book.jpg", "womam.jpg" }; }

    std::vector<cv::Mat> before, after;

    for (const std::string& path : files) {
        cv::Mat src = loadFlat(path);
        if (src.empty()) { std::cout << "Failed to load: " << path << "\n"; continue; }
        std::cout << "---- " << path << " (" << src.cols << "x" << src.rows << ")\n";

        int used = 0;
        const double tilt = estimateTilt(src, used);
        std::cout << "   lines used " << used << ", tilt " << tilt << " deg\n";

        if (std::abs(tilt) < 0.2) {
            std::cout << "   already straight, skip rotation\n";
            after.push_back(src.clone());
            before.push_back(src.clone());
            continue;
        }

        // rotate by tilt so that direction becomes horizontal; canvas grows to fit
        const cv::Point2f c(src.cols * 0.5f, src.rows * 0.5f);
        cv::Mat M = cv::getRotationMatrix2D(c, tilt, 1.0);
        const double rad = tilt * CV_PI / 180.0;
        const double ca = std::abs(std::cos(rad)), sa = std::abs(std::sin(rad));
        const int newW = (int)std::lround(src.cols * ca + src.rows * sa);
        const int newH = (int)std::lround(src.cols * sa + src.rows * ca);
        M.at<double>(0, 2) += newW * 0.5 - c.x;
        M.at<double>(1, 2) += newH * 0.5 - c.y;

        const cv::Vec3b bg = borderColor(src);
        cv::Mat dst;
        cv::warpAffine(src, dst, M, cv::Size(newW, newH),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(bg[0], bg[1], bg[2]));

        fs::path outDir = fs::path(path).parent_path();
        if (outDir.empty()) outDir = ".";
        const fs::path out = outDir / (fs::path(path).stem().string() + "_deskew.png");
        cv::imwrite(out.string(), dst);
        std::cout << "   saved " << fs::absolute(out).string()
                  << " (" << dst.cols << "x" << dst.rows << ")\n";

        before.push_back(src);
        after.push_back(dst);
    }

    // preview both, scaled to fit the screen
    for (size_t i = 0; i < files.size() && i < before.size(); ++i) {
        const double sc = std::min(1.0, 520.0 / std::max(before[i].cols, before[i].rows));
        cv::Mat a, b;
        cv::resize(before[i], a, cv::Size(), sc, sc, cv::INTER_AREA);
        cv::resize(after[i],  b, cv::Size(), sc, sc, cv::INTER_AREA);
        cv::imshow("before " + std::to_string(i), a);
        cv::imshow("after " + std::to_string(i),  b);
    }
    if (!before.empty()) {
        std::cout << "Press any key to close the windows (close them before rebuilding).\n";
        cv::waitKey(0);
        cv::destroyAllWindows();
    }
    return 0;
}
