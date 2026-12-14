// Exercise 2: histogram equalization on a 3-channel image.
// OpenCV's cv::equalizeHist accepts 8-bit single-channel images only, so the
// 3-channel case is implemented as: split -> equalizeHist per channel -> merge.
// Because the face image is grayscale, its three channels are identical, so the
// 3-channel result equals the single-channel result - printed and drawn as proof.

#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static cv::Mat loadColor(const std::string& name) {
    const std::vector<std::string> cand = { name, "..\\" + name, "..\\..\\" + name };
    for (const std::string& p : cand) {
        cv::Mat m = cv::imread(p, cv::IMREAD_COLOR);
        if (!m.empty()) { std::cout << "loaded: " << p << "\n"; return m; }
    }
    std::cout << "cannot open " << name << "\n";
    return cv::Mat();
}

// 3-channel equalization: the actual exercise
static cv::Mat equalize3Channel(const cv::Mat& bgr) {
    std::vector<cv::Mat> ch;
    cv::split(bgr, ch);                       // B, G, R
    for (cv::Mat& c : ch)
        cv::equalizeHist(c, c);               // each plane is 8-bit single channel
    cv::Mat out;
    cv::merge(ch, out);
    return out;
}

// Hand-written equalization (histogram -> CDF -> LUT), for comparison
static cv::Mat equalizeManual(const cv::Mat& gray) {
    const int total = (int)gray.total();
    int hist[256] = { 0 };
    for (int y = 0; y < gray.rows; ++y) {
        const uchar* p = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) hist[p[x]]++;
    }
    int i = 0;
    while (i < 256 && hist[i] == 0) ++i;      // first occupied bin
    const double scale = (total > hist[i]) ? 255.0 / (total - hist[i]) : 0.0;
    uchar lut[256];
    long sum = 0;
    for (int k = 0; k < 256; ++k) {
        sum += hist[k];
        lut[k] = cv::saturate_cast<uchar>((int)std::lround(sum * scale));
    }
    const cv::Mat lutMat(1, 256, CV_8U, lut);
    cv::Mat out;
    cv::LUT(gray, lutMat, out);
    return out;
}

static cv::Mat histPlot(const cv::Mat& gray, const std::string& caption) {
    int nb = 256;
    float range[] = { 0, 256 };
    const float* r = range;
    int ch[] = { 0 };
    cv::Mat hist;
    cv::calcHist(&gray, 1, ch, cv::noArray(), hist, 1, &nb, &r);
    double mx = 1.0;
    cv::minMaxLoc(hist, nullptr, &mx);
    const int W = 256, H = 180;
    cv::Mat img(H + 22, W, CV_8UC3, cv::Scalar(25, 25, 25));
    for (int i = 0; i < 256; ++i) {
        const int h = (int)std::lround(hist.at<float>(i) / mx * (H - 4));
        cv::line(img, cv::Point(i, H + 20), cv::Point(i, H + 20 - h),
                 cv::Scalar(0, 220, 0), 1);
    }
    cv::putText(img, caption, cv::Point(6, H + 16),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    return img;
}

int main() {
    std::cout.setf(std::ios::unitbuf);
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);  // silence OpenCV INFO logs
    cv::Mat src = loadColor("face.jpg");
    if (src.empty()) return -1;
    std::cout << "size " << src.cols << "x" << src.rows << "\n";

    cv::Mat gray;
    cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);

    // are the three channels really identical?
    std::vector<cv::Mat> ch;
    cv::split(src, ch);
    std::cout << "max|B-G| = " << cv::norm(ch[0], ch[1], cv::NORM_INF)
              << ", max|B-R| = " << cv::norm(ch[0], ch[2], cv::NORM_INF) << "\n";

    // 1) the only thing OpenCV offers directly: single channel
    cv::Mat eqSingle;
    cv::equalizeHist(gray, eqSingle);

    // 2) the exercise: 3 channels
    cv::Mat eq3 = equalize3Channel(src);

    // 3) hand-written version of the same algorithm
    cv::Mat eqManual = equalizeManual(gray);

    std::vector<cv::Mat> ch3;
    cv::split(eq3, ch3);
    std::cout << "max|3ch - single| = " << cv::norm(ch3[0], eqSingle, cv::NORM_INF) << "\n";
    // the hand-written version may differ by a couple of levels: OpenCV rounds the
    // CDF-to-LUT mapping slightly differently, this is not an error
    std::cout << "max|manual - equalizeHist| = " << cv::norm(eqManual, eqSingle, cv::NORM_INF) << "\n";

    cv::Mat diff;
    cv::absdiff(ch3[0], eqSingle, diff);
    cv::Mat diffView;
    diff.convertTo(diffView, CV_8U, 20.0);          // amplify x20 so a real difference would show

    // 4) sheet: original | single | 3-channel | amplified difference
    const int pw = src.cols, ph = src.rows, bar = 26;
    cv::Mat sheet(ph + bar, pw * 4, CV_8UC3, cv::Scalar(30, 30, 30));
    const std::vector<cv::Mat> panels = { src, eqSingle, eq3, diffView };
    const std::vector<std::string> caps = { "original BGR", "equalizeHist (single)",
                                            "split/eq/merge (3ch)", "|3ch-single| x20" };
    for (int i = 0; i < 4; ++i) {
        cv::Mat cell = sheet(cv::Rect(i * pw, bar, pw, ph));
        if (panels[i].channels() == 1) cv::cvtColor(panels[i], cell, cv::COLOR_GRAY2BGR);
        else                           panels[i].copyTo(cell);
        cv::putText(sheet, caps[i], cv::Point(i * pw + 6, 18),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    }
    cv::imwrite("hw2_equalize_result.png", sheet);

    // 5) histograms before / after
    cv::Mat h0 = histPlot(gray, "before");
    cv::Mat h1 = histPlot(eqSingle, "after equalizeHist");
    cv::Mat h2 = histPlot(ch3[0], "after 3-channel eq");
    cv::Mat hs(h0.rows, h0.cols * 3, CV_8UC3, cv::Scalar(0, 0, 0));
    h0.copyTo(hs(cv::Rect(0, 0, h0.cols, h0.rows)));
    h1.copyTo(hs(cv::Rect(h0.cols, 0, h0.cols, h0.rows)));
    h2.copyTo(hs(cv::Rect(h0.cols * 2, 0, h0.cols, h0.rows)));
    cv::imwrite("hw2_hist.png", hs);

    std::cout << "saved hw2_equalize_result.png, hw2_hist.png\n";

    cv::imshow("hw2 3-channel equalization", sheet);
    cv::imshow("hw2 histograms", hs);
    cv::waitKey(0);
    return 0;
}


