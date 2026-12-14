// Exercise 1: gamma correction, two implementations.
//   1) per-pixel:  normalize to [0,1] -> Output = Input^gamma -> *255
//   2) LUT:        build a 256-entry table once, then look up every pixel
// The two methods must produce exactly the same image.

#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static cv::Mat loadGray(const std::string& name) {
    const std::vector<std::string> cand = { name, "..\\" + name, "..\\..\\" + name };
    for (const std::string& p : cand) {
        cv::Mat m = cv::imread(p, cv::IMREAD_GRAYSCALE);
        if (!m.empty()) { std::cout << "loaded: " << p << "\n"; return m; }
    }
    std::cout << "cannot open " << name << "\n";
    return cv::Mat();
}

// Method 1: walk every pixel
static cv::Mat gammaPerPixel(const cv::Mat& src, double g) {
    cv::Mat dst(src.size(), CV_8U);
    for (int y = 0; y < src.rows; ++y) {
        const uchar* s = src.ptr<uchar>(y);
        uchar* d = dst.ptr<uchar>(y);
        for (int x = 0; x < src.cols; ++x) {
            const double v = s[x] / 255.0;                    // 1. normalize
            const double o = std::pow(v, g);                  // 2. Output = Input^gamma
            d[x] = cv::saturate_cast<uchar>(o * 255.0);       // 3. back to 0..255
        }
    }
    return dst;
}

// Method 2: build LUT[0..255], then map
static cv::Mat gammaLut(const cv::Mat& src, double g) {
    uchar table[256];
    for (int i = 0; i < 256; ++i) {
        const double v = i / 255.0;
        table[i] = cv::saturate_cast<uchar>(std::pow(v, g) * 255.0);
    }
    const cv::Mat lut(1, 256, CV_8U, table);
    cv::Mat dst;
    cv::LUT(src, lut, dst);
    return dst;
}

// Compose a 2x3 sheet with captions
static cv::Mat makeSheet(const std::vector<cv::Mat>& imgs,
                         const std::vector<std::string>& caps, int cols) {
    const int pw = imgs[0].cols, ph = imgs[0].rows, bar = 26;
    const int rows = (int)((imgs.size() + cols - 1) / cols);
    cv::Mat sheet(rows * (ph + bar), cols * pw, CV_8UC3, cv::Scalar(30, 30, 30));
    for (size_t i = 0; i < imgs.size(); ++i) {
        const int r = (int)i / cols, c = (int)i % cols;
        cv::Mat cell = sheet(cv::Rect(c * pw, r * (ph + bar) + bar, pw, ph));
        if (imgs[i].channels() == 1) cv::cvtColor(imgs[i], cell, cv::COLOR_GRAY2BGR);
        else                          imgs[i].copyTo(cell);
        cv::putText(sheet, caps[i], cv::Point(c * pw + 8, r * (ph + bar) + 18),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    }
    return sheet;
}

int main() {
    std::cout.setf(std::ios::unitbuf);
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);  // silence OpenCV INFO logs   // flush every line, handy when the window closes early
    cv::Mat src = loadGray("face.jpg");
    if (src.empty()) return -1;
    std::cout << "size " << src.cols << "x" << src.rows << "\n";

    const double gammas[] = { 0.4, 0.6, 0.8, 1.0, 1.6, 2.2 };

    std::vector<cv::Mat> sheetImgs;
    std::vector<std::string> caps;
    for (double g : gammas) {
        const cv::Mat a = gammaPerPixel(src, g);
        const cv::Mat b = gammaLut(src, g);
        const double diff = cv::norm(a, b, cv::NORM_INF);
        std::cout << "gamma " << g << "  max|perPixel-LUT| = " << diff << "\n";
        sheetImgs.push_back(a);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "gamma %.1f", g);
        caps.push_back(buf);
    }

    // timing on the slowest path (per-pixel) vs LUT
    {
        const auto t0 = std::chrono::high_resolution_clock::now();
        cv::Mat a = gammaPerPixel(src, 0.5);
        const auto t1 = std::chrono::high_resolution_clock::now();
        cv::Mat b = gammaLut(src, 0.5);
        const auto t2 = std::chrono::high_resolution_clock::now();
        auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::cout << "timing (one pass): per-pixel " << ms(t1 - t0)
                  << " ms, LUT " << ms(t2 - t1) << " ms\n";
    }

    cv::Mat sheet = makeSheet(sheetImgs, caps, 3);
    cv::imwrite("hw1_gamma_result.png", sheet);
    std::cout << "saved hw1_gamma_result.png\n";

    cv::imshow("hw1 gamma (per-pixel result)", sheet);
    cv::waitKey(0);
    return 0;
}

