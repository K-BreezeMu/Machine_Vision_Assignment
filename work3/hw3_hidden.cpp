// Exercise 3: the photo is badly underexposed and one line of text is hidden.
// Sweep gamma (Output = Input^gamma, gamma < 1 brightens), then show the result
// that makes the text readable, plus a zoom of that area.

#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>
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

// gamma via LUT: build a 256-entry table, then map the whole image at once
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

static cv::Mat makeSheet(const std::vector<cv::Mat>& imgs,
                         const std::vector<std::string>& caps, int cols) {
    const int pw = imgs[0].cols, ph = imgs[0].rows, bar = 26;
    const int rows = (int)((imgs.size() + cols - 1) / cols);
    cv::Mat sheet(rows * (ph + bar), cols * pw, CV_8UC3, cv::Scalar(30, 30, 30));
    for (size_t i = 0; i < imgs.size(); ++i) {
        const int r = (int)i / cols, c = (int)i % cols;
        cv::Mat cell = sheet(cv::Rect(c * pw, r * (ph + bar) + bar, pw, ph));
        cv::cvtColor(imgs[i], cell, cv::COLOR_GRAY2BGR);
        cv::putText(sheet, caps[i], cv::Point(c * pw + 8, r * (ph + bar) + 18),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    }
    return sheet;
}

int main() {
    std::cout.setf(std::ios::unitbuf);
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);  // silence OpenCV INFO logs
    cv::Mat src = loadGray("hidden.jpg");
    if (src.empty()) return -1;
    std::cout << "size " << src.cols << "x" << src.rows << "\n";

    double mn, mx;
    cv::minMaxLoc(src, &mn, &mx);
    std::cout << "intensity min " << mn << ", max " << mx << ", mean " << cv::mean(src)[0]
              << " - almost everything is nearly black, the text cannot be seen\n";

    // sweep gamma; smaller gamma -> stronger brightening
    const double gammas[] = { 0.30, 0.40, 0.45, 0.50, 0.60, 0.70 };
    std::vector<cv::Mat> small;
    std::vector<std::string> caps;
    for (double g : gammas) {
        cv::Mat r = gammaLut(src, g);
        cv::Mat s;
        cv::resize(r, s, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
        small.push_back(s);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "gamma %.2f", g);
        caps.push_back(buf);
        double mean = cv::mean(r)[0];
        std::cout << "gamma " << g << "  mean " << mean << "\n";
    }
    cv::Mat sheet = makeSheet(small, caps, 3);
    cv::imwrite("hw3_gamma_montage.png", sheet);

    // the readable one
    const double best = 0.45;
    cv::Mat shown = gammaLut(src, best);
    cv::imwrite("hw3_hidden_gamma.png", shown);

    // histogram equalization after gamma: the letters pop out clearly
    cv::Mat eq;
    cv::equalizeHist(shown, eq);
    cv::imwrite("hw3_hidden_equalized.png", eq);

    // zoom around the text (relative coordinates, so it follows the image size)
    const cv::Rect roi(cvRound(src.cols * 0.63), cvRound(src.rows * 0.35),
                       cvRound(src.cols * 0.33), cvRound(src.rows * 0.12));
    cv::Mat zoom;
    cv::resize(eq(roi), zoom, cv::Size(), 4.0, 4.0, cv::INTER_CUBIC);
    cv::imwrite("hw3_text_zoom.png", zoom);
    std::cout << "text region: " << roi << "\n";

    std::cout << "saved hw3_gamma_montage.png, hw3_hidden_gamma.png, "
                 "hw3_hidden_equalized.png, hw3_text_zoom.png\n";

    cv::imshow("hw3 gamma sweep", sheet);
    cv::imshow("hw3 text zoom", zoom);
    cv::waitKey(0);
    return 0;
}


