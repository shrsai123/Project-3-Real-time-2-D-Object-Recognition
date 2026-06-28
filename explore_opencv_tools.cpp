/*
 * Project 3 - OpenCV Recognition Tool Exploration
 * Author: Shreyas Raman
 *
 * C++ version of explore_opencv_tools.py. This program compares three OpenCV
 * recognition approaches that are separate from the main region/moment
 * classifier and from ResNet embeddings:
 *
 *   1. HOGDescriptor nearest neighbor on cropped object ROIs
 *   2. ORB keypoint matching with brute-force Hamming distance
 *   3. Template matching on resized binary object ROIs
 *
 * Outputs:
 *   opencv_tool_exploration/results.csv
 *   opencv_tool_exploration/summary.csv
 *   opencv_tool_exploration/confusion_<method>.csv
 */

#include "explore_opencv_tools.hpp"

#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/objdetect.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

static const fs::path TRAIN_DIR = "my_training";
static const fs::path TEST_DIR = "test_images";
static const fs::path OUT_DIR = "opencv_tool_exploration";
static const cv::Size ROI_SIZE(128, 128);

// Returns true if a file extension is supported as an input image.
static bool isImageFile(const fs::path &path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" ||
           ext == ".tif" || ext == ".tiff";
}

// Recursively collects all supported images under a root directory.
static std::vector<fs::path> collectImages(const fs::path &root) {
    std::vector<fs::path> paths;
    if (!fs::exists(root)) {
        return paths;
    }
    for (const fs::directory_entry &entry : fs::recursive_directory_iterator(root)) {
        if (entry.is_regular_file() && isImageFile(entry.path())) {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

// Crops the main thresholded foreground object and resizes it to a fixed ROI.
static std::pair<cv::Mat, cv::Mat> preprocessRoi(const fs::path &path) {
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (image.empty()) {
        throw std::runtime_error("could not read " + path.string());
    }

    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0.0);
    cv::Mat binary;
    cv::threshold(blurred, binary, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);

    const cv::Mat kernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(binary, binary, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), 2);
    cv::morphologyEx(binary, binary, cv::MORPH_OPEN, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) {
        throw std::runtime_error("no foreground contour found in " + path.string());
    }

    const auto largest = std::max_element(
        contours.begin(), contours.end(),
        [](const auto &a, const auto &b) { return cv::contourArea(a) < cv::contourArea(b); });
    cv::Rect box = cv::boundingRect(*largest);
    const int pad = std::max(8, static_cast<int>(0.10 * std::max(box.width, box.height)));
    const int x0 = std::max(0, box.x - pad);
    const int y0 = std::max(0, box.y - pad);
    const int x1 = std::min(gray.cols, box.x + box.width + pad);
    const int y1 = std::min(gray.rows, box.y + box.height + pad);
    const cv::Rect cropRect(x0, y0, x1 - x0, y1 - y0);

    cv::Mat roiGray;
    cv::Mat roiBinary;
    cv::resize(gray(cropRect), roiGray, ROI_SIZE, 0, 0, cv::INTER_AREA);
    cv::resize(binary(cropRect), roiBinary, ROI_SIZE, 0, 0, cv::INTER_NEAREST);
    return {roiGray, roiBinary};
}

// Creates the HOG descriptor used by this experiment.
static cv::HOGDescriptor makeHog() {
    return cv::HOGDescriptor(ROI_SIZE, cv::Size(16, 16), cv::Size(8, 8),
                             cv::Size(8, 8), 9);
}

// Loads labeled samples and precomputes all descriptors used by the methods.
static std::vector<Sample> loadSamples(const fs::path &root, cv::HOGDescriptor &hogger,
                                       const cv::Ptr<cv::ORB> &orb) {
    std::vector<Sample> samples;
    for (const fs::path &path : collectImages(root)) {
        Sample sample;
        sample.label = path.parent_path().filename().string();
        sample.path = path;
        auto [roiGray, roiBinary] = preprocessRoi(path);
        sample.roiGray = roiGray;
        sample.roiBinary = roiBinary;

        std::vector<float> hogValues;
        hogger.compute(sample.roiGray, hogValues);
        sample.hog = cv::Mat(hogValues).reshape(1, 1).clone();
        orb->detectAndCompute(sample.roiGray, cv::noArray(), sample.orbKeypoints,
                              sample.orbDescriptors);
        samples.push_back(sample);
    }
    return samples;
}

// Computes cosine distance between two HOG vectors.
static double hogDistance(const cv::Mat &a, const cv::Mat &b) {
    const double denom = cv::norm(a) * cv::norm(b) + 1e-12;
    return 1.0 - a.dot(b) / denom;
}

// Computes normalized squared-difference template distance.
static double templateDistance(const cv::Mat &a, const cv::Mat &b) {
    cv::Mat result;
    cv::matchTemplate(a, b, result, cv::TM_SQDIFF_NORMED);
    return static_cast<double>(result.at<float>(0, 0));
}

// Scores ORB descriptor matches using Lowe ratio filtering.
static double orbDistance(const Sample &test, const Sample &train, cv::BFMatcher &matcher) {
    if (test.orbDescriptors.empty() || train.orbDescriptors.empty() ||
        test.orbDescriptors.rows < 2 || train.orbDescriptors.rows < 2) {
        return std::numeric_limits<double>::infinity();
    }

    std::vector<std::vector<cv::DMatch>> matches;
    matcher.knnMatch(test.orbDescriptors, train.orbDescriptors, matches, 2);
    std::vector<cv::DMatch> good;
    for (const auto &pair : matches) {
        if (pair.size() == 2 && pair[0].distance < 0.75f * pair[1].distance) {
            good.push_back(pair[0]);
        }
    }
    if (good.empty()) {
        return std::numeric_limits<double>::infinity();
    }

    double sum = 0.0;
    for (const cv::DMatch &match : good) {
        sum += match.distance;
    }
    const double mean = sum / static_cast<double>(good.size());
    return mean / static_cast<double>(good.size());
}

// Classifies one test sample with the requested OpenCV descriptor method.
static std::pair<std::string, double> classify(const std::string &method, const Sample &test,
                                               const std::vector<Sample> &training,
                                               cv::BFMatcher &matcher) {
    std::string bestLabel;
    double bestDistance = std::numeric_limits<double>::infinity();
    for (const Sample &train : training) {
        double distance = std::numeric_limits<double>::infinity();
        if (method == "hog") {
            distance = hogDistance(test.hog, train.hog);
        } else if (method == "orb") {
            distance = orbDistance(test, train, matcher);
        } else if (method == "template") {
            distance = templateDistance(test.roiBinary, train.roiBinary);
        }
        if (distance < bestDistance) {
            bestDistance = distance;
            bestLabel = train.label;
        }
    }
    if (bestLabel.empty()) {
        return {"unmatched", bestDistance};
    }
    return {bestLabel, bestDistance};
}

// Writes a confusion matrix for one method.
static void writeConfusion(const std::string &method, const std::vector<std::string> &labels,
                           const std::vector<ResultRow> &rows) {
    std::vector<std::string> predictedLabels = labels;
    const bool hasUnmatched = std::any_of(rows.begin(), rows.end(), [&](const ResultRow &row) {
        return row.method == method && row.predictedLabel == "unmatched";
    });
    if (hasUnmatched) {
        predictedLabels.push_back("unmatched");
    }

    std::map<std::string, std::map<std::string, int>> matrix;
    for (const std::string &label : labels) {
        for (const std::string &predicted : predictedLabels) {
            matrix[label][predicted] = 0;
        }
    }
    for (const ResultRow &row : rows) {
        if (row.method == method) {
            ++matrix[row.trueLabel][row.predictedLabel];
        }
    }

    std::ofstream out(OUT_DIR / ("confusion_" + method + ".csv"));
    out << "true\\pred";
    for (const std::string &label : predictedLabels) {
        out << "," << label;
    }
    out << "\n";
    for (const std::string &label : labels) {
        out << label;
        for (const std::string &predicted : predictedLabels) {
            out << "," << matrix[label][predicted];
        }
        out << "\n";
    }
}

// Runs the OpenCV descriptor comparison and writes all result CSV files.
int main() {
    try {
        fs::create_directories(OUT_DIR);
        cv::HOGDescriptor hogger = makeHog();
        cv::Ptr<cv::ORB> orb = cv::ORB::create(750);
        cv::BFMatcher matcher(cv::NORM_HAMMING, false);

        const std::vector<Sample> training = loadSamples(TRAIN_DIR, hogger, orb);
        const std::vector<Sample> tests = loadSamples(TEST_DIR, hogger, orb);
        if (training.empty() || tests.empty()) {
            throw std::runtime_error("training or test images are missing");
        }

        std::set<std::string> labelSet;
        for (const Sample &sample : training) {
            labelSet.insert(sample.label);
        }
        const std::vector<std::string> labels(labelSet.begin(), labelSet.end());
        const std::vector<std::string> methods = {"hog", "orb", "template"};

        std::vector<ResultRow> rows;
        for (const std::string &method : methods) {
            for (const Sample &test : tests) {
                auto [predicted, distance] = classify(method, test, training, matcher);
                rows.push_back({method, test.path.string(), test.label, predicted, distance,
                                predicted == test.label ? 1 : 0});
            }
        }

        std::ofstream results(OUT_DIR / "results.csv");
        results << "method,image,true_label,predicted_label,distance,correct\n"
                << std::setprecision(17);
        for (const ResultRow &row : rows) {
            results << row.method << "," << row.image << "," << row.trueLabel << ","
                    << row.predictedLabel << "," << row.distance << "," << row.correct << "\n";
        }

        std::ofstream summary(OUT_DIR / "summary.csv");
        summary << "method,correct,total,accuracy\n" << std::setprecision(17);
        for (const std::string &method : methods) {
            int correct = 0;
            int total = 0;
            for (const ResultRow &row : rows) {
                if (row.method == method) {
                    correct += row.correct;
                    ++total;
                }
            }
            const double accuracy = total == 0 ? 0.0 : static_cast<double>(correct) / total;
            summary << method << "," << correct << "," << total << "," << accuracy << "\n";
            writeConfusion(method, labels, rows);
            std::cout << method << ": " << correct << "/" << total
                      << " accuracy=" << std::fixed << std::setprecision(3) << accuracy << "\n";
        }
        std::cout << "saved " << (OUT_DIR / "summary.csv").string() << "\n";
    } catch (const std::exception &err) {
        std::cerr << "Error: " << err.what() << "\n";
        return 1;
    }
    return 0;
}
