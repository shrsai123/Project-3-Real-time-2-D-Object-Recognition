/*
 * Project 3 - OpenCV Tool Exploration Types
 * Author: Shreyas Raman
 *
 * Declares the sample and result rows used by explore_opencv_tools.cpp when
 * comparing HOG, ORB, and template matching.
 */

#pragma once

#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// Stores one labeled image and all descriptors needed by the OpenCV experiments.
struct Sample {
    std::string label;
    fs::path path;
    cv::Mat roiGray;
    cv::Mat roiBinary;
    cv::Mat hog;
    std::vector<cv::KeyPoint> orbKeypoints;
    cv::Mat orbDescriptors;
};

// Stores one per-image classification result for a descriptor method.
struct ResultRow {
    std::string method;
    std::string image;
    std::string trueLabel;
    std::string predictedLabel;
    double distance = 0.0;
    int correct = 0;
};

// Stores aggregate accuracy for one descriptor method.
struct SummaryRow {
    std::string method;
    int correct = 0;
    int total = 0;
    double accuracy = 0.0;
};
