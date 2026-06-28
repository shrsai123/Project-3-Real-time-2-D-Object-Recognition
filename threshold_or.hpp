/*
 * Project 3 - Main Recognition Pipeline Types
 * Author: Shreyas Raman
 *
 * Declares the shared data structures used by threshold_or.cpp for command
 * options, connected-component region features, display regions, and labeled
 * model samples.
 */

#pragma once

#include <opencv2/opencv.hpp>

#include <array>
#include <optional>
#include <string>
#include <vector>

// Stores all command-line options that control input, output, and processing.
struct Options {
    std::optional<std::string> inputPath;
    std::optional<std::string> videoPath;
    std::optional<std::string> trainDir;
    std::optional<std::string> evalDir;
    int cameraIndex = -1;
    std::optional<int> fixedThreshold;
    int blurSize = 5;
    int morphSize = 3;
    int minArea = 500;
    int maxRegions = 10;
    bool display = true;
    bool recognize = false;
    bool useEmbedding = false;
    std::string modelPath = "object_model.csv";
    std::string networkPath = "resnet18-v2-7.onnx";
    std::string saveDir = "threshold_output";
};

// Stores geometric and shape features extracted from one foreground region.
struct RegionFeature {
    cv::Point2d centroid;
    cv::Rect bbox;
    std::array<cv::Point2d, 4> orientedBox;
    double area = 0.0;
    double orientation = 0.0;
    double minMajor = 0.0;
    double maxMajor = 0.0;
    double minMinor = 0.0;
    double maxMinor = 0.0;
    double orientedWidth = 0.0;
    double orientedHeight = 0.0;
    double percentFilled = 0.0;
    double aspectRatio = 0.0;
    std::vector<double> values;
};

// Stores the connected-component label and display statistics for one region.
struct RegionDisplay {
    int label = 0;
    int area = 0;
    cv::Point2d centroid;
    cv::Rect bbox;
};

// Stores one labeled training example and its feature vector.
struct FeatureSample {
    std::string label;
    std::vector<double> values;
};
