/*
 * Project 3 - C++ GUI Types
 * Author: Shreyas Raman
 *
 * Declares the data structures used by object_recognition_gui.cpp for the
 * OpenCV HighGUI dashboard, hand-built feature mode, and ResNet embedding mode.
 */

#pragma once

#include <opencv2/opencv.hpp>

#include <array>
#include <string>
#include <vector>

// Stores one labeled database entry for either 5-D hand features or 512-D embeddings.
struct FeatureSample {
    std::string label;
    std::vector<double> values;
};

// Stores one connected foreground region and its region-based shape measurements.
struct RegionFeature {
    int componentLabel = 0;
    int area = 0;
    cv::Point2d centroid;
    cv::Rect bbox;
    double orientation = 0.0;
    std::array<cv::Point2d, 4> orientedBox;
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

// Stores command-line options for the GUI executable.
struct GuiOptions {
    int cameraIndex = 1;
    std::string modelPath = "object_model.csv";
    std::string networkPath = "resnet18-v2-7.onnx";
    std::string saveDir = "gui_output_cpp";
    bool useEmbedding = false;
};
