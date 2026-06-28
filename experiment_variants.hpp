/*
 * Project 3 - Experiment Variant Types
 * Author: Shreyas Raman
 *
 * Declares table-like data structures used by experiment_variants.cpp when
 * comparing feature subsets, classifiers, embeddings, and distance metrics.
 */

#pragma once

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

// Stores labels, image names, and numeric feature/embedding rows.
struct Dataset {
    std::vector<std::string> labels;
    std::vector<std::string> images;
    cv::Mat values;
};

// Stores aggregate accuracy for one experiment configuration.
struct SummaryRow {
    std::string system;
    std::string variant;
    std::string metric;
    int correct = 0;
    int total = 0;
    double accuracy = 0.0;
};

// Stores one per-image prediction result for one experiment configuration.
struct DetailRow {
    std::string system;
    std::string variant;
    std::string metric;
    std::string image;
    std::string trueLabel;
    std::string predictedLabel;
    double distance = 0.0;
    int correct = 0;
};
