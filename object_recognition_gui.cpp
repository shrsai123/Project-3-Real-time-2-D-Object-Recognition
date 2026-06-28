/*
 * Project 3 - C++ Object Recognition GUI
 * Author: Shreyas Raman
 *
 * OpenCV HighGUI front end for demonstrating the object recognition pipeline
 * and managing the model CSV. It supports the hand-built feature database
 * object_model.csv and the ResNet18 embedding database object_embedding_model.csv.
 * The database format is compatible with threshold_or.cpp:
 *
 *   label,f0,f1,f2,f3,f4
 *
 * Controls:
 *   a  add the current largest detected object to the DB
 *   d  delete the selected DB row
 *   n/p or arrow keys  select next/previous DB row
 *   r  reload the model CSV
 *   w  write/save the model CSV
 *   s  save input/threshold/overlay snapshots
 *   q or Esc  quit
 */

#include "object_recognition_gui.hpp"

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static cv::dnn::Net gEmbeddingNet;
static bool gEmbeddingNetLoaded = false;
static int gBlurSize = 5;
static int gMorphSize = 5;
static int gMinArea = 500;
static int gMaxRegions = 3;
static int gUseFixedThreshold = 0;
static int gFixedThreshold = 100;

// Prints command-line usage for the C++ GUI program.
static void printUsage(const char *programName) {
    std::cout << "Usage: " << programName
              << " [--camera index] [--model model.csv] [--embedding] [--network resnet18-v2-7.onnx]\n";
}

// Parses the small set of GUI command-line options.
static GuiOptions parseArgs(int argc, char **argv) {
    GuiOptions options;
    bool modelProvided = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--camera" && i + 1 < argc) {
            options.cameraIndex = std::stoi(argv[++i]);
        } else if (arg == "--model" && i + 1 < argc) {
            options.modelPath = argv[++i];
            modelProvided = true;
        } else if (arg == "--embedding") {
            options.useEmbedding = true;
        } else if (arg == "--network" && i + 1 < argc) {
            options.networkPath = argv[++i];
        } else if (arg == "--save-dir" && i + 1 < argc) {
            options.saveDir = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    if (options.useEmbedding && !modelProvided) {
        options.modelPath = "object_embedding_model.csv";
    }
    return options;
}

// Computes how likely a BGR pixel is to belong to a dark or saturated object.
static unsigned char foregroundScore(const cv::Vec3b &bgr) {
    const int b = bgr[0];
    const int g = bgr[1];
    const int r = bgr[2];
    const int gray = (r + g + b) / 3;
    const int maxc = std::max({r, g, b});
    const int minc = std::min({r, g, b});
    const int saturation = maxc == 0 ? 0 : (255 * (maxc - minc)) / maxc;
    const int darkness = 255 - gray;
    return static_cast<unsigned char>(std::clamp(std::max(darkness, saturation), 0, 255));
}

// Estimates a foreground threshold using sampled ISODATA iteration.
static int isodataThreshold(const cv::Mat &bgr) {
    int minScore = 255;
    int maxScore = 0;
    const int rowStep = std::max(1, bgr.rows / 120);
    const int colStep = std::max(1, bgr.cols / 160);

    for (int y = 0; y < bgr.rows; y += rowStep) {
        const cv::Vec3b *row = bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < bgr.cols; x += colStep) {
            const int score = foregroundScore(row[x]);
            minScore = std::min(minScore, score);
            maxScore = std::max(maxScore, score);
        }
    }

    int threshold = (minScore + maxScore) / 2;
    for (int iter = 0; iter < 20; ++iter) {
        long long lowSum = 0;
        long long highSum = 0;
        int lowCount = 0;
        int highCount = 0;
        for (int y = 0; y < bgr.rows; y += rowStep) {
            const cv::Vec3b *row = bgr.ptr<cv::Vec3b>(y);
            for (int x = 0; x < bgr.cols; x += colStep) {
                const int score = foregroundScore(row[x]);
                if (score <= threshold) {
                    lowSum += score;
                    ++lowCount;
                } else {
                    highSum += score;
                    ++highCount;
                }
            }
        }
        if (lowCount == 0 || highCount == 0) {
            break;
        }
        const int next = static_cast<int>((lowSum / lowCount + highSum / highCount) / 2);
        if (std::abs(next - threshold) <= 1) {
            threshold = next;
            break;
        }
        threshold = next;
    }
    return std::clamp(threshold, 0, 255);
}

// Produces a binary foreground mask and returns the threshold used.
static cv::Mat thresholdFrame(const cv::Mat &frame, int &thresholdUsed) {
    int blur = std::max(1, gBlurSize);
    if (blur % 2 == 0) {
        ++blur;
    }

    cv::Mat working;
    if (blur > 1) {
        cv::GaussianBlur(frame, working, cv::Size(blur, blur), 0.0);
    } else {
        working = frame;
    }

    thresholdUsed = gUseFixedThreshold ? gFixedThreshold : isodataThreshold(working);
    cv::Mat binary(frame.rows, frame.cols, CV_8UC1);
    for (int y = 0; y < working.rows; ++y) {
        const cv::Vec3b *src = working.ptr<cv::Vec3b>(y);
        unsigned char *dst = binary.ptr<unsigned char>(y);
        for (int x = 0; x < working.cols; ++x) {
            dst[x] = foregroundScore(src[x]) > thresholdUsed ? 255 : 0;
        }
    }
    return binary;
}

// Fills black holes that are fully enclosed by foreground pixels.
static cv::Mat fillForegroundHoles(const cv::Mat &binary) {
    cv::Mat flood = binary.clone();
    cv::Mat floodMask(binary.rows + 2, binary.cols + 2, CV_8UC1, cv::Scalar(0));
    cv::floodFill(flood, floodMask, cv::Point(0, 0), cv::Scalar(255));

    cv::Mat holes;
    cv::bitwise_not(flood, holes);
    cv::Mat filled;
    cv::bitwise_or(binary, holes, filled);
    return filled;
}

// Applies opening, closing, and hole filling to stabilize the foreground mask.
static cv::Mat cleanBinary(const cv::Mat &binary) {
    int morph = std::max(1, gMorphSize);
    if (morph % 2 == 0) {
        ++morph;
    }
    if (morph <= 1) {
        return fillForegroundHoles(binary);
    }

    cv::Mat cleaned;
    const cv::Mat kernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(morph, morph));
    cv::morphologyEx(binary, cleaned, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, kernel);
    return fillForegroundHoles(cleaned);
}

// Converts a Hu moment into the compact signed-log feature used by the project.
static double signedLogMoment(double value) {
    if (std::abs(value) < 1e-30) {
        return 0.0;
    }
    return (value < 0.0 ? -1.0 : 1.0) * std::log10(std::abs(value));
}

// Computes an oriented bounding box aligned with the central moment axis.
static void computeMomentAlignedBox(const cv::Mat &mask, RegionFeature &region) {
    const cv::Point2d majorAxis(std::cos(region.orientation), std::sin(region.orientation));
    const cv::Point2d minorAxis(-std::sin(region.orientation), std::cos(region.orientation));

    double minMajor = std::numeric_limits<double>::infinity();
    double maxMajor = -std::numeric_limits<double>::infinity();
    double minMinor = std::numeric_limits<double>::infinity();
    double maxMinor = -std::numeric_limits<double>::infinity();

    for (int y = 0; y < mask.rows; ++y) {
        const unsigned char *row = mask.ptr<unsigned char>(y);
        for (int x = 0; x < mask.cols; ++x) {
            if (row[x] == 0) {
                continue;
            }
            const cv::Point2d offset =
                cv::Point2d(static_cast<double>(x), static_cast<double>(y)) - region.centroid;
            minMajor = std::min(minMajor, offset.dot(majorAxis));
            maxMajor = std::max(maxMajor, offset.dot(majorAxis));
            minMinor = std::min(minMinor, offset.dot(minorAxis));
            maxMinor = std::max(maxMinor, offset.dot(minorAxis));
        }
    }

    if (!std::isfinite(minMajor)) {
        region.orientedBox = {region.centroid, region.centroid, region.centroid, region.centroid};
        return;
    }

    region.minMajor = minMajor;
    region.maxMajor = maxMajor;
    region.minMinor = minMinor;
    region.maxMinor = maxMinor;
    region.orientedWidth = std::max(1.0, maxMajor - minMajor + 1.0);
    region.orientedHeight = std::max(1.0, maxMinor - minMinor + 1.0);
    region.aspectRatio = std::min(region.orientedWidth, region.orientedHeight) /
                         std::max(region.orientedWidth, region.orientedHeight);
    region.percentFilled =
        static_cast<double>(region.area) / (region.orientedWidth * region.orientedHeight);
    region.orientedBox = {
        region.centroid + majorAxis * minMajor + minorAxis * minMinor,
        region.centroid + majorAxis * maxMajor + minorAxis * minMinor,
        region.centroid + majorAxis * maxMajor + minorAxis * maxMinor,
        region.centroid + majorAxis * minMajor + minorAxis * maxMinor,
    };
}

// Builds the five hand-made region features used by object_model.csv.
static std::vector<double> buildFeatureVector(const cv::Moments &moments,
                                              const RegionFeature &region) {
    double hu[7] = {};
    cv::HuMoments(moments, hu);
    return {region.percentFilled, region.aspectRatio, signedLogMoment(hu[0]),
            signedLogMoment(hu[1]), signedLogMoment(hu[2])};
}

// Segments foreground components and computes features for major regions.
static std::vector<RegionFeature> findRegions(const cv::Mat &binary, cv::Mat &componentLabels) {
    cv::Mat stats;
    cv::Mat centroids;
    const int count = cv::connectedComponentsWithStats(binary, componentLabels, stats, centroids, 8);

    std::vector<RegionFeature> regions;
    for (int label = 1; label < count; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < gMinArea) {
            continue;
        }

        cv::Mat mask = componentLabels == label;
        const cv::Moments moments = cv::moments(mask, true);
        if (std::abs(moments.m00) < 1e-9) {
            continue;
        }

        RegionFeature region;
        region.componentLabel = label;
        region.area = area;
        region.centroid = cv::Point2d(moments.m10 / moments.m00, moments.m01 / moments.m00);
        region.bbox = cv::Rect(stats.at<int>(label, cv::CC_STAT_LEFT),
                               stats.at<int>(label, cv::CC_STAT_TOP),
                               stats.at<int>(label, cv::CC_STAT_WIDTH),
                               stats.at<int>(label, cv::CC_STAT_HEIGHT));
        region.orientation = 0.5 * std::atan2(2.0 * moments.mu11, moments.mu20 - moments.mu02);
        computeMomentAlignedBox(mask, region);
        region.values = buildFeatureVector(moments, region);
        regions.push_back(region);
    }

    std::sort(regions.begin(), regions.end(),
              [](const RegionFeature &a, const RegionFeature &b) { return a.area > b.area; });
    if (static_cast<int>(regions.size()) > gMaxRegions) {
        regions.resize(gMaxRegions);
    }
    return regions;
}

// Loads the object DB CSV used by both the GUI and threshold_or.exe.
static std::vector<FeatureSample> loadModel(const std::string &modelPath) {
    std::ifstream in(modelPath);
    if (!in) {
        return {};
    }

    std::vector<FeatureSample> samples;
    std::string line;
    bool firstLine = true;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        if (firstLine) {
            firstLine = false;
            if (line.rfind("label,", 0) == 0) {
                continue;
            }
        }

        std::stringstream ss(line);
        std::string cell;
        FeatureSample sample;
        if (!std::getline(ss, sample.label, ',')) {
            continue;
        }
        while (std::getline(ss, cell, ',')) {
            sample.values.push_back(std::stod(cell));
        }
        if (!sample.label.empty() && !sample.values.empty()) {
            samples.push_back(sample);
        }
    }
    return samples;
}

// Writes the object DB CSV after additions or deletions.
static void saveModel(const std::vector<FeatureSample> &samples, const std::string &modelPath) {
    std::ofstream out(modelPath);
    if (!out) {
        throw std::runtime_error("could not write model: " + modelPath);
    }
    const size_t featureCount = samples.empty() ? 0 : samples.front().values.size();
    out << "label";
    for (size_t i = 0; i < featureCount; ++i) {
        out << ",f" << i;
    }
    out << "\n" << std::setprecision(17);
    for (const FeatureSample &sample : samples) {
        out << sample.label;
        for (double value : sample.values) {
            out << "," << value;
        }
        out << "\n";
    }
}

// Computes per-feature standard deviation for scaled Euclidean matching.
static std::vector<double> featureStdDev(const std::vector<FeatureSample> &samples) {
    if (samples.empty()) {
        return std::vector<double>(5, 1.0);
    }

    const size_t featureCount = samples.front().values.size();
    std::vector<double> mean(featureCount, 0.0);
    std::vector<double> stdev(featureCount, 0.0);
    for (const FeatureSample &sample : samples) {
        for (size_t i = 0; i < featureCount; ++i) {
            mean[i] += sample.values[i];
        }
    }
    for (double &value : mean) {
        value /= static_cast<double>(samples.size());
    }
    for (const FeatureSample &sample : samples) {
        for (size_t i = 0; i < featureCount; ++i) {
            const double diff = sample.values[i] - mean[i];
            stdev[i] += diff * diff;
        }
    }
    for (double &value : stdev) {
        value = std::sqrt(value / static_cast<double>(samples.size()));
        if (value < 1e-6) {
            value = 1.0;
        }
    }
    return stdev;
}

// Classifies a region by nearest DB row in scaled feature space.
static std::pair<std::string, double> classifyRegion(
    const RegionFeature &region, const std::vector<FeatureSample> &samples) {
    if (samples.empty()) {
        return {"untrained", std::numeric_limits<double>::quiet_NaN()};
    }

    const std::vector<double> stdev = featureStdDev(samples);
    std::string bestLabel = "unknown";
    double bestDistance = std::numeric_limits<double>::infinity();
    for (const FeatureSample &sample : samples) {
        if (sample.values.size() != region.values.size()) {
            continue;
        }
        double sum = 0.0;
        for (size_t i = 0; i < region.values.size(); ++i) {
            const double diff = (region.values[i] - sample.values[i]) / stdev[i];
            sum += diff * diff;
        }
        const double distance = std::sqrt(sum);
        if (distance < bestDistance) {
            bestDistance = distance;
            bestLabel = sample.label;
        }
    }
    return {bestLabel, bestDistance};
}

// Loads the ResNet18 ONNX model the first time embedding mode needs it.
static void ensureEmbeddingNetLoaded(const GuiOptions &options) {
    if (gEmbeddingNetLoaded) {
        return;
    }
    gEmbeddingNet = cv::dnn::readNetFromONNX(options.networkPath);
    if (gEmbeddingNet.empty()) {
        throw std::runtime_error("could not load embedding network: " + options.networkPath);
    }
    gEmbeddingNetLoaded = true;
}

// Rotates and crops the original object ROI before ResNet embedding.
static cv::Mat prepareEmbeddingImage(const cv::Mat &frame, const RegionFeature &region) {
    const int largest = static_cast<int>(1.414 * std::max(frame.cols, frame.rows));
    cv::Mat rotated;
    cv::Mat transform =
        cv::getRotationMatrix2D(region.centroid, -region.orientation * 180.0 / CV_PI, 1.0);
    cv::warpAffine(frame, rotated, transform, cv::Size(largest, largest), cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(245, 245, 245));

    const int margin =
        static_cast<int>(std::round(0.10 * std::max(region.orientedWidth, region.orientedHeight)));
    int left = static_cast<int>(std::floor(region.centroid.x + region.minMajor)) - margin;
    int top = static_cast<int>(std::floor(region.centroid.y + region.minMinor)) - margin;
    int width = static_cast<int>(std::ceil(region.maxMajor - region.minMajor + 1.0)) +
                2 * margin;
    int height = static_cast<int>(std::ceil(region.maxMinor - region.minMinor + 1.0)) +
                 2 * margin;

    left = std::clamp(left, 0, rotated.cols - 1);
    top = std::clamp(top, 0, rotated.rows - 1);
    width = std::clamp(width, 1, rotated.cols - left);
    height = std::clamp(height, 1, rotated.rows - top);
    return rotated(cv::Rect(left, top, width, height)).clone();
}

// Computes the 512-D ResNet18 global-average-pooling embedding for a region.
static std::vector<double> computeEmbedding(const cv::Mat &frame, const RegionFeature &region,
                                            const GuiOptions &options) {
    ensureEmbeddingNetLoaded(options);
    cv::Mat roi = prepareEmbeddingImage(frame, region);
    cv::Mat resized;
    cv::resize(roi, resized, cv::Size(224, 224));

    cv::Mat blob;
    cv::dnn::blobFromImage(resized, blob, (1.0 / 255.0) * (1.0 / 0.226),
                           cv::Size(224, 224), cv::Scalar(124, 116, 104), true, false,
                           CV_32F);
    gEmbeddingNet.setInput(blob);
    cv::Mat embedding =
        gEmbeddingNet.forward("onnx_node!resnetv22_flatten0_reshape0").reshape(1, 1);

    std::vector<double> values;
    values.reserve(static_cast<size_t>(embedding.total()));
    const float *row = embedding.ptr<float>(0);
    for (int i = 0; i < embedding.cols; ++i) {
        values.push_back(static_cast<double>(row[i]));
    }
    return values;
}

// Measures cosine distance between two embedding vectors.
static double cosineDistance(const std::vector<double> &a, const std::vector<double> &b) {
    if (a.size() != b.size() || a.empty()) {
        return std::numeric_limits<double>::infinity();
    }

    double dot = 0.0;
    double normA = 0.0;
    double normB = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        normA += a[i] * a[i];
        normB += b[i] * b[i];
    }
    if (normA < 1e-12 || normB < 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    return 1.0 - dot / (std::sqrt(normA) * std::sqrt(normB));
}

// Classifies a CNN embedding by nearest DB row using cosine distance.
static std::pair<std::string, double> classifyEmbedding(
    const std::vector<double> &embedding, const std::vector<FeatureSample> &samples) {
    if (samples.empty()) {
        return {"untrained", std::numeric_limits<double>::quiet_NaN()};
    }

    std::string bestLabel = "unknown";
    double bestDistance = std::numeric_limits<double>::infinity();
    for (const FeatureSample &sample : samples) {
        const double distance = cosineDistance(embedding, sample.values);
        if (distance < bestDistance) {
            bestDistance = distance;
            bestLabel = sample.label;
        }
    }
    return {bestLabel, bestDistance};
}

// Chooses the active classifier: hand-built region features or ResNet embeddings.
static std::pair<std::string, double> classifyCurrent(
    const cv::Mat &frame, const RegionFeature &region, const std::vector<FeatureSample> &samples,
    const GuiOptions &options, std::vector<double> *activeVector = nullptr) {
    if (options.useEmbedding) {
        std::vector<double> embedding = computeEmbedding(frame, region, options);
        if (activeVector != nullptr) {
            *activeVector = embedding;
        }
        return classifyEmbedding(embedding, samples);
    }
    if (activeVector != nullptr) {
        *activeVector = region.values;
    }
    return classifyRegion(region, samples);
}

// Returns a repeatable high-contrast component color.
static cv::Vec3b regionColor(int index) {
    static const std::vector<cv::Vec3b> palette = {
        {230, 25, 75}, {60, 180, 75}, {255, 225, 25}, {0, 130, 200},
        {245, 130, 48}, {145, 30, 180}, {70, 240, 240}, {240, 50, 230},
    };
    return palette[index % static_cast<int>(palette.size())];
}

// Builds a color region map for the component preview panel.
static cv::Mat buildRegionMap(const cv::Mat &labels, const std::vector<RegionFeature> &regions) {
    cv::Mat map(labels.rows, labels.cols, CV_8UC3, cv::Scalar(0, 0, 0));
    for (size_t i = 0; i < regions.size(); ++i) {
        map.setTo(regionColor(static_cast<int>(i)), labels == regions[i].componentLabel);
    }
    return map;
}

// Draws geometric features and the predicted label on one region.
static void drawRegion(cv::Mat &image, const RegionFeature &region, const std::string &label,
                       double distance) {
    cv::rectangle(image, region.bbox, cv::Scalar(0, 200, 0), 2);
    cv::circle(image, region.centroid, 4, cv::Scalar(0, 0, 255), -1);

    const double axisLength = std::max(25.0, std::min(90.0, std::sqrt(region.area) * 0.8));
    const cv::Point2d direction(std::cos(region.orientation), std::sin(region.orientation));
    cv::line(image, region.centroid - direction * axisLength,
             region.centroid + direction * axisLength, cv::Scalar(255, 0, 0), 2, cv::LINE_AA);

    for (size_t i = 0; i < region.orientedBox.size(); ++i) {
        cv::line(image, region.orientedBox[i], region.orientedBox[(i + 1) % region.orientedBox.size()],
                 cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    }

    std::ostringstream text;
    text << label;
    if (std::isfinite(distance)) {
        text << " d=" << std::fixed << std::setprecision(1) << distance;
    }
    text << " fill=" << std::setprecision(2) << region.percentFilled
         << " ar=" << region.aspectRatio;
    int y = region.bbox.y - 8;
    if (y < 48) {
        y = region.bbox.y + region.bbox.height + 22;
    }
    cv::putText(image, text.str(), cv::Point(std::max(4, region.bbox.x), std::min(image.rows - 8, y)),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 200, 0), 2, cv::LINE_AA);
}

// Draws a text row on the dashboard canvas.
static void putRow(cv::Mat &canvas, const std::string &text, int x, int y,
                   double scale = 0.48, cv::Scalar color = cv::Scalar(35, 35, 35),
                   int thickness = 1) {
    cv::putText(canvas, text, cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, scale, color,
                thickness, cv::LINE_AA);
}

// Places a resized image panel with a label on the dashboard canvas.
static void drawPanel(cv::Mat &canvas, const cv::Mat &image, const cv::Rect &rect,
                      const std::string &title) {
    cv::rectangle(canvas, rect, cv::Scalar(205, 205, 205), 1);
    cv::putText(canvas, title, cv::Point(rect.x + 10, rect.y + 24), cv::FONT_HERSHEY_SIMPLEX,
                0.65, cv::Scalar(25, 25, 25), 2, cv::LINE_AA);

    cv::Mat display;
    if (image.channels() == 1) {
        cv::cvtColor(image, display, cv::COLOR_GRAY2BGR);
    } else {
        display = image;
    }
    const cv::Rect imageRect(rect.x + 8, rect.y + 34, rect.width - 16, rect.height - 42);
    cv::Mat resized;
    cv::resize(display, resized, imageRect.size(), 0, 0, cv::INTER_AREA);
    resized.copyTo(canvas(imageRect));
}

// Builds the full GUI dashboard image shown in the main HighGUI window.
static cv::Mat buildDashboard(const cv::Mat &frame, const cv::Mat &threshold,
                              const cv::Mat &regionMap, const cv::Mat &overlay,
                              const std::vector<FeatureSample> &samples, int selectedRow,
                              int thresholdUsed, const std::string &status,
                              const GuiOptions &options) {
    cv::Mat canvas(760, 1240, CV_8UC3, cv::Scalar(245, 247, 249));
    drawPanel(canvas, overlay, cv::Rect(12, 12, 760, 520), "Live recognition");
    drawPanel(canvas, threshold, cv::Rect(12, 542, 374, 206), "Threshold");
    drawPanel(canvas, regionMap, cv::Rect(398, 542, 374, 206), "Regions");

    const cv::Rect side(790, 12, 438, 736);
    cv::rectangle(canvas, side, cv::Scalar(230, 230, 230), 1);
    putRow(canvas, options.useEmbedding ? "ResNet18 Embedding DB" : "Object DB", 806, 42,
           0.72, cv::Scalar(20, 20, 20), 2);

    std::ostringstream config;
    config << "threshold=" << thresholdUsed << "  blur=" << gBlurSize
           << "  morph=" << gMorphSize << "  minArea=" << gMinArea;
    putRow(canvas, config.str(), 806, 70);
    putRow(canvas, "a add  d delete  n/p select  r reload  s snapshot  q quit", 806, 94, 0.43);

    int y = 132;
    if (options.useEmbedding) {
        putRow(canvas, "#  label             dim     f0      f1      f2", 806, y, 0.45,
               cv::Scalar(70, 70, 70), 1);
    } else {
        putRow(canvas, "#  label             fill   aspect   hu0     hu1     hu2", 806, y,
               0.45, cv::Scalar(70, 70, 70), 1);
    }
    y += 20;
    for (size_t i = 0; i < samples.size(); ++i) {
        const bool selected = static_cast<int>(i) == selectedRow;
        if (selected) {
            cv::rectangle(canvas, cv::Rect(800, y - 16, 416, 22), cv::Scalar(220, 235, 255), -1);
        }
        std::ostringstream row;
        row << std::setw(2) << i << " " << std::left << std::setw(16) << samples[i].label
            << std::right << std::fixed << std::setprecision(2);
        if (options.useEmbedding) {
            row << std::setw(6) << samples[i].values.size();
            for (size_t j = 0; j < std::min<size_t>(3, samples[i].values.size()); ++j) {
                row << std::setw(8) << samples[i].values[j];
            }
        } else {
            row << std::setw(6) << samples[i].values[0] << std::setw(8)
                << samples[i].values[1] << std::setw(8) << samples[i].values[2]
                << std::setw(8) << samples[i].values[3] << std::setw(8)
                << samples[i].values[4];
        }
        putRow(canvas, row.str(), 806, y, 0.45,
               selected ? cv::Scalar(0, 80, 160) : cv::Scalar(35, 35, 35),
               selected ? 2 : 1);
        y += 24;
    }

    y = 660;
    putRow(canvas, "Status", 806, y, 0.62, cv::Scalar(20, 20, 20), 2);
    putRow(canvas, status, 806, y + 28, 0.48, cv::Scalar(30, 30, 30), 1);
    (void)frame;
    return canvas;
}

// Saves raw, threshold, and overlay frames for report screenshots.
static void saveSnapshot(const std::string &saveDir, const cv::Mat &frame, const cv::Mat &threshold,
                         const cv::Mat &overlay) {
    fs::create_directories(saveDir);
    const auto now = std::chrono::system_clock::now();
    const auto stamp = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
    const fs::path base = fs::path(saveDir) / std::to_string(stamp);
    cv::imwrite((base.string() + "_input.png"), frame);
    cv::imwrite((base.string() + "_threshold.png"), threshold);
    cv::imwrite((base.string() + "_overlay.png"), overlay);
}

// Runs the C++ GUI loop and handles all keyboard DB actions.
static int runGui(const GuiOptions &options) {
    std::vector<FeatureSample> samples = loadModel(options.modelPath);
    int selectedRow = samples.empty() ? -1 : 0;
    if (options.useEmbedding) {
        ensureEmbeddingNetLoaded(options);
    }
    std::string status = std::string(options.useEmbedding ? "Embedding mode: " : "Hand-feature mode: ") +
                         "Loaded " + std::to_string(samples.size()) + " DB item(s)";

    cv::VideoCapture capture(options.cameraIndex, cv::CAP_DSHOW);
    if (!capture.isOpened()) {
        capture.open(options.cameraIndex);
    }
    if (!capture.isOpened()) {
        throw std::runtime_error("could not open camera " + std::to_string(options.cameraIndex));
    }

    cv::namedWindow("Object Recognition GUI", cv::WINDOW_NORMAL);
    cv::resizeWindow("Object Recognition GUI", 1240, 760);
    cv::namedWindow("Pipeline Controls", cv::WINDOW_NORMAL);
    cv::resizeWindow("Pipeline Controls", 420, 220);
    cv::createTrackbar("blur", "Pipeline Controls", &gBlurSize, 31);
    cv::createTrackbar("morph", "Pipeline Controls", &gMorphSize, 31);
    cv::createTrackbar("min area", "Pipeline Controls", &gMinArea, 20000);
    cv::createTrackbar("max regions", "Pipeline Controls", &gMaxRegions, 10);
    cv::createTrackbar("use fixed thresh", "Pipeline Controls", &gUseFixedThreshold, 1);
    cv::createTrackbar("fixed thresh", "Pipeline Controls", &gFixedThreshold, 255);

    cv::Mat frame;
    while (capture.read(frame)) {
        gMaxRegions = std::max(1, gMaxRegions);
        gMinArea = std::max(1, gMinArea);

        int thresholdUsed = 0;
        cv::Mat threshold = cleanBinary(thresholdFrame(frame, thresholdUsed));
        cv::Mat labels;
        std::vector<RegionFeature> regions = findRegions(threshold, labels);
        cv::Mat regionMap = buildRegionMap(labels, regions);
        cv::Mat overlay = frame.clone();
        for (const RegionFeature &region : regions) {
            const auto [label, distance] = classifyCurrent(frame, region, samples, options);
            drawRegion(overlay, region, label, distance);
        }

        if (!regions.empty()) {
            std::ostringstream features;
            std::vector<double> activeVector;
            const auto [label, distance] =
                classifyCurrent(frame, regions.front(), samples, options, &activeVector);
            features << label << " distance=" << std::fixed << std::setprecision(2) << distance
                     << " fill=" << regions.front().values[0]
                     << " aspect=" << regions.front().values[1];
            if (options.useEmbedding) {
                features << " embedding_dim=" << activeVector.size();
            }
            status = features.str();
        } else {
            status = "No foreground region detected";
        }

        cv::Mat dashboard =
            buildDashboard(frame, threshold, regionMap, overlay, samples, selectedRow,
                           thresholdUsed, status, options);
        cv::imshow("Object Recognition GUI", dashboard);

        const int key = cv::waitKey(20);
        if (key == 27 || key == 'q' || key == 'Q') {
            break;
        }
        if ((key == 'n' || key == 'N' || key == 83) && !samples.empty()) {
            selectedRow = (selectedRow + 1) % static_cast<int>(samples.size());
        } else if ((key == 'p' || key == 'P' || key == 81) && !samples.empty()) {
            selectedRow = (selectedRow - 1 + static_cast<int>(samples.size())) %
                          static_cast<int>(samples.size());
        } else if (key == 'r' || key == 'R') {
            samples = loadModel(options.modelPath);
            selectedRow = samples.empty() ? -1 : 0;
            status = "Reloaded " + std::to_string(samples.size()) + " DB item(s)";
        } else if (key == 'w' || key == 'W') {
            saveModel(samples, options.modelPath);
            status = "Saved DB to " + options.modelPath;
        } else if (key == 's' || key == 'S') {
            saveSnapshot(options.saveDir, frame, threshold, overlay);
            status = "Saved snapshot set to " + options.saveDir;
        } else if ((key == 'd' || key == 'D') && selectedRow >= 0 &&
                   selectedRow < static_cast<int>(samples.size())) {
            const std::string removed = samples[selectedRow].label;
            samples.erase(samples.begin() + selectedRow);
            if (samples.empty()) {
                selectedRow = -1;
            } else {
                selectedRow = std::min(selectedRow, static_cast<int>(samples.size()) - 1);
            }
            saveModel(samples, options.modelPath);
            status = "Deleted " + removed + " and saved DB";
        } else if (key == 'a' || key == 'A') {
            if (regions.empty()) {
                status = "Cannot add: no foreground region";
                continue;
            }
            std::cout << "\nEnter label for current object: ";
            std::string label;
            std::getline(std::cin, label);
            if (label.empty()) {
                status = "Add cancelled: empty label";
                continue;
            }
            std::vector<double> activeVector;
            classifyCurrent(frame, regions.front(), samples, options, &activeVector);
            samples.push_back({label, activeVector});
            selectedRow = static_cast<int>(samples.size()) - 1;
            saveModel(samples, options.modelPath);
            status = "Added " + label + " and saved DB";
        }
    }
    return 0;
}

// Parses options, launches the GUI, and reports any startup/runtime errors.
int main(int argc, char **argv) {
    try {
        return runGui(parseArgs(argc, argv));
    } catch (const std::exception &err) {
        std::cerr << "Error: " << err.what() << "\n";
        printUsage(argv[0]);
        return 1;
    }
}
