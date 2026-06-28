/*
 * Project 3 - Real-time 2-D Object Recognition
 * Author: Shreyas Raman
 *
 * Implements a thresholding, training, and recognition pipeline for dark
 * 2-D objects on a light background. The thresholding step is implemented
 * from scratch with explicit pixel loops; OpenCV is used for I/O, display,
 * morphology, connected components, and moment features.
 */

#include "threshold_or.hpp"

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static cv::dnn::Net gEmbeddingNet;
static bool gEmbeddingNetLoaded = false;

// Prints command-line usage and the supported operating modes.
static void printUsage(const char *programName) {
    std::cout
        << "Usage:\n"
        << "  " << programName << " [image-or-directory]\n"
        << "  " << programName << " --video video_file\n"
        << "  " << programName << " --camera [index]\n"
        << "  " << programName << " --train training_dir --model object_model.csv\n"
        << "  " << programName << " --eval test_dir --model object_model.csv\n"
        << "  " << programName << " --recognize --model object_model.csv [image-or-directory]\n\n"
        << "Training directory layout:\n"
        << "  training_dir/class_name/image1.png\n"
        << "  training_dir/class_name/image2.png\n\n"
        << "Options:\n"
        << "  --threshold value  Use a fixed foreground threshold from 0-255.\n"
        << "  --blur odd_value   Blur size before thresholding, default 5. Use 0 to disable.\n"
        << "  --morph odd_value  Morphological cleanup size, default 3. Use 0 to disable.\n"
        << "  --min-area value   Ignore connected components smaller than this, default 500.\n"
        << "  --max-regions n    Maximum regions to label per frame, default 10.\n"
        << "  --save-dir dir     Output directory, default threshold_output.\n"
        << "  --embedding        Use ResNet18 CNN embeddings instead of hand-built features.\n"
        << "  --network path     ONNX network for --embedding, default resnet18-v2-7.onnx.\n"
        << "  --no-display       Save/process without opening windows.\n"
        << "  In camera/video mode, press n to save a training vector, t to save a test image.\n"
        << "  --help             Show this help.\n";
}

// Parses a complete integer and reports whether conversion succeeded.
static bool parseInt(const std::string &text, int &value) {
    try {
        size_t used = 0;
        int parsed = std::stoi(text, &used);
        if (used != text.size()) {
            return false;
        }
        value = parsed;
        return true;
    } catch (...) {
        return false;
    }
}

// Converts argv into an Options object and validates incompatible modes.
static Options parseArgs(int argc, char **argv) {
    Options options;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            printUsage(argv[0]);
            std::exit(0);
        } else if (arg == "--train") {
            if (++i >= argc) {
                throw std::runtime_error("--train needs a directory path");
            }
            options.trainDir = argv[i];
        } else if (arg == "--eval") {
            if (++i >= argc) {
                throw std::runtime_error("--eval needs a directory path");
            }
            options.evalDir = argv[i];
        } else if (arg == "--recognize") {
            options.recognize = true;
        } else if (arg == "--model") {
            if (++i >= argc) {
                throw std::runtime_error("--model needs a file path");
            }
            options.modelPath = argv[i];
        } else if (arg == "--embedding") {
            options.useEmbedding = true;
        } else if (arg == "--network") {
            if (++i >= argc) {
                throw std::runtime_error("--network needs a file path");
            }
            options.networkPath = argv[i];
        } else if (arg == "--video") {
            if (++i >= argc) {
                throw std::runtime_error("--video needs a file path");
            }
            options.videoPath = argv[i];
        } else if (arg == "--camera") {
            options.cameraIndex = 0;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                int parsed = 0;
                if (!parseInt(argv[i + 1], parsed)) {
                    throw std::runtime_error("--camera index must be an integer");
                }
                options.cameraIndex = parsed;
                ++i;
            }
        } else if (arg == "--threshold") {
            if (++i >= argc) {
                throw std::runtime_error("--threshold needs a value");
            }
            int parsed = 0;
            if (!parseInt(argv[i], parsed) || parsed < 0 || parsed > 255) {
                throw std::runtime_error("--threshold must be an integer from 0 to 255");
            }
            options.fixedThreshold = parsed;
        } else if (arg == "--blur") {
            if (++i >= argc) {
                throw std::runtime_error("--blur needs a value");
            }
            int parsed = 0;
            if (!parseInt(argv[i], parsed) || parsed < 0) {
                throw std::runtime_error("--blur must be a non-negative integer");
            }
            if (parsed > 0 && parsed % 2 == 0) {
                ++parsed;
            }
            options.blurSize = parsed;
        } else if (arg == "--morph") {
            if (++i >= argc) {
                throw std::runtime_error("--morph needs a value");
            }
            int parsed = 0;
            if (!parseInt(argv[i], parsed) || parsed < 0) {
                throw std::runtime_error("--morph must be a non-negative integer");
            }
            if (parsed > 0 && parsed % 2 == 0) {
                ++parsed;
            }
            options.morphSize = parsed;
        } else if (arg == "--min-area") {
            if (++i >= argc) {
                throw std::runtime_error("--min-area needs a value");
            }
            int parsed = 0;
            if (!parseInt(argv[i], parsed) || parsed < 1) {
                throw std::runtime_error("--min-area must be a positive integer");
            }
            options.minArea = parsed;
        } else if (arg == "--max-regions") {
            if (++i >= argc) {
                throw std::runtime_error("--max-regions needs a value");
            }
            int parsed = 0;
            if (!parseInt(argv[i], parsed) || parsed < 1) {
                throw std::runtime_error("--max-regions must be a positive integer");
            }
            options.maxRegions = parsed;
        } else if (arg == "--save-dir") {
            if (++i >= argc) {
                throw std::runtime_error("--save-dir needs a directory path");
            }
            options.saveDir = argv[i];
        } else if (arg == "--no-display") {
            options.display = false;
        } else if (!arg.empty() && arg[0] == '-') {
            throw std::runtime_error("unknown option: " + arg);
        } else {
            if (options.inputPath.has_value()) {
                throw std::runtime_error("only one image/directory input can be provided");
            }
            options.inputPath = arg;
        }
    }

    if (options.trainDir.has_value() || options.evalDir.has_value()) {
        const int inputCount = static_cast<int>(options.inputPath.has_value()) +
                               static_cast<int>(options.videoPath.has_value()) +
                               (options.cameraIndex >= 0 ? 1 : 0);
        if (inputCount > 0) {
            throw std::runtime_error("--train/--eval cannot be combined with image/video/camera input");
        }
        if (options.trainDir.has_value() && options.evalDir.has_value()) {
            throw std::runtime_error("--train and --eval cannot be combined");
        }
        return options;
    }

    const int inputCount = static_cast<int>(options.inputPath.has_value()) +
                           static_cast<int>(options.videoPath.has_value()) +
                           (options.cameraIndex >= 0 ? 1 : 0);
    if (inputCount == 0) {
        options.cameraIndex = 0;
    } else if (inputCount > 1) {
        throw std::runtime_error("choose only one input source");
    }

    return options;
}

// Returns true when a path has an image extension supported by this program.
static bool hasImageExtension(const fs::path &path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" ||
           ext == ".tif" || ext == ".tiff";
}

// Collects image files from a file or directory, optionally walking subfolders.
static std::vector<fs::path> collectImages(const fs::path &path, bool recursive) {
    std::vector<fs::path> images;
    if (fs::is_regular_file(path) && hasImageExtension(path)) {
        images.push_back(path);
    } else if (fs::is_directory(path)) {
        if (recursive) {
            for (const fs::directory_entry &entry : fs::recursive_directory_iterator(path)) {
                if (entry.is_regular_file() && hasImageExtension(entry.path())) {
                    images.push_back(entry.path());
                }
            }
        } else {
            for (const fs::directory_entry &entry : fs::directory_iterator(path)) {
                if (entry.is_regular_file() && hasImageExtension(entry.path())) {
                    images.push_back(entry.path());
                }
            }
        }
    }
    std::sort(images.begin(), images.end());
    return images;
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

// Estimates a foreground threshold using a sampled ISODATA-style iteration.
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

        const int lowMean = static_cast<int>(lowSum / lowCount);
        const int highMean = static_cast<int>(highSum / highCount);
        const int next = (lowMean + highMean) / 2;
        if (std::abs(next - threshold) <= 1) {
            threshold = next;
            break;
        }
        threshold = next;
    }

    return std::clamp(threshold, 0, 255);
}

// Produces a binary foreground mask using either fixed or automatic thresholding.
static cv::Mat thresholdFrame(const cv::Mat &input, const Options &options, int &thresholdUsed) {
    cv::Mat working;
    if (options.blurSize > 1) {
        cv::GaussianBlur(input, working, cv::Size(options.blurSize, options.blurSize), 0.0);
    } else {
        working = input;
    }

    thresholdUsed = options.fixedThreshold.value_or(isodataThreshold(working));

    cv::Mat binary(input.rows, input.cols, CV_8UC1);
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

// Applies morphology and hole filling to remove specks and interior gaps from a mask.
static cv::Mat cleanBinary(const cv::Mat &binary, const Options &options) {
    if (options.morphSize <= 1) {
        return fillForegroundHoles(binary);
    }

    cv::Mat cleaned;
    const cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(options.morphSize, options.morphSize));
    cv::morphologyEx(binary, cleaned, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(cleaned, cleaned, cv::MORPH_CLOSE, kernel);
    return fillForegroundHoles(cleaned);
}

// Divides two values while avoiding unstable zero-denominator results.
static double safeDivide(double numerator, double denominator, double fallback = 0.0) {
    return std::abs(denominator) < 1e-9 ? fallback : numerator / denominator;
}

// Converts a moment value into a compact signed log value.
static double signedLogMoment(double value) {
    if (std::abs(value) < 1e-30) {
        return 0.0;
    }
    return (value < 0.0 ? -1.0 : 1.0) * std::log10(std::abs(value));
}

// Computes the oriented bounding box aligned to the central-moment axis.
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
            const double major = offset.dot(majorAxis);
            const double minor = offset.dot(minorAxis);
            minMajor = std::min(minMajor, major);
            maxMajor = std::max(maxMajor, major);
            minMinor = std::min(minMinor, minor);
            maxMinor = std::max(maxMinor, minor);
        }
    }

    if (!std::isfinite(minMajor) || !std::isfinite(minMinor)) {
        region.orientedBox = {region.centroid, region.centroid, region.centroid, region.centroid};
        return;
    }

    region.minMajor = minMajor;
    region.maxMajor = maxMajor;
    region.minMinor = minMinor;
    region.maxMinor = maxMinor;
    region.orientedWidth = std::max(1.0, maxMajor - minMajor + 1.0);
    region.orientedHeight = std::max(1.0, maxMinor - minMinor + 1.0);
    region.aspectRatio =
        std::min(region.orientedWidth, region.orientedHeight) /
        std::max(region.orientedWidth, region.orientedHeight);
    region.percentFilled = safeDivide(region.area, region.orientedWidth * region.orientedHeight);

    region.orientedBox = {
        region.centroid + majorAxis * minMajor + minorAxis * minMinor,
        region.centroid + majorAxis * maxMajor + minorAxis * minMinor,
        region.centroid + majorAxis * maxMajor + minorAxis * maxMinor,
        region.centroid + majorAxis * minMajor + minorAxis * maxMinor,
    };
}

// Builds region-based, translation/scale/rotation-friendly shape features.
static std::vector<double> buildFeatureVector(const cv::Moments &moments,
                                              const RegionFeature &region) {
    double hu[7] = {};
    cv::HuMoments(moments, hu);

    std::vector<double> features;
    features.reserve(5);
    features.push_back(region.percentFilled);
    features.push_back(region.aspectRatio);
    features.push_back(signedLogMoment(hu[0]));
    features.push_back(signedLogMoment(hu[1]));
    features.push_back(signedLogMoment(hu[2]));
    return features;
}

// Loads the ResNet18 ONNX model used for CNN embeddings.
static void ensureEmbeddingNetLoaded(const Options &options) {
    if (gEmbeddingNetLoaded) {
        return;
    }

    gEmbeddingNet = cv::dnn::readNetFromONNX(options.networkPath);
    if (gEmbeddingNet.empty()) {
        throw std::runtime_error("could not load embedding network: " + options.networkPath);
    }
    gEmbeddingNetLoaded = true;
}

// Prepares the original object ROI for ResNet embedding.
// Adapted from Bruce A. Maxwell's Project 3 utilities.cpp prepEmbeddingImage helper.
static cv::Mat prepareEmbeddingImage(const cv::Mat &frame, const RegionFeature &region) {
    const int largest = static_cast<int>(1.414 * std::max(frame.cols, frame.rows));
    cv::Mat rotated;
    cv::Mat transform = cv::getRotationMatrix2D(
        region.centroid, -region.orientation * 180.0 / CV_PI, 1.0);
    cv::warpAffine(frame, rotated, transform, cv::Size(largest, largest),
                   cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(245, 245, 245));

    const int margin =
        static_cast<int>(std::round(0.10 * std::max(region.orientedWidth, region.orientedHeight)));
    int left = static_cast<int>(std::floor(region.centroid.x + region.minMajor)) - margin;
    int top = static_cast<int>(std::floor(region.centroid.y + region.minMinor)) - margin;
    int width = static_cast<int>(std::ceil(region.maxMajor - region.minMajor + 1.0)) + 2 * margin;
    int height = static_cast<int>(std::ceil(region.maxMinor - region.minMinor + 1.0)) + 2 * margin;

    left = std::clamp(left, 0, rotated.cols - 1);
    top = std::clamp(top, 0, rotated.rows - 1);
    width = std::clamp(width, 1, rotated.cols - left);
    height = std::clamp(height, 1, rotated.rows - top);

    return rotated(cv::Rect(left, top, width, height)).clone();
}

// Computes the ResNet18 global-average-pooling embedding for one prepared ROI.
// Adapted from Bruce A. Maxwell's Project 3 utilities.cpp getEmbedding helper.
static std::vector<double> computeEmbedding(const cv::Mat &frame, const RegionFeature &region,
                                            const Options &options) {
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

// Classifies a CNN embedding by nearest training embedding using cosine distance.
static std::pair<std::string, double> classifyEmbedding(
    const std::vector<double> &embedding, const std::vector<FeatureSample> &samples) {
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

// Finds foreground components and extracts region-based shape features.
static std::vector<RegionFeature> findRegions(const cv::Mat &binary, const Options &options) {
    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int count = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8);

    std::vector<RegionFeature> regions;
    for (int label = 1; label < count; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < options.minArea) {
            continue;
        }

        cv::Mat mask = labels == label;
        const cv::Moments moments = cv::moments(mask, true);
        if (std::abs(moments.m00) < 1e-9) {
            continue;
        }

        RegionFeature region;
        region.area = static_cast<double>(area);
        region.centroid = cv::Point2d(moments.m10 / moments.m00, moments.m01 / moments.m00);
        region.bbox = cv::Rect(stats.at<int>(label, cv::CC_STAT_LEFT),
                               stats.at<int>(label, cv::CC_STAT_TOP),
                               stats.at<int>(label, cv::CC_STAT_WIDTH),
                               stats.at<int>(label, cv::CC_STAT_HEIGHT));
        region.orientation =
            0.5 * std::atan2(2.0 * moments.mu11, moments.mu20 - moments.mu02);
        computeMomentAlignedBox(mask, region);
        region.values = buildFeatureVector(moments, region);
        regions.push_back(region);
    }

    std::sort(regions.begin(), regions.end(),
              [](const RegionFeature &a, const RegionFeature &b) { return a.area > b.area; });
    if (static_cast<int>(regions.size()) > options.maxRegions) {
        regions.resize(options.maxRegions);
    }
    return regions;
}

// Returns a repeatable, high-contrast color for a sequential region index.
static cv::Vec3b regionColor(int index) {
    static const std::vector<cv::Vec3b> palette = {
        {230, 25, 75},   {60, 180, 75},   {255, 225, 25},  {0, 130, 200},
        {245, 130, 48},  {145, 30, 180},  {70, 240, 240},  {240, 50, 230},
        {210, 245, 60},  {250, 190, 190}, {0, 128, 128},   {230, 190, 255},
        {170, 110, 40},  {255, 250, 200}, {128, 0, 0},     {170, 255, 195},
        {128, 128, 0},   {255, 215, 180}, {0, 0, 128},     {128, 128, 128},
    };
    return palette[index % static_cast<int>(palette.size())];
}

// Builds a colored region map after filtering small components and limiting count.
static cv::Mat buildRegionMap(const cv::Mat &binary, const Options &options,
                              std::vector<RegionDisplay> *displayRegions = nullptr) {
    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int count = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8);

    std::vector<RegionDisplay> regions;
    for (int label = 1; label < count; ++label) {
        const int area = stats.at<int>(label, cv::CC_STAT_AREA);
        if (area < options.minArea) {
            continue;
        }

        RegionDisplay region;
        region.label = label;
        region.area = area;
        region.centroid =
            cv::Point2d(centroids.at<double>(label, 0), centroids.at<double>(label, 1));
        region.bbox = cv::Rect(stats.at<int>(label, cv::CC_STAT_LEFT),
                               stats.at<int>(label, cv::CC_STAT_TOP),
                               stats.at<int>(label, cv::CC_STAT_WIDTH),
                               stats.at<int>(label, cv::CC_STAT_HEIGHT));
        regions.push_back(region);
    }

    std::sort(regions.begin(), regions.end(),
              [](const RegionDisplay &a, const RegionDisplay &b) { return a.area > b.area; });
    if (static_cast<int>(regions.size()) > options.maxRegions) {
        regions.resize(options.maxRegions);
    }

    cv::Mat regionMap(binary.rows, binary.cols, CV_8UC3, cv::Scalar(0, 0, 0));
    for (size_t i = 0; i < regions.size(); ++i) {
        const cv::Mat mask = labels == regions[i].label;
        regionMap.setTo(regionColor(static_cast<int>(i)), mask);

        cv::rectangle(regionMap, regions[i].bbox, cv::Scalar(255, 255, 255), 1);
        cv::putText(regionMap, std::to_string(i + 1), regions[i].centroid,
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 2,
                    cv::LINE_AA);
    }

    if (displayRegions != nullptr) {
        *displayRegions = regions;
    }
    return regionMap;
}

// Derives a training label from a class folder name or image filename prefix.
static std::string labelForTrainingImage(const fs::path &trainingRoot, const fs::path &imagePath) {
    const fs::path parent = imagePath.parent_path();
    if (parent != trainingRoot && parent.has_filename()) {
        return parent.filename().string();
    }

    const std::string stem = imagePath.stem().string();
    std::string label;
    for (char ch : stem) {
        if (ch == '_' || ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            break;
        }
        label.push_back(ch);
    }
    return label.empty() ? stem : label;
}

// Writes labeled feature samples to a CSV model file.
static void saveModel(const std::vector<FeatureSample> &samples, const std::string &modelPath) {
    std::ofstream out(modelPath);
    if (!out) {
        throw std::runtime_error("could not open model for writing: " + modelPath);
    }

    out << "label";
    const size_t featureCount = samples.empty() ? 0 : samples.front().values.size();
    for (size_t i = 0; i < featureCount; ++i) {
        out << ",f" << i;
    }
    out << "\n";

    out << std::setprecision(17);
    for (const FeatureSample &sample : samples) {
        out << sample.label;
        for (double value : sample.values) {
            out << "," << value;
        }
        out << "\n";
    }
}

// Appends one labeled feature sample to the CSV model file, creating a header if needed.
static void appendSampleToModel(const FeatureSample &sample, const std::string &modelPath) {
    const fs::path modelFile(modelPath);
    const bool needsHeader = !fs::exists(modelFile) || fs::file_size(modelFile) == 0;

    std::ofstream out(modelPath, std::ios::app);
    if (!out) {
        throw std::runtime_error("could not open model for appending: " + modelPath);
    }

    if (needsHeader) {
        out << "label";
        for (size_t i = 0; i < sample.values.size(); ++i) {
            out << ",f" << i;
        }
        out << "\n";
    }

    out << std::setprecision(17) << sample.label;
    for (double value : sample.values) {
        out << "," << value;
    }
    out << "\n";
}

// Reads labeled feature samples from a CSV model file.
static std::vector<FeatureSample> loadModel(const std::string &modelPath) {
    std::ifstream in(modelPath);
    if (!in) {
        throw std::runtime_error("could not open model: " + modelPath);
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

    if (samples.empty()) {
        throw std::runtime_error("model contains no samples: " + modelPath);
    }
    return samples;
}

// Computes per-feature standard deviations for normalized nearest-neighbor distance.
static std::vector<double> featureStdDev(const std::vector<FeatureSample> &samples) {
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

// Classifies a region by nearest stored training sample in normalized feature space.
static std::pair<std::string, double> classifyRegion(const RegionFeature &region,
                                                     const std::vector<FeatureSample> &samples,
                                                     const std::vector<double> &stdev) {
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

// Formats a region feature vector for console output and on-image display.
static std::string featureVectorText(const RegionFeature &region) {
    std::ostringstream text;
    text << std::fixed << std::setprecision(3)
         << "fill=" << region.values[0]
         << " aspect=" << region.values[1]
         << " hu0=" << region.values[2]
         << " hu1=" << region.values[3]
         << " hu2=" << region.values[4];
    return text.str();
}

// Draws a short status string in the upper-left corner of an image.
static void putStatus(cv::Mat &image, const std::string &text) {
    cv::putText(image, text, cv::Point(18, 32), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 180, 255), 2, cv::LINE_AA);
}

// Draws a region's moment axis, oriented bounding box, axis-aligned box, and features.
static void drawRegion(cv::Mat &image, const RegionFeature &region, const std::string &label,
                       double distance) {
    cv::rectangle(image, region.bbox, cv::Scalar(0, 200, 0), 2);
    cv::circle(image, region.centroid, 4, cv::Scalar(0, 0, 255), -1);

    const double axisLength = std::max(25.0, std::min(90.0, std::sqrt(region.area) * 0.8));
    const cv::Point2d direction(std::cos(region.orientation), std::sin(region.orientation));
    const cv::Point p1 = region.centroid - direction * axisLength;
    const cv::Point p2 = region.centroid + direction * axisLength;
    cv::line(image, p1, p2, cv::Scalar(255, 0, 0), 2, cv::LINE_AA);

    for (size_t i = 0; i < region.orientedBox.size(); ++i) {
        const cv::Point p0 = region.orientedBox[i];
        const cv::Point pNext = region.orientedBox[(i + 1) % region.orientedBox.size()];
        cv::line(image, p0, pNext, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    }

    std::ostringstream text;
    text << label;
    if (std::isfinite(distance)) {
        text << " d=" << std::fixed << std::setprecision(1) << distance;
    }
    text << " fill=" << std::fixed << std::setprecision(2) << region.percentFilled
         << " ar=" << region.aspectRatio;
    int y = region.bbox.y - 8;
    if (y < 48) {
        y = region.bbox.y + region.bbox.height + 22;
    }
    y = std::clamp(y, 20, image.rows - 8);
    const int x = std::clamp(region.bbox.x, 4, std::max(4, image.cols - 160));
    cv::putText(image, text.str(), cv::Point(x, y),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 0), 2, cv::LINE_AA);
}

// Trains the object model from labeled images arranged in class subdirectories.
static int trainModel(const Options &options) {
    const fs::path trainingRoot = *options.trainDir;
    const std::vector<fs::path> images = collectImages(trainingRoot, true);
    if (images.empty()) {
        throw std::runtime_error("no training images found in " + trainingRoot.string());
    }

    std::vector<FeatureSample> samples;
    std::map<std::string, int> labelCounts;

    for (const fs::path &path : images) {
        cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "Skipping unreadable image: " << path << "\n";
            continue;
        }

        int thresholdUsed = 0;
        cv::Mat binary = cleanBinary(thresholdFrame(image, options, thresholdUsed), options);
        std::vector<RegionFeature> regions = findRegions(binary, options);
        if (regions.empty()) {
            std::cerr << "Skipping image with no foreground region: " << path << "\n";
            continue;
        }

        FeatureSample sample;
        sample.label = labelForTrainingImage(trainingRoot, path);
        sample.values = options.useEmbedding
                            ? computeEmbedding(image, regions.front(), options)
                            : regions.front().values;
        samples.push_back(sample);
        ++labelCounts[sample.label];

        std::cout << "trained " << sample.label << " from " << path.filename().string()
                  << " threshold=" << thresholdUsed
                  << " features=" << sample.values.size()
                  << (options.useEmbedding ? " embedding" : " hand") << "\n";
    }

    if (samples.empty()) {
        throw std::runtime_error("no usable training samples found");
    }

    saveModel(samples, options.modelPath);
    std::cout << "\nSaved " << samples.size() << " training samples to " << options.modelPath
              << "\n";
    for (const auto &[label, count] : labelCounts) {
        std::cout << "  " << label << ": " << count << "\n";
    }
    if (labelCounts.size() < 5) {
        std::cout << "Warning: the assignment asks for at least 5 object categories.\n";
    }
    return 0;
}

// Thresholds one still image and saves the resulting binary mask.
static bool processStillImageThresholdOnly(const fs::path &path, const Options &options) {
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Could not read image: " << path << "\n";
        return false;
    }

    int thresholdUsed = 0;
    cv::Mat binary = cleanBinary(thresholdFrame(image, options, thresholdUsed), options);
    std::vector<RegionFeature> regions = findRegions(binary, options);
    cv::Mat regionMap = buildRegionMap(binary, options);
    cv::Mat featureDisplay = image.clone();
    putStatus(featureDisplay, "threshold=" + std::to_string(thresholdUsed));
    for (size_t i = 0; i < regions.size(); ++i) {
        drawRegion(featureDisplay, regions[i], "R" + std::to_string(i + 1),
                   std::numeric_limits<double>::quiet_NaN());
        std::cout << path.filename().string() << " region " << (i + 1)
                  << " features: " << featureVectorText(regions[i]) << "\n";
    }

    fs::create_directories(options.saveDir);
    const fs::path thresholdPath =
        fs::path(options.saveDir) / (path.stem().string() + "_threshold.png");
    const fs::path regionPath =
        fs::path(options.saveDir) / (path.stem().string() + "_regions.png");
    const fs::path featurePath =
        fs::path(options.saveDir) / (path.stem().string() + "_features.png");
    if (!cv::imwrite(thresholdPath.string(), binary)) {
        std::cerr << "Could not save threshold image: " << thresholdPath << "\n";
        return false;
    }
    if (!cv::imwrite(regionPath.string(), regionMap)) {
        std::cerr << "Could not save region map: " << regionPath << "\n";
        return false;
    }
    if (!cv::imwrite(featurePath.string(), featureDisplay)) {
        std::cerr << "Could not save feature overlay: " << featurePath << "\n";
        return false;
    }

    std::cout << path.filename().string() << ": threshold=" << thresholdUsed
              << ", saved " << thresholdPath.string() << ", " << regionPath.string()
              << ", and " << featurePath.string() << "\n";

    if (options.display) {
        cv::Mat display = image.clone();
        putStatus(display, "threshold=" + std::to_string(thresholdUsed));
        cv::imshow("Input", display);
        cv::imshow("Threshold", binary);
        cv::imshow("Regions", regionMap);
        cv::imshow("Features", featureDisplay);
        cv::waitKey(0);
    }

    return true;
}

// Recognizes objects in one still image and saves threshold and annotated outputs.
static bool processStillImageRecognize(const fs::path &path, const Options &options,
                                       const std::vector<FeatureSample> &samples,
                                       const std::vector<double> &stdev) {
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Could not read image: " << path << "\n";
        return false;
    }

    int thresholdUsed = 0;
    cv::Mat binary = cleanBinary(thresholdFrame(image, options, thresholdUsed), options);
    std::vector<RegionFeature> regions = findRegions(binary, options);
    cv::Mat regionMap = buildRegionMap(binary, options);

    cv::Mat annotated = image.clone();
    putStatus(annotated, "threshold=" + std::to_string(thresholdUsed));
    for (size_t i = 0; i < regions.size(); ++i) {
        const RegionFeature &region = regions[i];
        const auto [label, distance] =
            options.useEmbedding
                ? classifyEmbedding(computeEmbedding(image, region, options), samples)
                : classifyRegion(region, samples, stdev);
        drawRegion(annotated, region, label, distance);
        std::cout << path.filename().string() << ": " << label << " at ("
                  << static_cast<int>(region.centroid.x) << ","
                  << static_cast<int>(region.centroid.y) << ") distance=" << distance
                  << " features: " << featureVectorText(region)
                  << (options.useEmbedding ? " embedding" : "") << "\n";
    }

    fs::create_directories(options.saveDir);
    const fs::path thresholdPath =
        fs::path(options.saveDir) / (path.stem().string() + "_threshold.png");
    const fs::path regionPath =
        fs::path(options.saveDir) / (path.stem().string() + "_regions.png");
    const fs::path recognizedPath =
        fs::path(options.saveDir) / (path.stem().string() + "_recognized.png");
    cv::imwrite(thresholdPath.string(), binary);
    cv::imwrite(regionPath.string(), regionMap);
    cv::imwrite(recognizedPath.string(), annotated);
    std::cout << "saved " << recognizedPath.string() << "\n";

    if (options.display) {
        cv::imshow("Recognition", annotated);
        cv::imshow("Threshold", binary);
        cv::imshow("Regions", regionMap);
        cv::imshow("Features", annotated);
        cv::waitKey(0);
    }

    return true;
}

// Returns sorted unique labels from the loaded model database.
static std::vector<std::string> modelLabels(const std::vector<FeatureSample> &samples) {
    std::vector<std::string> labels;
    for (const FeatureSample &sample : samples) {
        if (std::find(labels.begin(), labels.end(), sample.label) == labels.end()) {
            labels.push_back(sample.label);
        }
    }
    std::sort(labels.begin(), labels.end());
    return labels;
}

// Looks up a label in the matrix label order.
static int labelIndex(const std::vector<std::string> &labels, const std::string &label) {
    const auto it = std::find(labels.begin(), labels.end(), label);
    if (it == labels.end()) {
        return -1;
    }
    return static_cast<int>(std::distance(labels.begin(), it));
}

// Evaluates a labeled test directory and writes a confusion matrix.
static int evaluateDirectory(const Options &options,
                             const std::vector<FeatureSample> &samples,
                             const std::vector<double> &stdev) {
    const fs::path evalRoot = *options.evalDir;
    const std::vector<fs::path> images = collectImages(evalRoot, true);
    if (images.empty()) {
        throw std::runtime_error("no evaluation images found in " + evalRoot.string());
    }

    const std::vector<std::string> labels = modelLabels(samples);
    std::vector<std::vector<int>> matrix(labels.size(), std::vector<int>(labels.size(), 0));
    std::map<std::string, int> trueCounts;
    int correct = 0;
    int evaluated = 0;
    int skipped = 0;

    fs::create_directories(options.saveDir);
    std::ofstream results(fs::path(options.saveDir) / "eval_results.csv");
    results << "image,true_label,predicted_label,distance,correct,features\n";
    std::ofstream embeddingVectors;
    if (options.useEmbedding) {
        embeddingVectors.open(fs::path(options.saveDir) / "embedding_vectors.csv");
        embeddingVectors << "image,true_label,predicted_label,source";
        for (size_t i = 0; i < samples.front().values.size(); ++i) {
            embeddingVectors << ",f" << i;
        }
        embeddingVectors << "\n" << std::setprecision(17);
    }

    for (const fs::path &path : images) {
        const std::string trueLabel = labelForTrainingImage(evalRoot, path);
        const int trueIdx = labelIndex(labels, trueLabel);
        if (trueIdx < 0) {
            std::cerr << "Skipping image with label not in model: " << path << "\n";
            ++skipped;
            continue;
        }

        cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "Skipping unreadable image: " << path << "\n";
            ++skipped;
            continue;
        }

        int thresholdUsed = 0;
        cv::Mat binary = cleanBinary(thresholdFrame(image, options, thresholdUsed), options);
        const std::vector<RegionFeature> regions = findRegions(binary, options);
        if (regions.empty()) {
            std::cerr << "Skipping image with no foreground region: " << path << "\n";
            ++skipped;
            continue;
        }

        std::vector<double> embedding;
        std::pair<std::string, double> classification;
        if (options.useEmbedding) {
            embedding = computeEmbedding(image, regions.front(), options);
            classification = classifyEmbedding(embedding, samples);
        } else {
            classification = classifyRegion(regions.front(), samples, stdev);
        }
        const auto [predictedLabel, distance] = classification;
        const int predictedIdx = labelIndex(labels, predictedLabel);
        if (predictedIdx < 0) {
            std::cerr << "Skipping image with prediction not in model: " << path << "\n";
            ++skipped;
            continue;
        }

        ++matrix[trueIdx][predictedIdx];
        ++trueCounts[trueLabel];
        ++evaluated;
        if (trueLabel == predictedLabel) {
            ++correct;
        }

        cv::Mat annotated = image.clone();
        putStatus(annotated, "true=" + trueLabel + " pred=" + predictedLabel);
        drawRegion(annotated, regions.front(), predictedLabel, distance);

        const fs::path outputName =
            fs::path(options.saveDir) /
            (trueLabel + "_" + path.stem().string() + "_recognized.png");
        cv::imwrite(outputName.string(), annotated);

        results << path.string() << "," << trueLabel << "," << predictedLabel << ","
                << distance << "," << (trueLabel == predictedLabel ? "1" : "0") << ",\""
                << featureVectorText(regions.front())
                << (options.useEmbedding ? " embedding" : "") << "\"\n";
        if (options.useEmbedding) {
            embeddingVectors << path.string() << "," << trueLabel << "," << predictedLabel
                             << ",test";
            for (double value : embedding) {
                embeddingVectors << "," << value;
            }
            embeddingVectors << "\n";
        }

        std::cout << path.filename().string() << ": true=" << trueLabel
                  << " predicted=" << predictedLabel << " distance=" << distance
                  << (trueLabel == predictedLabel ? " correct" : " wrong") << "\n";
    }

    std::ofstream matrixOut(fs::path(options.saveDir) / "confusion_matrix.csv");
    matrixOut << "true\\pred";
    for (const std::string &label : labels) {
        matrixOut << "," << label;
    }
    matrixOut << "\n";
    for (size_t row = 0; row < labels.size(); ++row) {
        matrixOut << labels[row];
        for (size_t col = 0; col < labels.size(); ++col) {
            matrixOut << "," << matrix[row][col];
        }
        matrixOut << "\n";
    }

    std::cout << "\nConfusion matrix rows=true labels, columns=predicted labels\n";
    std::cout << std::setw(16) << "true\\pred";
    for (const std::string &label : labels) {
        std::cout << std::setw(16) << label;
    }
    std::cout << "\n";
    for (size_t row = 0; row < labels.size(); ++row) {
        std::cout << std::setw(16) << labels[row];
        for (size_t col = 0; col < labels.size(); ++col) {
            std::cout << std::setw(16) << matrix[row][col];
        }
        std::cout << "\n";
    }

    for (const std::string &label : labels) {
        const int count = trueCounts[label];
        if (count < 3) {
            std::cout << "Warning: " << label << " has only " << count
                      << " evaluation image(s); the assignment asks for at least 3.\n";
        }
    }

    const double accuracy = evaluated == 0 ? 0.0 : static_cast<double>(correct) / evaluated;
    std::cout << "\nEvaluated " << evaluated << " image(s), skipped " << skipped
              << ", accuracy=" << std::fixed << std::setprecision(3) << accuracy << "\n"
              << "Saved " << (fs::path(options.saveDir) / "confusion_matrix.csv").string()
              << " and " << (fs::path(options.saveDir) / "eval_results.csv").string()
              << "\n";

    return evaluated > 0 ? 0 : 1;
}

// Processes either a single image path or all images directly inside a directory.
static int processImagePath(const fs::path &path, const Options &options,
                            const std::vector<FeatureSample> *samples,
                            const std::vector<double> *stdev) {
    const std::vector<fs::path> images = collectImages(path, false);
    if (images.empty()) {
        std::cerr << "No image files found: " << path << "\n";
        return 1;
    }

    int failures = 0;
    for (const fs::path &imagePath : images) {
        const bool ok = options.recognize
                            ? processStillImageRecognize(imagePath, options, *samples, *stdev)
                            : processStillImageThresholdOnly(imagePath, options);
        if (!ok) {
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}

// Builds the next available path for a labeled test image.
static fs::path nextLabeledImagePath(const fs::path &root, const std::string &label) {
    const fs::path labelDir = root / label;
    fs::create_directories(labelDir);

    int index = 1;
    while (true) {
        std::ostringstream name;
        name << label << "_" << std::setw(2) << std::setfill('0') << index << ".png";
        const fs::path candidate = labelDir / name.str();
        if (!fs::exists(candidate)) {
            return candidate;
        }
        ++index;
    }
}

// Processes a webcam or video stream frame by frame for thresholding or recognition.
static int processCapture(cv::VideoCapture &capture, const Options &options,
                          const std::vector<FeatureSample> *samples,
                          const std::vector<double> *stdev) {
    if (!capture.isOpened()) {
        std::cerr << "Could not open video source.\n";
        return 1;
    }

    fs::create_directories(options.saveDir);
    int frameNumber = 0;
    cv::Mat frame;
    while (capture.read(frame)) {
        int thresholdUsed = 0;
        cv::Mat binary = cleanBinary(thresholdFrame(frame, options, thresholdUsed), options);
        const std::vector<RegionFeature> regions = findRegions(binary, options);
        cv::Mat regionMap = buildRegionMap(binary, options);

        cv::Mat display = frame.clone();
        std::string status =
            "threshold=" + std::to_string(thresholdUsed) +
            "  q/esc=quit  s=save  n=train  t=test";
        putStatus(display, status);

        for (size_t i = 0; i < regions.size(); ++i) {
            const RegionFeature &region = regions[i];
            if (options.recognize) {
                const auto [label, distance] =
                    options.useEmbedding
                        ? classifyEmbedding(computeEmbedding(frame, region, options), *samples)
                        : classifyRegion(region, *samples, *stdev);
                drawRegion(display, region, label, distance);
            } else {
                drawRegion(display, region, "R" + std::to_string(i + 1),
                           std::numeric_limits<double>::quiet_NaN());
            }
        }

        if (options.display) {
            cv::imshow(options.recognize ? "Recognition" : "Input", display);
            cv::imshow("Threshold", binary);
            cv::imshow("Regions", regionMap);
            const int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q') {
                break;
            }
            if (key == 'n' || key == 'N') {
                if (regions.empty()) {
                    std::cout << "No region available to train.\n";
                } else {
                    std::cout << "Label for current object: ";
                    std::string label;
                    std::getline(std::cin >> std::ws, label);
                    if (label.empty()) {
                        std::cout << "Skipped empty label.\n";
                    } else {
                        FeatureSample sample;
                        sample.label = label;
                        sample.values = regions.front().values;
                        appendSampleToModel(sample, options.modelPath);
                        std::cout << "Saved training sample '" << label << "' to "
                                  << options.modelPath << " features: "
                                  << featureVectorText(regions.front()) << "\n";
                    }
                }
            }
            if (key == 't' || key == 'T') {
                std::cout << "True label for test image: ";
                std::string label;
                std::getline(std::cin >> std::ws, label);
                if (label.empty()) {
                    std::cout << "Skipped empty label.\n";
                } else {
                    const fs::path testPath = nextLabeledImagePath("test_images", label);
                    if (cv::imwrite(testPath.string(), frame)) {
                        std::cout << "Saved test image to " << testPath.string() << "\n";
                    } else {
                        std::cerr << "Could not save test image to " << testPath << "\n";
                    }
                }
            }
            if (key == 's' || key == 'S') {
                const fs::path thresholdPath =
                    fs::path(options.saveDir) /
                    ("frame_" + std::to_string(frameNumber) + "_threshold.png");
                const fs::path regionPath =
                    fs::path(options.saveDir) /
                    ("frame_" + std::to_string(frameNumber) + "_regions.png");
                const fs::path featurePath =
                    fs::path(options.saveDir) /
                    ("frame_" + std::to_string(frameNumber) + "_features.png");
                const fs::path displayPath =
                    fs::path(options.saveDir) /
                    ("frame_" + std::to_string(frameNumber) +
                     (options.recognize ? "_recognized.png" : "_input.png"));
                cv::imwrite(thresholdPath.string(), binary);
                cv::imwrite(regionPath.string(), regionMap);
                cv::imwrite(featurePath.string(), display);
                cv::imwrite(displayPath.string(), display);
                std::cout << "Saved " << thresholdPath.string() << ", "
                          << regionPath.string() << ", " << featurePath.string()
                          << ", and " << displayPath.string() << "\n";
            }
        } else if (frameNumber % 30 == 0) {
            const fs::path thresholdPath =
                fs::path(options.saveDir) /
                ("frame_" + std::to_string(frameNumber) + "_threshold.png");
            const fs::path regionPath =
                fs::path(options.saveDir) /
                ("frame_" + std::to_string(frameNumber) + "_regions.png");
            const fs::path featurePath =
                fs::path(options.saveDir) /
                ("frame_" + std::to_string(frameNumber) + "_features.png");
            const fs::path displayPath =
                fs::path(options.saveDir) /
                ("frame_" + std::to_string(frameNumber) +
                 (options.recognize ? "_recognized.png" : "_input.png"));
            cv::imwrite(thresholdPath.string(), binary);
            cv::imwrite(regionPath.string(), regionMap);
            cv::imwrite(featurePath.string(), display);
            cv::imwrite(displayPath.string(), display);
            std::cout << "Saved " << thresholdPath.string() << ", " << regionPath.string()
                      << ", " << featurePath.string() << ", and " << displayPath.string()
                      << "\n";
        }

        ++frameNumber;
    }

    return 0;
}

// Dispatches the requested mode after parsing arguments and loading any model.
// Dispatches command-line modes for training, recognition, evaluation, or live camera use.
int main(int argc, char **argv) {
    try {
        const Options options = parseArgs(argc, argv);

        if (options.trainDir.has_value()) {
            return trainModel(options);
        }

        std::vector<FeatureSample> samples;
        std::vector<double> stdev;
        if (options.recognize || options.evalDir.has_value()) {
            samples = loadModel(options.modelPath);
            stdev = featureStdDev(samples);
            std::cout << "Loaded " << samples.size() << " model samples from "
                      << options.modelPath << "\n";
        }

        if (options.evalDir.has_value()) {
            return evaluateDirectory(options, samples, stdev);
        }

        if (options.inputPath.has_value()) {
            return processImagePath(*options.inputPath, options,
                                    options.recognize ? &samples : nullptr,
                                    options.recognize ? &stdev : nullptr);
        }

        if (options.videoPath.has_value()) {
            cv::VideoCapture capture(*options.videoPath);
            return processCapture(capture, options, options.recognize ? &samples : nullptr,
                                  options.recognize ? &stdev : nullptr);
        }

        cv::VideoCapture capture(options.cameraIndex);
        return processCapture(capture, options, options.recognize ? &samples : nullptr,
                              options.recognize ? &stdev : nullptr);
    } catch (const std::exception &err) {
        std::cerr << "Error: " << err.what() << "\n\n";
        printUsage(argv[0]);
        return 1;
    }
}
