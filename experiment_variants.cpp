/*
 * Project 3 - Feature, Classifier, Embedding, and Distance Experiments
 * Author: Shreyas Raman
 *
 * C++ version of experiment_variants.py. This reads outputs from the main
 * recognizer and compares:
 *   - hand-built feature subsets,
 *   - nearest-neighbor distance metrics,
 *   - full ResNet18 embeddings versus PCA-reduced embeddings,
 *   - OpenCV HOG/ORB/template results, if available.
 *
 * Outputs:
 *   experiment_variants_output/summary.csv
 *   experiment_variants_output/detailed_results.csv
 *   experiment_variants_output/confusion_*.csv
 *   experiment_variants_output/experiment_summary.png
 */

#include "experiment_variants.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;

static const fs::path OUT_DIR = "experiment_variants_output";
static const fs::path HAND_TRAIN = "object_model.csv";
static const fs::path HAND_EVAL = "evaluation_output/eval_results.csv";
static const fs::path EMBED_TRAIN = "object_embedding_model.csv";
static const fs::path EMBED_TEST = "embedding_evaluation_output/embedding_vectors.csv";
static const fs::path OPENCV_SUMMARY = "opencv_tool_exploration/summary.csv";

// Splits the simple CSV rows used by this project.
static std::vector<std::string> splitCsvLine(const std::string &line) {
    std::vector<std::string> cells;
    std::string cell;
    bool inQuotes = false;
    for (char ch : line) {
        if (ch == '"') {
            inQuotes = !inQuotes;
        } else if (ch == ',' && !inQuotes) {
            cells.push_back(cell);
            cell.clear();
        } else {
            cell.push_back(ch);
        }
    }
    cells.push_back(cell);
    return cells;
}

// Returns the index of a header column or -1 if it is absent.
static int columnIndex(const std::vector<std::string> &header, const std::string &name) {
    const auto it = std::find(header.begin(), header.end(), name);
    if (it == header.end()) {
        return -1;
    }
    return static_cast<int>(std::distance(header.begin(), it));
}

// Reads CSV files shaped as label,f0,f1,...
static Dataset readFeatureCsv(const fs::path &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("could not open " + path.string());
    }

    std::string line;
    std::getline(in, line);
    const std::vector<std::string> header = splitCsvLine(line);
    std::vector<int> featureCols;
    for (size_t i = 0; i < header.size(); ++i) {
        if (!header[i].empty() && header[i][0] == 'f') {
            featureCols.push_back(static_cast<int>(i));
        }
    }

    Dataset dataset;
    std::vector<std::vector<double>> rows;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> cells = splitCsvLine(line);
        if (cells.empty()) {
            continue;
        }
        dataset.labels.push_back(cells[0]);
        dataset.images.push_back("");
        std::vector<double> values;
        for (int col : featureCols) {
            values.push_back(std::stod(cells.at(col)));
        }
        rows.push_back(values);
    }

    dataset.values = cv::Mat(static_cast<int>(rows.size()), static_cast<int>(featureCols.size()),
                             CV_64F);
    for (int r = 0; r < dataset.values.rows; ++r) {
        for (int c = 0; c < dataset.values.cols; ++c) {
            dataset.values.at<double>(r, c) = rows[r][c];
        }
    }
    return dataset;
}

// Reads baseline evaluation features from eval_results.csv.
static Dataset readHandEval(const fs::path &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("could not open " + path.string());
    }

    std::string line;
    std::getline(in, line);
    const std::vector<std::string> header = splitCsvLine(line);
    const int imageCol = columnIndex(header, "image");
    const int labelCol = columnIndex(header, "true_label");
    const int featuresCol = columnIndex(header, "features");
    if (imageCol < 0 || labelCol < 0 || featuresCol < 0) {
        throw std::runtime_error("missing expected columns in " + path.string());
    }

    const std::regex pattern("(fill|aspect|hu0|hu1|hu2)=(-?\\d+(?:\\.\\d+)?)");
    const std::vector<std::string> names = {"fill", "aspect", "hu0", "hu1", "hu2"};
    Dataset dataset;
    std::vector<std::vector<double>> rows;
    while (std::getline(in, line)) {
        const std::vector<std::string> cells = splitCsvLine(line);
        if (static_cast<int>(cells.size()) <= featuresCol) {
            continue;
        }

        std::map<std::string, double> found;
        auto begin = std::sregex_iterator(cells[featuresCol].begin(), cells[featuresCol].end(),
                                          pattern);
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            found[(*it)[1].str()] = std::stod((*it)[2].str());
        }
        if (found.size() < names.size()) {
            continue;
        }

        dataset.images.push_back(cells[imageCol]);
        dataset.labels.push_back(cells[labelCol]);
        std::vector<double> values;
        for (const std::string &name : names) {
            values.push_back(found[name]);
        }
        rows.push_back(values);
    }

    dataset.values = cv::Mat(static_cast<int>(rows.size()), 5, CV_64F);
    for (int r = 0; r < dataset.values.rows; ++r) {
        for (int c = 0; c < dataset.values.cols; ++c) {
            dataset.values.at<double>(r, c) = rows[r][c];
        }
    }
    return dataset;
}

// Reads embedding evaluation vectors from embedding_vectors.csv.
static Dataset readEmbeddingTest(const fs::path &path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("could not open " + path.string());
    }

    std::string line;
    std::getline(in, line);
    const std::vector<std::string> header = splitCsvLine(line);
    const int imageCol = columnIndex(header, "image");
    const int labelCol = columnIndex(header, "true_label");
    std::vector<int> featureCols;
    for (size_t i = 0; i < header.size(); ++i) {
        if (!header[i].empty() && header[i][0] == 'f') {
            featureCols.push_back(static_cast<int>(i));
        }
    }

    Dataset dataset;
    std::vector<std::vector<double>> rows;
    while (std::getline(in, line)) {
        const std::vector<std::string> cells = splitCsvLine(line);
        if (static_cast<int>(cells.size()) <= labelCol) {
            continue;
        }
        dataset.images.push_back(cells[imageCol]);
        dataset.labels.push_back(cells[labelCol]);
        std::vector<double> values;
        for (int col : featureCols) {
            values.push_back(std::stod(cells.at(col)));
        }
        rows.push_back(values);
    }

    dataset.values = cv::Mat(static_cast<int>(rows.size()), static_cast<int>(featureCols.size()),
                             CV_64F);
    for (int r = 0; r < dataset.values.rows; ++r) {
        for (int c = 0; c < dataset.values.cols; ++c) {
            dataset.values.at<double>(r, c) = rows[r][c];
        }
    }
    return dataset;
}

// Selects a subset of columns from a matrix.
static cv::Mat selectColumns(const cv::Mat &values, const std::vector<int> &cols) {
    cv::Mat selected(values.rows, static_cast<int>(cols.size()), CV_64F);
    for (int r = 0; r < values.rows; ++r) {
        for (int c = 0; c < selected.cols; ++c) {
            selected.at<double>(r, c) = values.at<double>(r, cols[c]);
        }
    }
    return selected;
}

// Computes per-column standard deviation with small values clamped to 1.
static std::vector<double> columnStdev(const cv::Mat &values) {
    std::vector<double> stdev(values.cols, 1.0);
    for (int c = 0; c < values.cols; ++c) {
        double mean = 0.0;
        for (int r = 0; r < values.rows; ++r) {
            mean += values.at<double>(r, c);
        }
        mean /= static_cast<double>(values.rows);
        double variance = 0.0;
        for (int r = 0; r < values.rows; ++r) {
            const double diff = values.at<double>(r, c) - mean;
            variance += diff * diff;
        }
        stdev[c] = std::sqrt(variance / static_cast<double>(values.rows));
        if (stdev[c] < 1e-9) {
            stdev[c] = 1.0;
        }
    }
    return stdev;
}

// Computes a nearest-neighbor distance using the requested metric.
static double distanceRows(const cv::Mat &a, int aRow, const cv::Mat &b, int bRow,
                           const std::string &metric, const std::vector<double> &scale) {
    double sum = 0.0;
    if (metric == "cosine") {
        double dot = 0.0;
        double normA = 0.0;
        double normB = 0.0;
        for (int c = 0; c < a.cols; ++c) {
            const double av = a.at<double>(aRow, c);
            const double bv = b.at<double>(bRow, c);
            dot += av * bv;
            normA += av * av;
            normB += bv * bv;
        }
        return 1.0 - dot / (std::sqrt(normA) * std::sqrt(normB) + 1e-12);
    }

    for (int c = 0; c < a.cols; ++c) {
        double diff = a.at<double>(aRow, c) - b.at<double>(bRow, c);
        if (metric == "scaled_euclidean") {
            diff /= scale[c];
        }
        if (metric == "manhattan") {
            sum += std::abs(diff);
        } else {
            sum += diff * diff;
        }
    }
    return metric == "manhattan" ? sum : std::sqrt(sum);
}

// Evaluates one system/variant/metric combination.
static std::pair<SummaryRow, std::vector<DetailRow>> evaluate(
    const std::string &system, const std::string &variant, const std::string &metric,
    const Dataset &train, const Dataset &test) {
    const std::vector<double> scale =
        metric == "scaled_euclidean" ? columnStdev(train.values)
                                     : std::vector<double>(train.values.cols, 1.0);
    std::vector<DetailRow> rows;
    int correct = 0;
    for (int r = 0; r < test.values.rows; ++r) {
        int best = 0;
        double bestDistance = std::numeric_limits<double>::infinity();
        for (int t = 0; t < train.values.rows; ++t) {
            const double d = distanceRows(test.values, r, train.values, t, metric, scale);
            if (d < bestDistance) {
                bestDistance = d;
                best = t;
            }
        }
        const std::string predicted = train.labels[best];
        const int isCorrect = predicted == test.labels[r] ? 1 : 0;
        correct += isCorrect;
        rows.push_back({system, variant, metric, test.images[r], test.labels[r], predicted,
                        bestDistance, isCorrect});
    }

    SummaryRow summary{system, variant, metric, correct, test.values.rows,
                       test.values.rows == 0 ? 0.0
                                             : static_cast<double>(correct) / test.values.rows};
    return {summary, rows};
}

// Projects train/test matrices into a PCA space fitted on the training rows.
static std::pair<cv::Mat, cv::Mat> pcaProject(const cv::Mat &trainValues,
                                              const cv::Mat &testValues, int components) {
    cv::PCA pca(trainValues, cv::Mat(), cv::PCA::DATA_AS_ROW, components);
    cv::Mat trainProjected;
    cv::Mat testProjected;
    pca.project(trainValues, trainProjected);
    pca.project(testValues, testProjected);
    trainProjected.convertTo(trainProjected, CV_64F);
    testProjected.convertTo(testProjected, CV_64F);
    return {trainProjected, testProjected};
}

// Writes a confusion matrix for a selected detail row set.
static void writeConfusion(const std::string &name, const std::vector<std::string> &labels,
                           const std::vector<DetailRow> &rows) {
    std::map<std::string, std::map<std::string, int>> matrix;
    for (const std::string &label : labels) {
        for (const std::string &predicted : labels) {
            matrix[label][predicted] = 0;
        }
    }
    for (const DetailRow &row : rows) {
        ++matrix[row.trueLabel][row.predictedLabel];
    }

    std::ofstream out(OUT_DIR / ("confusion_" + name + ".csv"));
    out << "true\\pred";
    for (const std::string &label : labels) {
        out << "," << label;
    }
    out << "\n";
    for (const std::string &label : labels) {
        out << label;
        for (const std::string &predicted : labels) {
            out << "," << matrix[label][predicted];
        }
        out << "\n";
    }
}

// Adds HOG/ORB/template summary rows if that experiment has been run.
static void appendOpenCvSummary(std::vector<SummaryRow> &summaryRows) {
    std::ifstream in(OPENCV_SUMMARY);
    if (!in) {
        return;
    }
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> cells = splitCsvLine(line);
        if (cells.size() < 4) {
            continue;
        }
        summaryRows.push_back({"OpenCV descriptor", cells[0], "method_default",
                               std::stoi(cells[1]), std::stoi(cells[2]),
                               std::stod(cells[3])});
    }
}

// Tests whether a row should be included in the compact PNG chart.
static bool isChosenForPlot(const SummaryRow &row) {
    const std::string key = row.system + "|" + row.variant + "|" + row.metric;
    static const std::set<std::string> chosen = {
        "Hand features|all_5_features|scaled_euclidean",
        "Hand features|fill_aspect|scaled_euclidean",
        "Hand features|hu_only|scaled_euclidean",
        "ResNet18 embedding|full_512|cosine",
        "ResNet18 embedding|full_512|euclidean",
        "ResNet18 embedding|pca_2|euclidean",
        "OpenCV descriptor|hog|method_default",
        "OpenCV descriptor|template|method_default",
        "OpenCV descriptor|orb|method_default",
    };
    return chosen.count(key) > 0;
}

// Draws a simple bar-chart PNG using OpenCV drawing primitives.
static void plotSummary(const std::vector<SummaryRow> &summaryRows) {
    std::vector<SummaryRow> rows;
    for (const SummaryRow &row : summaryRows) {
        if (isChosenForPlot(row)) {
            rows.push_back(row);
        }
    }
    const int width = 1870;
    const int height = 935;
    cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::putText(canvas, "Object Recognition Experiment Variants", cv::Point(565, 55),
                cv::FONT_HERSHEY_SIMPLEX, 1.15, cv::Scalar(20, 20, 20), 2, cv::LINE_AA);

    const int left = 190;
    const int right = width - 45;
    const int top = 90;
    const int bottom = 720;
    cv::line(canvas, cv::Point(left, bottom), cv::Point(right, bottom), cv::Scalar(0, 0, 0), 2);
    cv::line(canvas, cv::Point(left, bottom), cv::Point(left, top), cv::Scalar(0, 0, 0), 2);
    for (int value = 0; value <= 100; value += 20) {
        const int y = bottom - static_cast<int>((bottom - top) * (value / 105.0));
        cv::line(canvas, cv::Point(left - 8, y), cv::Point(right, y), cv::Scalar(230, 230, 230), 1);
        cv::putText(canvas, std::to_string(value), cv::Point(70, y + 8),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(20, 20, 20), 1, cv::LINE_AA);
    }

    const int n = static_cast<int>(rows.size());
    const int slot = (right - left) / std::max(1, n);
    const int barWidth = std::max(60, static_cast<int>(slot * 0.72));
    for (int i = 0; i < n; ++i) {
        const SummaryRow &row = rows[i];
        const int center = left + slot * i + slot / 2;
        const int barHeight = static_cast<int>((bottom - top) * (row.accuracy * 100.0 / 105.0));
        const int x0 = center - barWidth / 2;
        const int y0 = bottom - barHeight;
        cv::Scalar color(40, 140, 240);
        if (row.system.find("ResNet") != std::string::npos) {
            color = cv::Scalar(168, 120, 76);
        } else if (row.system.find("Hand") != std::string::npos) {
            color = cv::Scalar(79, 160, 89);
        }
        cv::rectangle(canvas, cv::Rect(x0, y0, barWidth, barHeight), color, -1);

        std::ostringstream pct;
        pct << std::fixed << std::setprecision(0) << row.accuracy * 100.0 << "%";
        cv::putText(canvas, pct.str(), cv::Point(center - 26, y0 - 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(20, 20, 20), 1, cv::LINE_AA);

        const std::vector<std::string> labelLines = {row.system, row.variant, row.metric};
        int textY = bottom + 40;
        for (const std::string &label : labelLines) {
            cv::putText(canvas, label, cv::Point(x0 - 5, textY), cv::FONT_HERSHEY_SIMPLEX,
                        0.42, cv::Scalar(20, 20, 20), 1, cv::LINE_AA);
            textY += 24;
        }
    }
    cv::putText(canvas, "Accuracy (%)", cv::Point(24, 438), cv::FONT_HERSHEY_SIMPLEX,
                0.85, cv::Scalar(20, 20, 20), 2, cv::LINE_AA);
    cv::imwrite((OUT_DIR / "experiment_summary.png").string(), canvas);
}

// Writes the combined summary and detailed CSV outputs.
static void writeOutputs(const std::vector<SummaryRow> &summaryRows,
                         const std::vector<DetailRow> &detailRows) {
    std::ofstream summary(OUT_DIR / "summary.csv");
    summary << "system,variant,metric,correct,total,accuracy\n" << std::setprecision(17);
    for (const SummaryRow &row : summaryRows) {
        summary << row.system << "," << row.variant << "," << row.metric << "," << row.correct
                << "," << row.total << "," << row.accuracy << "\n";
    }

    std::ofstream details(OUT_DIR / "detailed_results.csv");
    details << "system,variant,metric,image,true_label,predicted_label,distance,correct\n"
            << std::setprecision(17);
    for (const DetailRow &row : detailRows) {
        details << row.system << "," << row.variant << "," << row.metric << "," << row.image
                << "," << row.trueLabel << "," << row.predictedLabel << "," << row.distance
                << "," << row.correct << "\n";
    }
}

// Runs all feature/classifier/distance experiments and writes summary artifacts.
int main() {
    try {
        fs::create_directories(OUT_DIR);
        Dataset handTrain = readFeatureCsv(HAND_TRAIN);
        Dataset handTest = readHandEval(HAND_EVAL);
        Dataset embedTrain = readFeatureCsv(EMBED_TRAIN);
        Dataset embedTest = readEmbeddingTest(EMBED_TEST);

        std::vector<SummaryRow> summaryRows;
        std::vector<DetailRow> detailRows;
        std::map<std::string, std::vector<int>> handVariants = {
            {"all_5_features", {0, 1, 2, 3, 4}},
            {"fill_aspect", {0, 1}},
            {"hu_only", {2, 3, 4}},
            {"fill_aspect_hu0", {0, 1, 2}},
        };
        const std::vector<std::string> metrics = {"scaled_euclidean", "euclidean",
                                                  "manhattan", "cosine"};

        for (const auto &[variant, cols] : handVariants) {
            Dataset train{handTrain.labels, handTrain.images, selectColumns(handTrain.values, cols)};
            Dataset test{handTest.labels, handTest.images, selectColumns(handTest.values, cols)};
            for (const std::string &metric : metrics) {
                auto [summary, rows] = evaluate("Hand features", variant, metric, train, test);
                summaryRows.push_back(summary);
                detailRows.insert(detailRows.end(), rows.begin(), rows.end());
                if (variant == "all_5_features" && metric == "scaled_euclidean") {
                    std::set<std::string> labelSet(handTrain.labels.begin(), handTrain.labels.end());
                    writeConfusion("hand_all5_scaled_euclidean",
                                   std::vector<std::string>(labelSet.begin(), labelSet.end()), rows);
                }
            }
        }

        for (const std::string &metric : metrics) {
            auto [summary, rows] =
                evaluate("ResNet18 embedding", "full_512", metric, embedTrain, embedTest);
            summaryRows.push_back(summary);
            detailRows.insert(detailRows.end(), rows.begin(), rows.end());
            if (metric == "cosine") {
                std::set<std::string> labelSet(embedTrain.labels.begin(), embedTrain.labels.end());
                writeConfusion("resnet_full512_cosine",
                               std::vector<std::string>(labelSet.begin(), labelSet.end()), rows);
            }
        }

        for (int components : {2, 3, 4}) {
            auto [trainPca, testPca] = pcaProject(embedTrain.values, embedTest.values, components);
            Dataset train{embedTrain.labels, embedTrain.images, trainPca};
            Dataset test{embedTest.labels, embedTest.images, testPca};
            for (const std::string metric : {"euclidean", "cosine"}) {
                auto [summary, rows] = evaluate("ResNet18 embedding",
                                                "pca_" + std::to_string(components),
                                                metric, train, test);
                summaryRows.push_back(summary);
                detailRows.insert(detailRows.end(), rows.begin(), rows.end());
            }
        }

        appendOpenCvSummary(summaryRows);
        writeOutputs(summaryRows, detailRows);
        plotSummary(summaryRows);

        std::sort(summaryRows.begin(), summaryRows.end(), [](const SummaryRow &a, const SummaryRow &b) {
            if (a.accuracy != b.accuracy) {
                return a.accuracy > b.accuracy;
            }
            return a.system < b.system;
        });
        for (size_t i = 0; i < std::min<size_t>(10, summaryRows.size()); ++i) {
            const SummaryRow &row = summaryRows[i];
            std::cout << row.system << " | " << row.variant << " | " << row.metric << ": "
                      << row.correct << "/" << row.total << " accuracy=" << std::fixed
                      << std::setprecision(3) << row.accuracy << "\n";
        }
        std::cout << "saved " << (OUT_DIR / "summary.csv").string() << "\n";
        std::cout << "saved " << (OUT_DIR / "experiment_summary.png").string() << "\n";
    } catch (const std::exception &err) {
        std::cerr << "Error: " << err.what() << "\n";
        return 1;
    }
    return 0;
}
