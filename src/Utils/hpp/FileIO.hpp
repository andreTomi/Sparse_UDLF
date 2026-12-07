#ifndef FILE_IO_HPP
#define FILE_IO_HPP

#include <omp.h>

#include <filesystem>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ConfigProvider.hpp"
#include "DataProvider.hpp"
#include "Type.hpp"
#include "VirtualArray.hpp"

namespace fs = std::filesystem;

class FileIO {
 public:
  // Reads all lines from a file into a vector of strings
  static std::vector<std::string> readFileToLines(const std::string &filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
      throw std::runtime_error("Failed to open file: " + filename);
    }

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
      // Remove spaces and comments
      line.erase(std::remove(line.begin(), line.end(), ' '), line.end());
      line.erase(std::remove(line.begin(), line.end(), '\t'), line.end());
      line = line.substr(0, line.find("#", 0));
      size_t pos = line.find_last_not_of("\r");
      line = line.substr(0, pos + 1);
      if (!line.empty()) {
        lines.push_back(line);
      }
    }
    return lines;
  }

  // Fused function: generates distance matrix and writes ranked lists in one pass
  static void generateDistanceMatrixAndWriteRankedLists(
      const std::string &matrixFilepath,
      const std::string &rankedListsFilepath, 
      int n) {
    
    DataProvider &dp = DataProvider::getInstance();
    VirtualArray<uint32_t> &rkLists = dp.getRkLists();
    const size_t l = rkLists.size() / n;
    std::string inputFilepath = ConfigProvider::getInstance().getConfig().input->inputFile;

    // Read input file for ranked lists
    std::ifstream inputFile(inputFilepath);
    if (!inputFile) {
      throw std::runtime_error("Failed to open input file: " + inputFilepath);
    }

    std::vector<std::string> inputLines(n);
    for (uint64_t i = 0; i < n; ++i) {
      if (!std::getline(inputFile, inputLines[i])) {
        throw std::runtime_error("Failed to read line " + std::to_string(i) + " from input file");
      }
    }
    inputFile.close();

    // Open output files
    std::ofstream matrixFile(matrixFilepath, std::ios::binary);
    std::ofstream rankedListsFile(rankedListsFilepath, std::ios::binary);
    
    if (!matrixFile) {
      throw std::runtime_error("Failed to open matrix output file: " + matrixFilepath);
    }
    if (!rankedListsFile) {
      throw std::runtime_error("Failed to open ranked lists output file: " + rankedListsFilepath);
    }

    constexpr size_t BUFFER_SIZE = 65536;
    std::string matrixBuffer, rankedListsBuffer;
    matrixBuffer.reserve(BUFFER_SIZE);
    rankedListsBuffer.reserve(BUFFER_SIZE);
    std::vector<float> rowValues(n);
    std::string matrixRow;

    // Process each row
    for (size_t row = 0; row < n; ++row) {
      const size_t row_offset = row * l;

      formatMatrixRow(rkLists, row_offset, l, false, rowValues, matrixRow);

      if (matrixBuffer.size() + matrixRow.size() > BUFFER_SIZE) {
        matrixFile.write(matrixBuffer.data(), matrixBuffer.size());
        matrixBuffer.clear();
      }
      matrixBuffer += matrixRow;

      // Generate ranked lists output line
      std::istringstream iss(inputLines[row]);
      std::string rankedListLine;
      rankedListLine.reserve(n * 12);

      std::vector<uint32_t> inputValues;
      uint32_t val;
      while (iss >> val) {
        inputValues.push_back(val);
      }

      // Replace first l values with reranked list
      for (uint64_t j = 0; j < l && j < inputValues.size(); ++j) {
        rankedListLine += std::to_string(rkLists[row_offset + j]) + ' ';
      }

      // Add remaining values from original input
      for (uint64_t k = l; k < inputValues.size(); ++k) {
        rankedListLine += std::to_string(inputValues[k]) + ' ';
      }

      // Remove last space and add newline
      if (!rankedListLine.empty() && rankedListLine.back() == ' ') {
        rankedListLine.back() = '\n';
      } else {
        rankedListLine += '\n';
      }

      if (rankedListsBuffer.size() + rankedListLine.size() > BUFFER_SIZE) {
        rankedListsFile.write(rankedListsBuffer.data(), rankedListsBuffer.size());
        rankedListsBuffer.clear();
      }
      rankedListsBuffer += rankedListLine;
    }

    // Write remaining buffers
    if (!matrixBuffer.empty()) {
      matrixFile.write(matrixBuffer.data(), matrixBuffer.size());
    }
    if (!rankedListsBuffer.empty()) {
      rankedListsFile.write(rankedListsBuffer.data(), rankedListsBuffer.size());
    }

    matrixFile.close();
    rankedListsFile.close();
  }

  static void ensureParentDir(const std::string &filepath) {
    const auto parent = fs::path(filepath).parent_path();
    if (parent.empty()) return;
    std::error_code ec;
    fs::create_directories(parent, ec);
    if (ec) throw std::runtime_error("Failed to create output dir for: " + filepath + ": " + ec.message());
  }

  static void generateDistanceMatrix(const std::string &matrixFilepath, int n) {
    generateMatrix(matrixFilepath, n, "DIST");
  }

  // MATRIX output writes only the matrix to OUTPUT_FILE_PATH.
  static void generateMatrix(const std::string &matrixFilepath, int n,
                             const std::string &matrixType) {
    DataProvider &dp = DataProvider::getInstance();
    const auto &rkLists = dp.getRkLists();
    const size_t l = rkLists.size() / static_cast<size_t>(n);
    const bool similarity = matrixType == "SIM";
    ensureParentDir(matrixFilepath);
    std::ofstream matrixFile(matrixFilepath, std::ios::binary);
    if (!matrixFile) throw std::runtime_error("Failed to open matrix output file: " + matrixFilepath);
    constexpr size_t BUFFER_SIZE = 65536;
    std::string buffer;
    buffer.reserve(BUFFER_SIZE);
    std::vector<float> rowValues(static_cast<size_t>(n));
    std::string matrixRow;
    for (int row = 0; row < n; ++row) {
      const size_t row_offset = static_cast<size_t>(row) * l;
      formatMatrixRow(rkLists, row_offset, l, similarity, rowValues, matrixRow);
      if (buffer.size() + matrixRow.size() > BUFFER_SIZE) {
        matrixFile.write(buffer.data(), buffer.size());
        buffer.clear();
      }
      buffer += matrixRow;
    }
    if (!buffer.empty()) matrixFile.write(buffer.data(), buffer.size());
  }

  static void writeRankedListsToFile(const std::string &filepath, int n) {
    DataProvider &dp = DataProvider::getInstance();
    VirtualArray<uint32_t> &rkLists = dp.getRkLists();
    int l = rkLists.size() / n;

    ensureParentDir(filepath);
    std::ofstream file(filepath, std::ios::binary);
    if (!file) {
      throw std::runtime_error("Failed to open output file: " + filepath);
    }

    constexpr size_t BUFFER_SIZE = 65536;
    std::string buffer;
    buffer.reserve(BUFFER_SIZE);

    constexpr size_t BATCH_ROWS = 1024;
    const size_t totalRows = static_cast<size_t>(n);

    for (size_t start = 0; start < totalRows; start += BATCH_ROWS) {
      const size_t end = std::min(start + BATCH_ROWS, totalRows);
      const size_t batchCount = end - start;
      std::vector<std::string> batchLines(batchCount);

#pragma omp parallel for
      for (size_t b = 0; b < batchCount; ++b) {
        const uint64_t i = static_cast<uint64_t>(start + b);
        std::string line;
        line.reserve(static_cast<size_t>(l) * 12);

        // Fix #12: exactly L ids per line like the original UDLF (no input tail).
        for (uint64_t j = 0; j < static_cast<uint64_t>(l); ++j) {
          line += std::to_string(rkLists[i * static_cast<uint64_t>(l) + j]) + ' ';
        }

        if (!line.empty() && line.back() == ' ') {
          line.back() = '\n';
        } else {
          line += '\n';
        }

        batchLines[b] = std::move(line);
      }

      for (const auto &outputLine : batchLines) {
        if (buffer.size() + outputLine.size() > BUFFER_SIZE) {
          file.write(buffer.data(), buffer.size());
          buffer.clear();
        }
        buffer += outputLine;
      }
    }

    if (!buffer.empty()) {
      file.write(buffer.data(), buffer.size());
    }
  }

 private:
  static void formatMatrixRow(const VirtualArray<uint32_t> &ranks, size_t offset,
                              size_t width, bool similarity,
                              std::vector<float> &values, std::string &line) {
    std::fill(values.begin(), values.end(), similarity ? 0.0f : static_cast<float>(width));
    for (size_t rank = 0; rank < width; ++rank) {
      const uint32_t id = ranks[offset + rank];
      if (id >= values.size()) continue;
      const float weight = static_cast<float>(width - rank);
      // UDLF 1.70 accumulates distance updates and assigns similarity updates.
      if (similarity) {
        values[id] = weight;
      } else {
        values[id] -= weight;
      }
    }

    line.clear();
    for (float value : values) {
      if (!line.empty()) line += ' ';
      char token[32];
      const auto converted = std::to_chars(token, token + sizeof(token), value,
                                           std::chars_format::general, 6);
      line.append(token, converted.ptr);
    }
    line += '\n';
  }
};

#endif  // FILE_IO_HPP
