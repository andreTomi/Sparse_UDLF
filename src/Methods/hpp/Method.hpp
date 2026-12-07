#ifndef METHOD_HPP
#define METHOD_HPP

#include <omp.h>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <vector>

#include "Config.hpp"
#include "ConfigProvider.hpp"
#include "DataProvider.hpp"
#include "Evaluation.hpp"
#include "EventQueue.hpp"
#include "FileIO.hpp"
#include "Logger.hpp"
#include "Time.hpp"
#include "Type.hpp"
#include "Validator.hpp"
#include "VirtualArray.hpp"

namespace fs = std::filesystem;

class Method {
 public:
  explicit Method()
      : config(ConfigProvider::getInstance().getConfig()),
        dataProvider(DataProvider::getInstance()),
        evaluation(config),
        rkLists(&dataProvider.getRkLists()),
        imgList(&dataProvider.getImageList()),
        n(config.get<int>("SIZE_DATASET")) {}

  void run() {
    const auto wallStart = Time::startTimer();
    try {
      std::cout << "Execution started at: " << Time::getCurrentTime() << std::endl;
      Logger::getInstance().logGeneralInfo(n);
      preprocess();
      EventQueue::getInstance().processEvents();
      Time::measureExecutionTime([this]() { execute(); });
      postprocess();
      finalize();
      Logger::getInstance().logExecutionTime(Time::stopTimer(wallStart));
      Logger::getInstance().finalizeLog();
      std::cout << "Execution finished at: " << Time::getCurrentTime() << std::endl;
    } catch (const std::exception& e) {
      logMessage("Execution Error: " + std::string(e.what()));
      // T9 fix #6: propagate the error instead of exiting 0 (pyUDLF and scripts
      // could not detect failures through the return code).
      std::exit(1);
    }
  }

 protected:
  const Config& config;
  DataProvider& dataProvider;
  Evaluation evaluation;

  VirtualArray<uint32_t>* rkLists;
  std::vector<std::string>* imgList;

  uint32_t n, l;

  virtual void preprocess() = 0;
  virtual void execute() = 0;
  virtual void postprocess() = 0;

  void logMessage(const std::string& msg) const {
    std::cout << msg << std::endl;
  }

 protected:
  template <typename T>
  void clearAndRelease(T& container) {
    T().swap(container);  // Libera memória via swap idiom
  }

 private:
  void finalize() {
    // Fix #8: honor OUTPUT_FILE / OUTPUT_FILE_FORMAT / OUTPUT_FILE_PATH like
    // the original UDLF (writeOutput). RK writes ranked lists to
    // OUTPUT_FILE_PATH (parents created); MATRIX writes only the matrix.
    // The legacy output/reranked_lists.txt is kept as a compat copy because
    // the integration tests read it. Gains are logged per #11.
    std::map<int, float> precBefore, recBefore, precAfter, recAfter;
    float mapBefore = 0.0f, mapAfter = 0.0f;
    const std::string compatRk = "output/reranked_lists.txt";
    const std::string outPath = config.output->filePath;
    const std::string outFormat = config.output->fileFormat;
    if (config.output->outputFile) {
      if (outFormat == "MATRIX") {
        const auto &matrixType = config.output->matrixType;
        std::cout << "\n[" << (matrixType == "SIM" ? "Similarity" : "Distance")
                  << " Matrix] Writing to output file: " << outPath << std::endl;
        FileIO::generateMatrix(outPath, n, matrixType);
      } else {
        std::cout << "\n[Ranked Lists] Writing to output file: " << outPath << std::endl;
        FileIO::writeRankedListsToFile(outPath, n);
        if (outPath != compatRk) {
          std::error_code ec;
          FileIO::ensureParentDir(compatRk);
          fs::copy_file(outPath, compatRk, fs::copy_options::overwrite_existing, ec);
        }
      }
    }
    if (config.output->outputFile && outFormat == "RK") {
      evaluation.evaluateWithGains(config.input->inputFile, outPath, precBefore, recBefore, mapBefore,
                                   precAfter, recAfter, mapAfter);
    } else {
      evaluation.evaluate(config.input->inputFile, evalFallbackRk(compatRk));
    }
    if (!precBefore.empty() || !precAfter.empty() || mapBefore != 0.0f || mapAfter != 0.0f) {
      Logger::getInstance().logRelativeGains(precBefore, precAfter, mapBefore, mapAfter);
      Logger::getInstance().logRelativeGains(recBefore, recAfter, mapBefore, mapAfter);
    }
  }

  std::string evalFallbackRk(const std::string& compatRk) const {
    std::error_code ec;
    if (fs::exists(compatRk, ec)) return compatRk;
    return config.input->inputFile;
  }
};

#endif  // METHOD_HPP
