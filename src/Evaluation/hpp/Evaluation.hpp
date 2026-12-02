#ifndef EVALUATION_HPP
#define EVALUATION_HPP

#include <omp.h>

#include <algorithm>
#include <iostream>
#include <map>
#include <memory>
#include <vector>

#include "ConfigProvider.hpp"
#include "DataProvider.hpp"
#include "EventQueue.hpp"
#include "Logger.hpp"

class IEvaluationStrategy {
 public:
  virtual ~IEvaluationStrategy() = default;
  virtual float compute(int k) const = 0;

 protected:
  DataProvider& dataProvider = DataProvider::getInstance();
  int n = dataProvider.getN();
  VirtualArray<uint32_t>* rkLists = &dataProvider.getRkLists();
  size_t stride = (n > 0 && rkLists->cols() > 0)
                      ? rkLists->cols()
                      : (n > 0 ? rkLists->size() / static_cast<size_t>(n) : static_cast<size_t>(n));
  const std::vector<uint32_t>& imageIds = dataProvider.getImageIds();
  const std::map<uint32_t, uint32_t>& classSizes = dataProvider.getClassIdSizes();
};

class PrecisionStrategy : public IEvaluationStrategy {
 public:
  float compute(int k) const override {
    const size_t imageIdsSize = imageIds.size();
    const size_t totalComparisons = static_cast<size_t>(n) * k;
    uint64_t totalCorrect = 0;

    for (int i = 0; i < n; i++) {
      const uint32_t queryClassId = imageIds[i];
      const size_t rowOffset = static_cast<size_t>(i) * stride;

      for (int j = 0; j < k; j++) {
        const size_t matrixIndex = rowOffset + j;
        const uint32_t retrievedIndex = (*rkLists)[matrixIndex];

        if (retrievedIndex < imageIdsSize && imageIds[retrievedIndex] == queryClassId) {
          totalCorrect++;
        }
      }
    }

    return static_cast<float>(totalCorrect) / totalComparisons;
  }
};

class RecallStrategy : public IEvaluationStrategy {
 public:
  // Fix #10: average BY CLASS like the original UDLF
  // (Effectiveness::computeRecall: per-query score -> mean within each class
  // -> mean over classes). The previous mean-over-queries differs on
  // imbalanced datasets.
  float compute(int k) const override {
    double classMeanSum = 0.0;
    size_t classesSeen = 0;

    for (const auto& [classId, classSize] : classSizes) {
      if (classSize == 0) continue;
      double perQuerySum = 0.0;
      size_t queriesInClass = 0;
      for (int i = 0; i < n; i++) {
        if (imageIds[i] != classId) continue;
        const size_t rowOffset = static_cast<size_t>(i) * stride;
        uint32_t relevantRetrieved = 0;
        for (int j = 0; j < k; j++) {
          const uint32_t retrievedIndex = (*rkLists)[rowOffset + j];
          if (retrievedIndex < imageIds.size() && imageIds[retrievedIndex] == classId) {
            relevantRetrieved++;
          }
        }
        perQuerySum += static_cast<double>(relevantRetrieved) / classSize;
        queriesInClass++;
      }
      if (queriesInClass == 0) continue;
      classMeanSum += perQuerySum / queriesInClass;
      classesSeen++;
    }

    if (classesSeen == 0) return 0.0f;
    return static_cast<float>(classMeanSum / classesSeen);
  }
};

class MAPStrategy : public IEvaluationStrategy {
 public:
  float compute(int k) const override {
    float mapSum = 0.0f;

    for (int i = 0; i < n; i++) {
      const uint32_t queryClassId = imageIds[i];
      auto it = classSizes.find(queryClassId);
      if (it == classSizes.end() || it->second == 0) continue;

      const uint32_t relevantTotal = it->second;
      const size_t rowOffset = static_cast<size_t>(i) * stride;
      float sumPrecision = 0.0f;
      uint32_t relevantRetrieved = 0;

      for (int j = 0; j < k; j++) {
        const uint32_t retrievedIndex = (*rkLists)[rowOffset + j];
        if (retrievedIndex < imageIds.size() && imageIds[retrievedIndex] == queryClassId) {
          relevantRetrieved++;
          sumPrecision += static_cast<float>(relevantRetrieved) / (j + 1);
        }
      }

      mapSum += sumPrecision / std::min(static_cast<uint32_t>(k), relevantTotal);
    }

    return mapSum / n;
  }
};

class Evaluation {
 public:
  explicit Evaluation(const Config& config)
      : config(config),
        n(config.datasetSize),
        dataProvider(DataProvider::getInstance()),
        rkLists(&dataProvider.getRkLists()) {}

  void evaluate(const fs::path& inputFile, const fs::path& outputFile) {
    std::map<int, float> pb, rb, pa, ra;
    float mb = 0.0f, ma = 0.0f;
    evaluateWithGains(inputFile, outputFile, pb, rb, mb, pa, ra, ma);
  }

  // Fix #11: before/after flow that also returns the metric maps so the
  // caller can log relative gains. Blocks are labeled BEFORE/AFTER RERANKING.
  void evaluateWithGains(const fs::path& inputFile, const fs::path& outputFile, std::map<int, float>& precBefore,
                         std::map<int, float>& recBefore, float& mapBefore, std::map<int, float>& precAfter,
                         std::map<int, float>& recAfter, float& mapAfter) {
    if (!config.evaluation->effectivenessEval) return;

    // Fix #12: sem classes file (ou classes vazio) nao existe ground truth, e
    // os estrategias de effectiveness indexam imageIds[i] para i in [0,n).
    // Com imageIds vazio isso e leitura fora dos limites (SIGSEGV). O
    // original aborta em readClassesFile (exit(1)) quando o arquivo nao abre;
    // aqui falhamos de forma explicita e NAO computamos metricas (em vez de
    // crash silencioso). O reranking ja foi gravado antes deste ponto.
    const std::vector<uint32_t>& ids = dataProvider.getImageIds();
    if (ids.empty()) {
      std::cerr << "[Evaluation] WARNING: no classes loaded (empty/missing "
                << config.input->inputFileClasses
                << ") -- effectiveness metrics (P/Recall/MAP) are SKIPPED."
                << std::endl;
      return;
    }

    size_t evalStride = 0;
    if (config.evaluation->computePrecisions) {
      for (int k : config.evaluation->precisionsToCompute) {
        if (k > 0) evalStride = std::max(evalStride, static_cast<size_t>(k));
      }
    }
    if (config.evaluation->computeRecall) {
      for (int k : config.evaluation->recallsToCompute) {
        if (k > 0) evalStride = std::max(evalStride, static_cast<size_t>(k));
      }
    }
    if (config.evaluation->computeMap) {
      const int l = dataProvider.getL();
      if (l > 0) evalStride = std::max(evalStride, static_cast<size_t>(l));
    }
    if (evalStride == 0) {
      const int l = dataProvider.getL();
      evalStride = (l > 0) ? static_cast<size_t>(l) : static_cast<size_t>(n);
    }
    evalStride = std::min(evalStride, static_cast<size_t>(n));

    std::cout << "[Evaluation] Loading ranked lists for effectiveness evaluation...\n";

    rkLists->assignFromTextFile(inputFile, n, evalStride);
    std::cout << "[Evaluation] Evaluating effectiveness before reranking...\n";
    evaluateEffectiveness(precBefore, recBefore, mapBefore, "BEFORE RERANKING");

    rkLists->assignFromTextFile(outputFile, n, evalStride);
    std::cout << "[Evaluation] Evaluating effectiveness after reranking...\n";
    evaluateEffectiveness(precAfter, recAfter, mapAfter, "AFTER RERANKING");
  }

  void evaluateEffectiveness() {
    std::map<int, float> precisions;
    std::map<int, float> recalls;
    float mapValue = 0.0f;
    evaluateEffectiveness(precisions, recalls, mapValue, "");
  }

  void evaluateEffectiveness(std::map<int, float>& precisions, std::map<int, float>& recalls, float& mapValue,
                             const std::string& stage) {

    // Fix #12 (defesa em profundidade): os estrategias indexam imageIds[i]
    // para i in [0,n); sem ground truth carregado isso e leitura fora dos
    // limites. Ver o guard em evaluateWithGains().
    if (dataProvider.getImageIds().empty()) {
      std::cerr << "[Evaluation] WARNING: no classes loaded -- effectiveness "
                << "metrics (P/Recall/MAP) are SKIPPED." << std::endl;
      return;
    }

    std::mutex precisionsMutex;
    std::mutex recallsMutex;
    std::mutex mapMutex;

    auto& eventQueue = EventQueue::getInstance();

    if (config.evaluation->computePrecisions) {
      for (int k : config.evaluation->precisionsToCompute) {
        eventQueue.registerEvent(EventType::COMPUTE_PRECISION, [k, &precisions, &precisionsMutex]() {
          PrecisionStrategy precisionStrategy;
          float result = precisionStrategy.compute(k);
          std::lock_guard<std::mutex> lock(precisionsMutex);
          precisions[k] = result;
        });
      }
    }

    if (config.evaluation->computeRecall) {
      for (int k : config.evaluation->recallsToCompute) {
        eventQueue.registerEvent(EventType::COMPUTE_RECALL, [k, &recalls, &recallsMutex]() {
          RecallStrategy recallStrategy;
          float result = recallStrategy.compute(k);
          std::lock_guard<std::mutex> lock(recallsMutex);
          recalls[k] = result;
        });
      }
    }

    if (config.evaluation->computeMap) {
      int l = dataProvider.getL();
      eventQueue.registerEvent(EventType::COMPUTE_MAP, [&mapValue, &mapMutex, l, this]() {
        MAPStrategy mapStrategy;
        float result = mapStrategy.compute(l);
        std::lock_guard<std::mutex> lock(mapMutex);
        mapValue = result;
      });
    }

    eventQueue.processEvents();
    Logger::getInstance().logEffectiveness(precisions, recalls, mapValue, stage);
  }

 private:
  const Config& config;
  int n;
  DataProvider& dataProvider;
  VirtualArray<uint32_t>* rkLists;
};

#endif  // EVALUATION_HPP