#ifndef VALIDATOR_HPP
#define VALIDATOR_HPP

#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "Type.hpp"

class Validator {
 public:
  Validator() = default;

  static const std::map<std::string, Type::Param>& getRules() {
    static std::map<std::string, Type::Param> rules = {
        // General settings
        {"UDL_TASK", {"UDL", {"UDL", "FUSION"}, true}},
        // RFE (RFECore carrier): registered in Method.cpp as "RFE".
        // RDPAC (RDPACSparseCore carrier): registered as "RDPAC".
        {"UDL_METHOD", {"CPRR_SPARSE", {"CPRR_SPARSE", "BFSTree", "LHRR_SPARSE", "RDPAC", "RFE", "RLRECOM", "RKGRAPH", "RECKNNGRAPH", "CORGRAPH", "RLSIM", "CONTEXTRR"}, true}},

        // Input settings
        {"SIZE_DATASET", {1400, {}, true}},
        {"INPUT_FILE_FORMAT", {"AUTO", {"AUTO", "MATRIX", "RK"}, true}},
        {"INPUT_MATRIX_TYPE", {"DIST", {"DIST", "SIM"}, true}},
        {"INPUT_RK_FORMAT", {"NUM", {"NUM", "STR"}, true}},
        {"MATRIX_TO_RK_SORTING", {"HEAP", {"HEAP", "INSERTION"}, true}},
        {"NUM_INPUT_FUSION_FILES", {0, {}, false}},
        {"INPUT_FILE", {"input.txt", {}, false}},
        {"INPUT_FILE_LIST", {"list.txt", {}, false}},
        {"INPUT_FILE_CLASSES", {"classes.txt", {}, false}},
        {"INPUT_IMAGES_PATH", {"images/", {}, false}},

        // Output settings
        {"OUTPUT_FILE", {true, {}, false}},
        {"OUTPUT_FILE_FORMAT", {"RK", {"RK", "MATRIX"}, false}},
        {"OUTPUT_MATRIX_TYPE", {"DIST", {"DIST", "SIM"}, false}},
        {"OUTPUT_RK_FORMAT", {"NUM", {"NUM", "STR", "HTML", "ALL"}, false}},
        {"OUTPUT_FILE_PATH", {"output", {}, false}},
        {"OUTPUT_HTML_RK_PER_FILE", {1, {}, false}},
        {"OUTPUT_HTML_RK_SIZE", {20, {}, false}},
        {"OUTPUT_HTML_RK_COLORS", {true, {}, false}},
        {"OUTPUT_HTML_RK_BEFORE_AFTER", {true, {}, false}},
        {"OUTPUT_LOG_FILE_PATH", {"log.txt", {}, false}},

        // Evaluation settings
        {"EFFICIENCY_EVAL", {true, {}, false}},
        {"EFFECTIVENESS_EVAL", {true, {}, false}},
        {"EFFECTIVENESS_COMPUTE_PRECISIONS", {true, {}, false}},
        {"EFFECTIVENESS_COMPUTE_MAP", {true, {}, false}},
        {"EFFECTIVENESS_COMPUTE_RECALL", {true, {}, false}},
        {"EFFECTIVENESS_RECALLS_TO_COMPUTE", {"4,5,10,20,40", {}, false}},
        {"EFFECTIVENESS_PRECISIONS_TO_COMPUTE", {"4,5,10,15,20,30,50,100", {}, false}},

        // CPRR Parameters
        {"PARAM_CPRR_SPARSE_L", {400, {}, false}},
        {"PARAM_CPRR_SPARSE_K", {20, {}, false}},
        {"PARAM_CPRR_SPARSE_T", {2, {}, false}},

        // LHRR Parameters
        {"PARAM_LHRR_SPARSE_L", {1400, {}, false}},
        {"PARAM_LHRR_SPARSE_K", {18, {}, false}},
        {"PARAM_LHRR_SPARSE_T", {2, {}, false}},
        {"PARAM_LHRR_SPARSE_THREADS", {1, {}, false}},

        // RDPAC Parameters (RDPACSparseCore carrier; defaults mirror
        // Test/config/config_aloi.ini working values: L=200, L_MULT=2,
        // P=0.60, PL=0.99, K 1..15 step 1).
        {"PARAM_RDPAC_L", {200, {}, false}},
        {"PARAM_RDPAC_L_MULT", {2.0, {}, false}},
        {"PARAM_RDPAC_P", {0.60, {}, false}},
        {"PARAM_RDPAC_PL", {0.99, {}, false}},
        {"PARAM_RDPAC_K_START", {1, {}, false}},
        {"PARAM_RDPAC_K_INC", {1, {}, false}},
        {"PARAM_RDPAC_K_END", {15, {}, false}},

        // RLRECOM Parameters (legacy single-descriptor defaults)
        {"PARAM_RLRECOM_L", {400, {}, false}},
        {"PARAM_RLRECOM_K", {8, {}, false}},
        {"PARAM_RLRECOM_LAMBDA", {2.0, {}, false}},
        {"PARAM_RLRECOM_EPSILON", {0.0125, {}, false}},

        {"PARAM_RKGRAPH_L", {100, {}, false}},
        {"PARAM_RKGRAPH_K", {20, {}, false}},
        {"PARAM_RKGRAPH_T", {1, {}, false}},
        {"PARAM_RKGRAPH_P", {0.95, {}, false}},

        // RECKNNGRAPH Parameters (legacy single-descriptor defaults)
        {"PARAM_RECKNNGRAPH_L", {200, {}, false}},
        {"PARAM_RECKNNGRAPH_K", {15, {}, false}},
        {"PARAM_RECKNNGRAPH_EPSILON", {0.0125, {}, false}},

        // CORGRAPH Parameters (legacy single-descriptor defaults)
        {"PARAM_CORGRAPH_L", {200, {}, false}},
        {"PARAM_CORGRAPH_K", {25, {}, false}},
        {"PARAM_CORGRAPH_THRESHOLD_START", {0.35, {}, false}},
        {"PARAM_CORGRAPH_THRESHOLD_END", {1.0, {}, false}},
        {"PARAM_CORGRAPH_THRESHOLD_INC", {0.005, {}, false}},
        {"PARAM_CORGRAPH_CORRELATION", {"PEARSON", {"PEARSON", "RBO"}, false}},

        // RLSIM Parameters (legacy full-ranking single-descriptor defaults)
        {"PARAM_RLSIM_TOPK", {15, {}, false}},
        {"PARAM_RLSIM_CK", {700, {}, false}},
        {"PARAM_RLSIM_T", {3, {}, false}},
        {"PARAM_RLSIM_METRIC", {"INTERSECTION", {"INTERSECTION", "RBO", "KENDALL_TAU", "SPEARMAN", "GOODMAN", "JACCARD", "JACCARD_K", "KENDALL_TAU_W"}, false}},

        // CONTEXTRR Parameters (legacy defaults)
        {"PARAM_CONTEXTRR_L", {25, {}, false}},
        {"PARAM_CONTEXTRR_K", {7, {}, false}},
        {"PARAM_CONTEXTRR_T", {5, {}, false}},
        {"PARAM_CONTEXTRR_NBYK", {1, {}, false}},
        {"PARAM_CONTEXTRR_OPTIMIZATIONS", {true, {}, false}},

        // RFE Parameters
        {"PARAM_RFE_K", {20, {}, false}},
        // BFSTree Parameters (sparse core with estimated-allocation threshold)
        {"PARAM_BFSTree_L", {400, {}, false}},
        {"PARAM_BFSTree_K", {20, {}, false}},
        {"PARAM_BFSTree_B", {256, {}, false}},
        {"PARAM_BFSTree_MEMORY_BUDGET_MB", {4096, {}, false}},
        {"PARAM_BFSTree_CORRELATION_METRIC", {"RBO", {"RBO"}, false}},

        {"PARAM_RFE_T", {2, {}, false}},
        {"PARAM_RFE_L", {400, {}, false}},
        {"PARAM_RFE_PA", {0.1, {}, false}},
        {"PARAM_RFE_TH_CC", {0.0, {}, false}},
        {"PARAM_RFE_PERFORM_CCS", {false, {}, false}},
        {"PARAM_RFE_RERANK_BY_EMB", {false, {}, false}},
        {"PARAM_RFE_EXPORT_EMBEDDINGS", {false, {}, false}},

    };
    return rules;
  }
};

#endif
