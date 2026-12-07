#ifndef CORRELATION_GRAPH_SPARSE_HPP
#define CORRELATION_GRAPH_SPARSE_HPP

#include "CorrelationGraphCore.hpp"
#include "Method.hpp"
#include "MethodFactory.hpp"

class CorrelationGraph : public Method {
 protected:
  void preprocess() override {
    if (config.task != "UDL")
      throw std::runtime_error("CORGRAPH: fusion is not implemented; use UDL_TASK=UDL");
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
    throw std::runtime_error("CORGRAPH: use the strict build (make udlf-strict)");
#endif
    if (config.input->fileFormat == "MATRIX")
      throw std::runtime_error("CORGRAPH: matrix input is unsupported; use numeric RK input");
    if (config.input->rkFormat != "NUM")
      throw std::runtime_error("CORGRAPH: only numeric RK input is supported");

    const int width = config.get<int>("PARAM_CORGRAPH_L");
    const int k = config.get<int>("PARAM_CORGRAPH_K");
    if (n == 0 || width <= 0 || static_cast<std::size_t>(width) > n || k < 0 || k > width)
      throw std::runtime_error("CORGRAPH: require 0 <= K <= L <= N and N > 0");
    l = static_cast<uint32_t>(width);
    dataProvider.setL(l);
  }

  void execute() override {
    auto& storage = *rkLists;
    if (storage.size() != static_cast<std::size_t>(n) * l)
      throw std::runtime_error("CORGRAPH: input ranking size must be N*L");

    RkView view(&storage[0], storage.size());
    CorrelationGraphCore core(view, n, static_cast<int>(l),
        config.get<int>("PARAM_CORGRAPH_K"),
        config.get<double>("PARAM_CORGRAPH_THRESHOLD_START"),
        config.get<double>("PARAM_CORGRAPH_THRESHOLD_END"),
        config.get<double>("PARAM_CORGRAPH_THRESHOLD_INC"),
        config.get<std::string>("PARAM_CORGRAPH_CORRELATION"));
    core.run();
    const auto& result = core.result();
    for (std::size_t i = 0; i < result.size(); ++i) view.set_u32(i, result[i]);
  }

  void postprocess() override {}

 private:
  static MethodRegister<CorrelationGraph> signInMethod;
};

#endif  // CORRELATION_GRAPH_SPARSE_HPP
