#ifndef RECKNNGRAPH_SPARSE_HPP
#define RECKNNGRAPH_SPARSE_HPP

#include <cstring>

#include "Method.hpp"
#include "MethodFactory.hpp"
#include "ReckNNGraphCore.hpp"

class ReckNNGraph : public Method {
 protected:
  void preprocess() override {
    if (config.task != "UDL")
      throw std::runtime_error("RECKNNGRAPH: fusion is not implemented; use UDL_TASK=UDL");
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
    throw std::runtime_error("RECKNNGRAPH: use the strict build (make udlf-strict)");
#endif
    const int width = config.get<int>("PARAM_RECKNNGRAPH_L");
    const int k = config.get<int>("PARAM_RECKNNGRAPH_K");
    ReckNNGraphCore::check_dimensions(n, width, k);
    l = static_cast<uint32_t>(width);
    dataProvider.setL(l);
  }

  void execute() override {
    auto& storage = *rkLists;
    if (storage.size() != static_cast<std::size_t>(n) * l)
      throw std::runtime_error("RECKNNGRAPH: input ranking size must be N*L");

    RkView view(&storage[0], storage.size());
    ReckNNGraphCore core(view, n, static_cast<int>(l),
                         config.get<int>("PARAM_RECKNNGRAPH_K"),
                         config.get<double>("PARAM_RECKNNGRAPH_EPSILON"),
                         false);
    core.run();
    const auto& result = core.result();
    // Core retains a separate result, so publish only after a complete run.
    if (!result.empty()) {
      std::memcpy(&storage[0], result.data(), result.size() * sizeof(std::uint32_t));
    }
  }

  void postprocess() override {}

 private:
  static MethodRegister<ReckNNGraph> signInMethod;
};

#endif  // RECKNNGRAPH_SPARSE_HPP
