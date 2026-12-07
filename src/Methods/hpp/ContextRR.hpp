#ifndef CONTEXTRR_SPARSE_HPP
#define CONTEXTRR_SPARSE_HPP

#include "ContextRRCore.hpp"
#include "Method.hpp"
#include "MethodFactory.hpp"

class ContextRR : public Method {
 protected:
  void preprocess() override {
    if (config.task != "UDL")
      throw std::runtime_error("CONTEXTRR: fusion is not implemented; use UDL_TASK=UDL");
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
    throw std::runtime_error("CONTEXTRR: use the strict build (make udlf-strict)");
#endif
    if (config.input->fileFormat == "MATRIX")
      throw std::runtime_error("CONTEXTRR: matrix input is unsupported; use numeric RK input");
    if (config.input->rkFormat != "NUM")
      throw std::runtime_error("CONTEXTRR: only numeric RK input is supported");
    const int width = config.get<int>("PARAM_CONTEXTRR_L");
    const int k = config.get<int>("PARAM_CONTEXTRR_K");
    if (n < 3 || width < 3 || static_cast<std::size_t>(width) > n || k < 1 ||
        static_cast<std::size_t>(k) >= n || k > width - 1)
      throw std::runtime_error("CONTEXTRR: require N >= 3, 3 <= L <= N, and 1 <= K < N with K <= L-1");
    // The method compares complete rankings and updates every pair distance.
    l = n;
    dataProvider.setL(l);
  }

  void execute() override {
    auto& storage = *rkLists;
    if (storage.size() != static_cast<std::size_t>(n) * n)
      throw std::runtime_error("CONTEXTRR: input ranking size must be N*N");
    RkView view(&storage[0], storage.size());
    ContextRRCore core(view, n, config.get<int>("PARAM_CONTEXTRR_L"),
        config.get<int>("PARAM_CONTEXTRR_K"), config.get<int>("PARAM_CONTEXTRR_T"),
        config.get<bool>("PARAM_CONTEXTRR_OPTIMIZATIONS"));
    core.run();
    const auto& result = core.result();
    for (std::size_t i = 0; i < result.size(); ++i)
      view.set_u32(i, static_cast<uint32_t>(result[i]));
  }

  void postprocess() override {}

 private:
  static MethodRegister<ContextRR> signInMethod;
};

#endif  // CONTEXTRR_SPARSE_HPP
