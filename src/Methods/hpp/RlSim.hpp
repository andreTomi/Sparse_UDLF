#ifndef RLSIM_SPARSE_HPP
#define RLSIM_SPARSE_HPP

#include "Method.hpp"
#include "MethodFactory.hpp"
#include "RlSimCore.hpp"

class RlSim : public Method {
 protected:
  void preprocess() override {
    if (config.task != "UDL")
      throw std::runtime_error("RLSIM: fusion is not implemented; use UDL_TASK=UDL");
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
    throw std::runtime_error("RLSIM: use the strict build (make udlf-strict)");
#endif
    if (config.input->fileFormat == "MATRIX")
      throw std::runtime_error("RLSIM: matrix input is unsupported; use numeric RK input");
    if (config.input->rkFormat != "NUM")
      throw std::runtime_error("RLSIM: only numeric RK input is supported");
    if (n == 0) throw std::runtime_error("RLSIM: require N > 0");
    l = n;  // The original consumes complete N-wide rankings, regardless of CK.
    dataProvider.setL(l);
  }

  void execute() override {
    auto& storage = *rkLists;
    if (storage.size() != static_cast<std::size_t>(n) * n)
      throw std::runtime_error("RLSIM: input ranking size must be N*N");
    RkView view(&storage[0], storage.size());
    RlSimCore core(view, n,
                   config.get<int>("PARAM_RLSIM_TOPK"),
                   config.get<int>("PARAM_RLSIM_CK"),
                   config.get<int>("PARAM_RLSIM_T"),
                   config.get<std::string>("PARAM_RLSIM_METRIC"));
    core.run();
    const auto& result = core.result();
    for (std::size_t i = 0; i < result.size(); ++i)
      view.set_u32(i, static_cast<uint32_t>(result[i]));
  }

  void postprocess() override {}

 private:
  static MethodRegister<RlSim> signInMethod;
};

#endif  // RLSIM_SPARSE_HPP
