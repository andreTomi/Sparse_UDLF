#ifndef RLRECOM_SPARSE_HPP
#define RLRECOM_SPARSE_HPP

#include "Method.hpp"
#include "MethodFactory.hpp"
#include "RlRecomCore.hpp"

class RlRecom : public Method {
 protected:
  void preprocess() override {
    if (config.task != "UDL")
      throw std::runtime_error("RLRECOM: fusion is not implemented; use UDL_TASK=UDL");
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
    throw std::runtime_error("RLRECOM: use the strict build (make udlf-strict)");
#endif
    const int width = config.get<int>("PARAM_RLRECOM_L");
    const int k = config.get<int>("PARAM_RLRECOM_K");
    RlRecomCore::check_dimensions(n, width, k);
    l = static_cast<uint32_t>(width);
    dataProvider.setL(l);
  }

  void execute() override {
    auto& storage = *rkLists;
    if (storage.size() != static_cast<size_t>(n) * l)
      throw std::runtime_error("RLRECOM: input ranking size must be N*L");

    RkView view(&storage[0], storage.size());
    RlRecomCore core(view, n, static_cast<int>(l), config.get<int>("PARAM_RLRECOM_K"),
                     config.get<double>("PARAM_RLRECOM_LAMBDA"),
                     config.get<double>("PARAM_RLRECOM_EPSILON"));
    core.run();
    const auto& result = core.result();
    for (size_t i = 0; i < result.size(); ++i) view.set(i, result[i]);
  }

  void postprocess() override {}

 private:
  static MethodRegister<RlRecom> signInMethod;
};

#endif  // RLRECOM_SPARSE_HPP
