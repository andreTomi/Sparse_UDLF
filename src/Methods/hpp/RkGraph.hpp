#ifndef RKGRAPH_SPARSE_HPP
#define RKGRAPH_SPARSE_HPP

#include "Method.hpp"
#include "MethodFactory.hpp"
#include "RkGraphCore.hpp"

class RkGraph : public Method {
 protected:
  void preprocess() override {
    if (config.task != "UDL")
      throw std::runtime_error("RKGRAPH: fusion is not implemented; use UDL_TASK=UDL");
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
    throw std::runtime_error("RKGRAPH: use the strict build (make udlf-strict)");
#endif
    const int width = config.get<int>("PARAM_RKGRAPH_L");
    const int k = config.get<int>("PARAM_RKGRAPH_K");
    const int t = config.get<int>("PARAM_RKGRAPH_T");
    RkGraphCore::check_dimensions(n, width, k, t);
    l = static_cast<uint32_t>(width);
    dataProvider.setL(l);
  }

  void execute() override {
    auto& storage = *rkLists;
    if (storage.size() != static_cast<std::size_t>(n) * l)
      throw std::runtime_error("RKGRAPH: input ranking size must be N*L");

    RkView view(&storage[0], storage.size());
    RkGraphCore core(view, n, static_cast<int>(l), config.get<int>("PARAM_RKGRAPH_K"),
                     config.get<int>("PARAM_RKGRAPH_T"), config.get<double>("PARAM_RKGRAPH_P"));
    core.run();
    const auto& result = core.result();
    for (std::size_t i = 0; i < result.size(); ++i) view.set_u32(i, result[i]);
  }

  void postprocess() override {}

 private:
  static MethodRegister<RkGraph> signInMethod;
};

#endif  // RKGRAPH_SPARSE_HPP
