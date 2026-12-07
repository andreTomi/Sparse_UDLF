#ifndef UDLF_CORE_RANK_METRICS_HPP
#define UDLF_CORE_RANK_METRICS_HPP

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include "RkView.hpp"

class RankMetrics {
 public:
  // Finite-prefix RBO used by the legacy methods. Offsets are element indices
  // into borrowed ranking buffers. Each equal pair contributes, including
  // repeated IDs. The type of persistence selects the accumulator precision.
  template <typename Real>
  static Real rbo(const RkView& first, std::size_t first_offset,
                  const RkView& second, std::size_t second_offset,
                  int depth, Real persistence) {
    static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                  "RBO requires float or double persistence");

    if (depth < 0) throw std::invalid_argument("RBO depth cannot be negative");
    const auto count = static_cast<std::size_t>(depth);
    if (!has_prefix(first, first_offset, count) || !has_prefix(second, second_offset, count))
      throw std::out_of_range("RBO prefix exceeds the ranking view");
    if (depth == 0) return Real{0};

    Real result = Real{0};
    for (int exponent = 0; exponent < depth; ++exponent) {
      const int prefix = exponent + 1;
      Real intersection = Real{0};
      for (int i = 0; i < prefix; ++i) {
        for (int j = 0; j < prefix; ++j) {
          if (first.get_u32(first_offset + i) == second.get_u32(second_offset + j))
            intersection += Real{1};
        }
      }
      // Keep the integer exponent and the legacy rounding at each addition.
      result += std::pow(persistence, exponent) * (intersection / prefix);
    }
    return (Real{1} - persistence) * result;
  }

 private:
  static bool has_prefix(const RkView& ranks, std::size_t offset,
                         std::size_t count) noexcept {
    return offset <= ranks.size() && count <= ranks.size() - offset &&
           (count == 0 || !ranks.is_null());
  }
};

#endif  // UDLF_CORE_RANK_METRICS_HPP
