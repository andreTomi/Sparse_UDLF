#ifndef UDLF_CORE_RANK_METRICS_HPP
#define UDLF_CORE_RANK_METRICS_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "RkView.hpp"

class RankMetrics {
 public:
  template <typename Real>
  static std::vector<double> rbo_pow_table(int depth, Real persistence) {
    static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                  "RBO requires float or double persistence");
    if (depth < 0) throw std::invalid_argument("RBO depth cannot be negative");

    std::vector<double> table(static_cast<std::size_t>(depth));
    for (int exponent = 0; exponent < depth; ++exponent) {
      // Must match std::pow(persistence, exponent) verbatim (never iterative).
      table[static_cast<std::size_t>(exponent)] = std::pow(persistence, exponent);
    }
    return table;
  }

  template <typename Real>
  static Real rbo_ptr(const std::uint32_t* a, const std::uint32_t* b,
                      int depth, Real persistence, const double* pow_table) {
    return rbo_ptr_impl<Real>(a, b, depth, persistence, pow_table);
  }

  template <typename Real>
  static Real rbo_ptr(const int* a, const int* b,
                      int depth, Real persistence, const double* pow_table) {
    return rbo_ptr_impl<Real>(a, b, depth, persistence, pow_table);
  }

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

    constexpr int kStackPowCap = 256;
    double stack_pow[kStackPowCap];
    std::vector<double> heap_pow;
    double* pow_ptr = stack_pow;
    if (depth > kStackPowCap) {
      heap_pow.resize(count);
      pow_ptr = heap_pow.data();
    }
    for (int exponent = 0; exponent < depth; ++exponent) {
      pow_ptr[exponent] = std::pow(persistence, exponent);
    }

    if (first.is_u32()) {
      const auto* a = static_cast<const std::uint32_t*>(first.raw_data()) + first_offset;
      if (second.is_u32()) {
        const auto* b = static_cast<const std::uint32_t*>(second.raw_data()) + second_offset;
        return rbo_ptr_impl<Real>(a, b, depth, persistence, pow_ptr);
      }
      const auto* b = static_cast<const int*>(second.raw_data()) + second_offset;
      return rbo_ptr_impl<Real>(a, b, depth, persistence, pow_ptr);
    }

    const auto* a = static_cast<const int*>(first.raw_data()) + first_offset;
    if (second.is_u32()) {
      const auto* b = static_cast<const std::uint32_t*>(second.raw_data()) + second_offset;
      return rbo_ptr_impl<Real>(a, b, depth, persistence, pow_ptr);
    }
    const auto* b = static_cast<const int*>(second.raw_data()) + second_offset;
    return rbo_ptr_impl<Real>(a, b, depth, persistence, pow_ptr);
  }

 private:
  template <typename Real, typename T1, typename T2>
  static Real rbo_ptr_impl(const T1* a, const T2* b, int depth,
                           Real persistence, const double* pow_table) {
    static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>,
                  "RBO requires float or double persistence");
    if (depth < 0) throw std::invalid_argument("RBO depth cannot be negative");
    if (depth == 0) return Real{0};

    // Guard against float integer precision loss (> 2^24) on large depths.
    if constexpr (std::is_same_v<Real, float>) {
      if (static_cast<std::uint64_t>(depth) * static_cast<std::uint64_t>(depth) > (1ULL << 24)) {
        Real result = Real{0};
        for (int d = 0; d < depth; ++d) {
          const int prefix = d + 1;
          Real intersection = Real{0};
          for (int i = 0; i < prefix; ++i) {
            const auto ai = static_cast<std::uint32_t>(a[i]);
            for (int j = 0; j < prefix; ++j) {
              if (ai == static_cast<std::uint32_t>(b[j])) intersection += Real{1};
            }
          }
          // Keep the integer exponent and the legacy rounding at each addition.
          result += pow_table[d] * (intersection / prefix);
        }
        return (Real{1} - persistence) * result;
      }
    }

    std::uint64_t inter = 0;
    Real result = Real{0};
    for (int d = 0; d < depth; ++d) {
      const auto ad = static_cast<std::uint32_t>(a[d]);
      const auto bd = static_cast<std::uint32_t>(b[d]);
      std::uint64_t delta = 0;
      for (int j = 0; j < d; ++j) {
        delta += (ad == static_cast<std::uint32_t>(b[j]));
      }
      for (int i = 0; i < d; ++i) {
        delta += (static_cast<std::uint32_t>(a[i]) == bd);
      }
      inter += delta + (ad == bd);
      const int prefix = d + 1;
      // Keep the integer exponent and the legacy rounding at each addition.
      result += pow_table[d] * (static_cast<Real>(inter) / prefix);
    }
    return (Real{1} - persistence) * result;
  }

  static bool has_prefix(const RkView& ranks, std::size_t offset,
                         std::size_t count) noexcept {
    return offset <= ranks.size() && count <= ranks.size() - offset &&
           (count == 0 || !ranks.is_null());
  }
};

#endif  // UDLF_CORE_RANK_METRICS_HPP
