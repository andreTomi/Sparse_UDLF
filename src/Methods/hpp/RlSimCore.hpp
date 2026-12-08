#ifndef RLSIM_CORE_HPP
#define RLSIM_CORE_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "RankMetrics.hpp"
#include "RkView.hpp"

class RlSimCore {
 public:
  struct TraceObserver {
    // Called in row-major order for each legacy temporary matrix cell.
    std::function<void(int iteration, int top_k, std::size_t row,
                       std::size_t column, float value)> updated;
    // Called for each normalized symmetric cell, before any ranking is sorted.
    std::function<void(int iteration, int top_k, std::size_t row,
                       std::size_t column, float value)> normalized;
    // Called once after normalization. The view references the current full
    // ranking buffer and is valid only for the duration of the callback.
    std::function<void(int iteration, int top_k, const RkView&)> pre_sort_ranks;
    // Called once after sorting each row; the view references that full buffer.
    std::function<void(int iteration, int top_k, const RkView&)> sorted_ranks;
  };

  RlSimCore(const RkView& input, std::size_t n, int top_k, int c_k,
            int iterations, std::string metric)
      : n_(n),
        initial_top_k_(top_k),
        c_k_(c_k),
        iterations_(iterations),
        metric_(std::move(metric)),
        metric_enum_(parse_metric(metric_)) {
    const std::size_t count = checked_count(n);
    if (input.is_null() || input.size() != count)
      throw std::invalid_argument("RLSIM: input ranking size must be N*N");
    if (n == 0 || n > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("RLSIM: N must be in [1, INT_MAX]");
    if (c_k < 0 || static_cast<std::size_t>(c_k) >= n)
      throw std::invalid_argument("RLSIM: require 0 <= CK < N");
    if (iterations < 0)
      throw std::invalid_argument("RLSIM: T cannot be negative");
    if (iterations > 0 &&
        (top_k < 1 || top_k > static_cast<int>(n) - iterations + 1))
      throw std::invalid_argument(
          "RLSIM: require 1 <= TOPK and TOPK+T-1 <= N");
    if (iterations == 0 && top_k < 0)
      throw std::invalid_argument("RLSIM: TOPK cannot be negative");

    ranks_.resize(count);
    inv_ranks_.resize(count);

    std::atomic<bool> invalid{false};
    #pragma omp parallel
    {
      std::vector<std::uint8_t> seen(n_);
      #pragma omp for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        if (invalid.load(std::memory_order_relaxed)) continue;
        std::fill(seen.begin(), seen.end(), std::uint8_t{0});
        const std::size_t base = row * n_;
        for (std::size_t pos = 0; pos < n_; ++pos) {
          const std::uint32_t id = input.get_u32(base + pos);
          if (id >= n_ || seen[id]) {
            invalid.store(true, std::memory_order_relaxed);
            break;
          }
          seen[id] = 1;
          ranks_[base + pos] = static_cast<int>(id);
          inv_ranks_[base + id] = static_cast<std::uint32_t>(pos);
        }
      }
    }
    if (invalid.load(std::memory_order_relaxed))
      throw std::invalid_argument(
          "RLSIM: each input row must be a permutation of [0,N)");

    if (iterations_ > 0) {
      const int max_top_k = initial_top_k_ + iterations_ - 1;
      if (metric_enum_ == Metric::RBO) {
        pow_rbo_ = RankMetrics::rbo_pow_table<float>(max_top_k, 0.9f);
      } else if (metric_enum_ == Metric::KENDALL_TAU_W) {
        pow_kw_.resize(static_cast<std::size_t>(max_top_k));
        for (int k = 0; k < max_top_k; ++k) {
          pow_kw_[static_cast<std::size_t>(k)] =
              std::pow(0.8f, static_cast<float>(k));
        }
      }
    }

    // One packed symmetric score triangle replaces the legacy pair of dense
    // float matrices. The initial DIST values are directed rank positions;
    // they are consumed on the first pass without materializing a second copy.
    scores_.assign(triangle_count(n_), 0.0f);
  }

  void set_trace_observer(TraceObserver observer) {
    observer_ = std::move(observer);
  }

  void run() {
    for (int iteration = 0; iteration < iterations_; ++iteration) {
      const int top_k = initial_top_k_ + iteration;
      current_iteration_ = iteration;
      if (iteration == 0)
        first_update(top_k);
      else
        next_update(top_k);
      notify_pre_sort(iteration, top_k);
      sort_rankings(iteration, top_k);
    }
  }

  const std::vector<int>& result() const noexcept { return ranks_; }

 private:
  enum class Metric : std::uint8_t {
    INTERSECTION,
    RBO,
    KENDALL_TAU,
    KENDALL_TAU_W,
    SPEARMAN,
    GOODMAN,
    JACCARD,
    JACCARD_K
  };

  struct ScratchBuffers {
    std::vector<int> set1;
    std::vector<int> set2;
    std::vector<int> p1;
    std::vector<int> p2;
  };

  static Metric parse_metric(const std::string& metric) {
    if (metric == "INTERSECTION") return Metric::INTERSECTION;
    if (metric == "RBO") return Metric::RBO;
    if (metric == "KENDALL_TAU") return Metric::KENDALL_TAU;
    if (metric == "KENDALL_TAU_W") return Metric::KENDALL_TAU_W;
    if (metric == "SPEARMAN") return Metric::SPEARMAN;
    if (metric == "GOODMAN") return Metric::GOODMAN;
    if (metric == "JACCARD") return Metric::JACCARD;
    if (metric == "JACCARD_K") return Metric::JACCARD_K;
    throw std::invalid_argument("RLSIM: unsupported metric " + metric);
  }

  static std::size_t checked_count(std::size_t n) {
    if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n)
      throw std::invalid_argument("RLSIM: N*N overflows size_t");
    return n * n;
  }

  static std::size_t triangle_count(std::size_t n) {
    if (n == std::numeric_limits<std::size_t>::max() ||
        n > std::numeric_limits<std::size_t>::max() / (n + 1))
      throw std::invalid_argument("RLSIM: packed score dimensions overflow");
    return n * (n + 1) / 2;
  }

  std::size_t cell(std::size_t i, std::size_t j) const noexcept {
    if (i > j) std::swap(i, j);
    return (i == 0 ? 0 : i * n_ - i * (i - 1) / 2) + (j - i);
  }

  std::size_t row_start(std::size_t i) const noexcept {
    return i == 0 ? 0 : i * n_ - i * (i - 1) / 2;
  }

  int at(std::size_t row, std::size_t pos) const noexcept {
    return ranks_[row * n_ + pos];
  }

  RkView rank_view() noexcept { return RkView(ranks_); }

  template <Metric M>
  bool can_reuse_symmetry(int top_k) const noexcept {
    if constexpr (M == Metric::INTERSECTION || M == Metric::RBO ||
                  M == Metric::JACCARD || M == Metric::JACCARD_K ||
                  M == Metric::GOODMAN) {
      return true;
    } else if constexpr (M == Metric::KENDALL_TAU) {
      return top_k <= 2896;
    } else if constexpr (M == Metric::SPEARMAN) {
      return 2LL * static_cast<std::int64_t>(top_k) *
                 static_cast<std::int64_t>(n_) <=
             (1LL << 24);
    } else {
      return false;
    }
  }

  // Computes union_prefix positions in O(K) using inv_ranks_, preserving
  // the exact ordering of ids from legacy union_prefix().
  std::size_t build_prefix_positions(std::size_t first, std::size_t second,
                                     int top_k, ScratchBuffers& buf) const {
    const std::size_t max_sz = static_cast<std::size_t>(top_k) * 2;
    if (buf.p1.size() < max_sz) {
      buf.p1.resize(max_sz);
      buf.p2.resize(max_sz);
    }
    const int* r1 = ranks_.data() + first * n_;
    const int* r2 = ranks_.data() + second * n_;
    const std::uint32_t* inv1 = inv_ranks_.data() + first * n_;
    const std::uint32_t* inv2 = inv_ranks_.data() + second * n_;
    const std::uint32_t utop_k = static_cast<std::uint32_t>(top_k);

    std::size_t sz = static_cast<std::size_t>(top_k);
    for (int i = 0; i < top_k; ++i) {
      const std::uint32_t id = static_cast<std::uint32_t>(r1[i]);
      buf.p1[static_cast<std::size_t>(i)] = i;
      buf.p2[static_cast<std::size_t>(i)] = static_cast<int>(inv2[id]);
    }
    for (int i = 0; i < top_k; ++i) {
      const std::uint32_t id = static_cast<std::uint32_t>(r2[i]);
      const std::uint32_t pos1 = inv1[id];
      if (pos1 >= utop_k) {
        buf.p1[sz] = static_cast<int>(pos1);
        buf.p2[sz] = i;
        ++sz;
      }
    }
    return sz;
  }

  float intersection_fast(std::size_t first, std::size_t second, int top_k,
                          ScratchBuffers& buf) const {
    if (first == second) return 1.0f;
    const std::size_t utop_k = static_cast<std::size_t>(top_k);
    if (buf.set1.size() < utop_k) {
      buf.set1.resize(utop_k);
      buf.set2.resize(utop_k);
    }
    int* set1 = buf.set1.data();
    int* set2 = buf.set2.data();
    const int* a = ranks_.data() + first * n_;
    const int* b = ranks_.data() + second * n_;
    set1[0] = static_cast<int>(first);
    set2[0] = static_cast<int>(second);
    int size = 1, accumulated = 0, current = 0;
    for (int i = 1; i < top_k; ++i) {
      const int x = a[i], y = b[i];
      if (x == y) {
        ++current;
      } else {
        set1[size] = x;
        set2[size] = y;
        ++size;
        for (int j = 0; j < size; ++j) {
          if (set1[j] == y) {
            ++current;
            break;
          }
        }
        for (int j = 0; j < size; ++j) {
          if (set2[j] == x) {
            ++current;
            break;
          }
        }
      }
      accumulated += current;
    }
    return static_cast<float>(accumulated) /
           (static_cast<float>(static_cast<std::int64_t>(top_k) *
                               (static_cast<std::int64_t>(top_k) + 1)) /
            2.0f);
  }

  float rbo_fast(std::size_t first, std::size_t second, int top_k) const {
    const int* a = ranks_.data() + first * n_;
    const int* b = ranks_.data() + second * n_;
    if (top_k > (1 << 24)) {
      return RankMetrics::rbo_ptr<float>(a, b, top_k, 0.9f, pow_rbo_.data());
    }
    const std::uint32_t* inv_a = inv_ranks_.data() + first * n_;
    const std::uint32_t* inv_b = inv_ranks_.data() + second * n_;
    std::uint32_t inter = 0;
    float result = 0.0f;
    for (int d = 0; d < top_k; ++d) {
      const std::uint32_t ad = static_cast<std::uint32_t>(a[d]);
      const std::uint32_t bd = static_cast<std::uint32_t>(b[d]);
      const std::uint32_t ud = static_cast<std::uint32_t>(d);
      inter += static_cast<std::uint32_t>(inv_b[ad] < ud) +
               static_cast<std::uint32_t>(inv_a[bd] < ud) +
               static_cast<std::uint32_t>(ad == bd);
      const int prefix = d + 1;
      result += pow_rbo_[static_cast<std::size_t>(d)] *
                (static_cast<float>(inter) / prefix);
    }
    return (1.0f - 0.9f) * result;
  }

  template <bool Weighted>
  float kendall_fast(std::size_t first, std::size_t second, int top_k,
                     ScratchBuffers& buf) const {
    const std::size_t sz = build_prefix_positions(first, second, top_k, buf);
    const std::size_t max_size = static_cast<std::size_t>(top_k) * 2;
    if (sz == max_size) return 0.0f;
    const int* p1 = buf.p1.data();
    const int* p2 = buf.p2.data();
    float tau = 0.0f;
    for (std::size_t i = 0; i < sz; ++i) {
      const int p1i = p1[i];
      const int p2i = p2[i];
      for (std::size_t j = i + 1; j < sz; ++j) {
        const int p1j = p1[j];
        const int p2j = p2[j];
        if ((p1i >= p1j) != (p2i >= p2j)) {
          if constexpr (!Weighted) {
            tau += 1.0f;
          } else {
            const int min_pos =
                std::min(std::min(p1i, p1j), std::min(p2i, p2j));
            const float diff1 = static_cast<float>(std::abs(p1i - p1j));
            const float diff2 = static_cast<float>(std::abs(p2i - p2j));
            const float mult =
                std::min(2.0f, (diff1 + diff2) / static_cast<float>(top_k));
            tau += pow_kw_[static_cast<std::size_t>(min_pos)] * mult;
          }
        }
      }
    }
    if constexpr (Weighted) {
      tau = tau / static_cast<float>(2LL * top_k * (top_k - 1LL));
    } else {
      tau = tau / static_cast<float>(static_cast<std::int64_t>(top_k) *
                                     (top_k - 1LL));
    }
    return 1.0f / (1.0f + tau);
  }

  float spearman_fast(std::size_t first, std::size_t second, int top_k,
                      ScratchBuffers& buf) const {
    const std::size_t sz = build_prefix_positions(first, second, top_k, buf);
    if (sz == static_cast<std::size_t>(top_k) * 2) return 0.0f;
    const int* p1 = buf.p1.data();
    const int* p2 = buf.p2.data();
    float value = 0.0f;
    for (std::size_t i = 0; i < sz; ++i)
      value += static_cast<float>(std::abs(p1[i] - p2[i]));
    value = value /
            static_cast<float>(2LL * top_k * static_cast<std::int64_t>(n_));
    return 1.0f / (1.0f + value);
  }

  float goodman_fast(std::size_t first, std::size_t second, int top_k,
                     ScratchBuffers& buf) const {
    const std::size_t sz = build_prefix_positions(first, second, top_k, buf);
    if (sz == static_cast<std::size_t>(top_k) * 2) return 0.0f;
    const int* p1 = buf.p1.data();
    const int* p2 = buf.p2.data();
    int concordant = 0, discordant = 0;
    for (std::size_t i = 0; i < sz; ++i) {
      const int p1i = p1[i];
      const int p2i = p2[i];
      for (std::size_t j = i + 1; j < sz; ++j) {
        if ((p1i >= p1[j]) != (p2i >= p2[j]))
          ++discordant;
        else
          ++concordant;
      }
    }
    float value = static_cast<float>(concordant - discordant) /
                  static_cast<float>(concordant + discordant);
    value = (value + 1.0f) / 2.0f;
    return value;
  }

  float jaccard_fast(std::size_t first, std::size_t second, int top_k) const {
    if (top_k > (1 << 24)) {
      float intersection_size = 0.0f;
      for (int i = 0; i < top_k; ++i)
        for (int j = 0; j < top_k; ++j)
          if (at(first, i) == at(second, j)) {
            intersection_size += 1.0f;
            break;
          }
      const float twice_top_k = static_cast<float>(2LL * top_k);
      const float union_size = twice_top_k - intersection_size;
      if (union_size == twice_top_k) return 0.0f;
      return intersection_size / union_size;
    }
    const int* a = ranks_.data() + first * n_;
    const std::uint32_t* inv_b = inv_ranks_.data() + second * n_;
    const std::uint32_t utop_k = static_cast<std::uint32_t>(top_k);
    std::uint32_t inter = 0;
    for (int i = 0; i < top_k; ++i) {
      inter += static_cast<std::uint32_t>(
          inv_b[static_cast<std::uint32_t>(a[i])] < utop_k);
    }
    const float intersection_size = static_cast<float>(inter);
    const float twice_top_k = static_cast<float>(2LL * top_k);
    const float union_size = twice_top_k - intersection_size;
    if (union_size == twice_top_k) return 0.0f;
    return intersection_size / union_size;
  }

  float jaccard_k_fast(std::size_t first, std::size_t second, int top_k) const {
    if (top_k > (1 << 24)) {
      float result = 0.0f;
      for (int k = 1; k <= top_k; ++k) {
        float intersection_size = 0.0f;
        for (int i = 0; i < k; ++i)
          for (int j = 0; j < k; ++j)
            if (at(first, i) == at(second, j)) {
              intersection_size += 1.0f;
              break;
            }
        const float union_size =
            static_cast<float>(2LL * k) - intersection_size;
        result += intersection_size / union_size;
      }
      return result / top_k;
    }
    const int* a = ranks_.data() + first * n_;
    const int* b = ranks_.data() + second * n_;
    const std::uint32_t* inv_a = inv_ranks_.data() + first * n_;
    const std::uint32_t* inv_b = inv_ranks_.data() + second * n_;
    std::uint32_t inter = 0;
    float result = 0.0f;
    for (int d = 0; d < top_k; ++d) {
      const std::uint32_t ad = static_cast<std::uint32_t>(a[d]);
      const std::uint32_t bd = static_cast<std::uint32_t>(b[d]);
      const std::uint32_t ud = static_cast<std::uint32_t>(d);
      inter += static_cast<std::uint32_t>(inv_b[ad] < ud) +
               static_cast<std::uint32_t>(inv_a[bd] < ud) +
               static_cast<std::uint32_t>(ad == bd);
      const int k = d + 1;
      const float intersection_size = static_cast<float>(inter);
      const float union_size = static_cast<float>(2LL * k) - intersection_size;
      result += intersection_size / union_size;
    }
    return result / top_k;
  }

  template <Metric M>
  float similarity_m(std::size_t first, std::size_t second, int top_k,
                     ScratchBuffers& buf) const {
    if constexpr (M == Metric::INTERSECTION) {
      return intersection_fast(first, second, top_k, buf);
    } else if constexpr (M == Metric::RBO) {
      return rbo_fast(first, second, top_k);
    } else if constexpr (M == Metric::KENDALL_TAU) {
      return kendall_fast<false>(first, second, top_k, buf);
    } else if constexpr (M == Metric::KENDALL_TAU_W) {
      return kendall_fast<true>(first, second, top_k, buf);
    } else if constexpr (M == Metric::SPEARMAN) {
      return spearman_fast(first, second, top_k, buf);
    } else if constexpr (M == Metric::GOODMAN) {
      return goodman_fast(first, second, top_k, buf);
    } else if constexpr (M == Metric::JACCARD) {
      return jaccard_fast(first, second, top_k);
    } else {
      return jaccard_k_fast(first, second, top_k);
    }
  }

  float similarity(std::size_t first, std::size_t second, int top_k,
                   ScratchBuffers& buf) const {
    switch (metric_enum_) {
      case Metric::INTERSECTION:
        return similarity_m<Metric::INTERSECTION>(first, second, top_k, buf);
      case Metric::RBO:
        return similarity_m<Metric::RBO>(first, second, top_k, buf);
      case Metric::KENDALL_TAU:
        return similarity_m<Metric::KENDALL_TAU>(first, second, top_k, buf);
      case Metric::KENDALL_TAU_W:
        return similarity_m<Metric::KENDALL_TAU_W>(first, second, top_k, buf);
      case Metric::SPEARMAN:
        return similarity_m<Metric::SPEARMAN>(first, second, top_k, buf);
      case Metric::GOODMAN:
        return similarity_m<Metric::GOODMAN>(first, second, top_k, buf);
      case Metric::JACCARD:
        return similarity_m<Metric::JACCARD>(first, second, top_k, buf);
      case Metric::JACCARD_K:
        return similarity_m<Metric::JACCARD_K>(first, second, top_k, buf);
    }
    return 0.0f;
  }

  template <Metric M>
  void first_update_impl(int top_k) {
    const std::uint32_t uc_k = static_cast<std::uint32_t>(c_k_);
    const bool sym = can_reuse_symmetry<M>(top_k);
    #pragma omp parallel
    {
      ScratchBuffers buf;
      #pragma omp for schedule(guided)
      for (std::size_t i = 0; i < n_; ++i) {
        std::size_t idx = row_start(i);
        scores_[idx++] = 0.0f;
        const std::uint32_t* inv_i = inv_ranks_.data() + i * n_;
        for (std::size_t j = i + 1; j < n_; ++j, ++idx) {
          const std::uint32_t pos_ij = inv_i[j];
          const std::uint32_t pos_ji = inv_ranks_[j * n_ + i];
          const bool cand_ij = (pos_ij >= 1u && pos_ij <= uc_k);
          const bool cand_ji = (pos_ji >= 1u && pos_ji <= uc_k);

          if (cand_ij && cand_ji && sym) {
            const float sim = similarity_m<M>(i, j, top_k, buf);
            scores_[idx] = sim > 0.0f
                               ? 1.0f / (1.0f + sim)
                               : std::min(static_cast<float>(pos_ij) + 1.0f,
                                          static_cast<float>(pos_ji) + 1.0f);
          } else {
            float prop_ij;
            if (pos_ij == 0u) {
              prop_ij = 0.0f;
            } else if (cand_ij) {
              const float sim = similarity_m<M>(i, j, top_k, buf);
              prop_ij = sim > 0.0f ? 1.0f / (1.0f + sim)
                                   : static_cast<float>(pos_ij) + 1.0f;
            } else {
              prop_ij = static_cast<float>(pos_ij) + 2.0f;
            }

            float prop_ji;
            if (pos_ji == 0u) {
              prop_ji = 0.0f;
            } else if (cand_ji) {
              const float sim = similarity_m<M>(j, i, top_k, buf);
              prop_ji = sim > 0.0f ? 1.0f / (1.0f + sim)
                                   : static_cast<float>(pos_ji) + 1.0f;
            } else {
              prop_ji = static_cast<float>(pos_ji) + 2.0f;
            }
            scores_[idx] = std::min(prop_ij, prop_ji);
          }
        }
      }
    }
  }

  void first_update_trace(int top_k) {
    ScratchBuffers buf;
    std::fill(scores_.begin(), scores_.end(),
              std::numeric_limits<float>::infinity());
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t pos = 0; pos < n_; ++pos) {
        const int id = at(i, pos);
        const bool candidate = pos >= 1 && pos <= static_cast<std::size_t>(c_k_);
        float proposal = 0.0f;
        if (pos != 0 && static_cast<std::size_t>(id) != i) {
          if (candidate) {
            const float sim =
                similarity(i, static_cast<std::size_t>(id), top_k, buf);
            proposal = sim > 0.0f ? 1.0f / (1.0f + sim)
                                  : static_cast<float>(pos) + 1.0f;
          } else {
            proposal = static_cast<float>(pos) + 2.0f;
          }
        }
        const std::size_t j = static_cast<std::size_t>(id);
        if (observer_.updated) observer_.updated(0, top_k, i, j, proposal);
        if (i == j)
          scores_[cell(i, j)] = 0.0f;
        else if (i < j)
          scores_[cell(i, j)] = proposal;
        else
          scores_[cell(i, j)] = std::min(scores_[cell(i, j)], proposal);
      }
    }
    if (observer_.normalized) {
      for (std::size_t i = 0; i < n_; ++i)
        for (std::size_t j = 0; j < n_; ++j)
          observer_.normalized(0, top_k, i, j, scores_[cell(i, j)]);
    }
  }

  void first_update(int top_k) {
    if (observer_.updated || observer_.normalized) {
      first_update_trace(top_k);
      return;
    }
    switch (metric_enum_) {
      case Metric::INTERSECTION:
        first_update_impl<Metric::INTERSECTION>(top_k);
        return;
      case Metric::RBO:
        first_update_impl<Metric::RBO>(top_k);
        return;
      case Metric::KENDALL_TAU:
        first_update_impl<Metric::KENDALL_TAU>(top_k);
        return;
      case Metric::KENDALL_TAU_W:
        first_update_impl<Metric::KENDALL_TAU_W>(top_k);
        return;
      case Metric::SPEARMAN:
        first_update_impl<Metric::SPEARMAN>(top_k);
        return;
      case Metric::GOODMAN:
        first_update_impl<Metric::GOODMAN>(top_k);
        return;
      case Metric::JACCARD:
        first_update_impl<Metric::JACCARD>(top_k);
        return;
      case Metric::JACCARD_K:
        first_update_impl<Metric::JACCARD_K>(top_k);
        return;
    }
  }

  void build_candidate_bits() {
    const std::size_t num_words = (scores_.size() + 31) / 32;
    candidate_bits_.assign(num_words, 0ULL);
    for (std::size_t row = 0; row < n_; ++row) {
      const int* r = ranks_.data() + row * n_;
      for (int pos = 1; pos <= c_k_; ++pos) {
        const std::size_t id = static_cast<std::size_t>(r[pos]);
        if (row == id) continue;
        const std::size_t index = cell(row, id);
        const unsigned shift =
            static_cast<unsigned>((index & 31u) * 2 + (row < id ? 0 : 1));
        candidate_bits_[index >> 5] |= (std::uint64_t{1} << shift);
      }
    }
  }

  template <Metric M>
  float eval_pair_candidate(std::size_t i, std::size_t j, float old,
                            unsigned pair_bits, int top_k, bool sym,
                            ScratchBuffers& buf) const {
    const bool fwd_cand = (pair_bits & 1u) != 0u;
    const bool rev_cand = (pair_bits & 2u) != 0u;
    if (fwd_cand && rev_cand && sym) {
      const float sim = similarity_m<M>(i, j, top_k, buf);
      return sim > 0.0f ? 1.0f / (1.0f + sim) : old + 1.0f;
    }
    float forward = old + 2.0f;
    float reverse = old + 2.0f;
    if (fwd_cand) {
      const float sim = similarity_m<M>(i, j, top_k, buf);
      forward = sim > 0.0f ? 1.0f / (1.0f + sim) : old + 1.0f;
    }
    if (rev_cand) {
      const float sim = similarity_m<M>(j, i, top_k, buf);
      reverse = sim > 0.0f ? 1.0f / (1.0f + sim) : old + 1.0f;
    }
    return std::min(forward, reverse);
  }

  template <Metric M>
  void next_update_impl(int top_k) {
    if (c_k_ == 0) {
      #pragma omp parallel for schedule(guided)
      for (std::size_t i = 0; i < n_; ++i) {
        std::size_t idx = row_start(i);
        scores_[idx++] = 0.0f;
        for (std::size_t j = i + 1; j < n_; ++j, ++idx) {
          scores_[idx] += 2.0f;
        }
      }
      return;
    }

    build_candidate_bits();
    const bool sym = can_reuse_symmetry<M>(top_k);

    #pragma omp parallel
    {
      ScratchBuffers buf;
      #pragma omp for schedule(guided)
      for (std::size_t i = 0; i < n_; ++i) {
        std::size_t idx = row_start(i);
        scores_[idx++] = 0.0f;
        std::size_t j = i + 1;

        const std::size_t lane = idx & 31u;
        if (lane != 0) {
          const std::size_t head_end = std::min(n_, j + (32u - lane));
          const std::uint64_t word = candidate_bits_[idx >> 5];
          for (; j < head_end; ++j, ++idx) {
            const unsigned pair_bits =
                static_cast<unsigned>((word >> ((idx & 31u) * 2u)) & 3u);
            if (pair_bits == 0u) {
              scores_[idx] += 2.0f;
            } else {
              scores_[idx] = eval_pair_candidate<M>(
                  i, j, scores_[idx], pair_bits, top_k, sym, buf);
            }
          }
        }

        while (j + 32u <= n_) {
          const std::uint64_t word = candidate_bits_[idx >> 5];
          if (word == 0ULL) {
            for (std::size_t k = 0; k < 32u; ++k) {
              scores_[idx + k] += 2.0f;
            }
            j += 32u;
            idx += 32u;
          } else {
            for (std::size_t k = 0; k < 32u; ++k, ++j, ++idx) {
              const unsigned pair_bits =
                  static_cast<unsigned>((word >> (k * 2u)) & 3u);
              if (pair_bits == 0u) {
                scores_[idx] += 2.0f;
              } else {
                scores_[idx] = eval_pair_candidate<M>(
                    i, j, scores_[idx], pair_bits, top_k, sym, buf);
              }
            }
          }
        }

        if (j < n_) {
          const std::uint64_t word = candidate_bits_[idx >> 5];
          for (; j < n_; ++j, ++idx) {
            const unsigned pair_bits =
                static_cast<unsigned>((word >> ((idx & 31u) * 2u)) & 3u);
            if (pair_bits == 0u) {
              scores_[idx] += 2.0f;
            } else {
              scores_[idx] = eval_pair_candidate<M>(
                  i, j, scores_[idx], pair_bits, top_k, sym, buf);
            }
          }
        }
      }
    }
  }

  void next_update_trace(int top_k) {
    if (c_k_ != 0) build_candidate_bits();
    ScratchBuffers buf;
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = i; j < n_; ++j) {
        const std::size_t index = cell(i, j);
        const float old = scores_[index];
        float forward = old + 2.0f, reverse = old + 2.0f;
        if (i == j) {
          forward = reverse = 0.0f;
        } else if (c_k_ != 0) {
          const std::uint64_t word = candidate_bits_[index >> 5];
          const unsigned shift = static_cast<unsigned>((index & 31u) * 2u);
          const bool forward_candidate = ((word >> shift) & 1u) != 0u;
          const bool reverse_candidate = ((word >> (shift + 1u)) & 1u) != 0u;
          if (forward_candidate) {
            const float sim = similarity(i, j, top_k, buf);
            forward = sim > 0.0f ? 1.0f / (1.0f + sim) : old + 1.0f;
          }
          if (reverse_candidate) {
            const float sim = similarity(j, i, top_k, buf);
            reverse = sim > 0.0f ? 1.0f / (1.0f + sim) : old + 1.0f;
          }
        }
        if (observer_.updated) {
          observer_.updated(current_iteration_, top_k, i, j, forward);
          if (i != j)
            observer_.updated(current_iteration_, top_k, j, i, reverse);
        }
        const float value = std::min(forward, reverse);
        scores_[index] = value;
        if (observer_.normalized) {
          observer_.normalized(current_iteration_, top_k, i, j, value);
          if (i != j)
            observer_.normalized(current_iteration_, top_k, j, i, value);
        }
      }
    }
  }

  void next_update(int top_k) {
    if (observer_.updated || observer_.normalized) {
      next_update_trace(top_k);
      return;
    }
    switch (metric_enum_) {
      case Metric::INTERSECTION:
        next_update_impl<Metric::INTERSECTION>(top_k);
        return;
      case Metric::RBO:
        next_update_impl<Metric::RBO>(top_k);
        return;
      case Metric::KENDALL_TAU:
        next_update_impl<Metric::KENDALL_TAU>(top_k);
        return;
      case Metric::KENDALL_TAU_W:
        next_update_impl<Metric::KENDALL_TAU_W>(top_k);
        return;
      case Metric::SPEARMAN:
        next_update_impl<Metric::SPEARMAN>(top_k);
        return;
      case Metric::GOODMAN:
        next_update_impl<Metric::GOODMAN>(top_k);
        return;
      case Metric::JACCARD:
        next_update_impl<Metric::JACCARD>(top_k);
        return;
      case Metric::JACCARD_K:
        next_update_impl<Metric::JACCARD_K>(top_k);
        return;
    }
  }

  void notify_pre_sort(int iteration, int top_k) {
    if (observer_.pre_sort_ranks) {
      const RkView view = rank_view();
      observer_.pre_sort_ranks(iteration, top_k, view);
    }
  }

  void sort_rankings(int iteration, int top_k) {
    struct RadixEntry {
      std::uint32_t key;
      int id;
    };
    const bool rebuild_inv = (iteration + 1 < iterations_);

    #pragma omp parallel
    {
      std::vector<RadixEntry> buf_a(n_);
      std::vector<RadixEntry> buf_b(n_);
      std::vector<std::pair<float, int>> fallback_buf;
      std::array<std::array<std::size_t, 256>, 4> counts;
      std::array<std::size_t, 256> offsets;

      #pragma omp for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        const std::size_t base = row * n_;
        for (int pass = 0; pass < 4; ++pass) counts[pass].fill(0);

        bool has_nan = false;
        for (std::size_t pos = 0; pos < n_; ++pos) {
          const int id = ranks_[base + pos];
          const float val = scores_[cell(row, static_cast<std::size_t>(id))];
          std::uint32_t bits = std::bit_cast<std::uint32_t>(val);
          if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            has_nan = true;
            break;
          }
          if (bits == 0x80000000u) bits = 0u;
          const std::uint32_t mask =
              static_cast<std::uint32_t>(-static_cast<std::int32_t>(bits >> 31)) |
              0x80000000u;
          const std::uint32_t key = bits ^ mask;
          buf_a[pos] = RadixEntry{key, id};
          ++counts[0][key & 0xFFu];
          ++counts[1][(key >> 8) & 0xFFu];
          ++counts[2][(key >> 16) & 0xFFu];
          ++counts[3][(key >> 24) & 0xFFu];
        }

        if (has_nan) {
          fallback_buf.clear();
          fallback_buf.reserve(n_);
          for (std::size_t pos = 0; pos < n_; ++pos) {
            const int id = ranks_[base + pos];
            fallback_buf.emplace_back(
                scores_[cell(row, static_cast<std::size_t>(id))], id);
          }
          std::stable_sort(
              fallback_buf.begin(), fallback_buf.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
          for (std::size_t pos = 0; pos < n_; ++pos)
            ranks_[base + pos] = fallback_buf[pos].second;
        } else {
          RadixEntry* src = buf_a.data();
          RadixEntry* dst = buf_b.data();
          for (int pass = 0; pass < 4; ++pass) {
            const auto& c = counts[pass];
            const std::uint8_t first_byte =
                static_cast<std::uint8_t>((src[0].key >> (pass * 8)) & 0xFFu);
            if (c[first_byte] == n_) continue;

            std::size_t sum = 0;
            for (std::size_t b = 0; b < 256; ++b) {
              offsets[b] = sum;
              sum += c[b];
            }
            const int shift = pass * 8;
            for (std::size_t pos = 0; pos < n_; ++pos) {
              const RadixEntry e = src[pos];
              const std::uint8_t byte =
                  static_cast<std::uint8_t>((e.key >> shift) & 0xFFu);
              dst[offsets[byte]++] = e;
            }
            std::swap(src, dst);
          }
          for (std::size_t pos = 0; pos < n_; ++pos)
            ranks_[base + pos] = src[pos].id;
        }

        std::size_t self = 0;
        while (self < n_ && ranks_[base + self] != static_cast<int>(row))
          ++self;
        if (self < n_ && self > 0) std::swap(ranks_[base], ranks_[base + self]);

        if (rebuild_inv) {
          std::uint32_t* inv_row = inv_ranks_.data() + base;
          for (std::size_t pos = 0; pos < n_; ++pos) {
            inv_row[static_cast<std::size_t>(ranks_[base + pos])] =
                static_cast<std::uint32_t>(pos);
          }
        }
      }
    }

    if (observer_.sorted_ranks) {
      const RkView view = rank_view();
      observer_.sorted_ranks(iteration, top_k, view);
    }
    (void)top_k;
  }

  const std::size_t n_;
  const int initial_top_k_, c_k_, iterations_;
  const std::string metric_;
  const Metric metric_enum_;
  std::vector<int> ranks_;
  std::vector<std::uint32_t> inv_ranks_;
  std::vector<float> scores_;
  std::vector<std::uint64_t> candidate_bits_;
  std::vector<double> pow_rbo_;
  std::vector<float> pow_kw_;
  TraceObserver observer_;
  int current_iteration_ = 0;
};

#endif  // RLSIM_CORE_HPP
