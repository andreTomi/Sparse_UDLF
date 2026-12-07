#ifndef RLSIM_CORE_HPP
#define RLSIM_CORE_HPP

#include <algorithm>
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
      : n_(n), initial_top_k_(top_k), c_k_(c_k), iterations_(iterations),
        metric_(std::move(metric)) {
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
    if (!is_metric(metric_))
      throw std::invalid_argument("RLSIM: unsupported metric " + metric_);

    ranks_.resize(count);
    std::vector<std::uint8_t> seen(n_);
    for (std::size_t row = 0; row < n_; ++row) {
      std::fill(seen.begin(), seen.end(), std::uint8_t{0});
      for (std::size_t pos = 0; pos < n_; ++pos) {
        const std::uint32_t id = input.get_u32(row * n_ + pos);
        if (id >= n_ || seen[id])
          throw std::invalid_argument("RLSIM: each input row must be a permutation of [0,N)");
        seen[id] = 1;
        ranks_[row * n_ + pos] = static_cast<int>(id);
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
    return i * n_ - i * (i - 1) / 2 + (j - i);
  }

  int at(std::size_t row, std::size_t pos) const noexcept {
    return ranks_[row * n_ + pos];
  }

  RkView rank_view() noexcept { return RkView(ranks_); }

  static bool is_metric(const std::string& metric) {
    return metric == "INTERSECTION" || metric == "RBO" ||
           metric == "KENDALL_TAU" || metric == "KENDALL_TAU_W" ||
           metric == "SPEARMAN" || metric == "GOODMAN" ||
           metric == "JACCARD" || metric == "JACCARD_K";
  }

  float similarity(int first, int second, int top_k) const {
    if (metric_ == "INTERSECTION") return intersection(first, second, top_k);
    if (metric_ == "RBO")
      return RankMetrics::rbo<float>(rank_view_const(),
          static_cast<std::size_t>(first) * n_, rank_view_const(),
          static_cast<std::size_t>(second) * n_, top_k, 0.9f);
    if (metric_ == "KENDALL_TAU") return kendall(first, second, top_k, false);
    if (metric_ == "KENDALL_TAU_W") return kendall(first, second, top_k, true);
    if (metric_ == "SPEARMAN") return spearman(first, second, top_k);
    if (metric_ == "GOODMAN") return goodman(first, second, top_k);
    if (metric_ == "JACCARD") return jaccard(first, second, top_k);
    return jaccard_k(first, second, top_k);
  }

  RkView rank_view_const() const noexcept {
    return RkView(const_cast<int*>(ranks_.data()), ranks_.size());
  }

  float intersection(int first, int second, int top_k) const {
    if (first == second) return 1.0f;
    std::vector<int> set1(static_cast<std::size_t>(top_k));
    std::vector<int> set2(static_cast<std::size_t>(top_k));
    std::vector<int> a(static_cast<std::size_t>(top_k));
    std::vector<int> b(static_cast<std::size_t>(top_k));
    set1[0] = first;
    set2[0] = second;
    int size = 1, accumulated = 0, current = 0;
    for (int i = 1; i < top_k; ++i) a[i] = at(first, i);
    for (int i = 1; i < top_k; ++i) b[i] = at(second, i);
    for (int i = 1; i < top_k; ++i) {
      const int x = a[i], y = b[i];
      if (x == y) {
        ++current;
      } else {
        set1[size] = x;
        set2[size] = y;
        ++size;
        for (int j = 0; j < size; ++j) if (set1[j] == y) { ++current; break; }
        for (int j = 0; j < size; ++j) if (set2[j] == x) { ++current; break; }
      }
      accumulated += current;
    }
    return static_cast<float>(accumulated) /
           (static_cast<float>(static_cast<std::int64_t>(top_k) *
                               (static_cast<std::int64_t>(top_k) + 1)) / 2.0f);
  }

  std::vector<int> union_prefix(int first, int second, int top_k) const {
    std::vector<int> ids;
    ids.reserve(static_cast<std::size_t>(top_k) * 2);
    for (int i = 0; i < top_k; ++i) ids.push_back(at(first, i));
    for (int i = 0; i < top_k; ++i) {
      const int id = at(second, i);
      if (std::find(ids.begin(), ids.end(), id) == ids.end()) ids.push_back(id);
    }
    return ids;
  }

  void prefix_positions(int first, int second, int top_k,
                        const std::vector<int>& ids,
                        std::vector<int>& p1, std::vector<int>& p2) const {
    p1.resize(ids.size()); p2.resize(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
      int j = 0;
      while (at(first, static_cast<std::size_t>(j)) != ids[i]) ++j;
      p1[i] = j;
      j = 0;
      while (at(second, static_cast<std::size_t>(j)) != ids[i]) ++j;
      p2[i] = j;
    }
    (void)top_k;
  }

  float kendall(int first, int second, int top_k, bool weighted) const {
    const std::vector<int> ids = union_prefix(first, second, top_k);
    const std::size_t max_size = static_cast<std::size_t>(top_k) * 2;
    if (ids.size() == max_size) return 0.0f;
    std::vector<int> p1, p2;
    prefix_positions(first, second, top_k, ids, p1, p2);
    float tau = 0.0f;
    const float persistence = 0.8f;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      for (std::size_t j = i + 1; j < ids.size(); ++j) {
        if ((p1[i] >= p1[j]) != (p2[i] >= p2[j])) {
          if (!weighted) {
            tau += 1.0f;
          } else {
            const float min_pos = static_cast<float>(
                std::min(std::min(p1[i], p1[j]), std::min(p2[i], p2[j])));
            const float diff1 = static_cast<float>(std::abs(p1[i] - p1[j]));
            const float diff2 = static_cast<float>(std::abs(p2[i] - p2[j]));
            const float mult = std::min(2.0f, (diff1 + diff2) / static_cast<float>(top_k));
            tau += std::pow(persistence, min_pos) * mult;
          }
        }
      }
    }
    if (weighted)
      tau = tau / static_cast<float>(2LL * top_k * (top_k - 1LL));
    else
      tau = tau / static_cast<float>(static_cast<std::int64_t>(top_k) *
                                    (top_k - 1LL));
    return 1.0f / (1.0f + tau);
  }

  float spearman(int first, int second, int top_k) const {
    const std::vector<int> ids = union_prefix(first, second, top_k);
    if (ids.size() == static_cast<std::size_t>(top_k) * 2) return 0.0f;
    std::vector<int> p1, p2;
    prefix_positions(first, second, top_k, ids, p1, p2);
    float value = 0.0f;
    for (std::size_t i = 0; i < ids.size(); ++i)
      value += static_cast<float>(std::abs(p1[i] - p2[i]));
    value = value / static_cast<float>(
        2LL * top_k * static_cast<std::int64_t>(n_));
    return 1.0f / (1.0f + value);
  }

  float goodman(int first, int second, int top_k) const {
    const std::vector<int> ids = union_prefix(first, second, top_k);
    if (ids.size() == static_cast<std::size_t>(top_k) * 2) return 0.0f;
    std::vector<int> p1, p2;
    prefix_positions(first, second, top_k, ids, p1, p2);
    int concordant = 0, discordant = 0;
    for (std::size_t i = 0; i < ids.size(); ++i)
      for (std::size_t j = i + 1; j < ids.size(); ++j)
        if ((p1[i] >= p1[j]) != (p2[i] >= p2[j])) ++discordant;
        else ++concordant;
    float value = static_cast<float>(concordant - discordant) /
                  static_cast<float>(concordant + discordant);
    value = (value + 1.0f) / 2.0f;
    return value;
  }

  float jaccard(int first, int second, int top_k) const {
    float intersection_size = 0.0f;
    for (int i = 0; i < top_k; ++i)
      for (int j = 0; j < top_k; ++j)
        if (at(first, i) == at(second, j)) { intersection_size += 1.0f; break; }
    const float twice_top_k = static_cast<float>(2LL * top_k);
    const float union_size = twice_top_k - intersection_size;
    if (union_size == twice_top_k) return 0.0f;
    return intersection_size / union_size;
  }

  float jaccard_k(int first, int second, int top_k) const {
    float result = 0.0f;
    for (int k = 1; k <= top_k; ++k) {
      float intersection_size = 0.0f;
      for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j)
          if (at(first, i) == at(second, j)) { intersection_size += 1.0f; break; }
      const float union_size = static_cast<float>(2LL * k) - intersection_size;
      result += intersection_size / union_size;
    }
    return result / top_k;
  }

  float directed_value(std::size_t row, int id, float old, bool candidate,
                       int top_k) const {
    if (candidate) {
      const float sim = similarity(static_cast<int>(row), id, top_k);
      return sim > 0.0f ? 1.0f / (1.0f + sim) : old + 1.0f;
    }
    return old + 2.0f;
  }

  void first_update(int top_k) {
    const bool trace = static_cast<bool>(observer_.updated) ||
                       static_cast<bool>(observer_.normalized);
    // First-pass old values are directed rank positions, not yet symmetric.
    std::fill(scores_.begin(), scores_.end(), std::numeric_limits<float>::infinity());
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t pos = 0; pos < n_; ++pos) {
        const int id = at(i, pos);
        const bool candidate = pos >= 1 && pos <= static_cast<std::size_t>(c_k_);
        const float proposal = (pos == 0 || static_cast<std::size_t>(id) == i) ? 0.0f :
            directed_value(i, id, static_cast<float>(pos), candidate, top_k);
        const std::size_t j = static_cast<std::size_t>(id);
        if (trace && observer_.updated)
          observer_.updated(0, top_k, i, j, proposal);
        if (i == j) scores_[cell(i, j)] = 0.0f;
        else if (i < j) scores_[cell(i, j)] = proposal;
        else scores_[cell(i, j)] = std::min(scores_[cell(i, j)], proposal);
      }
    }
    if (trace && observer_.normalized) {
      for (std::size_t i = 0; i < n_; ++i)
        for (std::size_t j = 0; j < n_; ++j)
          observer_.normalized(0, top_k, i, j, scores_[cell(i, j)]);
    }
  }

  void next_update(int top_k) {
    // Two direction bits per unordered pair identify candidate overrides.
    // This costs about N*N/8 bytes, instead of hash nodes for N*cK entries.
    std::vector<std::uint8_t> candidate_bits;
    if (c_k_ != 0) {
      candidate_bits.assign((scores_.size() + 3) / 4, 0);
      for (std::size_t row = 0; row < n_; ++row) {
        for (int pos = 1; pos <= c_k_; ++pos) {
          const std::size_t id = static_cast<std::size_t>(at(row, static_cast<std::size_t>(pos)));
          if (row == id) continue;
          const std::size_t index = cell(row, id);
          const unsigned shift = static_cast<unsigned>((index % 4) * 2 + (row < id ? 0 : 1));
          candidate_bits[index / 4] |= static_cast<std::uint8_t>(1u << shift);
        }
      }
    }
    for (std::size_t i = 0; i < n_; ++i) {
      for (std::size_t j = i; j < n_; ++j) {
        const float old = scores_[cell(i, j)];
        float forward = old + 2.0f, reverse = old + 2.0f;
        if (i == j) {
          forward = reverse = 0.0f;
        } else {
          if (c_k_ != 0) {
            const std::size_t index = cell(i, j);
            const std::uint8_t bits = candidate_bits[index / 4];
            const bool forward_candidate = ((bits >> ((index % 4) * 2)) & 1u) != 0;
            const bool reverse_candidate = ((bits >> ((index % 4) * 2 + 1)) & 1u) != 0;
            if (forward_candidate)
              forward = directed_value(i, static_cast<int>(j), old, true, top_k);
            if (reverse_candidate)
              reverse = directed_value(j, static_cast<int>(i), old, true, top_k);
          }
        }
        if (observer_.updated) {
          observer_.updated(current_iteration_, top_k, i, j, forward);
          if (i != j) observer_.updated(current_iteration_, top_k, j, i, reverse);
        }
        const float value = std::min(forward, reverse);
        scores_[cell(i, j)] = value;
        if (observer_.normalized) {
          observer_.normalized(current_iteration_, top_k, i, j, value);
          if (i != j) observer_.normalized(current_iteration_, top_k, j, i, value);
        }
      }
    }
  }

  void notify_pre_sort(int iteration, int top_k) {
    if (observer_.pre_sort_ranks) {
      const RkView view = rank_view();
      observer_.pre_sort_ranks(iteration, top_k, view);
    }
  }

  void sort_rankings(int iteration, int top_k) {
    for (std::size_t row = 0; row < n_; ++row) {
      const std::size_t base = row * n_;
      std::vector<std::pair<float, int>> ordered;
      ordered.reserve(n_);
      for (std::size_t pos = 0; pos < n_; ++pos) {
        const int id = ranks_[base + pos];
        ordered.emplace_back(scores_[cell(row, static_cast<std::size_t>(id))], id);
      }
      std::stable_sort(ordered.begin(), ordered.end(),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
      for (std::size_t pos = 0; pos < n_; ++pos)
        ranks_[base + pos] = ordered[pos].second;
      std::size_t self = 0;
      while (self < n_ && ranks_[base + self] != static_cast<int>(row)) ++self;
      if (self < n_ && self > 0) std::swap(ranks_[base], ranks_[base + self]);
    }
    if (observer_.sorted_ranks) {
      const RkView view = rank_view();
      observer_.sorted_ranks(iteration, top_k, view);
    }
    (void)iteration;
    (void)top_k;
  }

  const std::size_t n_;
  const int initial_top_k_, c_k_, iterations_;
  const std::string metric_;
  std::vector<int> ranks_;
  std::vector<float> scores_;
  TraceObserver observer_;
  int current_iteration_ = 0;
};

#endif  // RLSIM_CORE_HPP
