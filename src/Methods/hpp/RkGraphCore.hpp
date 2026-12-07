#ifndef RKGRAPH_CORE_HPP
#define RKGRAPH_CORE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "RankMetrics.hpp"
#include "RkView.hpp"

class RkGraphCore {
 public:
  static std::size_t check_dimensions(std::size_t n, int width, int k, int iterations) {
    if (width <= 0 || static_cast<std::size_t>(width) > n ||
        n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        k < 0 || k >= width || iterations < 0)
      throw std::invalid_argument("RKGRAPH: require 0 <= K < L <= N and T >= 0");
    if (n > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(width))
      throw std::length_error("RKGRAPH: ranking size exceeds size_t");
    return n * width;
  }

  RkGraphCore(const RkView& input, std::size_t n, int width, int k,
              int iterations, double persistence)
      : n_(n), width_(width), k_(k), iterations_(iterations), persistence_(persistence) {
    const auto count = check_dimensions(n, width, k, iterations);
    if (input.is_null() || input.size() != count)
      throw std::invalid_argument("RKGRAPH: input ranking size must be N*L");

    ranks_.resize(count);
    positions_.resize(count);
    for (std::size_t row = 0; row < n_; ++row) {
      const std::size_t base = row * width_;
      bool has_query = false;
      for (int pos = 0; pos < width_; ++pos) {
        const uint32_t id = input.get_u32(base + pos);
        if (id >= n_) throw std::invalid_argument("RKGRAPH: ranking ID out of range");
        ranks_[base + pos] = id;
        positions_[base + pos] = {id, static_cast<uint32_t>(pos + 1)};
        has_query |= id == row;
      }
      if (!has_query) throw std::invalid_argument("RKGRAPH: ranking is missing its query ID");
      const auto begin = positions_.begin() + base;
      std::sort(begin, begin + width_, [](const Position& a, const Position& b) {
        return a.id < b.id || (a.id == b.id && a.rank < b.rank);
      });
    }
  }

  void run() {
    sort_rankings([this](std::size_t row, uint32_t id) { return mutual_distance(row, id); });
    if (iterations_ == 0) return;
    std::vector<double> adjacency(ranks_.size());
    for (int iteration = 0; iteration < iterations_; ++iteration) {
      build_adjacency(adjacency);
      sort_rankings([this, &adjacency](std::size_t row, uint32_t id) {
        return graph_distance(adjacency[cell(row, id)]);
      });
    }
  }

  const std::vector<uint32_t>& result() const noexcept { return ranks_; }

 private:
  struct Position {
    uint32_t id;
    uint32_t rank;
  };

  struct ScoredId {
    uint32_t id;
    float distance;
  };

  // Candidate IDs never change across iterations. A repeated ID resolves to
  // its first original position and shares one adjacency accumulator.
  std::size_t cell(std::size_t row, uint32_t id) const {
    const auto begin = positions_.begin() + row * width_;
    const auto end = begin + width_;
    const auto found = std::lower_bound(begin, end, id,
        [](const Position& value, uint32_t target) { return value.id < target; });
    if (found == end || found->id != id) return positions_.size();
    return static_cast<std::size_t>(found - positions_.begin());
  }

  float mutual_distance(std::size_t row, uint32_t id) const {
    const std::size_t forward = cell(row, id);
    if (forward == positions_.size()) return static_cast<float>(2ULL * width_);
    const std::size_t reverse = cell(id, static_cast<uint32_t>(row));
    const uint64_t back = reverse == positions_.size() ? uint64_t{1} + width_
                                                       : positions_[reverse].rank;
    return static_cast<float>(positions_[forward].rank + back);
  }

  static float graph_distance(double adjacency) {
    return static_cast<float>(1.0 / (1.0 + adjacency));
  }

  void query_scores(const RkView& view, std::size_t query, std::vector<double>& scores) const {
    if (k_ == 0) {
      scores[0] = (1.0 - persistence_) * 0.0;
      return;
    }
    const std::size_t base = query * width_;
    for (int pos = 0; pos <= k_; ++pos) {
      const std::size_t neighbor = ranks_[base + pos];
      scores[pos] = RankMetrics::rbo(view, base, view, neighbor * width_, k_, persistence_);
    }
  }

  void build_adjacency(std::vector<double>& adjacency) {
    std::fill(adjacency.begin(), adjacency.end(), 0.0);
    std::vector<double> scores(static_cast<std::size_t>(k_) + 1);
    const RkView view(ranks_);
    const auto add = [&](std::size_t from, uint32_t to, double weight) {
      const auto index = cell(from, to);
      if (index != positions_.size()) adjacency[index] += weight;
    };
    // The query is first in its own list after sorting, so its own clique
    // supplies all RBO pairs the legacy increments read. RBO is symmetric.
    // Keep the query order, the strict/inclusive loop bounds, and both
    // additions to the diagonal in the first loop.
    for (std::size_t query = 0; query < n_; ++query) {
      const std::size_t base = query * width_;
      query_scores(view, query, scores);
      for (int i = 0; i < k_; ++i) {
        const uint32_t neighbor = ranks_[base + i];
        const double weight = (scores[i] * scores[i]) * 2.0;
        add(query, neighbor, weight);
        add(neighbor, static_cast<uint32_t>(query), weight);
      }
      for (int i = 0; i <= k_; ++i) {
        for (int j = 0; j <= k_; ++j) {
          const double weight = (scores[i] * scores[j]) * 2.0;
          add(ranks_[base + i], ranks_[base + j], weight);
        }
      }
    }
  }

  template <typename Distance>
  void sort_rankings(Distance distance) {
    std::vector<ScoredId> row_scores(width_);
    const auto less = [](const ScoredId& a, const ScoredId& b) { return a.distance < b.distance; };
    for (std::size_t row = 0; row < n_; ++row) {
      const std::size_t base = row * width_;
      bool has_nan = false;
      for (int pos = 0; pos < width_; ++pos) {
        const uint32_t id = ranks_[base + pos];
        const float score = distance(row, id);
        row_scores[pos] = {id, score};
        has_nan |= std::isnan(score);
      }
      if (has_nan) {
        // With NaN, floating-point < is unsuitable for std::stable_sort.
        // An insertion pass preserves the reference's unordered comparisons.
        for (int pos = 1; pos < width_; ++pos) {
          const auto current = row_scores[pos];
          int dest = pos;
          while (dest > 0 && less(current, row_scores[dest - 1])) {
            row_scores[dest] = row_scores[dest - 1];
            --dest;
          }
          row_scores[dest] = current;
        }
      } else {
        std::stable_sort(row_scores.begin(), row_scores.end(), less);
      }
      const auto self = std::find_if(row_scores.begin(), row_scores.end(),
                                     [row](const ScoredId& item) { return item.id == row; });
      std::iter_swap(row_scores.begin(), self);
      for (int pos = 0; pos < width_; ++pos) ranks_[base + pos] = row_scores[pos].id;
    }
  }

  const std::size_t n_;
  const int width_, k_, iterations_;
  const double persistence_;
  std::vector<uint32_t> ranks_;
  std::vector<Position> positions_;
};

#endif  // RKGRAPH_CORE_HPP
