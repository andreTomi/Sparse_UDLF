#ifndef RECKNNGRAPH_CORE_HPP
#define RECKNNGRAPH_CORE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "RkView.hpp"

// Sparse, directed implementation of the single-descriptor RECKNNGRAPH.
// Missing matrix cells have the legacy initial value +0.0f.
class ReckNNGraphCore {
 public:
  struct DistanceEntry {
    std::uint32_t row;
    std::uint32_t col;
    float value;
  };

  struct TraceIteration {
    int k;
    double convergence_score;
    double diff;
    std::vector<double> query_scores;
    std::vector<std::uint32_t> ranking;
    std::vector<DistanceEntry> distances;
  };

  static std::size_t check_dimensions(std::size_t n, int width, int k) {
    if (n == 0 || n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        width <= 0 || static_cast<std::size_t>(width) > n || k < 0 || k > width)
      throw std::invalid_argument("RECKNNGRAPH: require 0 <= K <= L <= N");
    if (n > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(width))
      throw std::length_error("RECKNNGRAPH: ranking size exceeds size_t");
    return n * static_cast<std::size_t>(width);
  }

  ReckNNGraphCore(const RkView& input, std::size_t n, int width, int k,
                  double epsilon)
      : n_(n), width_(width), initial_k_(k), epsilon_(epsilon) {
    const std::size_t count = check_dimensions(n, width, k);
    if (input.is_null() || input.size() != count)
      throw std::invalid_argument("RECKNNGRAPH: input ranking size must be N*L");
    ranks_.resize(count);
    std::vector<std::size_t> seen_at(n_, n_);
    for (std::size_t row = 0; row < n_; ++row) {
      for (int pos = 0; pos < width_; ++pos) {
        const std::uint32_t id = input.get_u32(row * width_ + pos);
        if (id >= n_) throw std::invalid_argument("RECKNNGRAPH: ranking ID out of range");
        if (seen_at[id] == row)
          throw std::invalid_argument("RECKNNGRAPH: duplicate ranking IDs make the legacy candidate buffer unsafe");
        seen_at[id] = row;
        if (id == row && pos != 0)
          throw std::invalid_argument("RECKNNGRAPH: self ID after rank 0 makes the legacy candidate buffer unsafe");
        ranks_[row * width_ + pos] = id;
      }
      // Legacy sort seeds self even when absent from the input row.
    }
  }

  void run() {
    double conv_score = 0.0;
    double prev_conv_score = 0.0;
    double diff_conv_score = 0.0;
    int k = initial_k_;
    for (;;) {
      // The reference reads positions [0..knn]. It increments knn to K, so
      // K==L would read one item past a ranking row.
      if (k > width_)
        throw std::runtime_error("RECKNNGRAPH: convergence continued past K=L; next iteration would read beyond the ranking row");

      // initializeDB calls initializeMatrix before this kernel on every pass.
      // No distance values carry between iterations.
      distances_.clear();
      std::vector<double> query_scores;
      double acum_score = 0.0;
      for (std::size_t row = 0; row < n_; ++row) {
        for (int knn = 1; knn < k; ++knn) {
          const double score = evaluate_ranked_list(row, knn);
          query_scores.push_back(score);
          acum_score += score;
        }
      }
      // Keep the original denominator and double precision accumulation.
      acum_score = acum_score / (static_cast<double>(k) * static_cast<double>(n_));
      conv_score = acum_score;

      compute_new_db();
      ++k;
      diff_conv_score = conv_score - prev_conv_score;
      prev_conv_score = conv_score;
      const double diff_before_increment = diff_conv_score;
      sort_rankings();

      TraceIteration snapshot;
      snapshot.k = k - 1;
      snapshot.convergence_score = conv_score;
      snapshot.diff = diff_before_increment;
      snapshot.query_scores = std::move(query_scores);
      snapshot.ranking = ranks_;
      snapshot.distances.reserve(distances_.size());
      for (const auto& item : distances_) {
        snapshot.distances.push_back({item.first.first, item.first.second, item.second});
      }
      trace_.push_back(std::move(snapshot));
      if (!(diff_conv_score > epsilon_)) return;
    }
  }

  const std::vector<std::uint32_t>& result() const noexcept { return ranks_; }
  const std::vector<TraceIteration>& trace() const noexcept { return trace_; }

 private:
  using Cell = std::pair<std::uint32_t, std::uint32_t>;

  std::uint32_t at(std::size_t row, int pos) const {
    return ranks_[row * width_ + static_cast<std::size_t>(pos)];
  }

  float distance(std::uint32_t row, std::uint32_t col) const {
    const auto found = distances_.find({row, col});
    return found == distances_.end() ? 0.0f : found->second;
  }

  void set_distance(std::uint32_t row, std::uint32_t col, float value) {
    const Cell key{row, col};
    if (value == 0.0f && !std::signbit(value)) {
      distances_.erase(key);
    } else {
      distances_[key] = value;
    }
  }

  // Position matrix stores the last occurrence for duplicate IDs.
  int position(std::size_t row, std::uint32_t col) const {
    int found = 0;
    for (int pos = 0; pos < width_; ++pos)
      if (at(row, pos) == col) found = pos + 1;
    return found == 0 ? width_ : found;
  }

  double evaluate_ranked_list(std::size_t row, int knn) {
    const int size = knn + 1;
    std::vector<std::uint32_t> set(static_cast<std::size_t>(size));
    for (int i = 0; i < size; ++i) set[i] = at(row, i);
    double score = 0.0;
    const double max_score = static_cast<double>(size) * static_cast<double>(size);
    for (int i = 0; i < size; ++i) {
      const std::uint32_t image1 = set[i];
      for (int j = 0; j < size; ++j) {
        const std::uint32_t image2 = at(image1, j);
        for (int l = 0; l < size; ++l)
          if (set[l] == image2) score += 1.0;
      }
    }
    score /= max_score;

    const float squared_score = static_cast<float>(std::pow(score, 2));
    for (int i = 0; i < size; ++i) {
      const std::uint32_t from = set[i];
      for (int j = 0; j < size; ++j) {
        const std::uint32_t to = set[j];
        float cur = distance(from, to);
        cur += squared_score;
        set_distance(from, to, cur);
      }
    }
    return score;
  }

  void compute_new_db() {
    // The dense reference writes L for every untouched off-list cell. These
    // cells tie behind the seeded L candidates (whose fallback scores are
    // 0..L-2), so they need not be materialized. Only clique-touched cells
    // can affect the top-L output.
    std::map<Cell, float> updated;
    for (const auto& item : distances_) {
      const std::uint32_t row = item.first.first;
      const std::uint32_t col = item.first.second;
      const int forward = position(row, col);
      const int reverse = position(col, row);
      const float reciprocal_pos = static_cast<float>(std::max(forward, reverse));
      const float pos_distance = reciprocal_pos / static_cast<float>(width_);
      const float new_distance = pos_distance / (1.0f + item.second);
      if (new_distance != 0.0f || std::signbit(new_distance)) updated[item.first] = new_distance;
    }
    // If self is absent, old position 0 is not seeded by the legacy sort.
    // It can still be appended as a candidate, so preserve its directed
    // position-derived distance. Ordinary seeds use their implicit position
    // fallback directly in sort_rankings.
    for (std::size_t row = 0; row < n_; ++row) {
      const auto r = static_cast<std::uint32_t>(row);
      const std::uint32_t col = at(row, 0);
      if (col == r || updated.find({r, col}) != updated.end()) continue;
      const int forward = position(row, col);
      // computeNewDB uses the directed position directly when currentDist
      // is zero. The reciprocal/max formula is only used for nonzero cells.
      const float new_distance = forward < width_
          ? static_cast<float>(forward) : static_cast<float>(width_);
      if (new_distance != 0.0f || std::signbit(new_distance))
        updated[{r, col}] = new_distance;
    }
    for (std::size_t row = 0; row < n_; ++row)
      updated.erase({static_cast<std::uint32_t>(row), static_cast<std::uint32_t>(row)});
    distances_.swap(updated);
  }

  void sort_rankings() {
    struct Candidate { std::uint32_t id; float score; };
    std::vector<std::size_t> processed_at(n_, n_);
    for (std::size_t row = 0; row < n_; ++row) {
      std::vector<Candidate> candidates;
      candidates.reserve(static_cast<std::size_t>(width_) + 8);
      candidates.push_back({static_cast<std::uint32_t>(row), 0.0f});
      processed_at[row] = row;
      for (int pos = 1; pos < width_; ++pos) {
        const std::uint32_t id = at(row, pos);
        float value = distance(static_cast<std::uint32_t>(row), id);
        if (value == 0.0f) value = static_cast<float>(pos + 1);
        candidates.push_back({id, value});
        processed_at[id] = row;
      }
      // Ordered sparse cells retain the legacy ascending-ID candidate order.
      const auto begin = distances_.lower_bound({static_cast<std::uint32_t>(row), 0});
      for (auto it = begin; it != distances_.end() && it->first.first == row; ++it) {
        const std::uint32_t id = it->first.second;
        if (processed_at[id] != row && it->second != 0.0f) {
          candidates.push_back({id, it->second});
          processed_at[id] = row;
        }
      }
      for (std::size_t pos = 1; pos < candidates.size(); ++pos) {
        const Candidate key = candidates[pos];
        std::size_t dest = pos;
        while (dest > 0 && candidates[dest - 1].score > key.score) {
          candidates[dest] = candidates[dest - 1];
          --dest;
        }
        candidates[dest] = key;
      }
      std::size_t self = 0;
      while (self < candidates.size() && candidates[self].id != row) ++self;
      if (self < candidates.size() && self > 0) std::swap(candidates[0], candidates[self]);
      for (int pos = 0; pos < width_; ++pos)
        ranks_[row * width_ + pos] = candidates[static_cast<std::size_t>(pos)].id;
    }
  }

  const std::size_t n_;
  const int width_;
  const int initial_k_;
  const double epsilon_;
  std::vector<std::uint32_t> ranks_;
  std::map<Cell, float> distances_;
  std::vector<TraceIteration> trace_;
};

#endif  // RECKNNGRAPH_CORE_HPP
