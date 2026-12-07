#ifndef CORRELATION_GRAPH_CORE_HPP
#define CORRELATION_GRAPH_CORE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "RankMetrics.hpp"
#include "RkView.hpp"

// Single-descriptor CORGRAPH core for numeric RK input. The ranking-derived
// descriptor matrix has implicit value L and listed values equal to rank.
class CorrelationGraphCore {
 public:
  struct TraceThreshold {
    double threshold = 0.0;
    std::vector<std::vector<std::pair<uint32_t, float>>> edges;
    std::map<uint64_t, float> graph_increments;
    std::vector<std::vector<uint32_t>> components;
    std::map<uint64_t, float> cumulative_increments;
  };

  CorrelationGraphCore(const RkView& input, std::size_t n, int width, int k,
                       double threshold_start, double threshold_end,
                       double threshold_increment, std::string correlation,
                       bool capture_trace = false)
      : n_(n), width_(width), k_(k), threshold_start_(threshold_start),
        threshold_end_(threshold_end), threshold_increment_(threshold_increment),
        correlation_(std::move(correlation)), capture_trace_(capture_trace) {
    if (n_ == 0 || n_ > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        width_ <= 0 || static_cast<std::size_t>(width_) > n_ || k_ < 0 || k_ > width_)
      throw std::invalid_argument("CORGRAPH: require 0 <= K <= L <= N and N > 0");
    if (!std::isfinite(threshold_start_) || !std::isfinite(threshold_end_) ||
        !std::isfinite(threshold_increment_) || !(threshold_start_ >= 0.0) ||
        !(threshold_end_ > 0.0) || !(threshold_increment_ > 0.0))
      throw std::invalid_argument("CORGRAPH: thresholds require finite start >= 0, end > 0, increment > 0");
    if (correlation_ != "RBO" && correlation_ != "PEARSON")
      throw std::invalid_argument("CORGRAPH: correlation must be RBO or PEARSON");
    if (n_ > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(width_))
      throw std::length_error("CORGRAPH: ranking size exceeds size_t");
    const std::size_t count = n_ * static_cast<std::size_t>(width_);
    if (input.is_null() || input.size() != count)
      throw std::invalid_argument("CORGRAPH: input ranking size must be N*L");
    ranks_.resize(count);
    descriptor_rows_.resize(n_);
    for (std::size_t p = 0; p < count; ++p) {
      const uint32_t id = input.get_u32(p);
      if (id >= n_) throw std::invalid_argument("CORGRAPH: ranking ID out of range");
      ranks_[p] = id;
      const std::size_t row = p / static_cast<std::size_t>(width_);
      const int pos = static_cast<int>(p % static_cast<std::size_t>(width_));
      auto inserted = descriptor_rows_[row].emplace(id, static_cast<float>(width_));
      float& value = inserted.first->second;
      value += pos - width_;
    }
  }

  void run() {
    correlations_.assign(n_ * static_cast<std::size_t>(width_), 0.0f);
    const RkView view(ranks_);
    for (std::size_t row = 0; row < n_; ++row) {
      for (int pos = 0; pos < width_; ++pos) {
        const uint32_t neighbor = ranks_[row * width_ + pos];
        correlations_[row * width_ + pos] = correlation_ == "RBO"
            ? RankMetrics::rbo(view, row * width_, view,
                               static_cast<std::size_t>(neighbor) * width_, k_, 0.95f)
            : pearson(row, neighbor);
      }
    }

    // Float-valued sparse matrix; keep legacy float narrowing after every +=.
    increments_.clear();
    trace_.clear();
    double threshold = threshold_start_;
    while (threshold < threshold_end_) {
      graph_.assign(n_, {});
      for (std::size_t row = 0; row < n_; ++row) {
        graph_[row].push_back(Edge{static_cast<uint32_t>(row), correlations_[row * width_]});
        for (int pos = 1; pos < width_; ++pos) {
          const float value = correlations_[row * width_ + pos];
          if (value >= threshold)
            graph_[row].push_back(Edge{ranks_[row * width_ + pos], value});
        }
      }
      TraceThreshold* snapshot = nullptr;
      if (capture_trace_) {
        trace_.emplace_back();
        snapshot = &trace_.back();
        snapshot->threshold = threshold;
        snapshot->edges.resize(n_);
        for (std::size_t row = 0; row < n_; ++row)
          for (const Edge edge : graph_[row]) snapshot->edges[row].push_back({edge.to, edge.weight});
      }
      for (std::size_t row = 0; row < n_; ++row) {
        for (const Edge edge1 : graph_[row]) {
          const uint32_t first = edge1.to;
          increment(row, first, threshold);
          for (const Edge edge2 : graph_[row]) increment(first, edge2.to, threshold);
        }
      }
      if (snapshot) snapshot->graph_increments = increments_;
      build_scc();
      if (snapshot) snapshot->components = components_;
      for (const auto& component : components_)
        for (uint32_t first : component)
          for (uint32_t second : component) increment(first, second, threshold);
      if (snapshot) snapshot->cumulative_increments = increments_;
      const double next_threshold = threshold + threshold_increment_;
      if (next_threshold == threshold)
        throw std::runtime_error("CORGRAPH: threshold increment no longer advances in double precision");
      threshold = next_threshold;
    }
    normalize_and_sort();
  }

  const std::vector<uint32_t>& result() const noexcept { return ranks_; }
  const std::vector<float>& correlations() const noexcept { return correlations_; }
  const std::vector<TraceThreshold>& trace() const noexcept { return trace_; }
  const std::vector<float>& final_distances() const noexcept { return final_distances_; }

 private:
  struct Edge { uint32_t to; float weight; };

  float descriptor_distance(std::size_t row, uint32_t id) const {
    // Udl::genDistMatrixFromRks starts each cell at L then adds j-L for every
    // occurrence. This form also preserves legacy duplicate-ID accumulation.
    const auto found = descriptor_rows_[row].find(id);
    return found == descriptor_rows_[row].end() ? static_cast<float>(width_) : found->second;
  }

  float pearson(std::size_t first, uint32_t second) const {
    std::set<uint32_t> ids;
    for (int pos = 0; pos < k_; ++pos) {
      ids.insert(ranks_[first * width_ + pos]);
      ids.insert(ranks_[static_cast<std::size_t>(second) * width_ + pos]);
    }
    double avg1 = 0.0, avg2 = 0.0;
    for (uint32_t id : ids) {
      avg1 += descriptor_distance(first, id);
      avg2 += descriptor_distance(second, id);
    }
    avg1 /= static_cast<double>(ids.size());
    avg2 /= static_cast<double>(ids.size());
    double numerator = 0.0, variance1 = 0.0, variance2 = 0.0;
    for (uint32_t id : ids) {
      const double d1 = descriptor_distance(first, id) - avg1;
      const double d2 = descriptor_distance(second, id) - avg2;
      numerator += d1 * d2;
      variance1 += std::pow(d1, 2);
      variance2 += std::pow(d2, 2);
    }
    const double correlation = numerator / (std::sqrt(variance1) * std::sqrt(variance2));
    return static_cast<float>((correlation + 1.0) / 2.0);
  }

  void increment(std::size_t row, uint32_t col, double amount) {
    const uint64_t key = static_cast<uint64_t>(row) * n_ + col;
    float& cell = increments_[key];
    cell = static_cast<float>(static_cast<double>(cell) + amount);
  }

  void build_scc() {
    indexes_.assign(n_, -1);
    lowlink_.assign(n_, 0);
    on_stack_.assign(n_, false);
    stack_.clear();
    components_.clear();
    next_index_ = 0;
    struct Frame { uint32_t node; std::size_t next_edge; };
    std::vector<Frame> dfs;
    for (std::size_t root = 0; root < n_; ++root) {
      if (indexes_[root] != -1) continue;
      indexes_[root] = lowlink_[root] = next_index_++;
      stack_.push_back(static_cast<uint32_t>(root));
      on_stack_[root] = true;
      dfs.push_back({static_cast<uint32_t>(root), 0});
      while (!dfs.empty()) {
        Frame& frame = dfs.back();
        const uint32_t node = frame.node;
        if (frame.next_edge < graph_[node].size()) {
          const uint32_t successor = graph_[node][frame.next_edge++].to;
          if (indexes_[successor] == -1) {
            indexes_[successor] = lowlink_[successor] = next_index_++;
            stack_.push_back(successor);
            on_stack_[successor] = true;
            dfs.push_back({successor, 0});
          } else if (on_stack_[successor]) {
            // The legacy recursive Tarjan implementation uses lowlink[w],
            // rather than indexes[w], for an active back-edge.
            lowlink_[node] = std::min(lowlink_[node], lowlink_[successor]);
          }
          continue;
        }
        if (lowlink_[node] == indexes_[node]) {
          std::vector<uint32_t> component;
          uint32_t popped;
          do {
            popped = stack_.back();
            stack_.pop_back();
            on_stack_[popped] = false;
            component.push_back(popped);
          } while (popped != node);
          components_.push_back(std::move(component));
        }
        dfs.pop_back();
        if (!dfs.empty()) {
          const uint32_t parent = dfs.back().node;
          lowlink_[parent] = std::min(lowlink_[parent], lowlink_[node]);
        }
      }
    }
  }

  void normalize_and_sort() {
    std::vector<double> column_sums(n_, 0.0);
    // The dense reference visits rows in ascending order for each column.
    for (std::size_t col = 0; col < n_; ++col)
      for (std::size_t row = 0; row < n_; ++row) {
        const auto found = increments_.find(static_cast<uint64_t>(row) * n_ + col);
        if (found != increments_.end()) column_sums[col] += found->second;
      }
    std::vector<float> distances(n_);
    std::vector<uint32_t> ids(n_);
    if (capture_trace_) final_distances_.resize(n_ * n_);
    for (std::size_t row = 0; row < n_; ++row) {
      for (std::size_t col = 0; col < n_; ++col) {
        const auto found = increments_.find(static_cast<uint64_t>(row) * n_ + col);
        const float value = found == increments_.end() ? 0.0f : found->second;
        const float normalized = static_cast<float>(static_cast<double>(value) / column_sums[col]);
        distances[col] = static_cast<float>(1.0f / (1.0f + normalized));
        if (capture_trace_) final_distances_[row * n_ + col] = distances[col];
        ids[col] = static_cast<uint32_t>(col);
      }
      heapsort(distances, ids, static_cast<int>(n_));
      for (int pos = 0; pos < width_; ++pos) ranks_[row * width_ + pos] = ids[pos];
    }
  }

  static void exchange(std::vector<float>& values, std::vector<uint32_t>& ids,
                       int first, int second) {
    const float value = values[first]; values[first] = values[second]; values[second] = value;
    const uint32_t id = ids[first]; ids[first] = ids[second]; ids[second] = id;
  }
  static void downheap(std::vector<float>& values, std::vector<uint32_t>& ids,
                       int count, int root) {
    int child = 2 * root + 1;
    while (child < count) {
      if (child + 1 < count && values[child + 1] > values[child]) ++child;
      if (values[root] >= values[child]) return;
      exchange(values, ids, root, child);
      root = child;
      child = 2 * root + 1;
    }
  }
  static void heapsort(std::vector<float>& values, std::vector<uint32_t>& ids, int count) {
    for (int root = count / 2 - 1; root >= 0; --root) downheap(values, ids, count, root);
    while (count > 1) {
      --count;
      exchange(values, ids, 0, count);
      downheap(values, ids, count, 0);
    }
  }

  std::size_t n_;
  int width_;
  int k_;
  double threshold_start_, threshold_end_, threshold_increment_;
  std::string correlation_;
  bool capture_trace_;
  std::vector<uint32_t> ranks_;
  std::vector<std::unordered_map<uint32_t, float>> descriptor_rows_;
  std::vector<float> correlations_;
  std::map<uint64_t, float> increments_;
  std::vector<std::vector<Edge>> graph_;
  std::vector<int> indexes_, lowlink_;
  std::vector<bool> on_stack_;
  std::vector<uint32_t> stack_;
  std::vector<std::vector<uint32_t>> components_;
  std::vector<TraceThreshold> trace_;
  std::vector<float> final_distances_;
  int next_index_ = 0;
};

#endif  // CORRELATION_GRAPH_CORE_HPP
