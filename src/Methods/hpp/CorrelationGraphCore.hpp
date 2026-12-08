#ifndef CORRELATION_GRAPH_CORE_HPP
#define CORRELATION_GRAPH_CORE_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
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
    const std::size_t w = static_cast<std::size_t>(width_);
    std::atomic<bool> out_of_range{false};

    if (correlation_ == "RBO") {
      // Skip descriptor_rows_ construction completely in RBO mode.
      #pragma omp parallel for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        const std::size_t base = row * w;
        for (int pos = 0; pos < width_; ++pos) {
          const uint32_t id = input.get_u32(base + static_cast<std::size_t>(pos));
          if (id >= n_) {
            out_of_range.store(true, std::memory_order_relaxed);
          }
          ranks_[base + static_cast<std::size_t>(pos)] = id;
        }
      }
      if (out_of_range.load(std::memory_order_relaxed))
        throw std::invalid_argument("CORGRAPH: ranking ID out of range");
    } else {
      // PEARSON mode: OpenMP-built flat CSR sorted (uint32_t id, float val),
      // coalescing duplicate IDs in ascending pos order.
      desc_entries_.resize(count);
      desc_row_sizes_.resize(n_);
      struct IdPos {
        uint32_t id;
        int pos;
      };
      #pragma omp parallel
      {
        std::vector<IdPos> row_pairs(w);
        #pragma omp for schedule(static)
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t base = row * w;
          for (int pos = 0; pos < width_; ++pos) {
            const uint32_t id = input.get_u32(base + static_cast<std::size_t>(pos));
            if (id >= n_) {
              out_of_range.store(true, std::memory_order_relaxed);
            }
            ranks_[base + static_cast<std::size_t>(pos)] = id;
            row_pairs[static_cast<std::size_t>(pos)] = IdPos{id, pos};
          }
          std::sort(row_pairs.begin(), row_pairs.end(),
                    [](const IdPos& a, const IdPos& b) {
                      return a.id < b.id || (a.id == b.id && a.pos < b.pos);
                    });
          uint32_t out_idx = 0;
          std::size_t i = 0;
          while (i < w) {
            const uint32_t cur_id = row_pairs[i].id;
            float val = static_cast<float>(width_);
            val += (row_pairs[i].pos - width_);
            ++i;
            while (i < w && row_pairs[i].id == cur_id) {
              val += (row_pairs[i].pos - width_);
              ++i;
            }
            desc_entries_[base + out_idx++] = DescEntry{cur_id, val};
          }
          desc_row_sizes_[row] = out_idx;
        }
      }
      if (out_of_range.load(std::memory_order_relaxed))
        throw std::invalid_argument("CORGRAPH: ranking ID out of range");
    }
  }

  void run() {
    const std::size_t w = static_cast<std::size_t>(width_);
    correlations_.assign(n_ * w, 0.0f);

    // Kernel 1: OpenMP row-parallel correlation computation.
    if (correlation_ == "RBO") {
      const std::vector<double> pow_table = RankMetrics::rbo_pow_table(k_, 0.95f);
      const double* pow_ptr = pow_table.data();
      #pragma omp parallel for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        const std::size_t row_base = row * w;
        const uint32_t* a = ranks_.data() + row_base;
        for (int pos = 0; pos < width_; ++pos) {
          const uint32_t neighbor = a[pos];
          const uint32_t* b = ranks_.data() + static_cast<std::size_t>(neighbor) * w;
          correlations_[row_base + static_cast<std::size_t>(pos)] =
              RankMetrics::rbo_ptr<float>(a, b, k_, 0.95f, pow_ptr);
        }
      }
    } else {
      // Pre-sort & deduplicate top-K IDs per row for zero-alloc linear merge.
      const std::size_t k_sz = static_cast<std::size_t>(k_);
      std::vector<uint32_t> top_k_sorted(n_ * k_sz);
      std::vector<int> top_k_len(n_, 0);
      if (k_ > 0) {
        #pragma omp parallel for schedule(static)
        for (std::size_t row = 0; row < n_; ++row) {
          uint32_t* dst = top_k_sorted.data() + row * k_sz;
          const uint32_t* src = ranks_.data() + row * w;
          std::memcpy(dst, src, k_sz * sizeof(uint32_t));
          std::sort(dst, dst + k_sz);
          uint32_t* unique_end = std::unique(dst, dst + k_sz);
          top_k_len[row] = static_cast<int>(unique_end - dst);
        }
      }

      #pragma omp parallel
      {
        std::vector<uint32_t> merged_ids(2 * k_sz);
        std::vector<float> v1(2 * k_sz);
        std::vector<float> v2(2 * k_sz);
        #pragma omp for schedule(dynamic, 16)
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t row_base = row * w;
          const uint32_t* tk1 = top_k_sorted.data() + row * k_sz;
          const int len1 = top_k_len[row];
          for (int pos = 0; pos < width_; ++pos) {
            const uint32_t neighbor = ranks_[row_base + static_cast<std::size_t>(pos)];
            const uint32_t* tk2 = top_k_sorted.data() + static_cast<std::size_t>(neighbor) * k_sz;
            const int len2 = top_k_len[neighbor];

            int i = 0, j = 0, m = 0;
            while (i < len1 && j < len2) {
              const uint32_t a = tk1[i];
              const uint32_t b = tk2[j];
              if (a < b) {
                merged_ids[m++] = a;
                ++i;
              } else if (b < a) {
                merged_ids[m++] = b;
                ++j;
              } else {
                merged_ids[m++] = a;
                ++i;
                ++j;
              }
            }
            while (i < len1) merged_ids[m++] = tk1[i++];
            while (j < len2) merged_ids[m++] = tk2[j++];

            double avg1 = 0.0, avg2 = 0.0;
            for (int idx = 0; idx < m; ++idx) {
              const uint32_t id = merged_ids[idx];
              const float d1 = descriptor_distance(row, id);
              const float d2 = descriptor_distance(neighbor, id);
              v1[idx] = d1;
              v2[idx] = d2;
              avg1 += d1;
              avg2 += d2;
            }
            avg1 /= static_cast<double>(m);
            avg2 /= static_cast<double>(m);

            double numerator = 0.0, variance1 = 0.0, variance2 = 0.0;
            for (int idx = 0; idx < m; ++idx) {
              const double d1 = v1[idx] - avg1;
              const double d2 = v2[idx] - avg2;
              numerator += d1 * d2;
              variance1 += std::pow(d1, 2);
              variance2 += std::pow(d2, 2);
            }
            const double correlation = numerator / (std::sqrt(variance1) * std::sqrt(variance2));
            correlations_[row_base + static_cast<std::size_t>(pos)] =
                static_cast<float>((correlation + 1.0) / 2.0);
          }
        }
      }
    }

    // Initialize reused flat CSR graph (adj_to_, adj_weight_, adj_row_len_).
    adj_to_.resize(n_ * w);
    adj_weight_.resize(n_ * w);
    adj_row_len_.resize(n_);
    #pragma omp parallel for schedule(static)
    for (std::size_t row = 0; row < n_; ++row) {
      const std::size_t base = row * w;
      adj_to_[base] = static_cast<uint32_t>(row);
      adj_weight_[base] = correlations_[base];
      uint32_t len = 1;
      for (int pos = 1; pos < width_; ++pos) {
        const float value = correlations_[base + static_cast<std::size_t>(pos)];
        if (value >= threshold_start_) {
          adj_to_[base + len] = ranks_[base + static_cast<std::size_t>(pos)];
          adj_weight_[base + len] = value;
          ++len;
        }
      }
      adj_row_len_[row] = len;
    }

    // Initialize increment storage.
    increments_.clear();
    dense_increments_.clear();
    row_tables_.clear();
    if (!capture_trace_) {
      if (n_ <= kDenseThreshold) {
        dense_increments_.assign(n_ * n_, 0.0f);
      } else {
        row_tables_.resize(n_);
      }
    }
    trace_.clear();

    // Preallocate Tarjan SCC workspaces.
    indexes_.resize(n_);
    lowlink_.resize(n_);
    on_stack_.resize(n_);
    stack_.reserve(n_);
    dfs_.reserve(n_);
    if (!capture_trace_) {
      comp_offsets_.reserve(n_ + 1);
      comp_nodes_.reserve(n_);
      node_to_comp_.resize(n_);
      in_degree_.resize(n_);
      in_offsets_.resize(n_ + 1);
      in_neighbors_.reserve(n_ * w);
    }

    double threshold = threshold_start_;
    bool first_iter = true;
    while (threshold < threshold_end_) {
      // Kernel 2: Monotonic edge pruning across increasing thresholds.
      if (!first_iter) {
        #pragma omp parallel for schedule(static)
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t base = row * w;
          const uint32_t old_len = adj_row_len_[row];
          uint32_t new_len = 1;
          for (uint32_t idx = 1; idx < old_len; ++idx) {
            const float value = adj_weight_[base + idx];
            if (value >= threshold) {
              adj_to_[base + new_len] = adj_to_[base + idx];
              adj_weight_[base + new_len] = value;
              ++new_len;
            }
          }
          adj_row_len_[row] = new_len;
        }
      }
      first_iter = false;

      if (capture_trace_) {
        trace_.emplace_back();
        TraceThreshold* snapshot = &trace_.back();
        snapshot->threshold = threshold;
        snapshot->edges.resize(n_);
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t base = row * w;
          const uint32_t len = adj_row_len_[row];
          snapshot->edges[row].reserve(len);
          for (uint32_t idx = 0; idx < len; ++idx) {
            snapshot->edges[row].emplace_back(adj_to_[base + idx], adj_weight_[base + idx]);
          }
        }
        // Kernel 3 (trace path): preserve exact snapshot ordering.
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t base = row * w;
          const uint32_t len = adj_row_len_[row];
          for (uint32_t i1 = 0; i1 < len; ++i1) {
            const uint32_t first = adj_to_[base + i1];
            increment_map(row, first, threshold);
            for (uint32_t i2 = 0; i2 < len; ++i2) {
              increment_map(first, adj_to_[base + i2], threshold);
            }
          }
        }
        snapshot->graph_increments = increments_;
        // Kernel 4 (trace path)
        build_scc();
        snapshot->components = components_;
        // Kernel 5 (trace path)
        for (const auto& component : components_) {
          for (uint32_t first : component) {
            for (uint32_t second : component) {
              increment_map(first, second, threshold);
            }
          }
        }
        snapshot->cumulative_increments = increments_;
      } else {
        // Fast path (!capture_trace_):
        // 1. Build transposed in_neighbors[r] (preserving edge multiplicity).
        std::fill(in_degree_.begin(), in_degree_.end(), 0u);
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t base = row * w;
          const uint32_t len = adj_row_len_[row];
          for (uint32_t idx = 0; idx < len; ++idx) {
            ++in_degree_[adj_to_[base + idx]];
          }
        }
        in_offsets_[0] = 0;
        for (std::size_t r = 0; r < n_; ++r) {
          in_offsets_[r + 1] = in_offsets_[r] + in_degree_[r];
        }
        in_neighbors_.resize(in_offsets_[n_]);
        // Reuse in_degree_ as write cursors.
        std::memcpy(in_degree_.data(), in_offsets_.data(), n_ * sizeof(uint32_t));
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t base = row * w;
          const uint32_t len = adj_row_len_[row];
          const uint32_t r32 = static_cast<uint32_t>(row);
          for (uint32_t idx = 0; idx < len; ++idx) {
            const uint32_t to = adj_to_[base + idx];
            in_neighbors_[in_degree_[to]++] = r32;
          }
        }

        // 2. Kernel 4: build_scc into flat CSR components.
        build_scc();

        // 3. Fused Kernel 3 (self + 2-hop) + Kernel 5 (SCC) per target row r.
        #pragma omp parallel
        {
          std::vector<uint32_t> counts(n_, 0u);
          std::vector<uint32_t> touched;
          touched.reserve(std::min<std::size_t>(n_, w * 4));
          #pragma omp for schedule(dynamic, 16)
          for (std::size_t r = 0; r < n_; ++r) {
            // 1-hop self edges from r
            const std::size_t r_base = r * w;
            const uint32_t r_len = adj_row_len_[r];
            for (uint32_t idx = 0; idx < r_len; ++idx) {
              const uint32_t c = adj_to_[r_base + idx];
              if (counts[c]++ == 0) touched.push_back(c);
            }
            // 2-hop via in_neighbors[r]
            const uint32_t in_begin = in_offsets_[r];
            const uint32_t in_end = in_offsets_[r + 1];
            for (uint32_t in_idx = in_begin; in_idx < in_end; ++in_idx) {
              const uint32_t mid = in_neighbors_[in_idx];
              const std::size_t m_base = static_cast<std::size_t>(mid) * w;
              const uint32_t m_len = adj_row_len_[mid];
              for (uint32_t idx = 0; idx < m_len; ++idx) {
                const uint32_t c = adj_to_[m_base + idx];
                if (counts[c]++ == 0) touched.push_back(c);
              }
            }
            // Kernel 5: SCC component containing r
            const uint32_t comp_id = node_to_comp_[r];
            const uint32_t c_begin = comp_offsets_[comp_id];
            const uint32_t c_end = comp_offsets_[comp_id + 1];
            for (uint32_t idx = c_begin; idx < c_end; ++idx) {
              const uint32_t c = comp_nodes_[idx];
              if (counts[c]++ == 0) touched.push_back(c);
            }

            // Commit each touched (r, c) sequentially with exact float narrowing.
            if (n_ <= kDenseThreshold) {
              float* row_ptr = dense_increments_.data() + r * n_;
              for (uint32_t c : touched) {
                const uint32_t m = counts[c];
                counts[c] = 0;
                float cell = row_ptr[c];
                for (uint32_t k = 0; k < m; ++k) {
                  const float next = static_cast<float>(static_cast<double>(cell) + threshold);
                  if (next == cell) break;
                  cell = next;
                }
                row_ptr[c] = cell;
              }
            } else {
              RowHashTable& tbl = row_tables_[r];
              tbl.ensure_capacity(static_cast<uint32_t>(touched.size()));
              for (uint32_t c : touched) {
                const uint32_t m = counts[c];
                counts[c] = 0;
                float* cell_ptr = tbl.find_or_insert(c);
                float cell = *cell_ptr;
                for (uint32_t k = 0; k < m; ++k) {
                  const float next = static_cast<float>(static_cast<double>(cell) + threshold);
                  if (next == cell) break;
                  cell = next;
                }
                *cell_ptr = cell;
              }
            }
            touched.clear();
          }
        }
      }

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
  static constexpr std::size_t kDenseThreshold = 8192;

  struct DescEntry {
    uint32_t id;
    float val;
  };

  struct Frame {
    uint32_t node;
    uint32_t next_edge;
  };

  struct SortItem {
    float dist;
    uint32_t id;
  };

  struct RowHashTable {
    static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> keys;
    std::vector<float> vals;
    uint32_t mask = 0;
    uint32_t size = 0;

    static uint32_t hash_u32(uint32_t x) noexcept {
      x ^= x >> 16;
      x *= 0x7feb352du;
      x ^= x >> 15;
      x *= 0x846ca68bu;
      x ^= x >> 16;
      return x;
    }

    void ensure_capacity(std::size_t extra) {
      const std::size_t need = (static_cast<std::size_t>(size) + extra) * 2;
      if (keys.empty()) {
        std::size_t cap = 16;
        while (cap < need) cap <<= 1;
        keys.assign(cap, kEmpty);
        vals.assign(cap, 0.0f);
        mask = static_cast<uint32_t>(cap - 1);
        return;
      }
      if (need > keys.size()) {
        std::size_t new_cap = keys.size() * 2;
        while (need > new_cap) new_cap <<= 1;
        rehash(static_cast<uint32_t>(new_cap));
      }
    }

    void rehash(uint32_t new_cap) {
      std::vector<uint32_t> new_keys(new_cap, kEmpty);
      std::vector<float> new_vals(new_cap, 0.0f);
      const uint32_t new_mask = new_cap - 1;
      for (std::size_t i = 0; i < keys.size(); ++i) {
        const uint32_t k = keys[i];
        if (k != kEmpty) {
          uint32_t idx = hash_u32(k) & new_mask;
          while (new_keys[idx] != kEmpty) idx = (idx + 1) & new_mask;
          new_keys[idx] = k;
          new_vals[idx] = vals[i];
        }
      }
      keys.swap(new_keys);
      vals.swap(new_vals);
      mask = new_mask;
    }

    float* find_or_insert(uint32_t col) {
      uint32_t idx = hash_u32(col) & mask;
      while (true) {
        const uint32_t k = keys[idx];
        if (k == col) return &vals[idx];
        if (k == kEmpty) {
          keys[idx] = col;
          vals[idx] = 0.0f;
          ++size;
          return &vals[idx];
        }
        idx = (idx + 1) & mask;
      }
    }
  };

  float descriptor_distance(std::size_t row, uint32_t id) const {
    const DescEntry* begin = desc_entries_.data() + row * static_cast<std::size_t>(width_);
    const uint32_t len = desc_row_sizes_[row];
    uint32_t lo = 0, hi = len;
    while (lo < hi) {
      const uint32_t mid = lo + (hi - lo) / 2;
      const uint32_t mid_id = begin[mid].id;
      if (mid_id < id) {
        lo = mid + 1;
      } else if (mid_id > id) {
        hi = mid;
      } else {
        return begin[mid].val;
      }
    }
    return static_cast<float>(width_);
  }

  void increment_map(std::size_t row, uint32_t col, double amount) {
    const uint64_t key = static_cast<uint64_t>(row) * n_ + col;
    float& cell = increments_[key];
    cell = static_cast<float>(static_cast<double>(cell) + amount);
  }

  void build_scc() {
    std::fill(indexes_.begin(), indexes_.end(), -1);
    std::fill(lowlink_.begin(), lowlink_.end(), 0);
    std::fill(on_stack_.begin(), on_stack_.end(), static_cast<uint8_t>(0));
    stack_.clear();
    dfs_.clear();
    if (capture_trace_) {
      components_.clear();
    } else {
      comp_offsets_.clear();
      comp_offsets_.push_back(0);
      comp_nodes_.clear();
    }
    next_index_ = 0;

    const std::size_t w = static_cast<std::size_t>(width_);
    auto emit_singleton = [&](uint32_t node) {
      if (capture_trace_) {
        components_.push_back(std::vector<uint32_t>{node});
      } else {
        const uint32_t comp_id = static_cast<uint32_t>(comp_offsets_.size() - 1);
        node_to_comp_[node] = comp_id;
        comp_nodes_.push_back(node);
        comp_offsets_.push_back(static_cast<uint32_t>(comp_nodes_.size()));
      }
    };

    for (std::size_t root = 0; root < n_; ++root) {
      if (indexes_[root] != -1) continue;
      if (adj_row_len_[root] == 1) {
        indexes_[root] = lowlink_[root] = next_index_++;
        emit_singleton(static_cast<uint32_t>(root));
        continue;
      }
      indexes_[root] = lowlink_[root] = next_index_++;
      stack_.push_back(static_cast<uint32_t>(root));
      on_stack_[root] = 1;
      dfs_.push_back({static_cast<uint32_t>(root), 0});
      while (!dfs_.empty()) {
        Frame& frame = dfs_.back();
        const uint32_t node = frame.node;
        const uint32_t row_len = adj_row_len_[node];
        if (frame.next_edge < row_len) {
          const uint32_t successor = adj_to_[static_cast<std::size_t>(node) * w + frame.next_edge++];
          if (indexes_[successor] == -1) {
            if (adj_row_len_[successor] == 1) {
              indexes_[successor] = lowlink_[successor] = next_index_++;
              emit_singleton(successor);
            } else {
              indexes_[successor] = lowlink_[successor] = next_index_++;
              stack_.push_back(successor);
              on_stack_[successor] = 1;
              dfs_.push_back({successor, 0});
            }
          } else if (on_stack_[successor]) {
            // The legacy recursive Tarjan implementation uses lowlink[w],
            // rather than indexes[w], for an active back-edge.
            lowlink_[node] = std::min(lowlink_[node], lowlink_[successor]);
          }
          continue;
        }
        if (lowlink_[node] == indexes_[node]) {
          if (capture_trace_) {
            std::vector<uint32_t> component;
            uint32_t popped;
            do {
              popped = stack_.back();
              stack_.pop_back();
              on_stack_[popped] = 0;
              component.push_back(popped);
            } while (popped != node);
            components_.push_back(std::move(component));
          } else {
            const uint32_t comp_id = static_cast<uint32_t>(comp_offsets_.size() - 1);
            uint32_t popped;
            do {
              popped = stack_.back();
              stack_.pop_back();
              on_stack_[popped] = 0;
              node_to_comp_[popped] = comp_id;
              comp_nodes_.push_back(popped);
            } while (popped != node);
            comp_offsets_.push_back(static_cast<uint32_t>(comp_nodes_.size()));
          }
        }
        dfs_.pop_back();
        if (!dfs_.empty()) {
          const uint32_t parent = dfs_.back().node;
          lowlink_[parent] = std::min(lowlink_[parent], lowlink_[node]);
        }
      }
    }
  }

  void normalize_and_sort() {
    std::vector<double> column_sums(n_, 0.0);
    // Visit rows in strictly ascending order 0..N-1 over non-zeros (O(S)).
    if (capture_trace_) {
      for (const auto& kv : increments_) {
        const std::size_t col = static_cast<std::size_t>(kv.first % n_);
        column_sums[col] += kv.second;
      }
    } else if (n_ <= kDenseThreshold) {
      for (std::size_t row = 0; row < n_; ++row) {
        const float* row_ptr = dense_increments_.data() + row * n_;
        for (std::size_t col = 0; col < n_; ++col) {
          const float v = row_ptr[col];
          if (v != 0.0f) column_sums[col] += v;
        }
      }
    } else {
      for (std::size_t row = 0; row < n_; ++row) {
        const RowHashTable& tbl = row_tables_[row];
        for (std::size_t i = 0; i < tbl.keys.size(); ++i) {
          const uint32_t col = tbl.keys[i];
          if (col != RowHashTable::kEmpty) {
            column_sums[col] += tbl.vals[i];
          }
        }
      }
    }

    // Precompute base_items (preserving exact NaN when column_sums[col] == 0).
    std::vector<SortItem> base_items(n_);
    for (std::size_t col = 0; col < n_; ++col) {
      const float normalized = static_cast<float>(0.0 / column_sums[col]);
      base_items[col] = SortItem{static_cast<float>(1.0f / (1.0f + normalized)),
                                 static_cast<uint32_t>(col)};
    }

    const std::size_t w = static_cast<std::size_t>(width_);
    if (capture_trace_) {
      final_distances_.resize(n_ * n_);
      std::vector<SortItem> items(n_);
      for (std::size_t row = 0; row < n_; ++row) {
        std::memcpy(items.data(), base_items.data(), n_ * sizeof(SortItem));
        const uint64_t row_start = static_cast<uint64_t>(row) * n_;
        const uint64_t row_end = row_start + n_;
        for (auto it = increments_.lower_bound(row_start);
             it != increments_.end() && it->first < row_end; ++it) {
          const std::size_t col = static_cast<std::size_t>(it->first - row_start);
          const float normalized = static_cast<float>(static_cast<double>(it->second) / column_sums[col]);
          items[col].dist = static_cast<float>(1.0f / (1.0f + normalized));
        }
        for (std::size_t col = 0; col < n_; ++col) {
          final_distances_[row * n_ + col] = items[col].dist;
        }
        heapsort(items.data(), static_cast<int>(n_));
        for (int pos = 0; pos < width_; ++pos) {
          ranks_[row * w + static_cast<std::size_t>(pos)] = items[pos].id;
        }
      }
    } else {
      #pragma omp parallel
      {
        std::vector<SortItem> items(n_);
        #pragma omp for schedule(static)
        for (std::size_t row = 0; row < n_; ++row) {
          std::memcpy(items.data(), base_items.data(), n_ * sizeof(SortItem));
          if (n_ <= kDenseThreshold) {
            const float* row_ptr = dense_increments_.data() + row * n_;
            for (std::size_t col = 0; col < n_; ++col) {
              const float v = row_ptr[col];
              if (v != 0.0f) {
                const float normalized = static_cast<float>(static_cast<double>(v) / column_sums[col]);
                items[col].dist = static_cast<float>(1.0f / (1.0f + normalized));
              }
            }
          } else {
            const RowHashTable& tbl = row_tables_[row];
            for (std::size_t i = 0; i < tbl.keys.size(); ++i) {
              const uint32_t col = tbl.keys[i];
              if (col != RowHashTable::kEmpty) {
                const float v = tbl.vals[i];
                if (v != 0.0f) {
                  const float normalized = static_cast<float>(static_cast<double>(v) / column_sums[col]);
                  items[col].dist = static_cast<float>(1.0f / (1.0f + normalized));
                }
              }
            }
          }
          heapsort(items.data(), static_cast<int>(n_));
          for (int pos = 0; pos < width_; ++pos) {
            ranks_[row * w + static_cast<std::size_t>(pos)] = items[pos].id;
          }
        }
      }
    }
  }

  static void downheap(SortItem* items, int count, int root) {
    const SortItem root_item = items[root];
    int child = 2 * root + 1;
    while (child < count) {
      if (child + 1 < count && items[child + 1].dist > items[child].dist) ++child;
      if (root_item.dist >= items[child].dist) break;
      items[root] = items[child];
      root = child;
      child = 2 * root + 1;
    }
    items[root] = root_item;
  }

  static void heapsort(SortItem* items, int count) {
    for (int root = count / 2 - 1; root >= 0; --root) downheap(items, count, root);
    while (count > 1) {
      --count;
      const SortItem tmp = items[0];
      items[0] = items[count];
      items[count] = tmp;
      downheap(items, count, 0);
    }
  }

  std::size_t n_;
  int width_;
  int k_;
  double threshold_start_, threshold_end_, threshold_increment_;
  std::string correlation_;
  bool capture_trace_;
  std::vector<uint32_t> ranks_;
  std::vector<DescEntry> desc_entries_;
  std::vector<uint32_t> desc_row_sizes_;
  std::vector<float> correlations_;
  std::map<uint64_t, float> increments_;
  std::vector<float> dense_increments_;
  std::vector<RowHashTable> row_tables_;
  std::vector<uint32_t> adj_to_;
  std::vector<float> adj_weight_;
  std::vector<uint32_t> adj_row_len_;
  std::vector<uint32_t> in_degree_;
  std::vector<uint32_t> in_offsets_;
  std::vector<uint32_t> in_neighbors_;
  std::vector<int> indexes_, lowlink_;
  std::vector<uint8_t> on_stack_;
  std::vector<uint32_t> stack_;
  std::vector<Frame> dfs_;
  std::vector<std::vector<uint32_t>> components_;
  std::vector<uint32_t> comp_offsets_;
  std::vector<uint32_t> comp_nodes_;
  std::vector<uint32_t> node_to_comp_;
  std::vector<TraceThreshold> trace_;
  std::vector<float> final_distances_;
  int next_index_ = 0;
};

#endif  // CORRELATION_GRAPH_CORE_HPP
