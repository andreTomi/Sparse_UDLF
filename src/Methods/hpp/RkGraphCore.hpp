#ifndef RKGRAPH_CORE_HPP
#define RKGRAPH_CORE_HPP

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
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
    pos_ids_.resize(count);
    pos_ranks_.resize(count);
    row_has_dup_.assign(n_, 0);

    const uint32_t* raw_u32 = input.is_u32() ? static_cast<const uint32_t*>(input.raw_data())
                                             : nullptr;
    std::atomic<bool> err_range{false};
    std::atomic<bool> err_missing{false};

    #pragma omp parallel
    {
      std::vector<uint64_t> packed(static_cast<std::size_t>(width_));

      #pragma omp for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        const std::size_t base = row * static_cast<std::size_t>(width_);
        bool has_query = false;
        bool range_ok = true;
        for (int pos = 0; pos < width_; ++pos) {
          const uint32_t id = raw_u32 ? raw_u32[base + pos] : input.get_u32(base + pos);
          if (id >= n_) {
            err_range.store(true, std::memory_order_relaxed);
            range_ok = false;
            break;
          }
          ranks_[base + pos] = id;
          packed[static_cast<std::size_t>(pos)] =
              (static_cast<uint64_t>(id) << 32) | static_cast<uint64_t>(pos + 1);
          has_query |= (id == row);
        }
        if (!range_ok) continue;
        if (!has_query) {
          err_missing.store(true, std::memory_order_relaxed);
          continue;
        }

        std::sort(packed.begin(), packed.end());

        uint32_t prev_id = 0;
        uint8_t has_dup = 0;
        for (int pos = 0; pos < width_; ++pos) {
          const uint64_t entry = packed[static_cast<std::size_t>(pos)];
          const uint32_t id = static_cast<uint32_t>(entry >> 32);
          const uint32_t rank = static_cast<uint32_t>(entry);
          pos_ids_[base + pos] = id;
          pos_ranks_[base + pos] = rank;
          if (pos > 0 && id == prev_id) has_dup = 1;
          prev_id = id;
        }
        row_has_dup_[row] = has_dup;
      }
    }

    if (err_range.load(std::memory_order_relaxed))
      throw std::invalid_argument("RKGRAPH: ranking ID out of range");
    if (err_missing.load(std::memory_order_relaxed))
      throw std::invalid_argument("RKGRAPH: ranking is missing its query ID");
  }

  void run() {
    if (2ULL * static_cast<uint64_t>(width_) + 1ULL <= (1ULL << 24)) {
      sort_mutual_counting();
    } else {
      sort_rankings([this](std::size_t row, uint32_t id) { return mutual_distance(row, id); });
    }
    pos_ranks_.clear();
    pos_ranks_.shrink_to_fit();

    if (iterations_ == 0) return;

    const std::size_t count = ranks_.size();
    auto adjacency = std::make_unique_for_overwrite<double[]>(count);
    const std::vector<double> pow_table = RankMetrics::rbo_pow_table<double>(k_, persistence_);

    for (int iteration = 0; iteration < iterations_; ++iteration) {
      build_adjacency(adjacency.get(), count, pow_table);
      const double* adj_ptr = adjacency.get();
      sort_rankings([this, adj_ptr](std::size_t row, uint32_t id) {
        return graph_distance(adj_ptr[cell(row, id)]);
      });
    }
  }

  const std::vector<uint32_t>& result() const noexcept { return ranks_; }

 private:
  struct ScoredId {
    uint32_t id;
    float distance;
  };

  // Candidate IDs never change across iterations. A repeated ID resolves to
  // its first original position and shares one adjacency accumulator.
  // Branchless cmov lower_bound on pos_ids_.
  std::size_t cell(std::size_t row, uint32_t id) const noexcept {
    const uint32_t* base_ptr = pos_ids_.data() + row * static_cast<std::size_t>(width_);
    const uint32_t* ptr = base_ptr;
    std::size_t len = static_cast<std::size_t>(width_);
    while (len > 1) {
      const std::size_t half = len >> 1;
      ptr = (ptr[half] < id) ? (ptr + half) : ptr;
      len -= half;
    }
    ptr += (*ptr < id);
    if (ptr == base_ptr + width_ || *ptr != id) return pos_ids_.size();
    return static_cast<std::size_t>(ptr - pos_ids_.data());
  }

  float mutual_distance(std::size_t row, uint32_t id) const {
    const std::size_t forward = cell(row, id);
    if (forward == pos_ids_.size()) return static_cast<float>(2ULL * width_);
    const std::size_t reverse = cell(id, static_cast<uint32_t>(row));
    const uint64_t back = reverse == pos_ids_.size() ? uint64_t{1} + width_
                                                     : pos_ranks_[reverse];
    return static_cast<float>(pos_ranks_[forward] + back);
  }

  static float graph_distance(double adjacency) {
    return static_cast<float>(1.0 / (1.0 + adjacency));
  }

  void sort_mutual_counting() {
    const std::size_t count = pos_ids_.size();
    const int max_sum = 2 * width_ + 1;
    const uint32_t miss_rank = static_cast<uint32_t>(width_ + 1);
    const std::size_t mid_offset = static_cast<std::size_t>(width_ >> 1);

    #pragma omp parallel
    {
      std::vector<uint32_t> counts(static_cast<std::size_t>(max_sum) + 1, 0);
      std::vector<uint32_t> row_sums(static_cast<std::size_t>(width_));
      std::vector<uint32_t> sorted_ids(static_cast<std::size_t>(width_));

      #pragma omp for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        const std::size_t base = row * static_cast<std::size_t>(width_);
        const bool has_dup = (row_has_dup_[row] != 0);

        for (int pos = 0; pos < width_; ++pos) {
          if (pos + 8 < width_) {
            const uint32_t next_id = ranks_[base + pos + 8];
            __builtin_prefetch(&pos_ids_[static_cast<std::size_t>(next_id) * width_ + mid_offset],
                               0, 1);
          }
          const uint32_t id = ranks_[base + pos];
          const uint32_t forward_rank =
              has_dup ? pos_ranks_[cell(row, id)] : static_cast<uint32_t>(pos + 1);
          const std::size_t reverse = cell(id, static_cast<uint32_t>(row));
          const uint32_t back_rank = (reverse == count) ? miss_rank : pos_ranks_[reverse];
          const uint32_t sum = forward_rank + back_rank;
          row_sums[static_cast<std::size_t>(pos)] = sum;
          ++counts[sum];
        }

        uint32_t offset = 0;
        for (int s = 2; s <= max_sum; ++s) {
          const uint32_t c = counts[s];
          counts[s] = offset;
          offset += c;
        }

        for (int pos = 0; pos < width_; ++pos) {
          const uint32_t s = row_sums[static_cast<std::size_t>(pos)];
          sorted_ids[counts[s]++] = ranks_[base + pos];
        }

        std::fill(counts.begin(), counts.end(), 0);

        for (int pos = 0; pos < width_; ++pos) {
          if (sorted_ids[static_cast<std::size_t>(pos)] == static_cast<uint32_t>(row)) {
            std::swap(sorted_ids[0], sorted_ids[static_cast<std::size_t>(pos)]);
            break;
          }
        }

        std::copy(sorted_ids.begin(), sorted_ids.end(), ranks_.begin() + base);
      }
    }
  }

  void query_scores(std::size_t query, double* scores, const double* pow_table,
                    double self_rbo) const {
    if (k_ == 0) {
      scores[0] = (1.0 - persistence_) * 0.0;
      return;
    }
    const std::size_t base = query * static_cast<std::size_t>(width_);
    const uint32_t* query_ptr = ranks_.data() + base;
    const bool no_dup = (row_has_dup_[query] == 0);
    for (int pos = 0; pos <= k_; ++pos) {
      const std::size_t neighbor = ranks_[base + pos];
      if (no_dup && neighbor == query) {
        scores[pos] = self_rbo;
      } else {
        scores[pos] = RankMetrics::rbo_ptr<double>(
            query_ptr, ranks_.data() + neighbor * static_cast<std::size_t>(width_),
            k_, persistence_, pow_table);
      }
    }
  }

  // Forward galloping lower_bound in [pos, width_) for non-decreasing targets.
  static std::size_t gallop_lower_bound(const uint32_t* ids, std::size_t width,
                                        std::size_t pos, uint32_t target) noexcept {
    if (pos >= width || ids[pos] >= target) return pos;
    std::size_t step = 1;
    std::size_t lo = pos;
    while (pos + step < width && ids[pos + step] < target) {
      lo = pos + step;
      step <<= 1;
    }
    const std::size_t hi = std::min(width, pos + step);
    const uint32_t* ptr = ids + lo;
    std::size_t len = hi - lo;
    while (len > 1) {
      const std::size_t half = len >> 1;
      ptr = (ptr[half] < target) ? (ptr + half) : ptr;
      len -= half;
    }
    ptr += (*ptr < target);
    return static_cast<std::size_t>(ptr - ids);
  }

  void build_adjacency(double* adjacency, std::size_t count,
                       const std::vector<double>& pow_table) {
    #pragma omp parallel for schedule(static)
    for (std::size_t idx = 0; idx < count; ++idx) {
      adjacency[idx] = 0.0;
    }

    double self_rbo = 0.0;
    if (k_ > 0) {
      double res = 0.0;
      for (int d = 0; d < k_; ++d) {
        res += pow_table[static_cast<std::size_t>(d)];
      }
      self_rbo = (1.0 - persistence_) * res;
    }

    constexpr std::size_t kBatchSize = 4096;
    const std::size_t clique_len = static_cast<std::size_t>(k_) + 1;
    const std::size_t actual_batch = std::min(n_, kBatchSize);
    std::vector<double> batch_scores(actual_batch * clique_len);
    std::vector<uint64_t> batch_clique(actual_batch * clique_len);
    const double* pow_ptr = pow_table.empty() ? nullptr : pow_table.data();
    const std::size_t w = static_cast<std::size_t>(width_);

    for (std::size_t batch_begin = 0; batch_begin < n_; batch_begin += kBatchSize) {
      const std::size_t batch_end = std::min(n_, batch_begin + kBatchSize);
      const std::size_t bs = batch_end - batch_begin;

      // Phase A: Parallel RBO score computation + sorted-clique (id, orig_j) build.
      #pragma omp parallel for schedule(static)
      for (std::size_t q_idx = 0; q_idx < bs; ++q_idx) {
        const std::size_t query = batch_begin + q_idx;
        const std::size_t base = query * w;
        query_scores(query, batch_scores.data() + q_idx * clique_len, pow_ptr, self_rbo);

        uint64_t* clique_ptr = batch_clique.data() + q_idx * clique_len;
        for (int j = 0; j <= k_; ++j) {
          clique_ptr[j] =
              (static_cast<uint64_t>(ranks_[base + j]) << 32) | static_cast<uint64_t>(j);
        }
        std::sort(clique_ptr, clique_ptr + clique_len);
      }

      // Phase B: Deterministic Row-Partitioned Parallel Scatter.
      #pragma omp parallel
      {
        const int tid = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();
        const std::size_t rows_per_thread = n_ / static_cast<std::size_t>(nthreads);
        const std::size_t rem = n_ % static_cast<std::size_t>(nthreads);
        const std::size_t row_begin = static_cast<std::size_t>(tid) * rows_per_thread +
                                      std::min(static_cast<std::size_t>(tid), rem);
        const std::size_t row_end =
            row_begin + rows_per_thread + (static_cast<std::size_t>(tid) < rem ? 1 : 0);

        if (row_begin < row_end) {
          for (std::size_t q_idx = 0; q_idx < bs; ++q_idx) {
            const std::size_t query = batch_begin + q_idx;
            const std::size_t base = query * w;
            const double* q_scores = batch_scores.data() + q_idx * clique_len;
            const bool own_query = (query >= row_begin && query < row_end);

            // Loop 1: preserve exact query/neighbor order.
            for (int i = 0; i < k_; ++i) {
              const uint32_t neighbor = ranks_[base + i];
              const bool own_neighbor = (neighbor >= row_begin && neighbor < row_end);
              if (own_query || own_neighbor) {
                const double s_i = q_scores[i];
                const double weight = (s_i * s_i) * 2.0;
                if (own_query) {
                  const std::size_t idx = cell(query, neighbor);
                  if (idx != count) adjacency[idx] += weight;
                }
                if (own_neighbor) {
                  const std::size_t idx = cell(neighbor, static_cast<uint32_t>(query));
                  if (idx != count) adjacency[idx] += weight;
                }
              }
            }

            // Loop 2: sorted-clique (id, orig_j) forward galloping merge.
            const uint64_t* clique_ptr = batch_clique.data() + q_idx * clique_len;
            for (int i = 0; i <= k_; ++i) {
              const std::size_t from = ranks_[base + i];
              if (from < row_begin || from >= row_end) continue;

              const double s_i = q_scores[i];
              const std::size_t from_base = from * w;
              const uint32_t* from_ids = pos_ids_.data() + from_base;

              std::size_t pos = 0;
              uint32_t prev_target = 0;
              std::size_t last_idx = count;

              for (std::size_t m = 0; m < clique_len; ++m) {
                const uint64_t packed = clique_ptr[m];
                const uint32_t target = static_cast<uint32_t>(packed >> 32);
                const int orig_j = static_cast<int>(static_cast<uint32_t>(packed));

                if (m > 0 && target == prev_target) {
                  if (last_idx != count) {
                    adjacency[last_idx] += (s_i * q_scores[orig_j]) * 2.0;
                  }
                } else {
                  pos = gallop_lower_bound(from_ids, w, pos, target);
                  if (pos < w && from_ids[pos] == target) {
                    last_idx = from_base + pos;
                    adjacency[last_idx] += (s_i * q_scores[orig_j]) * 2.0;
                  } else {
                    last_idx = count;
                  }
                  prev_target = target;
                }
              }
            }
          }
        }
      }
    }
  }

  static void stable_merge_sort(ScoredId* data, ScoredId* tmp, int len) {
    constexpr int kInsertRun = 16;
    for (int start = 0; start < len; start += kInsertRun) {
      const int end = std::min(start + kInsertRun, len);
      for (int pos = start + 1; pos < end; ++pos) {
        const ScoredId current = data[pos];
        int dest = pos;
        while (dest > start && current.distance < data[dest - 1].distance) {
          data[dest] = data[dest - 1];
          --dest;
        }
        data[dest] = current;
      }
    }

    if (len <= kInsertRun) return;

    ScoredId* src = data;
    ScoredId* dst = tmp;
    for (int run = kInsertRun; run < len; run <<= 1) {
      for (int left = 0; left < len; left += (run << 1)) {
        const int mid = std::min(left + run, len);
        const int right = std::min(left + (run << 1), len);
        if (mid < right) {
          int i = left;
          int j = mid;
          int out = left;
          while (i < mid && j < right) {
            if (!(src[j].distance < src[i].distance)) {
              dst[out++] = src[i++];
            } else {
              dst[out++] = src[j++];
            }
          }
          while (i < mid) dst[out++] = src[i++];
          while (j < right) dst[out++] = src[j++];
        } else {
          std::copy(src + left, src + mid, dst + left);
        }
      }
      std::swap(src, dst);
    }

    if (src != data) {
      std::copy(src, src + len, data);
    }
  }

  template <typename Distance>
  void sort_rankings(Distance distance) {
    #pragma omp parallel
    {
      std::vector<ScoredId> row_scores(static_cast<std::size_t>(width_));
      std::vector<ScoredId> merge_tmp(static_cast<std::size_t>(width_));

      #pragma omp for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        const std::size_t base = row * static_cast<std::size_t>(width_);
        bool has_nan = false;
        for (int pos = 0; pos < width_; ++pos) {
          const uint32_t id = ranks_[base + pos];
          const float score = distance(row, id);
          row_scores[static_cast<std::size_t>(pos)] = {id, score};
          has_nan |= std::isnan(score);
        }

        if (has_nan) {
          // With NaN, floating-point < is unsuitable for stable merge sort.
          // An insertion pass preserves the reference's unordered comparisons.
          for (int pos = 1; pos < width_; ++pos) {
            const auto current = row_scores[static_cast<std::size_t>(pos)];
            int dest = pos;
            while (dest > 0 && current.distance < row_scores[static_cast<std::size_t>(dest - 1)].distance) {
              row_scores[static_cast<std::size_t>(dest)] = row_scores[static_cast<std::size_t>(dest - 1)];
              --dest;
            }
            row_scores[static_cast<std::size_t>(dest)] = current;
          }
        } else {
          stable_merge_sort(row_scores.data(), merge_tmp.data(), width_);
        }

        for (int pos = 0; pos < width_; ++pos) {
          if (row_scores[static_cast<std::size_t>(pos)].id == static_cast<uint32_t>(row)) {
            std::swap(row_scores[0], row_scores[static_cast<std::size_t>(pos)]);
            break;
          }
        }

        for (int pos = 0; pos < width_; ++pos) {
          ranks_[base + pos] = row_scores[static_cast<std::size_t>(pos)].id;
        }
      }
    }
  }

  const std::size_t n_;
  const int width_, k_, iterations_;
  const double persistence_;
  std::vector<uint32_t> ranks_;
  std::vector<uint32_t> pos_ids_;
  std::vector<uint32_t> pos_ranks_;
  std::vector<uint8_t> row_has_dup_;
};

#endif  // RKGRAPH_CORE_HPP
