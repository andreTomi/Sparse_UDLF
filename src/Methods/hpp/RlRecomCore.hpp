#ifndef RLRECOM_CORE_HPP
#define RLRECOM_CORE_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "RkView.hpp"

class RlRecomCore {
 public:
  static size_t check_dimensions(size_t rows, int width, int k) {
    if (rows > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        width <= 0 || static_cast<size_t>(width) > rows || k < 0 || k >= width)
      throw std::invalid_argument("RLRECOM: require 0 <= K < L <= N");
    if (width > std::numeric_limits<int>::max() / 2 ||
        rows > std::numeric_limits<size_t>::max() / 2 / static_cast<size_t>(width))
      throw std::invalid_argument("RLRECOM: ranking dimensions overflow");
    return rows * width;
  }

  RlRecomCore(const RkView& input, size_t rows, int width, int k,
              double lambda, double epsilon)
      : rows_(rows), width_(width), initial_k_(k), lambda_(lambda), epsilon_(epsilon) {
    const size_t count = check_dimensions(rows, width, k);
    if (input.is_null() || input.size() != count)
      throw std::invalid_argument("RLRECOM: input ranking size must be N*L");
    if (!std::isfinite(lambda) || !std::isfinite(epsilon))
      throw std::invalid_argument("RLRECOM: LAMBDA and EPSILON must be finite");

    ranks_.resize(count);
    std::atomic<bool> bad_id{false};
    std::atomic<bool> missing_query{false};
    const bool is_u32 = input.is_u32();
    const auto* u_ptr = is_u32 ? static_cast<const std::uint32_t*>(input.raw_data()) : nullptr;
    const auto* i_ptr = is_u32 ? nullptr : static_cast<const int*>(input.raw_data());
    const size_t w = static_cast<size_t>(width_);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t row = 0; row < rows_; ++row) {
      bool has_query = false;
      const size_t base = row * w;
      if (is_u32) {
        for (size_t pos = 0; pos < w; ++pos) {
          const std::uint32_t id = u_ptr[base + pos];
          if (id >= rows_) {
            bad_id.store(true, std::memory_order_relaxed);
          } else {
            ranks_[base + pos] = static_cast<int>(id);
            has_query |= (id == row);
          }
        }
      } else {
        for (size_t pos = 0; pos < w; ++pos) {
          const std::uint32_t id = static_cast<std::uint32_t>(i_ptr[base + pos]);
          if (id >= rows_) {
            bad_id.store(true, std::memory_order_relaxed);
          } else {
            ranks_[base + pos] = static_cast<int>(id);
            has_query |= (id == row);
          }
        }
      }
      if (!has_query) {
        missing_query.store(true, std::memory_order_relaxed);
      }
    }

    if (bad_id.load(std::memory_order_relaxed)) {
      throw std::invalid_argument("RLRECOM: ranking ID out of range");
    }
    if (missing_query.load(std::memory_order_relaxed)) {
      throw std::invalid_argument("RLRECOM: ranking is missing its query ID");
    }
  }

  void run() {
    build_support_and_apply_positions();

    float mean = 0.0f;
    int k = initial_k_;
    for (;;) {
      if (k == width_) {
        throw std::runtime_error(
            "RLRECOM: cohesion did not converge before K reached L; "
            "the next iteration would read beyond the ranking row");
      }
      const float previous = mean;
      compute_cohesion(k);
      // The original carries the previous mean into the next reduction.
      mean = mean_cohesion(mean);
      recommend(k);
      sort_rankings();
      if (!continues(previous, mean)) return;
      ++k;
    }
  }

  const std::vector<int>& result() const noexcept { return ranks_; }

 private:
  int at(size_t row, int pos) const { return ranks_[row * static_cast<size_t>(width_) + pos]; }

  template <typename PackedT>
  void build_incoming_and_fuse(const std::vector<size_t>& incoming_offsets) {
    auto next = incoming_offsets;
    std::vector<PackedT> incoming(ranks_.size());
    const size_t w = static_cast<size_t>(width_);
    constexpr bool kPack32 = sizeof(PackedT) == sizeof(std::uint32_t);

    for (size_t row = 0; row < rows_; ++row) {
      const size_t base = row * w;
      for (int pos = 0; pos < width_; ++pos) {
        const int id = ranks_[base + pos];
        if constexpr (kPack32) {
          incoming[next[id]++] =
              (static_cast<std::uint32_t>(row) << 12) | static_cast<std::uint32_t>(pos);
        } else {
          incoming[next[id]++] =
              (static_cast<std::uint64_t>(row) << 32) |
              static_cast<std::uint64_t>(static_cast<std::uint32_t>(pos));
        }
      }
    }

    offsets_.assign(rows_ + 1, 0);

    // Pass 1: count unique support elements per row in parallel.
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      std::vector<std::uint32_t> visited(rows_, 0);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
      for (size_t row = 0; row < rows_; ++row) {
        const std::uint32_t stamp = static_cast<std::uint32_t>(row + 1);
        size_t count = 0;
        const size_t base = row * w;
        for (int pos = 0; pos < width_; ++pos) {
          const int id = ranks_[base + pos];
          if (visited[id] != stamp) {
            visited[id] = stamp;
            ++count;
          }
        }
        const size_t in_begin = incoming_offsets[row];
        const size_t in_end = incoming_offsets[row + 1];
        for (size_t i = in_begin; i < in_end; ++i) {
          const size_t v = kPack32 ? static_cast<size_t>(incoming[i] >> 12)
                                   : static_cast<size_t>(incoming[i] >> 32);
          if (visited[v] != stamp) {
            visited[v] = stamp;
            ++count;
          }
        }
        offsets_[row + 1] = count;
      }
    }

    std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
    columns_.resize(offsets_.back());
    distances_.resize(columns_.size());
    exceptional_distances_.clear();

    const float init_dist = static_cast<float>(2 * width_);
    const float fwidth = static_cast<float>(width_);

    // Pass 2: build sorted CSR columns, initialize distances, and apply 3-subpass positions.
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      std::vector<std::uint32_t> visited(rows_, 0);
      std::vector<std::uint32_t> col_to_idx(rows_);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
      for (size_t row = 0; row < rows_; ++row) {
        const std::uint32_t stamp = static_cast<std::uint32_t>(row + 1);
        const size_t row_start = offsets_[row];
        const size_t row_end = offsets_[row + 1];
        size_t cursor = row_start;
        const size_t base = row * w;
        const int* row_ranks = ranks_.data() + base;

        for (int pos = 0; pos < width_; ++pos) {
          const int id = row_ranks[pos];
          if (visited[id] != stamp) {
            visited[id] = stamp;
            columns_[cursor++] = id;
          }
        }
        const size_t in_begin = incoming_offsets[row];
        const size_t in_end = incoming_offsets[row + 1];
        for (size_t i = in_begin; i < in_end; ++i) {
          const size_t v = kPack32 ? static_cast<size_t>(incoming[i] >> 12)
                                   : static_cast<size_t>(incoming[i] >> 32);
          if (visited[v] != stamp) {
            visited[v] = stamp;
            columns_[cursor++] = static_cast<int>(v);
          }
        }

        std::sort(columns_.begin() + row_start, columns_.begin() + row_end);

        const size_t deg = row_end - row_start;
        int* row_cols = columns_.data() + row_start;
        float* row_dist = distances_.data() + row_start;
        for (size_t idx = 0; idx < deg; ++idx) {
          row_dist[idx] = init_dist;
          col_to_idx[row_cols[idx]] = static_cast<std::uint32_t>(idx);
        }

        // Subpass 1: incoming (v, pos) with v < row in ascending (v, pos) order.
        size_t mid = in_begin;
        for (; mid < in_end; ++mid) {
          const PackedT packed = incoming[mid];
          const size_t v = kPack32 ? static_cast<size_t>(packed >> 12)
                                   : static_cast<size_t>(packed >> 32);
          if (v >= row) break;
          const int pos = kPack32 ? static_cast<int>(packed & 0xFFFu)
                                  : static_cast<int>(packed & 0xFFFFFFFFu);
          float& d = row_dist[col_to_idx[v]];
          d = (d + static_cast<float>(pos)) - fwidth;
        }

        // Subpass 2: outgoing ranks_[row] (diagonal v == row applied twice).
        for (int pos = 0; pos < width_; ++pos) {
          const int v = row_ranks[pos];
          const float fpos = static_cast<float>(pos);
          float& d = row_dist[col_to_idx[v]];
          d = (d + fpos) - fwidth;
          if (static_cast<size_t>(v) == row) {
            d = (d + fpos) - fwidth;
          }
        }

        // Subpass 3: incoming (v, pos) with v > row in ascending (v, pos) order.
        for (size_t i = mid; i < in_end; ++i) {
          const PackedT packed = incoming[i];
          const size_t v = kPack32 ? static_cast<size_t>(packed >> 12)
                                   : static_cast<size_t>(packed >> 32);
          if (v > row) {
            const int pos = kPack32 ? static_cast<int>(packed & 0xFFFu)
                                    : static_cast<int>(packed & 0xFFFFFFFFu);
            float& d = row_dist[col_to_idx[v]];
            d = (d + static_cast<float>(pos)) - fwidth;
          }
        }
      }
    }
  }

  // The initial support is the union of each ranking edge and its reverse.
  // Keep the row structure fixed so the serial in-place updates can overwrite
  // values directly, including explicit zeros.
  void build_support_and_apply_positions() {
    std::vector<size_t> incoming_offsets(rows_ + 1, 0);
    for (int id : ranks_) ++incoming_offsets[static_cast<size_t>(id) + 1];
    std::partial_sum(incoming_offsets.begin(), incoming_offsets.end(), incoming_offsets.begin());

    if (rows_ < (1u << 20) && static_cast<unsigned int>(width_) < (1u << 12)) {
      build_incoming_and_fuse<std::uint32_t>(incoming_offsets);
    } else {
      build_incoming_and_fuse<std::uint64_t>(incoming_offsets);
    }
  }

  size_t cell(size_t row, int col) const {
    const auto end = columns_.begin() + offsets_[row + 1];
    const auto found = std::lower_bound(columns_.begin() + offsets_[row], end, col);
    return found != end && *found == col ? static_cast<size_t>(found - columns_.begin())
                                         : columns_.size();
  }

  static float cohesion_weight(int position) {
    return 1.0f / (static_cast<float>(position) + 1.0f);
  }

  void compute_cohesion(int k) {
    if (k <= 1) {
      cohesion_.assign(rows_, 0.0f);
      return;
    }
    cohesion_.resize(rows_);

    std::vector<float> w(static_cast<size_t>(k));
    float normalization = 0.0f;
    for (int pos = 1; pos < k; ++pos) {
      const float wp = cohesion_weight(pos);
      w[pos] = wp;
      normalization += wp;
    }
    normalization *= static_cast<float>(k);

    const size_t stride = static_cast<size_t>(width_);
    if (k <= 32) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
      for (size_t row = 0; row < rows_; ++row) {
        int topk[32];
        const int* row_ranks = ranks_.data() + row * stride;
        for (int pos = 1; pos <= k; ++pos) {
          topk[pos - 1] = row_ranks[pos];
        }
        float sum = 0.0f;
        for (int neighbor = 1; neighbor <= k; ++neighbor) {
          const int* img_ranks = ranks_.data() + static_cast<size_t>(row_ranks[neighbor]) * stride;
          for (int pos = 1; pos < k; ++pos) {
            const int cand = img_ranks[pos];
            bool hit = false;
            for (int t = 0; t < k; ++t) {
              hit |= (topk[t] == cand);
            }
            if (hit) sum += w[pos];
          }
        }
        cohesion_[row] = sum / normalization;
      }
    } else {
#ifdef _OPENMP
#pragma omp parallel
#endif
      {
        std::vector<std::uint32_t> membership(rows_, 0);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (size_t row = 0; row < rows_; ++row) {
          const std::uint32_t stamp = static_cast<std::uint32_t>(row + 1);
          const int* row_ranks = ranks_.data() + row * stride;
          for (int pos = 1; pos <= k; ++pos) {
            membership[row_ranks[pos]] = stamp;
          }
          float sum = 0.0f;
          for (int neighbor = 1; neighbor <= k; ++neighbor) {
            const int* img_ranks =
                ranks_.data() + static_cast<size_t>(row_ranks[neighbor]) * stride;
            for (int pos = 1; pos < k; ++pos) {
              if (membership[img_ranks[pos]] == stamp) sum += w[pos];
            }
          }
          cohesion_[row] = sum / normalization;
        }
      }
    }
  }

  float mean_cohesion(float previous) const {
    for (float value : cohesion_) previous += value;
    return previous / static_cast<float>(rows_);
  }

  bool continues(float previous, float current) const {
    return current * epsilon_ <= current - previous;
  }

  float distance(size_t index, int row, int col) const {
    if (index != columns_.size()) return distances_[index];
    if (exceptional_distances_.empty()) return 0.0f;
    const auto it = exceptional_distances_.find({row, col});
    return it != exceptional_distances_.end() ? it->second : 0.0f;
  }

  void recommend(int k) {
    const int m = k + 1;
    const size_t mm = static_cast<size_t>(m) * static_cast<size_t>(m);
    std::vector<float> weights(static_cast<size_t>(m));
    for (int pos = 0; pos <= k; ++pos) {
      weights[pos] = 1.0f - static_cast<float>(pos + 1) / (static_cast<float>(k) + 1.0f);
    }
    std::vector<float> wij(mm);
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < m; ++j) {
        wij[static_cast<size_t>(i) * m + j] = weights[i] * weights[j];
      }
    }

    constexpr size_t kBatchSize = 1024;
    const size_t batch_cap = std::min(kBatchSize, rows_);
    std::vector<size_t> batch_idx(batch_cap * mm);
    const size_t sentinel = columns_.size();
    const size_t stride = static_cast<size_t>(width_);
    const int* cols_ptr = columns_.data();

    for (size_t batch_start = 0; batch_start < rows_; batch_start += kBatchSize) {
      const size_t batch_rows = std::min(kBatchSize, rows_ - batch_start);

      // Phase 4a (parallel): resolve idx[i][j] = cell(at(r, i), at(r, j)) once
      // using sorted-target bounded binary search.
#ifdef _OPENMP
#pragma omp parallel
#endif
      {
        std::vector<std::pair<int, int>> targets(static_cast<size_t>(m));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (size_t b = 0; b < batch_rows; ++b) {
          const size_t r = batch_start + b;
          const int* row_ranks = ranks_.data() + r * stride;
          size_t* row_idx = batch_idx.data() + b * mm;

          for (int j = 0; j < m; ++j) {
            targets[j] = {row_ranks[j], j};
          }
          std::sort(targets.begin(), targets.end(),
                    [](const auto& a, const auto& b_item) { return a.first < b_item.first; });

          for (int i = 0; i < m; ++i) {
            const int from = row_ranks[i];
            size_t lo = offsets_[from];
            const size_t hi = offsets_[from + 1];
            for (int p = 0; p < m; ++p) {
              const int to = targets[p].first;
              const int j = targets[p].second;
              lo = static_cast<size_t>(
                  std::lower_bound(cols_ptr + lo, cols_ptr + hi, to) - cols_ptr);
              row_idx[static_cast<size_t>(i) * m + j] =
                  (lo < hi && cols_ptr[lo] == to) ? lo : sentinel;
            }
          }
        }
      }

      // Phase 4b (strictly serial): apply exact in-place updates with 0 binary searches.
      for (size_t b = 0; b < batch_rows; ++b) {
        const size_t row = batch_start + b;
        const float coh = cohesion_[row];
        const size_t* row_idx = batch_idx.data() + b * mm;
        const int* row_ranks = ranks_.data() + row * stride;

        for (int i = 0; i < m; ++i) {
          const int from = row_ranks[i];
          for (int j = 0; j < m; ++j) {
            const size_t forward = row_idx[static_cast<size_t>(i) * m + j];
            if (forward == sentinel && lambda_ >= 0.0 && exceptional_distances_.empty()) {
              continue;
            }
            const int to = row_ranks[j];
            const float weight = wij[static_cast<size_t>(i) * m + j] * coh;
            const float factor = static_cast<float>(1.0 - std::min(1.0, lambda_ * weight));
            const size_t reverse = row_idx[static_cast<size_t>(j) * m + i];
            const float updated = distance(forward, from, to) * factor;
            const float value = std::min(updated, distance(reverse, to, from));
            if (forward != sentinel) {
              distances_[forward] = value;
            } else if (value != 0.0f || std::signbit(value) || !exceptional_distances_.empty()) {
              // An extreme lambda can yield +Inf after narrowing to float, so
              // an implicit zero may turn into NaN. Keep such updates sparse.
              if (value != 0.0f || std::signbit(value)) {
                exceptional_distances_[{from, to}] = value;
              } else {
                exceptional_distances_.erase({from, to});
              }
            }
          }
        }
      }
    }
  }

  void sort_rankings() {
    const size_t stride = static_cast<size_t>(width_);
    const bool has_exceptional = !exceptional_distances_.empty();
    constexpr int kMergeRun = 16;

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      std::vector<float> row_dist(rows_);
      std::vector<std::uint32_t> seen(rows_, 0);
      std::vector<float> scores(stride);
      std::vector<float> tmp_scores(stride);
      std::vector<int> tmp_ids(stride);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (size_t row = 0; row < rows_; ++row) {
        const std::uint32_t stamp = static_cast<std::uint32_t>(row + 1);
        const size_t r_begin = offsets_[row];
        const size_t r_end = offsets_[row + 1];
        for (size_t idx = r_begin; idx < r_end; ++idx) {
          const int col = columns_[idx];
          seen[col] = stamp;
          row_dist[col] = distances_[idx];
        }

        int* ids = ranks_.data() + row * stride;
        bool has_nan = false;
        for (int pos = 0; pos < width_; ++pos) {
          const int id = ids[pos];
          float s;
          if (seen[id] == stamp) {
            s = row_dist[id];
          } else if (!has_exceptional) {
            s = 0.0f;
          } else {
            const auto it = exceptional_distances_.find({static_cast<int>(row), id});
            s = it != exceptional_distances_.end() ? it->second : 0.0f;
          }
          scores[pos] = s;
          has_nan |= std::isnan(s);
        }

        if (has_nan || width_ <= kMergeRun) {
          // Insertion sort also preserves the legacy handling of unordered scores.
          for (int pos = 1; pos < width_; ++pos) {
            const int id = ids[pos];
            const float score = scores[pos];
            int destination = pos;
            while (destination > 0 && scores[destination - 1] > score) {
              scores[destination] = scores[destination - 1];
              ids[destination] = ids[destination - 1];
              --destination;
            }
            scores[destination] = score;
            ids[destination] = id;
          }
        } else {
          for (int start = 0; start < width_; start += kMergeRun) {
            const int end = std::min(start + kMergeRun, width_);
            for (int pos = start + 1; pos < end; ++pos) {
              const int id = ids[pos];
              const float score = scores[pos];
              int destination = pos;
              while (destination > start && scores[destination - 1] > score) {
                scores[destination] = scores[destination - 1];
                ids[destination] = ids[destination - 1];
                --destination;
              }
              scores[destination] = score;
              ids[destination] = id;
            }
          }

          float* s_src = scores.data();
          int* i_src = ids;
          float* s_dst = tmp_scores.data();
          int* i_dst = tmp_ids.data();
          for (int run = kMergeRun; run < width_; run *= 2) {
            for (int left = 0; left < width_; left += 2 * run) {
              const int mid = std::min(left + run, width_);
              const int right = std::min(left + 2 * run, width_);
              if (mid < right && s_src[mid - 1] > s_src[mid]) {
                int p = left;
                int q = mid;
                int out = left;
                while (p < mid && q < right) {
                  if (s_src[p] <= s_src[q]) {
                    s_dst[out] = s_src[p];
                    i_dst[out] = i_src[p];
                    ++p;
                  } else {
                    s_dst[out] = s_src[q];
                    i_dst[out] = i_src[q];
                    ++q;
                  }
                  ++out;
                }
                while (p < mid) {
                  s_dst[out] = s_src[p];
                  i_dst[out] = i_src[p];
                  ++p;
                  ++out;
                }
                while (q < right) {
                  s_dst[out] = s_src[q];
                  i_dst[out] = i_src[q];
                  ++q;
                  ++out;
                }
              } else {
                for (int k = left; k < right; ++k) {
                  s_dst[k] = s_src[k];
                  i_dst[k] = i_src[k];
                }
              }
            }
            std::swap(s_src, s_dst);
            std::swap(i_src, i_dst);
          }
          if (i_src != ids) {
            for (int k = 0; k < width_; ++k) {
              ids[k] = i_src[k];
            }
          }
        }

        const int query_id = static_cast<int>(row);
        if (ids[0] != query_id) {
          std::iter_swap(ids, std::find(ids + 1, ids + width_, query_id));
        }
      }
    }
  }

  const size_t rows_;
  const int width_, initial_k_;
  const double lambda_, epsilon_;
  std::vector<int> ranks_;
  std::vector<float> cohesion_;
  std::vector<size_t> offsets_;
  std::vector<int> columns_;
  std::vector<float> distances_;
  std::map<std::pair<int, int>, float> exceptional_distances_;
};

#endif  // RLRECOM_CORE_HPP
