#ifndef CONTEXTRR_CORE_HPP
#define CONTEXTRR_CORE_HPP

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "RkView.hpp"

// Parallel numerical port of the single-descriptor CONTEXTRR path. Rankings and
// distances are complete N*N arrays (both are consumed/emitted by the method);
// the weight matrix is a dense flat N*N array initialized to 1.0f.
class ContextRRCore {
 public:
  struct TraceObserver {
    // Effective weight matrix after context processing (implicit cells are 1).
    std::function<void(int iteration, std::size_t row, std::size_t column,
                       float value)> weight_ready;
    // Final distance matrix, row-major, after symmetric normalization.
    std::function<void(int iteration, std::size_t row, std::size_t column,
                       float value)> distance_updated;
    std::function<void(int iteration, const RkView&)> pre_sort_ranks;
    std::function<void(int iteration, const RkView&)> sorted_ranks;
  };

  ContextRRCore(const RkView& input, std::size_t n, int l, int k,
                int iterations, bool optimizations)
      : n_(n), l_(l), k_(k), iterations_(iterations),
        optimizations_(optimizations), count_(checked_count(n)) {
    if (input.is_null() || input.size() != count_)
      throw std::invalid_argument("CONTEXTRR: input ranking size must be N*N");
    if (n_ == 0 || n_ > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("CONTEXTRR: N must be in [1, INT_MAX]");
    if (iterations_ < 0)
      throw std::invalid_argument("CONTEXTRR: T cannot be negative");
    if (l_ < 3 || static_cast<std::size_t>(l_) > n_)
      throw std::invalid_argument("CONTEXTRR: require 3 <= L <= N");
    if (k_ < 1 || static_cast<std::size_t>(k_) >= n_)
      throw std::invalid_argument("CONTEXTRR: require 1 <= K < N");
    if (k_ > l_ - 1)
      throw std::invalid_argument("CONTEXTRR: require K < L");

    ranks_.resize(count_);
    distances_ = std::make_unique_for_overwrite<float[]>(count_);

    std::atomic<bool> invalid{false};
    #pragma omp parallel
    {
      std::vector<std::uint32_t> seen(n_, 0);
      std::uint32_t gen = 0;
      #pragma omp for schedule(static)
      for (std::ptrdiff_t row_s = 0; row_s < static_cast<std::ptrdiff_t>(n_); ++row_s) {
        if (invalid.load(std::memory_order_relaxed)) continue;
        const std::size_t row = static_cast<std::size_t>(row_s);
        ++gen;
        if (gen == 0) {
          std::fill(seen.begin(), seen.end(), std::uint32_t{0});
          gen = 1;
        }
        const std::size_t base = row * n_;
        for (std::size_t pos = 0; pos < n_; ++pos) {
          const std::uint32_t id_val = input.get_u32(base + pos);
          if (id_val >= n_ || seen[id_val] == gen) {
            invalid.store(true, std::memory_order_relaxed);
            break;
          }
          seen[id_val] = gen;
          ranks_[base + pos] = static_cast<int>(id_val);
          distances_[base + id_val] = static_cast<float>(pos);
        }
      }
    }
    if (invalid.load(std::memory_order_relaxed))
      throw std::invalid_argument("CONTEXTRR: each input row must be a permutation of [0,N)");

    weights_.resize(count_, 1.0f);

    // Legacy stores sqrt(2*L*L) in unsigned int, truncating toward zero.
    max_hip_ = static_cast<unsigned int>(std::sqrt(2.0 * l_ * l_));
    l2_ = static_cast<std::size_t>(l_) * static_cast<std::size_t>(l_);

    hip_ratio_.resize(l2_);
    const float max_hip_f = static_cast<float>(max_hip_);
    for (int i = 0; i < l_; ++i) {
      const double di2 = std::pow(static_cast<double>(i + 1), 2.0);
      const std::size_t li = static_cast<std::size_t>(l_) * static_cast<std::size_t>(i);
      for (int j = 0; j < l_; ++j) {
        const float distance_from_origin = static_cast<float>(
            std::sqrt(di2 + std::pow(static_cast<double>(j + 1), 2.0)));
        hip_ratio_[li + static_cast<std::size_t>(j)] = max_hip_f / distance_from_origin;
      }
    }

    // The non-optimized legacy path scans a fixed increment buffer and skips
    // entries whose flat index equals nullImg=5*N*K*L*L+1. That sentinel can
    // collide with a real matrix cell for small K,L and sufficiently large N.
    // Compute it only when it is a valid matrix index, using bounded products.
    const std::size_t bound = count_ > 1 ? (count_ - 2) / n_ : 0;
    std::size_t factor = static_cast<std::size_t>(k_);
    if (factor <= bound / 5) {
      factor *= 5;
      if (l2_ <= bound / factor) {
        factor *= l2_;
        sentinel_index_ = n_ * factor + 1;
      }
    }
  }

  void set_trace_observer(TraceObserver observer) {
    observer_ = std::move(observer);
  }

  void run() {
    constexpr std::size_t batch_size = 64;
    const std::size_t words_per_image = (l2_ + 63) / 64;
    const std::size_t k_sz = static_cast<std::size_t>(k_);
    std::vector<std::uint64_t> batch_bits;
    if (iterations_ > 0) {
      batch_bits.resize(batch_size * k_sz * words_per_image);
    }

    for (int iteration = 1; iteration <= iterations_; ++iteration) {
      current_iteration_ = iteration;
      if (iteration > 1) {
        #pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(count_); ++i) {
          weights_[static_cast<std::size_t>(i)] = 1.0f;
        }
      }

      for (std::size_t row_begin = 0; row_begin < n_; row_begin += batch_size) {
        const std::size_t row_end = std::min(row_begin + batch_size, n_);
        const std::size_t batch_rows = row_end - row_begin;
        const std::size_t total_tasks = batch_rows * k_sz;

        #pragma omp parallel
        {
          std::vector<std::uint8_t> image(l2_);
          #pragma omp for schedule(dynamic, 16)
          for (std::ptrdiff_t task_s = 0;
               task_s < static_cast<std::ptrdiff_t>(total_tasks); ++task_s) {
            const std::size_t task = static_cast<std::size_t>(task_s);
            const std::size_t r_local = task / k_sz;
            const int p_k = static_cast<int>(task % k_sz);
            const std::size_t row = row_begin + r_local;
            process_context_phase_a(row, p_k, image.data(),
                                    &batch_bits[task * words_per_image],
                                    words_per_image);
          }
        }

        for (std::size_t r_local = 0; r_local < batch_rows; ++r_local) {
          const std::size_t row = row_begin + r_local;
          for (int p_k = 0; p_k < k_; ++p_k) {
            const std::size_t task = r_local * k_sz + static_cast<std::size_t>(p_k);
            process_context_phase_b(row, p_k, &batch_bits[task * words_per_image],
                                    words_per_image);
          }
        }
      }

      if (observer_.weight_ready) {
        for (std::size_t row = 0; row < n_; ++row)
          for (std::size_t col = 0; col < n_; ++col)
            observer_.weight_ready(iteration, row, col, weight(row, col));
      }

      const float max_distance =
          (iteration == 1) ? static_cast<float>(n_ - 1) : 2.0f;
      update_distances(max_distance);
      if (observer_.pre_sort_ranks)
        observer_.pre_sort_ranks(iteration, rank_view());
      sort_rankings();
      if (observer_.sorted_ranks)
        observer_.sorted_ranks(iteration, rank_view());
    }
  }

  const std::vector<int>& result() const noexcept { return ranks_; }

 private:
  static std::size_t checked_count(std::size_t n) {
    if (n && n > std::numeric_limits<std::size_t>::max() / n)
      throw std::invalid_argument("CONTEXTRR: N*N overflows size_t");
    return n * n;
  }

  RkView rank_view() noexcept { return RkView(ranks_); }
  float weight(std::size_t row, std::size_t col) const noexcept {
    return weights_[row * n_ + col];
  }
  void add_weight(std::size_t row, std::size_t col, float amount) noexcept {
    const std::size_t index = row * n_ + col;
    // processMatrixWUpdates() applies this sentinel test only in the default
    // buffered mode. The optimized legacy path updates W directly.
    if (!optimizations_ && index == sentinel_index_) return;
    weights_[index] += amount;
  }
  int id(std::size_t row, std::size_t pos) const noexcept {
    return ranks_[row * n_ + pos];
  }

  void process_context_phase_a(std::size_t row, int p_k, std::uint8_t* image,
                               std::uint64_t* dst_bits,
                               std::size_t words_per_image) const noexcept {
    const std::size_t image_k = static_cast<std::size_t>(id(row, static_cast<std::size_t>(p_k + 1)));
    const int* rk_row = &ranks_[row * n_];
    const int* rk_k = &ranks_[image_k * n_];

    float max_value = 0.0f, average = 0.0f;
    unsigned int samples = 0;
    const std::size_t x_1a = static_cast<std::size_t>(rk_row[1]);
    const float* dist_x1a = &distances_[x_1a * n_];
    for (int j = 1; j < l_; ++j) {
      const std::size_t y = static_cast<std::size_t>(rk_k[j]);
      const float value = dist_x1a[y];
      ++samples;
      if (max_value < value) max_value = value;
      average += value;
    }
    average = average / static_cast<float>(samples);
    const unsigned int threshold = static_cast<unsigned int>((average / max_value) * 255.0f);

    for (int i = 0; i < l_; ++i) {
      const std::size_t li = static_cast<std::size_t>(l_) * static_cast<std::size_t>(i);
      const std::size_t x = static_cast<std::size_t>(rk_row[i]);
      const float* dist_x = &distances_[x * n_];
      for (int j = 0; j < l_; ++j) {
        const std::size_t y = static_cast<std::size_t>(rk_k[j]);
        const float value = dist_x[y] / max_value;
        const unsigned int scaled = static_cast<unsigned int>(value * 255.0f);
        image[li + static_cast<std::size_t>(j)] =
            scaled > threshold ? std::uint8_t{1} : std::uint8_t{0};
      }
    }

    // Exact raster-order sliding-window 3x3 filter: later windows see the
    // already-filtered values from earlier positions.
    constexpr unsigned int half_i = 5;
    const std::size_t l_sz = static_cast<std::size_t>(l_);
    for (int i = 1; i <= l_ - 2; ++i) {
      const std::size_t row_prev = static_cast<std::size_t>(i - 1) * l_sz;
      const std::size_t row_curr = static_cast<std::size_t>(i) * l_sz;
      const std::size_t row_next = static_cast<std::size_t>(i + 1) * l_sz;
      unsigned int c0 = image[row_prev] + image[row_curr] + image[row_next];
      unsigned int c1 = image[row_prev + 1] + image[row_curr + 1] + image[row_next + 1];
      for (int j = 1; j <= l_ - 2; ++j) {
        const std::size_t jp1 = static_cast<std::size_t>(j + 1);
        const unsigned int c2 = image[row_prev + jp1] + image[row_curr + jp1] + image[row_next + jp1];
        const unsigned int count = c0 + c1 + c2;
        const std::uint8_t old_val = image[row_curr + static_cast<std::size_t>(j)];
        const std::uint8_t new_val = count >= half_i - 1 ? std::uint8_t{1} : std::uint8_t{0};
        image[row_curr + static_cast<std::size_t>(j)] = new_val;
        c0 = c1 + new_val - old_val;
        c1 = c2;
      }
    }

    std::size_t idx = 0;
    for (std::size_t w = 0; w < words_per_image; ++w) {
      std::uint64_t mask = 0;
      const std::size_t end = std::min(idx + 64, l2_);
      for (std::size_t b = 0; idx < end; ++idx, ++b) {
        if (image[idx] == 0) mask |= (std::uint64_t{1} << b);
      }
      dst_bits[w] = mask;
    }
  }

  void process_context_phase_b(std::size_t row, int p_k,
                               const std::uint64_t* src_bits,
                               std::size_t words_per_image) noexcept {
    const std::size_t image_k = static_cast<std::size_t>(id(row, static_cast<std::size_t>(p_k + 1)));
    const int* rk_row = &ranks_[row * n_];
    const int* rk_k = &ranks_[image_k * n_];
    const float weight = static_cast<float>(k_ - p_k);
    const std::size_t l_sz = static_cast<std::size_t>(l_);

    for (std::size_t w = 0; w < words_per_image; ++w) {
      std::uint64_t mask = src_bits[w];
      while (mask != 0) {
        const unsigned bit = static_cast<unsigned>(std::countr_zero(mask));
        mask &= (mask - 1);
        const std::size_t idx = w * 64 + bit;
        const std::size_t i = idx / l_sz;
        const std::size_t j = idx % l_sz;
        const std::size_t x = static_cast<std::size_t>(rk_row[i]);
        const std::size_t y = static_cast<std::size_t>(rk_k[j]);
        const float base = weight * hip_ratio_[idx];
        const float quarter = base * 0.25f;
        add_weight(x, y, base);
        add_weight(row, x, quarter);
        add_weight(row, y, quarter);
        add_weight(image_k, x, quarter);
        add_weight(image_k, y, quarter);
      }
    }
  }

  float transformed(std::size_t row, std::size_t col, float max_distance) const noexcept {
    const float w = weight(row, col);
    if (w == 1.0f) return 1.0f + distances_[row * n_ + col] / max_distance;
    return (1.0f / w) * 2.0f;
  }

  void update_distances(float max_distance) {
    constexpr std::size_t tile_size = 64;
    const std::size_t num_tiles = (n_ + tile_size - 1) / tile_size;
    const std::size_t total_tiles = num_tiles * (num_tiles + 1) / 2;

    #pragma omp parallel for schedule(dynamic, 1)
    for (std::ptrdiff_t k_s = 0; k_s < static_cast<std::ptrdiff_t>(total_tiles); ++k_s) {
      const std::size_t k_rev = total_tiles - 1 - static_cast<std::size_t>(k_s);
      std::size_t rev_ti = static_cast<std::size_t>(
          std::floor((-1.0 + std::sqrt(1.0 + 8.0 * static_cast<double>(k_rev))) * 0.5));
      while ((rev_ti + 1) * (rev_ti + 2) / 2 <= k_rev) ++rev_ti;
      while (rev_ti * (rev_ti + 1) / 2 > k_rev) --rev_ti;
      const std::size_t ti = num_tiles - 1 - rev_ti;
      const std::size_t tj = ti + (k_rev - rev_ti * (rev_ti + 1) / 2);

      const std::size_t r_begin = ti * tile_size;
      const std::size_t r_end = std::min(r_begin + tile_size, n_);
      if (ti == tj) {
        for (std::size_t row = r_begin; row < r_end; ++row) {
          distances_[row * n_ + row] = 0.0f;
          for (std::size_t col = row + 1; col < r_end; ++col) {
            const float xy = transformed(row, col, max_distance);
            const float yx = transformed(col, row, max_distance);
            const float value = std::min(xy, yx);
            distances_[row * n_ + col] = value;
            distances_[col * n_ + row] = value;
          }
        }
      } else {
        const std::size_t c_begin = tj * tile_size;
        const std::size_t c_end = std::min(c_begin + tile_size, n_);
        for (std::size_t row = r_begin; row < r_end; ++row) {
          for (std::size_t col = c_begin; col < c_end; ++col) {
            const float xy = transformed(row, col, max_distance);
            const float yx = transformed(col, row, max_distance);
            const float value = std::min(xy, yx);
            distances_[row * n_ + col] = value;
            distances_[col * n_ + row] = value;
          }
        }
      }
    }

    if (observer_.distance_updated) {
      const int iteration = current_iteration_;
      for (std::size_t row = 0; row < n_; ++row)
        for (std::size_t col = 0; col < n_; ++col)
          observer_.distance_updated(iteration, row, col, distances_[row * n_ + col]);
    }
  }

  void insertion_sort_row(std::size_t row, std::vector<float>& values) {
    const std::size_t base = row * n_;
    for (std::size_t pos = 0; pos < n_; ++pos)
      values[pos] = distances_[base + static_cast<std::size_t>(ranks_[base + pos])];
    for (std::size_t pos = 1; pos < n_; ++pos) {
      const float key_value = values[pos];
      const int key_id = ranks_[base + pos];
      std::size_t i = pos;
      while (i > 0 && values[i - 1] > key_value) {
        values[i] = values[i - 1];
        ranks_[base + i] = ranks_[base + i - 1];
        --i;
      }
      values[i] = key_value;
      ranks_[base + i] = key_id;
    }
    std::size_t self = 0;
    while (self < n_ && ranks_[base + self] != static_cast<int>(row)) ++self;
    if (self < n_ && self > 0) std::swap(ranks_[base], ranks_[base + self]);
  }

  void sort_rankings() {
    #pragma omp parallel
    {
      std::vector<float> values_fallback;
      std::vector<std::uint32_t> keys_a(n_), keys_b(n_);
      std::vector<int> ids_a(n_), ids_b(n_);

      #pragma omp for schedule(static)
      for (std::ptrdiff_t row_s = 0; row_s < static_cast<std::ptrdiff_t>(n_); ++row_s) {
        const std::size_t row = static_cast<std::size_t>(row_s);
        if (n_ <= 32) {
          if (values_fallback.empty()) values_fallback.resize(n_);
          insertion_sort_row(row, values_fallback);
          continue;
        }

        const std::size_t base = row * n_;
        std::size_t counts[4][256] = {};
        bool has_nan = false;

        for (std::size_t pos = 0; pos < n_; ++pos) {
          const int r_id = ranks_[base + pos];
          const float val = distances_[base + static_cast<std::size_t>(r_id)];
          std::uint32_t bits = std::bit_cast<std::uint32_t>(val);
          if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            has_nan = true;
            break;
          }
          if (bits == 0x80000000u) bits = 0u;
          const std::uint32_t mask = (bits >> 31) ? 0xFFFFFFFFu : 0x80000000u;
          const std::uint32_t key = bits ^ mask;
          keys_a[pos] = key;
          ids_a[pos] = r_id;
          ++counts[0][key & 0xFFu];
          ++counts[1][(key >> 8) & 0xFFu];
          ++counts[2][(key >> 16) & 0xFFu];
          ++counts[3][(key >> 24) & 0xFFu];
        }

        if (has_nan) {
          if (values_fallback.empty()) values_fallback.resize(n_);
          insertion_sort_row(row, values_fallback);
          continue;
        }

        std::size_t offsets[256];

        // Pass 0: shift 0 (keys_a, ids_a -> keys_b, ids_b)
        {
          std::size_t sum = 0;
          for (std::size_t b = 0; b < 256; ++b) {
            offsets[b] = sum;
            sum += counts[0][b];
          }
          for (std::size_t pos = 0; pos < n_; ++pos) {
            const std::uint32_t key = keys_a[pos];
            const std::size_t dst = offsets[key & 0xFFu]++;
            keys_b[dst] = key;
            ids_b[dst] = ids_a[pos];
          }
        }

        // Pass 1: shift 8 (keys_b, ids_b -> keys_a, ids_a)
        {
          std::size_t sum = 0;
          for (std::size_t b = 0; b < 256; ++b) {
            offsets[b] = sum;
            sum += counts[1][b];
          }
          for (std::size_t pos = 0; pos < n_; ++pos) {
            const std::uint32_t key = keys_b[pos];
            const std::size_t dst = offsets[(key >> 8) & 0xFFu]++;
            keys_a[dst] = key;
            ids_a[dst] = ids_b[pos];
          }
        }

        // Pass 2: shift 16 (keys_a, ids_a -> keys_b, ids_b)
        {
          std::size_t sum = 0;
          for (std::size_t b = 0; b < 256; ++b) {
            offsets[b] = sum;
            sum += counts[2][b];
          }
          for (std::size_t pos = 0; pos < n_; ++pos) {
            const std::uint32_t key = keys_a[pos];
            const std::size_t dst = offsets[(key >> 16) & 0xFFu]++;
            keys_b[dst] = key;
            ids_b[dst] = ids_a[pos];
          }
        }

        // Pass 3: shift 24 (keys_b, ids_b -> ranks_[base + dst]), fusing self tracking
        {
          std::size_t sum = 0;
          for (std::size_t b = 0; b < 256; ++b) {
            offsets[b] = sum;
            sum += counts[3][b];
          }
          std::size_t self = n_;
          const int self_id = static_cast<int>(row);
          for (std::size_t pos = 0; pos < n_; ++pos) {
            const std::size_t dst = offsets[(keys_b[pos] >> 24) & 0xFFu]++;
            const int r_id = ids_b[pos];
            ranks_[base + dst] = r_id;
            if (r_id == self_id) self = dst;
          }
          if (self < n_ && self > 0) std::swap(ranks_[base], ranks_[base + self]);
        }
      }
    }
  }

  std::size_t n_, count_, l2_ = 0;
  std::size_t sentinel_index_ = std::numeric_limits<std::size_t>::max();
  int l_, k_, iterations_;
  bool optimizations_;
  unsigned int max_hip_ = 0;
  int current_iteration_ = 0;
  std::vector<int> ranks_;
  std::unique_ptr<float[]> distances_;
  std::vector<float> weights_;
  std::vector<float> hip_ratio_;
  TraceObserver observer_;
};

#endif  // CONTEXTRR_CORE_HPP
