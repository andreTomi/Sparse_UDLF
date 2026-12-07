#ifndef CONTEXTRR_CORE_HPP
#define CONTEXTRR_CORE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "RkView.hpp"

// Serial numerical port of the single-descriptor CONTEXTRR path. Rankings and
// distances are complete N*N arrays (both are consumed/emitted by the method);
// the weight matrix uses implicit 1.0 values and stores only touched cells.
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
    distances_.assign(count_, 0.0f);
    std::vector<std::uint8_t> seen(n_);
    for (std::size_t row = 0; row < n_; ++row) {
      std::fill(seen.begin(), seen.end(), std::uint8_t{0});
      for (std::size_t pos = 0; pos < n_; ++pos) {
        const std::uint32_t id = input.get_u32(row * n_ + pos);
        if (id >= n_ || seen[id])
          throw std::invalid_argument("CONTEXTRR: each input row must be a permutation of [0,N)");
        seen[id] = 1;
        ranks_[row * n_ + pos] = static_cast<int>(id);
        distances_[row * n_ + id] = static_cast<float>(pos);
      }
    }
    // Legacy stores sqrt(2*L*L) in unsigned int, truncating toward zero.
    max_hip_ = static_cast<unsigned int>(std::sqrt(2.0 * l_ * l_));
    l2_ = static_cast<std::size_t>(l_) * static_cast<std::size_t>(l_);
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
    for (int iteration = 1; iteration <= iterations_; ++iteration) {
      current_iteration_ = iteration;
      weights_.clear();
      for (int row = 0; row < static_cast<int>(n_); ++row)
        for (int neighbor = 0; neighbor < k_; ++neighbor)
          process_context(row, neighbor);
      if (observer_.weight_ready) {
        for (std::size_t row = 0; row < n_; ++row)
          for (std::size_t col = 0; col < n_; ++col)
            observer_.weight_ready(iteration, row, col, weight(row, col));
      }

      float max_distance = 2.0f;
      if (iteration == 1) {
        max_distance = 0.0f;
        for (float value : distances_) max_distance = std::max(value, max_distance);
      }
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
  std::uint64_t key(std::size_t row, std::size_t col) const noexcept {
    return static_cast<std::uint64_t>(row) * n_ + col;
  }
  float weight(std::size_t row, std::size_t col) const {
    const auto found = weights_.find(key(row, col));
    return found == weights_.end() ? 1.0f : found->second;
  }
  void add_weight(std::size_t row, std::size_t col, float amount) {
    const std::uint64_t index = key(row, col);
    // processMatrixWUpdates() applies this sentinel test only in the default
    // buffered mode. The optimized legacy path updates W directly.
    if (!optimizations_ && index == sentinel_index_) return;
    const auto found = weights_.find(index);
    if (found == weights_.end()) {
      const float updated = 1.0f + amount;
      if (updated != 1.0f) weights_.emplace(index, updated);
    } else {
      found->second += amount;
    }
  }
  int id(std::size_t row, std::size_t pos) const {
    return ranks_[row * n_ + pos];
  }

  void process_context(int p_n, int p_k) {
    const std::size_t row = static_cast<std::size_t>(p_n);
    const std::size_t image_k = static_cast<std::size_t>(id(row, p_k + 1));
    const std::size_t row_k = image_k * n_;

    float max_value = 0.0f, average = 0.0f;
    unsigned int samples = 0;
    for (int j = 1; j < l_; ++j) {
      const std::size_t x = static_cast<std::size_t>(id(row, 1));
      const std::size_t y = static_cast<std::size_t>(id(image_k, j));
      const float value = distances_[x * n_ + y];
      ++samples;
      if (max_value < value) max_value = value;
      average += value;
    }
    average = average / static_cast<float>(samples);
    const unsigned int threshold = static_cast<unsigned int>((average / max_value) * 255.0f);

    std::vector<unsigned int> image(l2_);
    std::size_t li = 0;
    for (int i = 0; i < l_; ++i) {
      li = static_cast<std::size_t>(l_) * i;
      for (int j = 0; j < l_; ++j) {
        const std::size_t x = static_cast<std::size_t>(id(row, i));
        const std::size_t y = static_cast<std::size_t>(id(image_k, j));
        const float value = distances_[x * n_ + y] / max_value;
        image[li + j] = static_cast<unsigned int>(value * 255.0f);
        image[li + j] = image[li + j] > threshold ? 1u : 0u;
      }
    }

    // The original filter overwrites in raster order; later windows see the
    // already-filtered values from earlier positions.
    constexpr unsigned int half_h = 1, half_i = 5;
    for (int i = 1; i <= l_ - 2; ++i) {
      li = static_cast<std::size_t>(l_) * i;
      for (int j = 1; j <= l_ - 2; ++j) {
        unsigned int count = 0;
        for (int m = i - 1; m <= i + 1; ++m)
          for (int q = j - 1; q <= j + 1; ++q)
            count += image[static_cast<std::size_t>(m) * l_ + q];
        image[li + j] = count >= half_i - 1 ? 1u : 0u;
      }
    }

    const float weight = static_cast<float>(k_ - p_k);
    for (int i = 0; i < l_; ++i) {
      li = static_cast<std::size_t>(l_) * i;
      for (int j = 0; j < l_; ++j) {
        if (image[li + j] != 0) continue;
        const std::size_t x = static_cast<std::size_t>(id(row, i));
        const std::size_t y = static_cast<std::size_t>(id(image_k, j));
        const float distance_from_origin = std::sqrt(
            std::pow(static_cast<double>(i + 1), 2.0) +
            std::pow(static_cast<double>(j + 1), 2.0));
        const float base = weight * (static_cast<float>(max_hip_) / distance_from_origin);
        const float quarter = base / 4.0f;
        add_weight(x, y, base);
        add_weight(row, x, quarter);
        add_weight(row, y, quarter);
        add_weight(image_k, x, quarter);
        add_weight(image_k, y, quarter);
      }
    }
  }

  float transformed(std::size_t row, std::size_t col, float max_distance) const {
    const float w = weight(row, col);
    if (w == 1.0f) return 1.0f + distances_[row * n_ + col] / max_distance;
    return (1.0f / w) * 2.0f;
  }
  void emit_distance(std::size_t row, std::size_t col, float value, int iteration) {
    if (observer_.distance_updated)
      observer_.distance_updated(iteration, row, col, value);
  }
  void update_distances(float max_distance) {
    if (optimizations_) {
      for (std::size_t row = 0; row < n_; ++row) {
        for (std::size_t col = row + 1; col < n_; ++col) {
          const float xy = transformed(row, col, max_distance);
          const float yx = transformed(col, row, max_distance);
          const float value = std::min(xy, yx);
          distances_[row * n_ + col] = value;
          distances_[col * n_ + row] = value;
        }
        distances_[row * n_ + row] = 0.0f;
      }
    } else {
      for (std::size_t row = 0; row < n_; ++row)
        for (std::size_t col = 0; col < n_; ++col)
          distances_[row * n_ + col] = row == col ? 0.0f : transformed(row, col, max_distance);
      for (std::size_t row = 0; row < n_; ++row) {
        for (std::size_t col = 0; col < n_; ++col) {
          const float value = std::min(distances_[row * n_ + col], distances_[col * n_ + row]);
          distances_[row * n_ + col] = value;
          distances_[col * n_ + row] = value;
        }
      }
    }
    const int iteration = current_iteration_;
    for (std::size_t row = 0; row < n_; ++row)
      for (std::size_t col = 0; col < n_; ++col)
        emit_distance(row, col, distances_[row * n_ + col], iteration);
  }

  void sort_rankings() {
    std::vector<float> values(n_);
    for (std::size_t row = 0; row < n_; ++row) {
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
  }

  std::size_t n_, count_, l2_ = 0;
  std::size_t sentinel_index_ = std::numeric_limits<std::size_t>::max();
  int l_, k_, iterations_;
  bool optimizations_;
  unsigned int max_hip_ = 0;
  int current_iteration_ = 0;
  std::vector<int> ranks_;
  std::vector<float> distances_;
  std::unordered_map<std::uint64_t, float> weights_;
  TraceObserver observer_;
};

#endif  // CONTEXTRR_CORE_HPP
