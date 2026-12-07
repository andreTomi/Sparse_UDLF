#ifndef RLRECOM_CORE_HPP
#define RLRECOM_CORE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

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
    for (size_t row = 0; row < rows_; ++row) {
      bool has_query = false;
      for (int pos = 0; pos < width_; ++pos) {
        const size_t index = row * width_ + pos;
        const auto id = input.get_u32(index);
        if (id >= rows_) throw std::invalid_argument("RLRECOM: ranking ID out of range");
        ranks_[index] = static_cast<int>(id);
        has_query |= id == row;
      }
      if (!has_query) throw std::invalid_argument("RLRECOM: ranking is missing its query ID");
    }
  }

  void run() {
    build_support();
    apply_positions();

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
  int at(size_t row, int pos) const { return ranks_[row * width_ + pos]; }

  // The initial support is the union of each ranking edge and its reverse.
  // Keep the row structure fixed so the serial in-place updates can overwrite
  // values directly, including explicit zeros.
  void build_support() {
    std::vector<size_t> incoming_offsets(rows_ + 1);
    for (int id : ranks_) ++incoming_offsets[static_cast<size_t>(id) + 1];
    std::partial_sum(incoming_offsets.begin(), incoming_offsets.end(), incoming_offsets.begin());

    auto next = incoming_offsets;
    std::vector<int> incoming(ranks_.size());
    for (size_t row = 0; row < rows_; ++row) {
      for (int pos = 0; pos < width_; ++pos)
        incoming[next[at(row, pos)]++] = static_cast<int>(row);
    }

    std::vector<size_t> visited(rows_, rows_);
    const auto visit_row = [&](size_t row, const auto& emit) {
      const auto visit = [&](int id) {
        if (visited[id] == row) return;
        visited[id] = row;
        emit(id);
      };
      for (int pos = 0; pos < width_; ++pos) visit(at(row, pos));
      for (size_t i = incoming_offsets[row]; i < incoming_offsets[row + 1]; ++i)
        visit(incoming[i]);
    };

    offsets_.assign(rows_ + 1, 0);
    for (size_t row = 0; row < rows_; ++row) {
      size_t count = 0;
      visit_row(row, [&](int) { ++count; });
      offsets_[row + 1] = offsets_[row] + count;
    }

    columns_.resize(offsets_.back());
    std::fill(visited.begin(), visited.end(), rows_);
    for (size_t row = 0; row < rows_; ++row) {
      size_t cursor = offsets_[row];
      visit_row(row, [&](int id) { columns_[cursor++] = id; });
      std::sort(columns_.begin() + offsets_[row], columns_.begin() + cursor);
    }
    distances_.assign(columns_.size(), static_cast<float>(2 * width_));
    exceptional_distances_.clear();
  }

  size_t cell(size_t row, int col) const {
    const auto end = columns_.begin() + offsets_[row + 1];
    const auto found = std::lower_bound(columns_.begin() + offsets_[row], end, col);
    return found != end && *found == col ? found - columns_.begin() : columns_.size();
  }

  void apply_positions() {
    for (size_t row = 0; row < rows_; ++row) {
      for (int pos = 0; pos < width_; ++pos) {
        const int image = at(row, pos);
        auto& forward = distances_[cell(row, image)];
        auto& reverse = distances_[cell(image, static_cast<int>(row))];
        forward = forward + pos - width_;
        reverse = reverse + pos - width_;
      }
    }
  }

  static float cohesion_weight(int position) {
    return 1.0f / (static_cast<float>(position) + 1.0f);
  }

  void compute_cohesion(int k) {
    cohesion_.assign(rows_, 0.0f);
    if (k <= 1) return;

    float normalization = 0.0f;
    for (int pos = 1; pos < k; ++pos) normalization += cohesion_weight(pos);
    normalization *= static_cast<float>(k);

    std::vector<size_t> membership(rows_, rows_);
    for (size_t row = 0; row < rows_; ++row) {
      for (int pos = 1; pos <= k; ++pos) membership[at(row, pos)] = row;
      float sum = 0.0f;
      for (int neighbor = 1; neighbor <= k; ++neighbor) {
        const int image = at(row, neighbor);
        for (int pos = 1; pos < k; ++pos) {
          if (membership[at(image, pos)] == row) sum += cohesion_weight(pos);
        }
      }
      cohesion_[row] = sum / normalization;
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
    std::vector<float> weights(static_cast<size_t>(k) + 1);
    for (int pos = 0; pos <= k; ++pos) {
      weights[pos] = 1.0f - static_cast<float>(pos + 1) / (static_cast<float>(k) + 1.0f);
    }
    for (size_t row = 0; row < rows_; ++row) {
      for (int i = 0; i <= k; ++i) {
        const int from = at(row, i);
        for (int j = 0; j <= k; ++j) {
          const int to = at(row, j);
          const float weight = (weights[i] * weights[j]) * cohesion_[row];
          const float factor = static_cast<float>(1.0 - std::min(1.0, lambda_ * weight));
          const size_t forward = cell(from, to);
          const size_t reverse = cell(to, from);
          const float updated = distance(forward, from, to) * factor;
          const float value = std::min(updated, distance(reverse, to, from));
          if (forward != columns_.size()) {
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

  void sort_rankings() {
    std::vector<float> scores(width_);
    for (size_t row = 0; row < rows_; ++row) {
      auto ids = ranks_.begin() + row * width_;
      for (int pos = 0; pos < width_; ++pos) {
        scores[pos] = distance(cell(row, ids[pos]), static_cast<int>(row), ids[pos]);
      }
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
      std::iter_swap(ids, std::find(ids, ids + width_, static_cast<int>(row)));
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
