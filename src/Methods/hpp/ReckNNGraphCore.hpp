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

#ifdef _OPENMP
#include <omp.h>
#endif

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
                  double epsilon, bool record_trace = true)
      : n_(n),
        width_(width),
        initial_k_(k),
        epsilon_(epsilon),
        record_trace_(record_trace) {
    const std::size_t count = check_dimensions(n, width, k);
    if (input.is_null() || input.size() != count)
      throw std::invalid_argument("RECKNNGRAPH: input ranking size must be N*L");
    ranks_.resize(count);
    if (!record_trace_) {
      next_ranks_.resize(count);
    }
    constexpr std::uint32_t kUnseen = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> seen_at(n_, kUnseen);
    for (std::size_t row = 0; row < n_; ++row) {
      const auto row_u32 = static_cast<std::uint32_t>(row);
      const std::size_t row_base = row * static_cast<std::size_t>(width_);
      for (int pos = 0; pos < width_; ++pos) {
        const std::uint32_t id = input.get_u32(row_base + static_cast<std::size_t>(pos));
        if (id >= n_) throw std::invalid_argument("RECKNNGRAPH: ranking ID out of range");
        if (seen_at[id] == row_u32)
          throw std::invalid_argument("RECKNNGRAPH: duplicate ranking IDs make the legacy candidate buffer unsafe");
        seen_at[id] = row_u32;
        if (id == row && pos != 0)
          throw std::invalid_argument("RECKNNGRAPH: self ID after rank 0 makes the legacy candidate buffer unsafe");
        ranks_[row_base + static_cast<std::size_t>(pos)] = id;
      }
      // Legacy sort seeds self even when absent from the input row.
    }
  }

  void run() {
    double conv_score = 0.0;
    double prev_conv_score = 0.0;
    double diff_conv_score = 0.0;
    int k = initial_k_;

    std::vector<double> iter_scores;
    std::vector<float> sq_scores;
    std::vector<std::size_t> csr_offsets;
    std::vector<std::size_t> csr_cursor;
    std::vector<CsrEntry> csr_entries;

    for (;;) {
      // The reference reads positions [0..knn]. It increments knn to K, so
      // K==L would read one item past a ranking row.
      if (k > width_)
        throw std::runtime_error("RECKNNGRAPH: convergence continued past K=L; next iteration would read beyond the ranking row");

      // Phase 1A: O(N * k^2) difference-array clique scoring, OpenMP parallel over row.
      const int num_knn = (k > 1) ? (k - 1) : 0;
      const std::size_t total_scores = n_ * static_cast<std::size_t>(num_knn);
      iter_scores.resize(total_scores);
      sq_scores.resize(total_scores);

      if (num_knn > 0) {
        const std::size_t stride = static_cast<std::size_t>(width_);
        const std::size_t k_u = static_cast<std::size_t>(k);
        const std::size_t num_knn_u = static_cast<std::size_t>(num_knn);

#pragma omp parallel
        {
          std::vector<int> rank_of(n_, -1);
          std::vector<std::uint64_t> delta(k_u + 1, 0);

#pragma omp for schedule(dynamic, 64)
          for (std::size_t row = 0; row < n_; ++row) {
            const std::uint32_t* row_ptr = &ranks_[row * stride];
            for (int r = 0; r < k; ++r) {
              rank_of[row_ptr[r]] = r;
            }
            std::fill(delta.begin(), delta.end(), 0);

            for (int i = 0; i < k; ++i) {
              const std::uint32_t* img1_ptr = &ranks_[static_cast<std::size_t>(row_ptr[i]) * stride];
              for (int j = 0; j < k; ++j) {
                const int r = rank_of[img1_ptr[j]];
                if (r >= 0) {
                  const int m = std::max(i, std::max(j, r)) + 1;
                  delta[static_cast<std::size_t>(m)] += 1;
                }
              }
            }

            for (int r = 0; r < k; ++r) {
              rank_of[row_ptr[r]] = -1;
            }

            std::uint64_t count = delta[1];
            const std::size_t out_base = row * num_knn_u;
            for (int knn = 1; knn < k; ++knn) {
              const int size = knn + 1;
              count += delta[static_cast<std::size_t>(size)];
              const double max_score = static_cast<double>(size) * static_cast<double>(size);
              const double score = static_cast<double>(count) / max_score;
              const std::size_t out_idx = out_base + static_cast<std::size_t>(knn - 1);
              iter_scores[out_idx] = score;
              sq_scores[out_idx] = static_cast<float>(std::pow(score, 2));
            }
          }
        }
      }

      // Sequential reduction in exact (row, knn) order for bit-identical acum_score.
      double acum_score = 0.0;
      for (std::size_t idx = 0; idx < total_scores; ++idx) {
        acum_score += iter_scores[idx];
      }
      // Keep the original denominator and double precision accumulation.
      acum_score = acum_score / (static_cast<double>(k) * static_cast<double>(n_));
      conv_score = acum_score;

      if (record_trace_) {
        // initializeDB calls initializeMatrix before this kernel on every pass.
        // No distance values carry between iterations.
        distances_.clear();
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t row_base = row * static_cast<std::size_t>(width_);
          for (int knn = 1; knn < k; ++knn) {
            const float squared_score =
                sq_scores[row * static_cast<std::size_t>(num_knn) + static_cast<std::size_t>(knn - 1)];
            const int size = knn + 1;
            for (int i = 0; i < size; ++i) {
              const std::uint32_t from = ranks_[row_base + static_cast<std::size_t>(i)];
              for (int j = 0; j < size; ++j) {
                const std::uint32_t to = ranks_[row_base + static_cast<std::size_t>(j)];
                float cur = distance(from, to);
                cur += squared_score;
                set_distance(from, to, cur);
              }
            }
          }
        }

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
        snapshot.query_scores = std::move(iter_scores);
        snapshot.ranking = ranks_;
        snapshot.distances.reserve(distances_.size());
        for (const auto& item : distances_) {
          snapshot.distances.push_back({item.first.first, item.first.second, item.second});
        }
        trace_.push_back(std::move(snapshot));
        if (!(diff_conv_score > epsilon_)) return;
      } else {
        // Fused from-parallel pipeline (Kernels 1B + 2 + 3).
        const std::size_t stride = static_cast<std::size_t>(width_);
        const std::size_t total_elems = n_ * stride;

        csr_offsets.assign(n_ + 1, 0);
        for (std::size_t idx = 0; idx < total_elems; ++idx) {
          csr_offsets[static_cast<std::size_t>(ranks_[idx]) + 1] += 1;
        }
        for (std::size_t i = 0; i < n_; ++i) {
          csr_offsets[i + 1] += csr_offsets[i];
        }
        csr_cursor.assign(csr_offsets.begin(), csr_offsets.begin() + static_cast<std::ptrdiff_t>(n_));
        csr_entries.resize(total_elems);
        for (std::size_t owner = 0; owner < n_; ++owner) {
          const auto owner_u32 = static_cast<std::uint32_t>(owner);
          const std::uint32_t* row_ptr = &ranks_[owner * stride];
          for (int pos = 0; pos < width_; ++pos) {
            const std::uint32_t id = row_ptr[pos];
            csr_entries[csr_cursor[id]++] = {owner_u32, static_cast<std::uint32_t>(pos + 1)};
          }
        }

        const int cur_k = k;
        const std::size_t num_knn_u = static_cast<std::size_t>(num_knn);

#pragma omp parallel
        {
          struct Candidate {
            std::uint32_t id;
            float score;
          };

          std::vector<float> acc(n_, 0.0f);
          std::vector<std::uint32_t> stamp(n_, 0);
          std::vector<int> fwd_pos(n_, 0);
          std::vector<std::uint32_t> fwd_stamp(n_, 0);
          std::vector<int> rev_pos(n_, 0);
          std::vector<std::uint32_t> rev_stamp(n_, 0);
          std::vector<std::uint32_t> proc_stamp(n_, 0);
          std::vector<std::uint32_t> touched;
          std::vector<Candidate> candidates;
          touched.reserve(static_cast<std::size_t>(width_) * 4);
          candidates.reserve(static_cast<std::size_t>(width_) + 64);
          std::uint32_t cur_stamp = 0;

#pragma omp for schedule(dynamic, 64)
          for (std::size_t from = 0; from < n_; ++from) {
            ++cur_stamp;
            if (cur_stamp == 0) {
              std::fill(stamp.begin(), stamp.end(), 0);
              std::fill(fwd_stamp.begin(), fwd_stamp.end(), 0);
              std::fill(rev_stamp.begin(), rev_stamp.end(), 0);
              std::fill(proc_stamp.begin(), proc_stamp.end(), 0);
              cur_stamp = 1;
            }
            touched.clear();
            const auto from_u32 = static_cast<std::uint32_t>(from);

            const std::size_t csr_begin = csr_offsets[from];
            const std::size_t csr_end = csr_offsets[from + 1];

            // Kernel 1B: accumulate squared_score in exact lexicographical (owner, knn) order.
            // Also populate rev_pos/rev_stamp for O(1) reverse position lookup.
            for (std::size_t c = csr_begin; c < csr_end; ++c) {
              const std::uint32_t owner = csr_entries[c].owner;
              const std::uint32_t pos_plus_1 = csr_entries[c].pos_plus_1;
              rev_pos[owner] = static_cast<int>(pos_plus_1);
              rev_stamp[owner] = cur_stamp;

              const int pos_from = static_cast<int>(pos_plus_1) - 1;
              if (pos_from < cur_k && num_knn > 0) {
                const std::uint32_t* owner_row = &ranks_[static_cast<std::size_t>(owner) * stride];
                const float* sq_base = &sq_scores[static_cast<std::size_t>(owner) * num_knn_u];
                const int knn_start = (pos_from > 1) ? pos_from : 1;
                for (int knn = knn_start; knn < cur_k; ++knn) {
                  const float sq = sq_base[knn - 1];
                  if (sq == 0.0f && !std::signbit(sq)) continue;
                  const int size = knn + 1;
                  for (int j = 0; j < size; ++j) {
                    const std::uint32_t to = owner_row[j];
                    if (to == from_u32) continue;
                    if (stamp[to] != cur_stamp) {
                      stamp[to] = cur_stamp;
                      acc[to] = sq;
                      touched.push_back(to);
                    } else {
                      acc[to] += sq;
                    }
                  }
                }
              }
            }

            // Populate fwd_pos/fwd_stamp for O(1) forward position lookup.
            const std::uint32_t* from_row = &ranks_[from * stride];
            for (int pos = 0; pos < width_; ++pos) {
              const std::uint32_t id = from_row[pos];
              fwd_pos[id] = pos + 1;
              fwd_stamp[id] = cur_stamp;
            }

            // Kernel 2: compute_new_db for row `from`.
            for (std::size_t t = 0; t < touched.size(); ++t) {
              const std::uint32_t to = touched[t];
              const float cur_dist = acc[to];
              if (cur_dist == 0.0f && !std::signbit(cur_dist)) {
                acc[to] = 0.0f;
                continue;
              }
              const int forward = (fwd_stamp[to] == cur_stamp) ? fwd_pos[to] : width_;
              const int reverse = (rev_stamp[to] == cur_stamp) ? rev_pos[to] : width_;
              const float reciprocal_pos = static_cast<float>(std::max(forward, reverse));
              const float pos_distance = reciprocal_pos / static_cast<float>(width_);
              const float new_distance = pos_distance / (1.0f + cur_dist);
              acc[to] = (new_distance != 0.0f || std::signbit(new_distance)) ? new_distance : 0.0f;
            }

            // Absent-self fixup for old position 0.
            const std::uint32_t col0 = from_row[0];
            if (col0 != from_u32) {
              const bool already_updated =
                  (stamp[col0] == cur_stamp) && (acc[col0] != 0.0f || std::signbit(acc[col0]));
              if (!already_updated) {
                const int forward = (fwd_stamp[col0] == cur_stamp) ? fwd_pos[col0] : width_;
                const float new_distance =
                    forward < width_ ? static_cast<float>(forward) : static_cast<float>(width_);
                if (new_distance != 0.0f || std::signbit(new_distance)) {
                  if (stamp[col0] != cur_stamp) {
                    stamp[col0] = cur_stamp;
                    touched.push_back(col0);
                  }
                  acc[col0] = new_distance;
                }
              }
            }

            // Kernel 3: sort_rankings for row `from`.
            candidates.clear();
            candidates.push_back({from_u32, 0.0f});
            proc_stamp[from_u32] = cur_stamp;

            for (int pos = 1; pos < width_; ++pos) {
              const std::uint32_t id = from_row[pos];
              float value = (stamp[id] == cur_stamp) ? acc[id] : 0.0f;
              if (value == 0.0f) value = static_cast<float>(pos + 1);
              candidates.push_back({id, value});
              proc_stamp[id] = cur_stamp;
            }

            std::sort(touched.begin(), touched.end());
            for (std::size_t t = 0; t < touched.size(); ++t) {
              const std::uint32_t id = touched[t];
              if (proc_stamp[id] != cur_stamp && acc[id] != 0.0f) {
                candidates.push_back({id, acc[id]});
                proc_stamp[id] = cur_stamp;
              }
            }

            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const Candidate& a, const Candidate& b) {
                               return a.score < b.score;
                             });

            std::size_t self = 0;
            while (self < candidates.size() && candidates[self].id != from_u32) ++self;
            if (self < candidates.size() && self > 0) std::swap(candidates[0], candidates[self]);

            std::uint32_t* out_row = &next_ranks_[from * stride];
            for (int pos = 0; pos < width_; ++pos) {
              out_row[pos] = candidates[static_cast<std::size_t>(pos)].id;
            }
          }
        }

        ranks_.swap(next_ranks_);
        ++k;
        diff_conv_score = conv_score - prev_conv_score;
        prev_conv_score = conv_score;
        if (!(diff_conv_score > epsilon_)) return;
      }
    }
  }

  const std::vector<std::uint32_t>& result() const noexcept { return ranks_; }
  const std::vector<TraceIteration>& trace() const noexcept { return trace_; }

 private:
  using Cell = std::pair<std::uint32_t, std::uint32_t>;

  struct CsrEntry {
    std::uint32_t owner;
    std::uint32_t pos_plus_1;
  };

  std::uint32_t at(std::size_t row, int pos) const {
    return ranks_[row * static_cast<std::size_t>(width_) + static_cast<std::size_t>(pos)];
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

  // Rows have no duplicate IDs, so the first match is the unique occurrence.
  int position(std::size_t row, std::uint32_t col) const {
    for (int pos = 0; pos < width_; ++pos)
      if (at(row, pos) == col) return pos + 1;
    return width_;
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
      std::stable_sort(candidates.begin(), candidates.end(),
                       [](const Candidate& a, const Candidate& b) {
                         return a.score < b.score;
                       });
      std::size_t self = 0;
      while (self < candidates.size() && candidates[self].id != row) ++self;
      if (self < candidates.size() && self > 0) std::swap(candidates[0], candidates[self]);
      const std::size_t row_base = row * static_cast<std::size_t>(width_);
      for (int pos = 0; pos < width_; ++pos)
        ranks_[row_base + static_cast<std::size_t>(pos)] = candidates[static_cast<std::size_t>(pos)].id;
    }
  }

  const std::size_t n_;
  const int width_;
  const int initial_k_;
  const double epsilon_;
  const bool record_trace_;
  std::vector<std::uint32_t> ranks_;
  std::vector<std::uint32_t> next_ranks_;
  std::map<Cell, float> distances_;
  std::vector<TraceIteration> trace_;
};

#endif  // RECKNNGRAPH_CORE_HPP
