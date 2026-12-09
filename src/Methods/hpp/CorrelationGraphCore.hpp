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

#ifdef _OPENMP
#include <omp.h>
#endif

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
      : input_(input), n_(n), width_(width), k_(k),
        threshold_start_(threshold_start), threshold_end_(threshold_end),
        threshold_increment_(threshold_increment),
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
    if (input_.is_null() || input_.size() != count)
      throw std::invalid_argument("CORGRAPH: input ranking size must be N*L");

    const std::size_t w = static_cast<std::size_t>(width_);
    std::atomic<bool> out_of_range{false};

    if (capture_trace_) {
      ranks_.resize(count);
      if (correlation_ == "RBO") {
        #pragma omp parallel for schedule(static)
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t base = row * w;
          for (int pos = 0; pos < width_; ++pos) {
            const uint32_t id = input_.get_u32(base + static_cast<std::size_t>(pos));
            if (id >= n_) {
              out_of_range.store(true, std::memory_order_relaxed);
            }
            ranks_[base + static_cast<std::size_t>(pos)] = id;
          }
        }
        if (out_of_range.load(std::memory_order_relaxed))
          throw std::invalid_argument("CORGRAPH: ranking ID out of range");
      } else {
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
              const uint32_t id = input_.get_u32(base + static_cast<std::size_t>(pos));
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
      return;
    }

    // Non-trace zero-copy validation & descriptor prep.
    if (correlation_ == "RBO") {
      const bool check_unique = (k_ >= 1 && k_ <= kRboFastMaxK);
      if (check_unique) {
        topk_unique_.assign(n_, 0);
      }
      const std::size_t ht_cap = check_unique
          ? next_pow2(std::max<std::size_t>(8, 2 * static_cast<std::size_t>(k_)))
          : 0;
      const uint32_t ht_mask = static_cast<uint32_t>(ht_cap - 1);
      #pragma omp parallel
      {
        std::vector<uint32_t> seen_keys(ht_cap, kEmpty32);
        std::vector<uint32_t> used_slots;
        if (check_unique) used_slots.reserve(static_cast<std::size_t>(k_));
        #pragma omp for schedule(static)
        for (std::size_t row = 0; row < n_; ++row) {
          const std::size_t base = row * w;
          bool unique = check_unique;
          if (check_unique) {
            for (int pos = 0; pos < k_; ++pos) {
              const uint32_t id = input_.get_u32(base + static_cast<std::size_t>(pos));
              if (id >= n_) {
                out_of_range.store(true, std::memory_order_relaxed);
              }
              if (unique) {
                uint32_t slot = hash_u32(id) & ht_mask;
                while (true) {
                  const uint32_t cur = seen_keys[slot];
                  if (cur == kEmpty32) {
                    seen_keys[slot] = id;
                    used_slots.push_back(slot);
                    break;
                  }
                  if (cur == id) {
                    unique = false;
                    break;
                  }
                  slot = (slot + 1) & ht_mask;
                }
              }
            }
            for (uint32_t slot : used_slots) seen_keys[slot] = kEmpty32;
            used_slots.clear();
            topk_unique_[row] = unique ? 1 : 0;
            for (int pos = k_; pos < width_; ++pos) {
              const uint32_t id = input_.get_u32(base + static_cast<std::size_t>(pos));
              if (id >= n_) {
                out_of_range.store(true, std::memory_order_relaxed);
              }
            }
          } else {
            for (int pos = 0; pos < width_; ++pos) {
              const uint32_t id = input_.get_u32(base + static_cast<std::size_t>(pos));
              if (id >= n_) {
                out_of_range.store(true, std::memory_order_relaxed);
              }
            }
          }
        }
      }
      if (out_of_range.load(std::memory_order_relaxed))
        throw std::invalid_argument("CORGRAPH: ranking ID out of range");
    } else {
      // PEARSON mode: check if all rows are duplicate-free during validation.
      if (width_ < 65536) {
        desc_ids_.resize(count);
        desc_pos_.resize(count);
        std::atomic<bool> any_dup{false};
        struct IdPos16 {
          uint32_t id;
          uint16_t pos;
        };
        #pragma omp parallel
        {
          std::vector<IdPos16> row_pairs(w);
          #pragma omp for schedule(static)
          for (std::size_t row = 0; row < n_; ++row) {
            const std::size_t base = row * w;
            for (int pos = 0; pos < width_; ++pos) {
              const uint32_t id = input_.get_u32(base + static_cast<std::size_t>(pos));
              if (id >= n_) {
                out_of_range.store(true, std::memory_order_relaxed);
              }
              row_pairs[static_cast<std::size_t>(pos)] =
                  IdPos16{id, static_cast<uint16_t>(pos)};
            }
            std::sort(row_pairs.begin(), row_pairs.end(),
                      [](const IdPos16& a, const IdPos16& b) {
                        return a.id < b.id || (a.id == b.id && a.pos < b.pos);
                      });
            bool row_dup = false;
            for (std::size_t i = 0; i < w; ++i) {
              if (i > 0 && row_pairs[i].id == row_pairs[i - 1].id) {
                row_dup = true;
              }
              desc_ids_[base + i] = row_pairs[i].id;
              desc_pos_[base + i] = row_pairs[i].pos;
            }
            if (row_dup) {
              any_dup.store(true, std::memory_order_relaxed);
            }
          }
        }
        if (out_of_range.load(std::memory_order_relaxed))
          throw std::invalid_argument("CORGRAPH: ranking ID out of range");

        if (!any_dup.load(std::memory_order_relaxed)) {
          all_rows_unique_ = true;
        } else {
          all_rows_unique_ = false;
          std::vector<uint32_t>().swap(desc_ids_);
          std::vector<uint16_t>().swap(desc_pos_);
          build_coalesced_descriptors();
        }
      } else {
        all_rows_unique_ = false;
        build_coalesced_descriptors_checked();
      }
    }
  }

  void run() {
    if (capture_trace_) {
      run_legacy_trace();
      return;
    }
    run_fast(nullptr);
  }

  void run_into(RkView out) {
    const std::size_t count = n_ * static_cast<std::size_t>(width_);
    if (out.is_null() || out.size() != count)
      throw std::invalid_argument("CORGRAPH: output ranking size must be N*L");
    if (capture_trace_) {
      run_legacy_trace();
      for (std::size_t i = 0; i < count; ++i) {
        out.set_u32(i, ranks_[i]);
      }
      return;
    }
    run_fast(&out);
  }

  const std::vector<uint32_t>& result() const noexcept {
    return capture_trace_ ? ranks_ : result_;
  }
  const std::vector<float>& correlations() const noexcept { return correlations_; }
  const std::vector<TraceThreshold>& trace() const noexcept { return trace_; }
  const std::vector<float>& final_distances() const noexcept { return final_distances_; }

 private:
  static constexpr std::size_t kDenseThreshold = 8192;
  static constexpr int kRboFastMaxK = 4096;
  static constexpr uint32_t kEmpty32 = std::numeric_limits<uint32_t>::max();

  struct DescEntry {
    uint32_t id;
    float val;
  };

  struct TopKEntry {
    uint32_t id;
    float dist;
  };

  struct Frame {
    uint32_t node;
    uint32_t next_edge;
  };

  struct SortItem {
    float dist;
    uint32_t id;
  };

  struct SccTreeNode {
    int32_t parent;
    uint32_t left;
    uint32_t right;
    uint32_t end_k;
  };

  struct AncSlice {
    uint32_t lo;
    uint32_t hi;
    uint32_t s;
  };

  struct TouchedCell {
    uint32_t euler_idx;
    uint32_t col;
    float val;
  };

  static int get_max_threads() noexcept {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
  }

  static int get_thread_num() noexcept {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
  }

  static uint32_t hash_u32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  static std::size_t next_pow2(std::size_t v) noexcept {
    std::size_t cap = 1;
    while (cap < v) cap <<= 1;
    return cap;
  }

  void build_coalesced_descriptors() {
    const std::size_t w = static_cast<std::size_t>(width_);
    const std::size_t count = n_ * w;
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
          const uint32_t id = input_.get_u32(base + static_cast<std::size_t>(pos));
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
  }

  void build_coalesced_descriptors_checked() {
    const std::size_t w = static_cast<std::size_t>(width_);
    const std::size_t count = n_ * w;
    desc_entries_.resize(count);
    desc_row_sizes_.resize(n_);
    std::atomic<bool> out_of_range{false};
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
          const uint32_t id = input_.get_u32(base + static_cast<std::size_t>(pos));
          if (id >= n_) {
            out_of_range.store(true, std::memory_order_relaxed);
          }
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

  float lookup_neighbor_desc_advancing(std::size_t neighbor, uint32_t id,
                                        uint32_t& nb_lo) const noexcept {
    const std::size_t w = static_cast<std::size_t>(width_);
    const std::size_t base = neighbor * w;
    if (all_rows_unique_) {
      const uint32_t* ids = desc_ids_.data() + base;
      const uint16_t* pos = desc_pos_.data() + base;
      uint32_t lo = nb_lo, hi = static_cast<uint32_t>(w);
      while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        const uint32_t mid_id = ids[mid];
        if (mid_id < id) {
          lo = mid + 1;
        } else if (mid_id > id) {
          hi = mid;
        } else {
          nb_lo = mid + 1;
          return static_cast<float>(pos[mid]);
        }
      }
      nb_lo = lo;
      return static_cast<float>(width_);
    } else {
      const DescEntry* entries = desc_entries_.data() + base;
      uint32_t lo = nb_lo, hi = desc_row_sizes_[neighbor];
      while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        const uint32_t mid_id = entries[mid].id;
        if (mid_id < id) {
          lo = mid + 1;
        } else if (mid_id > id) {
          hi = mid;
        } else {
          nb_lo = mid + 1;
          return entries[mid].val;
        }
      }
      nb_lo = lo;
      return static_cast<float>(width_);
    }
  }

  void run_fast(RkView* out_ptr) {
    // 1. Precompute exact threshold sequence.
    std::vector<double> thresholds;
    {
      double t = threshold_start_;
      while (t < threshold_end_) {
        thresholds.push_back(t);
        const double next = t + threshold_increment_;
        if (next == t)
          throw std::runtime_error("CORGRAPH: threshold increment no longer advances in double precision");
        t = next;
      }
    }

    // 2. M == 0 fast path: all-zero matrix -> column_sums = 0 -> legacy heapsort(N).
    if (thresholds.empty()) {
      free_kernel1_inputs();
      const std::size_t w = static_cast<std::size_t>(width_);
      std::vector<SortItem> items(n_);
      const float zero_norm = static_cast<float>(0.0 / 0.0);
      const float zero_dist = static_cast<float>(1.0f / (1.0f + zero_norm));
      for (std::size_t col = 0; col < n_; ++col) {
        items[col] = SortItem{zero_dist, static_cast<uint32_t>(col)};
      }
      heapsort(items.data(), static_cast<int>(n_));

      RkView target;
      if (out_ptr != nullptr) {
        target = *out_ptr;
      } else {
        result_.resize(n_ * w);
        target = RkView(result_);
      }
      #pragma omp parallel for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        const std::size_t base = row * w;
        for (std::size_t pos = 0; pos < w; ++pos) {
          target.set_u32(base + pos, items[pos].id);
        }
      }
      return;
    }

    if (thresholds.size() <= 65535) {
      run_fast_typed<uint16_t>(thresholds, out_ptr);
    } else {
      run_fast_typed<uint32_t>(thresholds, out_ptr);
    }
  }

  void free_kernel1_inputs() noexcept {
    std::vector<uint8_t>().swap(topk_unique_);
    std::vector<uint32_t>().swap(desc_ids_);
    std::vector<uint16_t>().swap(desc_pos_);
    std::vector<DescEntry>().swap(desc_entries_);
    std::vector<uint32_t>().swap(desc_row_sizes_);
  }

  template <typename DieT>
  void run_fast_typed(const std::vector<double>& thresholds, RkView* out_ptr) {
    const std::size_t w = static_cast<std::size_t>(width_);
    const std::size_t M = thresholds.size();
    const uint32_t M32 = static_cast<uint32_t>(M);
    const int max_threads = get_max_threads();
    const double th0 = thresholds[0];

    // -----------------------------------------------------------------------
    // Phase 1: Kernel 1 + Compact G_0 CSR Builder (zero correlations_ array)
    // -----------------------------------------------------------------------
    std::vector<std::size_t> g0_offsets(n_ + 1, 0);
    std::vector<uint32_t> g0_to;
    std::vector<DieT> g0_die;

    {
      struct LocalEdges {
        std::vector<uint32_t> to;
        std::vector<DieT> die;
      };
      std::vector<LocalEdges> local_edges(static_cast<std::size_t>(max_threads));
      std::vector<std::size_t> row_local_start(n_, 0);
      std::vector<uint32_t> row_local_len(n_, 0);
      std::vector<int> row_tid(n_, 0);

      if (correlation_ == "RBO") {
        const std::vector<double> pow_table = RankMetrics::rbo_pow_table(k_, 0.95f);
        const double* pow_ptr = pow_table.data();
        const bool can_fast_k = (k_ >= 1 && k_ <= kRboFastMaxK);
        const std::size_t ht_cap = can_fast_k
            ? next_pow2(std::max<std::size_t>(8, 2 * static_cast<std::size_t>(k_)))
            : 0;
        const uint32_t ht_mask = static_cast<uint32_t>(ht_cap - 1);

        auto run_rbo_loop = [&](auto type_tag) {
          using ElemT = decltype(type_tag);
          const ElemT* raw_base = static_cast<const ElemT*>(input_.raw_data());

          #pragma omp parallel
          {
            const int tid = get_thread_num();
            LocalEdges& le = local_edges[static_cast<std::size_t>(tid)];
            std::vector<uint32_t> ht_keys(ht_cap, kEmpty32);
            std::vector<uint16_t> ht_pos(ht_cap, 0);
            std::vector<uint32_t> ht_used;
            std::vector<uint16_t> delta_at(can_fast_k ? static_cast<std::size_t>(k_) : 0, 0);
            if (can_fast_k) ht_used.reserve(static_cast<std::size_t>(k_));

            #pragma omp for schedule(dynamic, 16)
            for (std::size_t row = 0; row < n_; ++row) {
              const std::size_t row_base = row * w;
              const ElemT* a = raw_base + row_base;
              const bool row_fast = can_fast_k && topk_unique_[row] != 0;

              if (row_fast) {
                for (int i = 0; i < k_; ++i) {
                  const uint32_t id = static_cast<uint32_t>(a[i]);
                  uint32_t slot = hash_u32(id) & ht_mask;
                  while (ht_keys[slot] != kEmpty32) slot = (slot + 1) & ht_mask;
                  ht_keys[slot] = id;
                  ht_pos[slot] = static_cast<uint16_t>(i);
                  ht_used.push_back(slot);
                }
              }

              const std::size_t start_off = le.to.size();
              uint32_t deg = 0;
              for (int pos = 1; pos < width_; ++pos) {
                const uint32_t neighbor = static_cast<uint32_t>(a[pos]);
                const ElemT* b = raw_base + static_cast<std::size_t>(neighbor) * w;
                float corr = 0.0f;
                if (row_fast && topk_unique_[neighbor] != 0) {
                  std::memset(delta_at.data(), 0, static_cast<std::size_t>(k_) * sizeof(uint16_t));
                  for (int j = 0; j < k_; ++j) {
                    const uint32_t id = static_cast<uint32_t>(b[j]);
                    uint32_t slot = hash_u32(id) & ht_mask;
                    while (true) {
                      const uint32_t k_val = ht_keys[slot];
                      if (k_val == id) {
                        const int i = static_cast<int>(ht_pos[slot]);
                        ++delta_at[i > j ? i : j];
                        break;
                      }
                      if (k_val == kEmpty32) break;
                      slot = (slot + 1) & ht_mask;
                    }
                  }
                  std::uint64_t inter = 0;
                  float res = 0.0f;
                  for (int d = 0; d < k_; ++d) {
                    inter += delta_at[d];
                    const int prefix = d + 1;
                    res += pow_ptr[d] * (static_cast<float>(inter) / prefix);
                  }
                  corr = (1.0f - 0.95f) * res;
                } else {
                  corr = RankMetrics::rbo_ptr<float>(a, b, k_, 0.95f, pow_ptr);
                }

                const double val_d = static_cast<double>(corr);
                if (val_d >= th0) {
                  const auto it = std::upper_bound(thresholds.begin(), thresholds.end(), val_d);
                  const DieT die = static_cast<DieT>(it - thresholds.begin());
                  le.to.push_back(neighbor);
                  le.die.push_back(die);
                  ++deg;
                }
              }

              if (row_fast) {
                for (uint32_t slot : ht_used) ht_keys[slot] = kEmpty32;
                ht_used.clear();
              }

              row_tid[row] = tid;
              row_local_start[row] = start_off;
              row_local_len[row] = deg;
            }
          }
        };

        if (input_.is_u32()) {
          run_rbo_loop(uint32_t{});
        } else {
          run_rbo_loop(int{});
        }
      } else {
        // PEARSON mode
        const std::size_t k_sz = static_cast<std::size_t>(k_);
        std::vector<TopKEntry> top_k_sorted(n_ * k_sz);
        std::vector<int> top_k_len(n_, 0);
        if (k_ > 0) {
          if (all_rows_unique_) {
            #pragma omp parallel for schedule(static)
            for (std::size_t row = 0; row < n_; ++row) {
              TopKEntry* dst = top_k_sorted.data() + row * k_sz;
              const std::size_t base = row * w;
              for (int pos = 0; pos < k_; ++pos) {
                dst[pos] = TopKEntry{input_.get_u32(base + static_cast<std::size_t>(pos)),
                                     static_cast<float>(pos)};
              }
              std::sort(dst, dst + k_sz, [](const TopKEntry& a, const TopKEntry& b) {
                return a.id < b.id;
              });
              top_k_len[row] = k_;
            }
          } else {
            #pragma omp parallel for schedule(static)
            for (std::size_t row = 0; row < n_; ++row) {
              TopKEntry* dst = top_k_sorted.data() + row * k_sz;
              const std::size_t base = row * w;
              for (int pos = 0; pos < k_; ++pos) {
                dst[pos] = TopKEntry{input_.get_u32(base + static_cast<std::size_t>(pos)), 0.0f};
              }
              std::sort(dst, dst + k_sz, [](const TopKEntry& a, const TopKEntry& b) {
                return a.id < b.id;
              });
              TopKEntry* unique_end = std::unique(
                  dst, dst + k_sz,
                  [](const TopKEntry& a, const TopKEntry& b) { return a.id == b.id; });
              const int ulen = static_cast<int>(unique_end - dst);
              for (int i = 0; i < ulen; ++i) {
                dst[i].dist = descriptor_distance(row, dst[i].id);
              }
              top_k_len[row] = ulen;
            }
          }
        }

        const std::size_t row_ht_cap = next_pow2(std::max<std::size_t>(8, 2 * w));
        const uint32_t row_ht_mask = static_cast<uint32_t>(row_ht_cap - 1);
        const float miss_dist = static_cast<float>(width_);

        #pragma omp parallel
        {
          const int tid = get_thread_num();
          LocalEdges& le = local_edges[static_cast<std::size_t>(tid)];
          std::vector<float> v1(2 * k_sz);
          std::vector<float> v2(2 * k_sz);
          std::vector<uint32_t> row_ht_keys(row_ht_cap, kEmpty32);
          std::vector<float> row_ht_vals(row_ht_cap, 0.0f);
          std::vector<uint32_t> row_ht_used;
          row_ht_used.reserve(w);

          #pragma omp for schedule(dynamic, 16)
          for (std::size_t row = 0; row < n_; ++row) {
            const std::size_t row_base = row * w;
            // Populate L1 hash table for row's descriptors once per row.
            if (all_rows_unique_) {
              const uint32_t* r_ids = desc_ids_.data() + row_base;
              const uint16_t* r_pos = desc_pos_.data() + row_base;
              for (std::size_t idx = 0; idx < w; ++idx) {
                const uint32_t id = r_ids[idx];
                uint32_t slot = hash_u32(id) & row_ht_mask;
                while (row_ht_keys[slot] != kEmpty32) slot = (slot + 1) & row_ht_mask;
                row_ht_keys[slot] = id;
                row_ht_vals[slot] = static_cast<float>(r_pos[idx]);
                row_ht_used.push_back(slot);
              }
            } else {
              const DescEntry* r_entries = desc_entries_.data() + row_base;
              const uint32_t r_len = desc_row_sizes_[row];
              for (uint32_t idx = 0; idx < r_len; ++idx) {
                const uint32_t id = r_entries[idx].id;
                uint32_t slot = hash_u32(id) & row_ht_mask;
                while (row_ht_keys[slot] != kEmpty32) slot = (slot + 1) & row_ht_mask;
                row_ht_keys[slot] = id;
                row_ht_vals[slot] = r_entries[idx].val;
                row_ht_used.push_back(slot);
              }
            }

            auto lookup_row_ht = [&](uint32_t id) -> float {
              uint32_t slot = hash_u32(id) & row_ht_mask;
              while (true) {
                const uint32_t k_val = row_ht_keys[slot];
                if (k_val == id) return row_ht_vals[slot];
                if (k_val == kEmpty32) return miss_dist;
                slot = (slot + 1) & row_ht_mask;
              }
            };

            const TopKEntry* tk1 = k_ > 0 ? (top_k_sorted.data() + row * k_sz) : nullptr;
            const int len1 = top_k_len[row];
            const std::size_t start_off = le.to.size();
            uint32_t deg = 0;

            for (int pos = 1; pos < width_; ++pos) {
              const uint32_t neighbor = input_.get_u32(row_base + static_cast<std::size_t>(pos));
              const TopKEntry* tk2 = k_ > 0 ? (top_k_sorted.data() + static_cast<std::size_t>(neighbor) * k_sz) : nullptr;
              const int len2 = top_k_len[neighbor];

              int i = 0, j = 0, m = 0;
              uint32_t nb_lo = 0;
              double avg1 = 0.0, avg2 = 0.0;

              while (i < len1 && j < len2) {
                const uint32_t a = tk1[i].id;
                const uint32_t b = tk2[j].id;
                float d1, d2;
                if (a < b) {
                  d1 = tk1[i].dist;
                  d2 = lookup_neighbor_desc_advancing(neighbor, a, nb_lo);
                  ++i;
                } else if (b < a) {
                  d1 = lookup_row_ht(b);
                  d2 = tk2[j].dist;
                  ++j;
                } else {
                  d1 = tk1[i].dist;
                  d2 = tk2[j].dist;
                  ++i;
                  ++j;
                }
                v1[m] = d1;
                v2[m] = d2;
                avg1 += d1;
                avg2 += d2;
                ++m;
              }
              while (i < len1) {
                const float d1 = tk1[i].dist;
                const float d2 = lookup_neighbor_desc_advancing(neighbor, tk1[i].id, nb_lo);
                v1[m] = d1;
                v2[m] = d2;
                avg1 += d1;
                avg2 += d2;
                ++m;
                ++i;
              }
              while (j < len2) {
                const float d1 = lookup_row_ht(tk2[j].id);
                const float d2 = tk2[j].dist;
                v1[m] = d1;
                v2[m] = d2;
                avg1 += d1;
                avg2 += d2;
                ++m;
                ++j;
              }

              avg1 /= static_cast<double>(m);
              avg2 /= static_cast<double>(m);

              double numerator = 0.0, variance1 = 0.0, variance2 = 0.0;
              for (int idx = 0; idx < m; ++idx) {
                const double d1 = v1[idx] - avg1;
                const double d2 = v2[idx] - avg2;
                numerator += d1 * d2;
                variance1 += d1 * d1;
                variance2 += d2 * d2;
              }
              const double correlation = numerator / (std::sqrt(variance1) * std::sqrt(variance2));
              const float corr = static_cast<float>((correlation + 1.0) / 2.0);
              const double val_d = static_cast<double>(corr);
              if (val_d >= th0) {
                const auto it = std::upper_bound(thresholds.begin(), thresholds.end(), val_d);
                const DieT die = static_cast<DieT>(it - thresholds.begin());
                le.to.push_back(neighbor);
                le.die.push_back(die);
                ++deg;
              }
            }

            for (uint32_t slot : row_ht_used) row_ht_keys[slot] = kEmpty32;
            row_ht_used.clear();

            row_tid[row] = tid;
            row_local_start[row] = start_off;
            row_local_len[row] = deg;
          }
        }
      }

      // Immediately release Kernel 1 descriptor & top-K buffers.
      free_kernel1_inputs();

      // Build flat CSR G_0 from thread-local edge buffers.
      for (std::size_t row = 0; row < n_; ++row) {
        g0_offsets[row + 1] = g0_offsets[row] + row_local_len[row];
      }
      const std::size_t e0 = g0_offsets[n_];
      g0_to.resize(e0);
      g0_die.resize(e0);
      #pragma omp parallel for schedule(static)
      for (std::size_t row = 0; row < n_; ++row) {
        const uint32_t len = row_local_len[row];
        if (len == 0) continue;
        const LocalEdges& le = local_edges[static_cast<std::size_t>(row_tid[row])];
        const std::size_t src = row_local_start[row];
        const std::size_t dst = g0_offsets[row];
        std::memcpy(g0_to.data() + dst, le.to.data() + src, len * sizeof(uint32_t));
        std::memcpy(g0_die.data() + dst, le.die.data() + src, len * sizeof(DieT));
      }
    }

    // -----------------------------------------------------------------------
    // Phase 2: Parallel G_0^T Builder (capped at min(threads, 16) workers)
    // -----------------------------------------------------------------------
    const std::size_t e0 = g0_offsets[n_];
    std::vector<std::size_t> gt_offsets(n_ + 1, 0);
    std::vector<uint32_t> gt_from(e0);
    std::vector<DieT> gt_die(e0);

    if (e0 > 0) {
      const int workers = static_cast<int>(
          std::min<std::size_t>(static_cast<std::size_t>(std::min(max_threads, 16)), n_));
      std::vector<std::size_t> counts(static_cast<std::size_t>(workers) * n_, 0);
      std::vector<std::size_t> r_bounds(static_cast<std::size_t>(workers) + 1, 0);
      for (int worker = 0; worker <= workers; ++worker) {
        r_bounds[static_cast<std::size_t>(worker)] =
            (static_cast<std::size_t>(worker) * n_) / static_cast<std::size_t>(workers);
      }

      #pragma omp parallel num_threads(workers)
      {
        const int wid = get_thread_num();
        const std::size_t r_lo = r_bounds[static_cast<std::size_t>(wid)];
        const std::size_t r_hi = r_bounds[static_cast<std::size_t>(wid) + 1];
        std::size_t* w_counts = counts.data() + static_cast<std::size_t>(wid) * n_;
        for (std::size_t r = r_lo; r < r_hi; ++r) {
          const std::size_t e_lo = g0_offsets[r];
          const std::size_t e_hi = g0_offsets[r + 1];
          for (std::size_t idx = e_lo; idx < e_hi; ++idx) {
            ++w_counts[g0_to[idx]];
          }
        }
      }

      std::vector<std::size_t> col_deg(n_, 0);
      #pragma omp parallel for schedule(static)
      for (std::size_t c = 0; c < n_; ++c) {
        std::size_t sum = 0;
        for (int wid = 0; wid < workers; ++wid) {
          sum += counts[static_cast<std::size_t>(wid) * n_ + c];
        }
        col_deg[c] = sum;
      }
      for (std::size_t c = 0; c < n_; ++c) {
        gt_offsets[c + 1] = gt_offsets[c] + col_deg[c];
      }
      #pragma omp parallel for schedule(static)
      for (std::size_t c = 0; c < n_; ++c) {
        std::size_t cur = gt_offsets[c];
        for (int wid = 0; wid < workers; ++wid) {
          const std::size_t idx = static_cast<std::size_t>(wid) * n_ + c;
          const std::size_t cnt = counts[idx];
          counts[idx] = cur;
          cur += cnt;
        }
      }

      #pragma omp parallel num_threads(workers)
      {
        const int wid = get_thread_num();
        const std::size_t r_lo = r_bounds[static_cast<std::size_t>(wid)];
        const std::size_t r_hi = r_bounds[static_cast<std::size_t>(wid) + 1];
        std::size_t* w_cur = counts.data() + static_cast<std::size_t>(wid) * n_;
        for (std::size_t r = r_lo; r < r_hi; ++r) {
          const uint32_t r32 = static_cast<uint32_t>(r);
          const std::size_t e_lo = g0_offsets[r];
          const std::size_t e_hi = g0_offsets[r + 1];
          for (std::size_t idx = e_lo; idx < e_hi; ++idx) {
            const uint32_t to = g0_to[idx];
            const std::size_t pos = w_cur[to]++;
            gt_from[pos] = r32;
            gt_die[pos] = g0_die[idx];
          }
        }
      }
    }

    // -----------------------------------------------------------------------
    // Phase 3: Monotonic Iterative Tarjan SCC Refinement Tree
    // -----------------------------------------------------------------------
    std::vector<SccTreeNode> tree_nodes;
    std::vector<int32_t> leaf_parent(n_, -1);
    std::vector<uint32_t> euler_order(n_);
    std::vector<uint32_t> inv_euler(n_);

    {
      struct ActiveComp {
        int32_t node_id;
        uint32_t offset;
        uint32_t count;
      };
      struct IterativeFrame {
        uint32_t node;
        std::size_t next_edge;
        std::size_t end_edge;
      };

      std::vector<int32_t> cur_comp(n_, -1);
      std::vector<int32_t> t_index(n_, -1);
      std::vector<int32_t> t_lowlink(n_, 0);
      std::vector<uint8_t> t_on_stack(n_, 0);
      std::vector<uint32_t> t_stack;
      std::vector<IterativeFrame> t_dfs;
      t_stack.reserve(std::min<std::size_t>(n_, 4096));
      t_dfs.reserve(std::min<std::size_t>(n_, 4096));

      std::vector<ActiveComp> active_list;
      std::vector<ActiveComp> next_active_list;
      std::vector<uint32_t> active_verts;
      std::vector<uint32_t> next_active_verts;

      std::vector<uint32_t> comp_buf;
      std::vector<uint32_t> p_comps_verts;
      std::vector<uint32_t> p_comps_offsets;

      // Start at virtual root P = -1 covering [0..N-1].
      active_list.push_back(ActiveComp{-1, 0, static_cast<uint32_t>(n_)});

      for (std::size_t k = 0; k < M && !active_list.empty(); ++k) {
        const DieT min_die = static_cast<DieT>(k + 1);  // require die > k, i.e. die >= k+1
        next_active_list.clear();
        next_active_verts.clear();

        for (const ActiveComp& ac : active_list) {
          const int32_t P = ac.node_id;
          const uint32_t count_P = ac.count;
          if (P >= 0) {
            const uint32_t* vp = active_verts.data() + ac.offset;
            for (uint32_t i = 0; i < count_P; ++i) {
              t_index[vp[i]] = -1;
            }
          }
          // Note: for P == -1 (only k == 0), t_index is already all -1.

          int32_t next_idx = 0;
          p_comps_verts.clear();
          p_comps_offsets.clear();
          p_comps_offsets.push_back(0);

          for (uint32_t vi = 0; vi < count_P; ++vi) {
            const uint32_t root = (P == -1) ? vi : active_verts[ac.offset + vi];
            if (t_index[root] != -1) continue;

            t_index[root] = t_lowlink[root] = next_idx++;
            t_stack.push_back(root);
            t_on_stack[root] = 1;
            t_dfs.push_back(IterativeFrame{root, g0_offsets[root], g0_offsets[root + 1]});

            while (!t_dfs.empty()) {
              IterativeFrame& fr = t_dfs.back();
              const uint32_t u = fr.node;
              if (fr.next_edge < fr.end_edge) {
                const std::size_t eidx = fr.next_edge++;
                if (g0_die[eidx] < min_die) continue;
                const uint32_t v = g0_to[eidx];
                if (cur_comp[v] != P) continue;
                if (t_index[v] == -1) {
                  t_index[v] = t_lowlink[v] = next_idx++;
                  t_stack.push_back(v);
                  t_on_stack[v] = 1;
                  t_dfs.push_back(IterativeFrame{v, g0_offsets[v], g0_offsets[v + 1]});
                } else if (t_on_stack[v]) {
                  if (t_lowlink[v] < t_lowlink[u]) {
                    t_lowlink[u] = t_lowlink[v];
                  }
                }
                continue;
              }

              if (t_lowlink[u] == t_index[u]) {
                comp_buf.clear();
                uint32_t popped;
                do {
                  popped = t_stack.back();
                  t_stack.pop_back();
                  t_on_stack[popped] = 0;
                  comp_buf.push_back(popped);
                } while (popped != u);

                if (comp_buf.size() == 1) {
                  const uint32_t sole = comp_buf[0];
                  leaf_parent[sole] = P;
                  cur_comp[sole] = -2;
                } else {
                  p_comps_verts.insert(p_comps_verts.end(), comp_buf.begin(), comp_buf.end());
                  p_comps_offsets.push_back(static_cast<uint32_t>(p_comps_verts.size()));
                }
              }

              t_dfs.pop_back();
              if (!t_dfs.empty()) {
                const uint32_t parent_node = t_dfs.back().node;
                if (t_lowlink[u] < t_lowlink[parent_node]) {
                  t_lowlink[parent_node] = t_lowlink[u];
                }
              }
            }
          }

          const std::size_t num_children = p_comps_offsets.size() - 1;
          if (num_children == 0) {
            continue;
          }
          if (P != -1 && num_children == 1 && p_comps_verts.size() == count_P) {
            // Unsplit component: extend end_k in place.
            tree_nodes[static_cast<std::size_t>(P)].end_k = static_cast<uint32_t>(k + 1);
            const uint32_t off = static_cast<uint32_t>(next_active_verts.size());
            const uint32_t* vp = active_verts.data() + ac.offset;
            next_active_verts.insert(next_active_verts.end(), vp, vp + count_P);
            next_active_list.push_back(ActiveComp{P, off, count_P});
          } else {
            // Split (or k == 0 from virtual root): create new tree node per SCC with |C| >= 2.
            for (std::size_t ci = 0; ci < num_children; ++ci) {
              const uint32_t c_beg = p_comps_offsets[ci];
              const uint32_t c_end = p_comps_offsets[ci + 1];
              const uint32_t c_cnt = c_end - c_beg;
              const int32_t Q = static_cast<int32_t>(tree_nodes.size());
              tree_nodes.push_back(SccTreeNode{P, 0, 0, static_cast<uint32_t>(k + 1)});
              const uint32_t off = static_cast<uint32_t>(next_active_verts.size());
              for (uint32_t idx = c_beg; idx < c_end; ++idx) {
                const uint32_t v = p_comps_verts[idx];
                cur_comp[v] = Q;
                next_active_verts.push_back(v);
              }
              next_active_list.push_back(ActiveComp{Q, off, c_cnt});
            }
          }
        }

        active_list.swap(next_active_list);
        active_verts.swap(next_active_verts);
      }

      // Attach any vertices still active after k = M - 1 to their final tree node.
      for (const ActiveComp& ac : active_list) {
        const int32_t P = ac.node_id;
        if (P >= 0) {
          for (uint32_t i = 0; i < ac.count; ++i) {
            const uint32_t u = active_verts[ac.offset + i];
            leaf_parent[u] = P;
          }
        }
      }

      // Iterative DFS Euler tour over tree_nodes.
      const std::size_t num_nodes = tree_nodes.size();
      std::vector<uint32_t> child_offsets(num_nodes + 1, 0);
      std::vector<uint32_t> roots;
      for (std::size_t q = 0; q < num_nodes; ++q) {
        const int32_t p = tree_nodes[q].parent;
        if (p >= 0) {
          ++child_offsets[static_cast<std::size_t>(p) + 1];
        } else {
          roots.push_back(static_cast<uint32_t>(q));
        }
      }
      for (std::size_t q = 0; q < num_nodes; ++q) {
        child_offsets[q + 1] += child_offsets[q];
      }
      std::vector<uint32_t> child_nodes(num_nodes);
      {
        std::vector<uint32_t> cursor = child_offsets;
        for (std::size_t q = 0; q < num_nodes; ++q) {
          const int32_t p = tree_nodes[q].parent;
          if (p >= 0) {
            child_nodes[cursor[static_cast<std::size_t>(p)]++] = static_cast<uint32_t>(q);
          }
        }
      }

      std::vector<uint32_t> leaf_offsets(num_nodes + 1, 0);
      for (std::size_t u = 0; u < n_; ++u) {
        const int32_t lp = leaf_parent[u];
        if (lp >= 0) {
          ++leaf_offsets[static_cast<std::size_t>(lp) + 1];
        }
      }
      for (std::size_t q = 0; q < num_nodes; ++q) {
        leaf_offsets[q + 1] += leaf_offsets[q];
      }
      std::vector<uint32_t> leaf_verts(leaf_offsets[num_nodes]);
      {
        std::vector<uint32_t> cursor = leaf_offsets;
        for (std::size_t u = 0; u < n_; ++u) {
          const int32_t lp = leaf_parent[u];
          if (lp >= 0) {
            leaf_verts[cursor[static_cast<std::size_t>(lp)]++] = static_cast<uint32_t>(u);
          }
        }
      }

      struct EulerFrame {
        uint32_t node;
        uint32_t next_child;
        uint32_t end_child;
        bool entered;
      };
      std::vector<EulerFrame> e_dfs;
      e_dfs.reserve(std::min<std::size_t>(num_nodes, 4096));
      uint32_t cur_euler = 0;

      for (uint32_t root : roots) {
        e_dfs.push_back(EulerFrame{root, child_offsets[root], child_offsets[root + 1], false});
        while (!e_dfs.empty()) {
          EulerFrame& ef = e_dfs.back();
          const uint32_t node = ef.node;
          if (!ef.entered) {
            ef.entered = true;
            tree_nodes[node].left = cur_euler;
            const uint32_t l_beg = leaf_offsets[node];
            const uint32_t l_end = leaf_offsets[node + 1];
            for (uint32_t li = l_beg; li < l_end; ++li) {
              const uint32_t u = leaf_verts[li];
              euler_order[cur_euler] = u;
              inv_euler[u] = cur_euler;
              ++cur_euler;
            }
          }
          if (ef.next_child < ef.end_child) {
            const uint32_t child = child_nodes[ef.next_child++];
            e_dfs.push_back(EulerFrame{child, child_offsets[child], child_offsets[child + 1], false});
          } else {
            tree_nodes[node].right = cur_euler;
            e_dfs.pop_back();
          }
        }
      }

      // Append singletons with leaf_parent[u] == -1 at the end of euler_order.
      for (std::size_t u = 0; u < n_; ++u) {
        if (leaf_parent[u] == -1) {
          euler_order[cur_euler] = static_cast<uint32_t>(u);
          inv_euler[u] = cur_euler;
          ++cur_euler;
        }
      }
    }

    // Precompute SCC-only accumulated float values for s = 0..M.
    std::vector<float> scc_only_val(M + 1, 0.0f);
    for (std::size_t s = 1; s <= M; ++s) {
      const float prev = scc_only_val[s - 1];
      const float next = static_cast<float>(static_cast<double>(prev) + thresholds[s - 1]);
      scc_only_val[s] = next;
    }

    // -----------------------------------------------------------------------
    // Phase 4: Matrix-Free 2-Pass Row-Streaming Engine
    // -----------------------------------------------------------------------
    struct EvalWorkspace {
      std::vector<uint32_t> head;
      std::vector<DieT> max_die;
      std::vector<uint32_t> touched;
      std::vector<uint32_t> ev_next;
      std::vector<DieT> ev_die;
      std::vector<uint32_t> diff;
      std::vector<uint32_t> m_buf;
    };

    auto eval_row = [&](std::size_t r, EvalWorkspace& ws,
                        std::vector<TouchedCell>& row_touched,
                        std::vector<AncSlice>& anc_slices) {
      if (ws.head.empty()) {
        ws.head.assign(n_, kEmpty32);
        ws.max_die.assign(n_, 0);
        ws.diff.assign(M + 1, 0);
        ws.m_buf.assign(M, 0);
        ws.touched.reserve(std::min<std::size_t>(n_, w * 4));
        ws.ev_next.reserve(w * 8);
        ws.ev_die.reserve(w * 8);
      }
      row_touched.clear();
      anc_slices.clear();

      // Build disjoint ancestor Euler-order slices for row r.
      int32_t node = leaf_parent[r];
      if (node >= 0) {
        const SccTreeNode& nd0 = tree_nodes[static_cast<std::size_t>(node)];
        uint32_t cur_l = nd0.left;
        uint32_t cur_r = nd0.right;
        if (cur_l < cur_r) {
          anc_slices.push_back(AncSlice{cur_l, cur_r, nd0.end_k});
        }
        node = nd0.parent;
        while (node >= 0) {
          const SccTreeNode& nd = tree_nodes[static_cast<std::size_t>(node)];
          if (nd.left < cur_l) {
            anc_slices.push_back(AncSlice{nd.left, cur_l, nd.end_k});
          }
          if (cur_r < nd.right) {
            anc_slices.push_back(AncSlice{cur_r, nd.right, nd.end_k});
          }
          cur_l = nd.left;
          cur_r = nd.right;
          node = nd.parent;
        }
        if (anc_slices.size() > 1) {
          std::sort(anc_slices.begin(), anc_slices.end(),
                    [](const AncSlice& a, const AncSlice& b) { return a.lo < b.lo; });
        }
      }

      auto add_event = [&](uint32_t c, DieT die) {
        const uint32_t h = ws.head[c];
        if (h == kEmpty32) {
          ws.touched.push_back(c);
        }
        const uint32_t eid = static_cast<uint32_t>(ws.ev_next.size());
        ws.ev_next.push_back(h);
        ws.ev_die.push_back(die);
        ws.head[c] = eid;
        if (die > ws.max_die[c]) ws.max_die[c] = die;
      };

      const uint32_t r32 = static_cast<uint32_t>(r);
      const DieT M_die = static_cast<DieT>(M32);

      // Self-loop (r -> r, die = M) from 1-hop and 2-hop via (r <- r).
      add_event(r32, M_die);
      add_event(r32, M_die);

      // 1-hop G_0[r] + 2-hop via (r <- r -> c).
      {
        const std::size_t r_beg = g0_offsets[r];
        const std::size_t r_end = g0_offsets[r + 1];
        for (std::size_t idx = r_beg; idx < r_end; ++idx) {
          const uint32_t c = g0_to[idx];
          const DieT d = g0_die[idx];
          add_event(c, d);
          add_event(c, d);
        }
      }

      // 2-hop via G_0^T[r].
      {
        const std::size_t in_beg = gt_offsets[r];
        const std::size_t in_end = gt_offsets[r + 1];
        for (std::size_t in_idx = in_beg; in_idx < in_end; ++in_idx) {
          const uint32_t mid = gt_from[in_idx];
          const DieT d_in = gt_die[in_idx];
          add_event(mid, d_in);  // via mid's implicit self-loop
          const std::size_t m_beg = g0_offsets[mid];
          const std::size_t m_end = g0_offsets[mid + 1];
          for (std::size_t out_idx = m_beg; out_idx < m_end; ++out_idx) {
            const uint32_t c = g0_to[out_idx];
            const DieT d_out = g0_die[out_idx];
            add_event(c, d_in < d_out ? d_in : d_out);
          }
        }
      }

      auto find_scc_lifetime = [&](uint32_t e) -> uint32_t {
        if (anc_slices.empty()) return 0;
        if (anc_slices.size() <= 16) {
          for (const AncSlice& sl : anc_slices) {
            if (e < sl.lo) break;
            if (e < sl.hi) return sl.s;
          }
          return 0;
        }
        std::size_t lo = 0, hi = anc_slices.size();
        while (lo < hi) {
          const std::size_t mid = lo + (hi - lo) / 2;
          if (anc_slices[mid].lo <= e) lo = mid + 1;
          else hi = mid;
        }
        if (lo > 0 && e < anc_slices[lo - 1].hi) {
          return anc_slices[lo - 1].s;
        }
        return 0;
      };

      row_touched.reserve(ws.touched.size());
      for (uint32_t c : ws.touched) {
        uint32_t eid = ws.head[c];
        ws.head[c] = kEmpty32;
        uint32_t md = static_cast<uint32_t>(ws.max_die[c]);
        ws.max_die[c] = 0;

        while (eid != kEmpty32) {
          ++ws.diff[ws.ev_die[eid]];
          eid = ws.ev_next[eid];
        }

        const uint32_t e = inv_euler[c];
        const uint32_t s = (c == r32) ? M32 : find_scc_lifetime(e);
        if (s > 0) {
          ++ws.diff[s];
          if (s > md) md = s;
        }

        uint32_t running = 0;
        for (uint32_t d = md; d >= 1; --d) {
          running += ws.diff[d];
          ws.diff[d] = 0;
          ws.m_buf[d - 1] = running;
        }

        float cell = 0.0f;
        for (uint32_t k = 0; k < md; ++k) {
          const uint32_t cnt = ws.m_buf[k];
          const double th = thresholds[k];
          for (uint32_t rep = 0; rep < cnt; ++rep) {
            const float next = static_cast<float>(static_cast<double>(cell) + th);
            if (next == cell) break;
            cell = next;
          }
        }

        row_touched.push_back(TouchedCell{e, c, cell});
      }

      ws.touched.clear();
      ws.ev_next.clear();
      ws.ev_die.clear();

      std::sort(row_touched.begin(), row_touched.end(),
                [](const TouchedCell& a, const TouchedCell& b) {
                  return a.euler_idx < b.euler_idx;
                });
    };

    // Pass 1: Compute colsum_euler[N] in strictly ascending r = 0..N-1 order.
    std::vector<EvalWorkspace> workspaces(static_cast<std::size_t>(max_threads));
    std::vector<double> colsum_euler(n_, 0.0);

    {
      const std::size_t batch_size = std::min<std::size_t>(
          64, std::max<std::size_t>(1, n_ / static_cast<std::size_t>(max_threads)));
      const std::size_t num_strips =
          std::min<std::size_t>(static_cast<std::size_t>(max_threads), n_);
      std::vector<std::vector<TouchedCell>> batch_touched(batch_size);
      std::vector<std::vector<AncSlice>> batch_slices(batch_size);

      #pragma omp parallel
      {
        const int tid = get_thread_num();
        EvalWorkspace& ws = workspaces[static_cast<std::size_t>(tid)];

        for (std::size_t r0 = 0; r0 < n_; r0 += batch_size) {
          const std::size_t batch_len = std::min(batch_size, n_ - r0);

          #pragma omp for schedule(dynamic, 1)
          for (std::size_t b = 0; b < batch_len; ++b) {
            eval_row(r0 + b, ws, batch_touched[b], batch_slices[b]);
          }

          #pragma omp for schedule(static, 1)
          for (std::size_t st = 0; st < num_strips; ++st) {
            const uint32_t e_lo = static_cast<uint32_t>((st * n_) / num_strips);
            const uint32_t e_hi = static_cast<uint32_t>(((st + 1) * n_) / num_strips);

            for (std::size_t b = 0; b < batch_len; ++b) {
              const std::vector<TouchedCell>& rt = batch_touched[b];
              const std::vector<AncSlice>& sl = batch_slices[b];

              std::size_t ti = static_cast<std::size_t>(
                  std::lower_bound(rt.begin(), rt.end(), e_lo,
                                   [](const TouchedCell& cell, uint32_t val) {
                                     return cell.euler_idx < val;
                                   }) -
                  rt.begin());
              const std::size_t t_end = rt.size();

              std::size_t si = 0;
              const std::size_t s_end = sl.size();
              if (s_end > 16) {
                si = static_cast<std::size_t>(
                    std::upper_bound(sl.begin(), sl.end(), e_lo,
                                     [](uint32_t val, const AncSlice& s_item) {
                                       return val < s_item.hi;
                                     }) -
                    sl.begin());
              } else {
                while (si < s_end && sl[si].hi <= e_lo) ++si;
              }

              while (si < s_end && sl[si].lo < e_hi) {
                const uint32_t seg_lo = std::max(sl[si].lo, e_lo);
                const uint32_t seg_hi = std::min(sl[si].hi, e_hi);
                const double sval = static_cast<double>(scc_only_val[sl[si].s]);

                while (ti < t_end && rt[ti].euler_idx < seg_lo) {
                  colsum_euler[rt[ti].euler_idx] += static_cast<double>(rt[ti].val);
                  ++ti;
                }

                uint32_t pos = seg_lo;
                while (ti < t_end && rt[ti].euler_idx < seg_hi) {
                  const uint32_t te = rt[ti].euler_idx;
                  for (uint32_t e = pos; e < te; ++e) {
                    colsum_euler[e] += sval;
                  }
                  colsum_euler[te] += static_cast<double>(rt[ti].val);
                  pos = te + 1;
                  ++ti;
                }
                for (uint32_t e = pos; e < seg_hi; ++e) {
                  colsum_euler[e] += sval;
                }
                ++si;
              }

              while (ti < t_end && rt[ti].euler_idx < e_hi) {
                colsum_euler[rt[ti].euler_idx] += static_cast<double>(rt[ti].val);
                ++ti;
              }
            }
          }
        }
      }
    }

    bool has_zero_colsum = false;
    for (std::size_t e = 0; e < n_; ++e) {
      if (colsum_euler[e] == 0.0) {
        has_zero_colsum = true;
        break;
      }
    }

    // Allocate result_ only at the start of Pass 2 if run() was called.
    RkView target;
    if (out_ptr != nullptr) {
      target = *out_ptr;
    } else {
      result_.resize(n_ * w);
      target = RkView(result_);
    }

    // Precompute base_items (only used on rows that fall back to legacy heapsort).
    std::vector<SortItem> base_items;
    if (has_zero_colsum || threshold_start_ < 0.0) {
      base_items.resize(n_);
      for (std::size_t e = 0; e < n_; ++e) {
        const uint32_t col = euler_order[e];
        const float normalized = static_cast<float>(0.0 / colsum_euler[e]);
        base_items[col] = SortItem{static_cast<float>(1.0f / (1.0f + normalized)), col};
      }
    } else {
      // Lazily usable base_items (when colsum_euler[e] > 0, all zero cells have dist = 1.0f).
      base_items.resize(n_);
      for (std::size_t e = 0; e < n_; ++e) {
        const uint32_t col = euler_order[e];
        base_items[col] = SortItem{1.0f, col};
      }
    }

    // Pass 2: Normalize + Tie-Free Top-L Fast-Path + Exact Legacy Fallback
    const bool allow_fast_sort = (!has_zero_colsum && threshold_start_ >= 0.0);

    #pragma omp parallel
    {
      const int tid = get_thread_num();
      EvalWorkspace& ws = workspaces[static_cast<std::size_t>(tid)];
      std::vector<TouchedCell> row_touched;
      std::vector<AncSlice> anc_slices;
      std::vector<SortItem> strict_items;
      std::vector<SortItem> fallback_items;
      strict_items.reserve(std::min<std::size_t>(n_, w * 4));

      #pragma omp for schedule(dynamic, 16)
      for (std::size_t r = 0; r < n_; ++r) {
        eval_row(r, ws, row_touched, anc_slices);
        bool fast_ok = false;

        if (allow_fast_sort) {
          strict_items.clear();
          std::size_t ti = 0;
          const std::size_t t_end = row_touched.size();

          for (std::size_t si = 0; si < anc_slices.size(); ++si) {
            const uint32_t seg_lo = anc_slices[si].lo;
            const uint32_t seg_hi = anc_slices[si].hi;
            const float sval_f = scc_only_val[anc_slices[si].s];
            const double sval_d = static_cast<double>(sval_f);

            while (ti < t_end && row_touched[ti].euler_idx < seg_lo) {
              const TouchedCell& tc = row_touched[ti++];
              if (tc.val != 0.0f) {
                const float normalized = static_cast<float>(
                    static_cast<double>(tc.val) / colsum_euler[tc.euler_idx]);
                const float dist = static_cast<float>(1.0f / (1.0f + normalized));
                if (dist < 1.0f) {
                  strict_items.push_back(SortItem{dist, tc.col});
                }
              }
            }

            if (sval_f != 0.0f) {
              uint32_t pos = seg_lo;
              while (ti < t_end && row_touched[ti].euler_idx < seg_hi) {
                const TouchedCell& tc = row_touched[ti++];
                const uint32_t te = tc.euler_idx;
                for (uint32_t e = pos; e < te; ++e) {
                  const float normalized = static_cast<float>(sval_d / colsum_euler[e]);
                  const float dist = static_cast<float>(1.0f / (1.0f + normalized));
                  if (dist < 1.0f) {
                    strict_items.push_back(SortItem{dist, euler_order[e]});
                  }
                }
                if (tc.val != 0.0f) {
                  const float normalized = static_cast<float>(
                      static_cast<double>(tc.val) / colsum_euler[te]);
                  const float dist = static_cast<float>(1.0f / (1.0f + normalized));
                  if (dist < 1.0f) {
                    strict_items.push_back(SortItem{dist, tc.col});
                  }
                }
                pos = te + 1;
              }
              for (uint32_t e = pos; e < seg_hi; ++e) {
                const float normalized = static_cast<float>(sval_d / colsum_euler[e]);
                const float dist = static_cast<float>(1.0f / (1.0f + normalized));
                if (dist < 1.0f) {
                  strict_items.push_back(SortItem{dist, euler_order[e]});
                }
              }
            } else {
              while (ti < t_end && row_touched[ti].euler_idx < seg_hi) {
                const TouchedCell& tc = row_touched[ti++];
                if (tc.val != 0.0f) {
                  const float normalized = static_cast<float>(
                      static_cast<double>(tc.val) / colsum_euler[tc.euler_idx]);
                  const float dist = static_cast<float>(1.0f / (1.0f + normalized));
                  if (dist < 1.0f) {
                    strict_items.push_back(SortItem{dist, tc.col});
                  }
                }
              }
            }
          }

          while (ti < t_end) {
            const TouchedCell& tc = row_touched[ti++];
            if (tc.val != 0.0f) {
              const float normalized = static_cast<float>(
                  static_cast<double>(tc.val) / colsum_euler[tc.euler_idx]);
              const float dist = static_cast<float>(1.0f / (1.0f + normalized));
              if (dist < 1.0f) {
                strict_items.push_back(SortItem{dist, tc.col});
              }
            }
          }

          if (strict_items.size() >= w) {
            if (strict_items.size() > w) {
              std::nth_element(
                  strict_items.begin(), strict_items.begin() + static_cast<std::ptrdiff_t>(w),
                  strict_items.end(),
                  [](const SortItem& a, const SortItem& b) { return a.dist < b.dist; });
            }
            std::sort(
                strict_items.begin(), strict_items.begin() + static_cast<std::ptrdiff_t>(w),
                [](const SortItem& a, const SortItem& b) { return a.dist < b.dist; });

            bool strictly_increasing = true;
            for (std::size_t p = 1; p < w; ++p) {
              if (!(strict_items[p - 1].dist < strict_items[p].dist)) {
                strictly_increasing = false;
                break;
              }
            }
            if (strictly_increasing && strict_items.size() > w) {
              const float cutoff = strict_items[w - 1].dist;
              for (std::size_t j = w; j < strict_items.size(); ++j) {
                if (!(cutoff < strict_items[j].dist)) {
                  strictly_increasing = false;
                  break;
                }
              }
            }
            if (strictly_increasing) {
              const std::size_t out_base = r * w;
              for (std::size_t p = 0; p < w; ++p) {
                target.set_u32(out_base + p, strict_items[p].id);
              }
              fast_ok = true;
            }
          }
        }

        if (!fast_ok) {
          if (fallback_items.empty()) fallback_items.resize(n_);
          std::memcpy(fallback_items.data(), base_items.data(), n_ * sizeof(SortItem));

          std::size_t ti = 0;
          const std::size_t t_end = row_touched.size();

          for (std::size_t si = 0; si < anc_slices.size(); ++si) {
            const uint32_t seg_lo = anc_slices[si].lo;
            const uint32_t seg_hi = anc_slices[si].hi;
            const float sval_f = scc_only_val[anc_slices[si].s];
            const double sval_d = static_cast<double>(sval_f);

            while (ti < t_end && row_touched[ti].euler_idx < seg_lo) {
              const TouchedCell& tc = row_touched[ti++];
              if (tc.val != 0.0f) {
                const float normalized = static_cast<float>(
                    static_cast<double>(tc.val) / colsum_euler[tc.euler_idx]);
                fallback_items[tc.col].dist = static_cast<float>(1.0f / (1.0f + normalized));
              }
            }

            if (sval_f != 0.0f) {
              uint32_t pos = seg_lo;
              while (ti < t_end && row_touched[ti].euler_idx < seg_hi) {
                const TouchedCell& tc = row_touched[ti++];
                const uint32_t te = tc.euler_idx;
                for (uint32_t e = pos; e < te; ++e) {
                  const float normalized = static_cast<float>(sval_d / colsum_euler[e]);
                  fallback_items[euler_order[e]].dist =
                      static_cast<float>(1.0f / (1.0f + normalized));
                }
                if (tc.val != 0.0f) {
                  const float normalized = static_cast<float>(
                      static_cast<double>(tc.val) / colsum_euler[te]);
                  fallback_items[tc.col].dist =
                      static_cast<float>(1.0f / (1.0f + normalized));
                }
                pos = te + 1;
              }
              for (uint32_t e = pos; e < seg_hi; ++e) {
                const float normalized = static_cast<float>(sval_d / colsum_euler[e]);
                fallback_items[euler_order[e]].dist =
                    static_cast<float>(1.0f / (1.0f + normalized));
              }
            } else {
              while (ti < t_end && row_touched[ti].euler_idx < seg_hi) {
                const TouchedCell& tc = row_touched[ti++];
                if (tc.val != 0.0f) {
                  const float normalized = static_cast<float>(
                      static_cast<double>(tc.val) / colsum_euler[tc.euler_idx]);
                  fallback_items[tc.col].dist =
                      static_cast<float>(1.0f / (1.0f + normalized));
                }
              }
            }
          }

          while (ti < t_end) {
            const TouchedCell& tc = row_touched[ti++];
            if (tc.val != 0.0f) {
              const float normalized = static_cast<float>(
                  static_cast<double>(tc.val) / colsum_euler[tc.euler_idx]);
              fallback_items[tc.col].dist = static_cast<float>(1.0f / (1.0f + normalized));
            }
          }

          heapsort(fallback_items.data(), static_cast<int>(n_));
          const std::size_t out_base = r * w;
          for (std::size_t p = 0; p < w; ++p) {
            target.set_u32(out_base + p, fallback_items[p].id);
          }
        }
      }
    }
  }

  void run_legacy_trace() {
    const std::size_t w = static_cast<std::size_t>(width_);
    correlations_.assign(n_ * w, 0.0f);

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
          const uint32_t* tk1 = k_ > 0 ? (top_k_sorted.data() + row * k_sz) : nullptr;
          const int len1 = top_k_len[row];
          for (int pos = 0; pos < width_; ++pos) {
            const uint32_t neighbor = ranks_[row_base + static_cast<std::size_t>(pos)];
            const uint32_t* tk2 = k_ > 0 ? (top_k_sorted.data() + static_cast<std::size_t>(neighbor) * k_sz) : nullptr;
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

    increments_.clear();
    trace_.clear();

    indexes_.resize(n_);
    lowlink_.resize(n_);
    on_stack_.resize(n_);
    stack_.reserve(n_);
    dfs_.reserve(n_);

    double threshold = threshold_start_;
    bool first_iter = true;
    while (threshold < threshold_end_) {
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
      build_scc();
      snapshot->components = components_;
      for (const auto& component : components_) {
        for (uint32_t first : component) {
          for (uint32_t second : component) {
            increment_map(first, second, threshold);
          }
        }
      }
      snapshot->cumulative_increments = increments_;

      const double next_threshold = threshold + threshold_increment_;
      if (next_threshold == threshold)
        throw std::runtime_error("CORGRAPH: threshold increment no longer advances in double precision");
      threshold = next_threshold;
    }

    normalize_and_sort_trace();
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
    components_.clear();
    next_index_ = 0;

    const std::size_t w = static_cast<std::size_t>(width_);
    auto emit_singleton = [&](uint32_t node) {
      components_.push_back(std::vector<uint32_t>{node});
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
            on_stack_[popped] = 0;
            component.push_back(popped);
          } while (popped != node);
          components_.push_back(std::move(component));
        }
        dfs_.pop_back();
        if (!dfs_.empty()) {
          const uint32_t parent = dfs_.back().node;
          lowlink_[parent] = std::min(lowlink_[parent], lowlink_[node]);
        }
      }
    }
  }

  void normalize_and_sort_trace() {
    std::vector<double> column_sums(n_, 0.0);
    for (const auto& kv : increments_) {
      const std::size_t col = static_cast<std::size_t>(kv.first % n_);
      column_sums[col] += kv.second;
    }

    std::vector<SortItem> base_items(n_);
    for (std::size_t col = 0; col < n_; ++col) {
      const float normalized = static_cast<float>(0.0 / column_sums[col]);
      base_items[col] = SortItem{static_cast<float>(1.0f / (1.0f + normalized)),
                                 static_cast<uint32_t>(col)};
    }

    const std::size_t w = static_cast<std::size_t>(width_);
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

  RkView input_;
  std::size_t n_;
  int width_;
  int k_;
  double threshold_start_, threshold_end_, threshold_increment_;
  std::string correlation_;
  bool capture_trace_;
  bool all_rows_unique_ = false;

  // Non-trace result (only allocated at Pass 2 if run() is called).
  std::vector<uint32_t> result_;

  // Non-trace Kernel 1 inputs (freed right after Kernel 1).
  std::vector<uint8_t> topk_unique_;
  std::vector<uint32_t> desc_ids_;
  std::vector<uint16_t> desc_pos_;
  std::vector<DescEntry> desc_entries_;
  std::vector<uint32_t> desc_row_sizes_;

  // Trace-path fields (preserved 100% intact for capture_trace_ == true).
  std::vector<uint32_t> ranks_;
  std::vector<float> correlations_;
  std::map<uint64_t, float> increments_;
  std::vector<uint32_t> adj_to_;
  std::vector<float> adj_weight_;
  std::vector<uint32_t> adj_row_len_;
  std::vector<int> indexes_, lowlink_;
  std::vector<uint8_t> on_stack_;
  std::vector<uint32_t> stack_;
  std::vector<Frame> dfs_;
  std::vector<std::vector<uint32_t>> components_;
  std::vector<TraceThreshold> trace_;
  std::vector<float> final_distances_;
  int next_index_ = 0;
};

#endif  // CORRELATION_GRAPH_CORE_HPP
