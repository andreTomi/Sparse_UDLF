#ifndef RDPAC_SPARSE_CORE_HPP
#define RDPAC_SPARSE_CORE_HPP

#include "SparseMatrix.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// OpenMP, bit-exact sparse reformulation of the legacy RDPAC pipeline
// (repo-root RDPAC.cpp). The framework coupling lives in RDPAC.hpp; this
// header stays standalone so the parity gates (Source/tests) can run it
// against the frozen dense reference at any thread count. The iteration
// loop hoists W (15x -> 1x): W depends only on rk_, which is frozen while
// the k-loop runs, so the reference's per-iteration clean+generate+
// normalize of W is idempotent and runs once.
//
// Layout: rk_ is the framework's positional N x list_width ranked list
// (wrapped in RkView to support both std::vector<int>& and uint32_t*).
// rwl_/prod_ are positional N x list_width buffers (column id is
// rk_[row*width + pos]), lazily allocated and staged-freed to minimize
// peak RSS. Phase 2 replaces fill_ CSRMatrix with a 2-pass flat reverse
// top-L CSR index (rev_rowptr_, rev_src_, rev_pos16_/32_) freed right
// after sort_rows(false) (or after post_fill). Phase 3 stores nonzero
// entries in a 2-pass flat CSR (nz_rowptr_, nz_col_, nz_pos16_/32_).
// Phase 1 uses Gustavson row-wise scatter for multiply_l1_out_of_place,
// materializes nz_val_ while freeing rwl_, and builds a flat SoA Eytzinger
// inverse index (inv_col_, inv_pos16_/32_) for multiply_l1_inplace.
//
// Bit-exactness contract: accumulation order mirrors the dense loops
// (lk asc, j asc, i asc) in float; sumIdentityAlpha's diagonal promotes to
// double exactly as the reference expression does. OpenMP splits only
// row-independent work (or reader/writer phases separated by a barrier),
// so results are identical at any thread count -- enforced by the parity
// gate and the thread-determinism sha256 check. Do NOT compile with
// -ffast-math or -ffp-contract=fast.
//
// Wait policy: on SMT hosts, run under OMP_WAIT_POLICY=PASSIVE. libgomp's
// default ACTIVE spin-wait in multiply_l1_inplace's per-level barriers
// starves the hardware thread each spinner shares a core with. The policy
// only changes the waiting strategy -- results are bit-exact under either.
class RDPACSparseCore {
 public:
  using size_type = std::size_t;
  using Hook = std::function<void(const char*)>;

  RDPACSparseCore(std::vector<int>& ranked_lists,
                  size_type n, size_type l, size_type list_width,
                  double p, double pl, int k_start, int k_inc, int k_end)
      : rk_(ranked_lists), n_(n), l_(l), width_(list_width),
        p_(p), pl_(pl), k_start_(k_start), k_inc_(k_inc), k_end_(k_end) {
    validate();
  }

  RDPACSparseCore(uint32_t* ranked_lists, size_type total_size,
                  size_type n, size_type l, size_type list_width,
                  double p, double pl, int k_start, int k_inc, int k_end)
      : rk_(ranked_lists, total_size), n_(n), l_(l), width_(list_width),
        p_(p), pl_(pl), k_start_(k_start), k_inc_(k_inc), k_end_(k_end) {
    validate();
  }

  // Full pipeline in the exact order of run_reference_pipeline().
  // Hook names are stable and are what test_rdpac_parity compares.
  void run(Hook hook = nullptr) {
    fill_and_sort();
    if (!hook) {
      free_rev();
    }
    notify(hook, "post_fill");
    free_rev();

    // W-hoist (15x -> 1x): W is a pure function of rk_ (frozen while the
    // loop runs) and p/k_end, so the dense loop's clean+generate+normalize
    // of W is idempotent. Run it once, in the reference's first-iteration
    // order: generate -> [dump w_k] -> copy raw W into RWL -> normalize
    // RWL -> [dump rwl_post_norm] -> normalize W.
    generate_w();
    notify(hook, "w_k");
    copy_w_to_rwl();
    normalize_rwl();
    notify(hook, "rwl_post_norm");
    normalize_w();

    std::vector<std::vector<int32_t>> dense_idx_tls(
        static_cast<size_type>(omp_get_max_threads()),
        std::vector<int32_t>(n_, -1));
    bool first = true;
    for (long long k = k_start_; k <= k_end_;
         k += static_cast<long long>(k_inc_)) {
      // Upstream computes curK = K_END on every iteration (the loop variable
      // only selects first/last bookkeeping); mirror that quirk exactly.
      // Iterations after the first re-normalize RWL only: W already holds
      // the value the reference would regenerate (see the hoist above).
      if (!first) normalize_rwl();

      const bool store = (k == static_cast<long long>(k_end_));
      multiply_by_transpose(store, dense_idx_tls);

      sum_identity_alpha(0.95f);
      if (first) notify(hook, "post_iter0");
      first = false;
    }
    {
      std::vector<std::vector<int32_t>>().swap(dense_idx_tls);
    }
    notify(hook, "post_15iter");
    std::vector<float>().swap(w_);

    normalize_rwl();
    prod_.assign(n_ * width_, 0.0f);
    multiply_l1_out_of_place(rwl_);   // RWL x RWL -> prod_ (Gustavson scatter)
    notify(hook, "post_mult1");
    materialize_nz_val_and_free_rwl();
    build_inv();
    tmp_col_.assign(n_, 0.0f);
    multiply_l1_inplace(prod_);       // RWL x prod_ -> prod_ (in-place alias)
    notify(hook, "post_mult2");

    copying_matrix_w_to_dbl();
    std::vector<int32_t>().swap(inv_col_);
    std::vector<uint16_t>().swap(inv_pos16_);
    std::vector<uint32_t>().swap(inv_pos32_);
    std::vector<float>().swap(tmp_col_);
    std::vector<size_type>().swap(nz_rowptr_);
    std::vector<uint32_t>().swap(nz_col_);
    std::vector<uint16_t>().swap(nz_pos16_);
    std::vector<uint32_t>().swap(nz_pos32_);
    std::vector<float>().swap(nz_val_);

    sort_rows(true);
    notify(hook, "final");
  }

  size_type n() const { return n_; }
  size_type l() const { return l_; }
  size_type width() const { return width_; }
  int k_start() const { return k_start_; }
  int k_end() const { return k_end_; }
  size_type fill_nnz() const { return fill_nnz_; }
  size_type nonzero_count() const { return nonzero_count_; }

  int rk(size_type row, size_type pos) const { return rk_[index(row, pos)]; }
  float w(size_type row, size_type pos) const {
    if (row >= n_) {
      throw std::out_of_range("RDPAC w() row out of range");
    }
    if (pos > static_cast<size_type>(k_end_)) {
      throw std::out_of_range("RDPAC w() position past k_end");
    }
    if (w_.empty()) return 0.0f;
    return w_[w_index(row, pos)];
  }
  float rwl(size_type row, size_type pos) const {
    if (row >= n_ || pos >= width_) {
      throw std::out_of_range("RDPAC rwl() index out of range");
    }
    if (!rwl_.empty()) return rwl_[index(row, pos)];
    if (row == 0 && pos == 0) return rwl00_;
    if (nz_val_.empty() || nz_rowptr_.empty()) return 0.0f;
    const NzRowView nz = nz_row_view(row);
    const float* vals = nz_val_.data() + nz_rowptr_[row];
    for (size_type idx = 0; idx < nz.len; ++idx) {
      if (nz.pos_at(idx) == pos) return vals[idx];
    }
    return 0.0f;
  }
  float prod(size_type row, size_type pos) const {
    if (row >= n_ || pos >= width_) {
      throw std::out_of_range("RDPAC prod() index out of range");
    }
    if (prod_.empty()) return 0.0f;
    return prod_[index(row, pos)];
  }
  float fill(size_type row, size_type col) const {
    if (rev_rowptr_.empty() || row >= n_ || col >= n_) {
      return 0.0f;
    }
    float direct = 0.0f;
    for (size_type e = rev_rowptr_[col]; e < rev_rowptr_[col + 1]; ++e) {
      if (rev_src_[e] == static_cast<uint32_t>(row)) {
        direct = pow_pl_[rev_pos(e)];
        break;
      }
    }
    float mirror = 0.0f;
    for (size_type e = rev_rowptr_[row]; e < rev_rowptr_[row + 1]; ++e) {
      if (rev_src_[e] == static_cast<uint32_t>(col)) {
        mirror = pow_pl_[rev_pos(e)];
        break;
      }
    }
    return direct + mirror;
  }
  std::vector<uint32_t> nonzero(size_type row) const {
    const NzRowView v = nz_row_view(row);
    return std::vector<uint32_t>(v.cols, v.cols + v.len);
  }

 private:
  struct RkView {
    int* iptr = nullptr;
    uint32_t* uptr = nullptr;
    size_type len = 0;

    explicit RkView(std::vector<int>& v)
        : iptr(v.data()), uptr(nullptr), len(v.size()) {}
    RkView(uint32_t* p, size_type n_elems)
        : iptr(nullptr), uptr(p), len(n_elems) {}

    size_type size() const { return len; }
    bool is_null() const { return iptr == nullptr && uptr == nullptr; }

    bool read_checked_int(size_type idx, int& out) const {
      if (uptr != nullptr) {
        const uint32_t v = uptr[idx];
        if (v > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
          return false;
        }
        out = static_cast<int>(v);
        return true;
      }
      out = iptr[idx];
      return true;
    }

    int operator[](size_type idx) const {
      return uptr != nullptr ? static_cast<int>(uptr[idx]) : iptr[idx];
    }

    void set(size_type idx, int val) {
      if (uptr != nullptr) {
        uptr[idx] = static_cast<uint32_t>(val);
      } else {
        iptr[idx] = val;
      }
    }
  };

  struct NzRowView {
    const uint32_t* cols;
    const uint32_t* pos32;
    const uint16_t* pos16;
    size_type len;
    uint32_t pos_at(size_type idx) const noexcept {
      return pos16 ? static_cast<uint32_t>(pos16[idx]) : pos32[idx];
    }
  };

  NzRowView nz_row_view(size_type row) const noexcept {
    if (nz_rowptr_.empty()) {
      return {nullptr, nullptr, nullptr, 0};
    }
    const size_type begin = nz_rowptr_[row];
    const size_type end = nz_rowptr_[row + 1];
    const uint32_t* cols = nz_col_.data() + begin;
    const uint16_t* pos16 =
        nz_pos16_.empty() ? nullptr : nz_pos16_.data() + begin;
    const uint32_t* pos32 =
        nz_pos32_.empty() ? nullptr : nz_pos32_.data() + begin;
    return {cols, pos32, pos16, end - begin};
  }

  static size_type checked_mul(size_type a, size_type b, const char* what) {
    if (b != 0 && a > std::numeric_limits<size_type>::max() / b) {
      throw std::overflow_error(std::string("RDPAC overflow: ") + what);
    }
    return a * b;
  }

  void validate() {
    if (n_ == 0 || l_ == 0 || width_ < l_ || k_end_ <= 0 ||
        k_start_ < 1 || k_inc_ <= 0 || k_end_ > static_cast<int>(width_) ||
        k_start_ > k_end_) {
      throw std::invalid_argument("Invalid RDPAC dimensions/parameters");
    }
    if (rk_.size() != checked_mul(n_, width_, "ranked-list storage") ||
        rk_.is_null()) {
      throw std::invalid_argument("RDPAC ranked-list storage has wrong width");
    }
    if (!std::isfinite(p_) || !std::isfinite(pl_) || p_ < 0.0 || pl_ < 0.0) {
      throw std::invalid_argument("RDPAC p/pl must be finite and non-negative");
    }
    if (width_ > n_) {
      throw std::invalid_argument(
          "RDPAC list width exceeds N (ids must be unique per row)");
    }

    enum class ValidateErr : uint8_t {
      None = 0,
      OutOfRange = 1,
      Duplicate = 2,
      MissingSelf = 3,
    };
    size_type best_row = n_;
    ValidateErr best_err = ValidateErr::None;

    #pragma omp parallel if (n_ >= 64)
    {
      std::vector<int> seen(n_, -1);
      size_type local_best_row = n_;
      ValidateErr local_err = ValidateErr::None;

      #pragma omp for schedule(static)
      for (long long row_ll = 0; row_ll < static_cast<long long>(n_); ++row_ll) {
        const size_type row = static_cast<size_type>(row_ll);
        if (local_err != ValidateErr::None && row >= local_best_row) {
          continue;
        }
        bool has_self = false;
        ValidateErr row_err = ValidateErr::None;
        for (size_type pos = 0; pos < width_; ++pos) {
          int col = 0;
          if (!rk_.read_checked_int(index(row, pos), col) || col < 0 ||
              static_cast<size_t>(col) >= n_) {
            row_err = ValidateErr::OutOfRange;
            break;
          }
          if (seen[col] == static_cast<int>(row)) {
            row_err = ValidateErr::Duplicate;
            break;
          }
          seen[col] = static_cast<int>(row);
          has_self = has_self || (col == static_cast<int>(row));
        }
        if (row_err == ValidateErr::None && !has_self) {
          row_err = ValidateErr::MissingSelf;
        }
        if (row_err != ValidateErr::None && row < local_best_row) {
          local_best_row = row;
          local_err = row_err;
        }
      }

      if (local_err != ValidateErr::None) {
        #pragma omp critical
        {
          if (local_best_row < best_row) {
            best_row = local_best_row;
            best_err = local_err;
          }
        }
      }
    }

    switch (best_err) {
      case ValidateErr::OutOfRange:
        throw std::invalid_argument("RDPAC rank id out of range");
      case ValidateErr::Duplicate:
        throw std::invalid_argument("RDPAC duplicate id in ranked list row");
      case ValidateErr::MissingSelf:
        throw std::invalid_argument("RDPAC query missing from ranked list");
      case ValidateErr::None:
        break;
    }
  }

  static void notify(const Hook& hook, const char* phase) {
    if (hook) hook(phase);
  }

  size_t index(size_t row, size_t pos) const { return row * width_ + pos; }
  size_t w_index(size_t row, size_t pos) const {
    return row * static_cast<size_t>(k_end_ + 1) + pos;
  }

  size_type rev_pos(size_type e) const {
    return !rev_pos16_.empty() ? static_cast<size_type>(rev_pos16_[e])
                               : static_cast<size_type>(rev_pos32_[e]);
  }

  void free_rev() {
    std::vector<size_type>{}.swap(rev_rowptr_);
    std::vector<uint32_t>{}.swap(rev_src_);
    std::vector<uint16_t>{}.swap(rev_pos16_);
    std::vector<uint32_t>{}.swap(rev_pos32_);
    std::vector<float>{}.swap(pow_pl_);
  }

  // ---- Phase S1: 2-pass flat reverse top-L CSR + first ranked-list sort ----
  void fill_and_sort() {
    pow_pl_.resize(l_);
    for (size_type pos = 0; pos < l_; ++pos) {
      pow_pl_[pos] = static_cast<float>(std::pow(pl_, pos + 1));
    }

    const size_type total_edges = n_ * l_;
    rev_rowptr_.assign(n_ + 1, 0);

    // Pass 1: parallel count of incoming top-L edges per col
    #pragma omp parallel for schedule(static)
    for (long long row_ll = 0; row_ll < static_cast<long long>(n_); ++row_ll) {
      const size_type row = static_cast<size_type>(row_ll);
      const size_type base = row * width_;
      for (size_type pos = 0; pos < l_; ++pos) {
        const size_type col = static_cast<size_type>(rk_[base + pos]);
        std::atomic_ref<size_type>(rev_rowptr_[col + 1])
            .fetch_add(1, std::memory_order_relaxed);
      }
    }

    // Serial prefix sum into rev_rowptr_
    for (size_type col = 0; col < n_; ++col) {
      rev_rowptr_[col + 1] += rev_rowptr_[col];
    }

    // Pass 2: parallel scatter of (uint32_t(row), pos) into reverse CSR
    rev_src_.resize(total_edges);
    const bool use_pos16 = (l_ <= 65535);
    if (use_pos16) {
      rev_pos16_.resize(total_edges);
      std::vector<uint32_t>{}.swap(rev_pos32_);
    } else {
      rev_pos32_.resize(total_edges);
      std::vector<uint16_t>{}.swap(rev_pos16_);
    }

    std::vector<size_type> write_cur(rev_rowptr_.begin(),
                                     rev_rowptr_.begin() + n_);

    #pragma omp parallel for schedule(static)
    for (long long row_ll = 0; row_ll < static_cast<long long>(n_); ++row_ll) {
      const size_type row = static_cast<size_type>(row_ll);
      const size_type base = row * width_;
      for (size_type pos = 0; pos < l_; ++pos) {
        const size_type col = static_cast<size_type>(rk_[base + pos]);
        const size_type dst =
            std::atomic_ref<size_type>(write_cur[col])
                .fetch_add(1, std::memory_order_relaxed);
        rev_src_[dst] = static_cast<uint32_t>(row);
        if (use_pos16) {
          rev_pos16_[dst] = static_cast<uint16_t>(pos);
        } else {
          rev_pos32_[dst] = static_cast<uint32_t>(pos);
        }
      }
    }

    sort_rows(false);
  }

  // Flat SoA Eytzinger inverse index (col -> position) built after post_mult1
  // for multiply_l1_inplace's prod(l, j) lookups.
  static size_type eytzinger_fill(const std::pair<int32_t, uint32_t>* sorted,
                                  size_type w, size_type k, size_type i,
                                  int32_t* inv_col, uint16_t* inv_pos16,
                                  uint32_t* inv_pos32) {
    if (k <= w) {
      i = eytzinger_fill(sorted, w, 2 * k, i, inv_col, inv_pos16, inv_pos32);
      inv_col[k - 1] = sorted[i].first;
      if (inv_pos16) {
        inv_pos16[k - 1] = static_cast<uint16_t>(sorted[i].second);
      } else {
        inv_pos32[k - 1] = sorted[i].second;
      }
      ++i;
      i = eytzinger_fill(sorted, w, 2 * k + 1, i, inv_col, inv_pos16, inv_pos32);
    }
    return i;
  }

  void build_inv() {
    const size_type total = n_ * width_;
    inv_col_.resize(total);
    const bool use_pos16 = (width_ <= 65535);
    if (use_pos16) {
      inv_pos16_.resize(total);
      std::vector<uint32_t>().swap(inv_pos32_);
    } else {
      inv_pos32_.resize(total);
      std::vector<uint16_t>().swap(inv_pos16_);
    }

    #pragma omp parallel
    {
      std::vector<std::pair<int32_t, uint32_t>> entries(width_);
      #pragma omp for schedule(static)
      for (long long row_ll = 0; row_ll < static_cast<long long>(n_); ++row_ll) {
        const size_type row = static_cast<size_type>(row_ll);
        const size_type row_off = row * width_;
        for (size_type pos = 0; pos < width_; ++pos) {
          entries[pos] = {static_cast<int32_t>(rk_[row_off + pos]),
                          static_cast<uint32_t>(pos)};
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        eytzinger_fill(entries.data(), width_, 1, 0,
                       inv_col_.data() + row_off,
                       use_pos16 ? inv_pos16_.data() + row_off : nullptr,
                       use_pos16 ? nullptr : inv_pos32_.data() + row_off);
      }
    }
  }

  // Position of column col in row via 1-indexed Eytzinger BFS layout, or -1.
  int find_pos_eytzinger(size_type row, int col) const noexcept {
    const size_type row_off = row * width_;
    const int32_t* row_col = inv_col_.data() + row_off;
    const int32_t target = static_cast<int32_t>(col);
    size_type k = 1;
    while (k <= width_) {
      __builtin_prefetch(row_col + (2 * k));
      k = 2 * k + static_cast<size_type>(row_col[k - 1] < target);
    }
    k >>= (std::countr_zero(~k) + 1);
    if (k > 0 && row_col[k - 1] == target) {
      return inv_pos16_.empty()
                 ? static_cast<int>(inv_pos32_[row_off + k - 1])
                 : static_cast<int>(inv_pos16_[row_off + k - 1]);
    }
    return -1;
  }

  void materialize_nz_val_and_free_rwl() {
    nz_val_.resize(nonzero_count_);

    #pragma omp parallel for schedule(static)
    for (long long i_ll = 0; i_ll < static_cast<long long>(n_); ++i_ll) {
      const size_type i = static_cast<size_type>(i_ll);
      const NzRowView nz = nz_row_view(i);
      const size_type off = nz_rowptr_[i];
      for (size_type idx = 0; idx < nz.len; ++idx) {
        nz_val_[off + idx] = rwl_[index(i, nz.pos_at(idx))];
      }
    }
    rwl00_ = rwl_.empty() ? 0.0f : rwl_[0];
    std::vector<float>().swap(rwl_);
  }

  void sort_row_from_scores(size_type row, std::vector<float>& scores,
                            std::vector<int>& cols,
                            std::vector<std::pair<float, int>>& items) {
    bool has_nan = false;
    for (size_type pos = 0; pos < width_; ++pos) {
      if (std::isnan(scores[pos])) {
        has_nan = true;
        break;
      }
    }

    if (has_nan) {
      for (size_t j = 1; j < width_; ++j) {
        const float key_a = scores[j];
        const int key_r = cols[j];
        size_t i = j;
        while (i > 0 && scores[i - 1] < key_a) {
          scores[i] = scores[i - 1];
          cols[i] = cols[i - 1];
          --i;
        }
        scores[i] = key_a;
        cols[i] = key_r;
      }
    } else {
      items.resize(width_);
      for (size_type pos = 0; pos < width_; ++pos) {
        items[pos] = {scores[pos], cols[pos]};
      }
      std::stable_sort(items.begin(), items.end(),
                       [](const auto& a, const auto& b) {
                         return a.first > b.first;
                       });
      for (size_type pos = 0; pos < width_; ++pos) {
        scores[pos] = items[pos].first;
        cols[pos] = items[pos].second;
      }
    }

    size_t query = 0;
    while (query < width_ && cols[query] != static_cast<int>(row)) ++query;
    if (query == width_) return;  // unreachable: validate() checked presence
    if (query != 0) {
      std::swap(cols[0], cols[query]);
      std::swap(scores[0], scores[query]);
    }
    for (size_type pos = 0; pos < width_; ++pos) {
      rk_.set(index(row, pos), cols[pos]);
    }
  }

  void sort_rows(bool use_prod) {
    if (use_prod) {
      #pragma omp parallel
      {
        std::vector<float> scores(width_);
        std::vector<int> cols(width_);
        std::vector<std::pair<float, int>> items(width_);
        #pragma omp for schedule(static)
        for (long long row_ll = 0; row_ll < static_cast<long long>(n_);
             ++row_ll) {
          const size_type row = static_cast<size_type>(row_ll);
          for (size_type pos = 0; pos < width_; ++pos) {
            cols[pos] = rk_[index(row, pos)];
            scores[pos] = prod_[index(row, pos)];
          }
          sort_row_from_scores(row, scores, cols, items);
        }
      }
    } else {
      size_type fill_nnz_acc = 0;
      #pragma omp parallel reduction(+:fill_nnz_acc)
      {
        std::vector<int32_t> pos_in_row(n_, -1);
        std::vector<float> scores(width_);
        std::vector<int> cols(width_);
        std::vector<std::pair<float, int>> items(width_);
        #pragma omp for schedule(static)
        for (long long row_ll = 0; row_ll < static_cast<long long>(n_);
             ++row_ll) {
          const size_type row = static_cast<size_type>(row_ll);
          const size_type base = row * width_;
          for (size_type pos = 0; pos < width_; ++pos) {
            const int col = rk_[base + pos];
            pos_in_row[static_cast<size_type>(col)] = static_cast<int32_t>(pos);
            cols[pos] = col;
            scores[pos] = (pos < l_) ? pow_pl_[pos] : 0.0f;
          }
          const size_type e_begin = rev_rowptr_[row];
          const size_type e_end = rev_rowptr_[row + 1];
          for (size_type e = e_begin; e < e_end; ++e) {
            const int32_t p = pos_in_row[rev_src_[e]];
            if (p >= 0) {
              scores[static_cast<size_type>(p)] += pow_pl_[rev_pos(e)];
            }
            if (p < 0 || static_cast<size_type>(p) >= l_) {
              ++fill_nnz_acc;
            }
          }
          for (size_type pos = 0; pos < width_; ++pos) {
            pos_in_row[static_cast<size_type>(cols[pos])] = -1;
          }
          sort_row_from_scores(row, scores, cols, items);
        }
      }
      fill_nnz_ = n_ * l_ + fill_nnz_acc;
    }
  }

  // ---- Phase S2: W generation + normalizations ----------------------------
  void generate_w() {
    const size_type kend = static_cast<size_type>(k_end_);
    w_.assign(n_ * (kend + 1), 0.0f);
    std::vector<float> pow_p(kend);
    for (size_type pos = 0; pos < kend; ++pos) {
      pow_p[pos] = static_cast<float>(std::pow(p_, pos + 1));
    }
    #pragma omp parallel for schedule(static)
    for (long long row_ll = 0; row_ll < static_cast<long long>(n_); ++row_ll) {
      const size_type row = static_cast<size_type>(row_ll);
      float* dst = w_.data() + w_index(row, 0);
      for (size_type pos = 0; pos < kend; ++pos) {
        dst[pos] = pow_p[pos];
      }
      dst[kend] = 0.0f;
    }
  }

  void copy_w_to_rwl() {
    rwl_.assign(n_ * width_, 0.0f);
    #pragma omp parallel for schedule(static)
    for (long long row_ll = 0; row_ll < static_cast<long long>(n_);
         ++row_ll) {
      const size_type row = static_cast<size_type>(row_ll);
      for (size_type pos = 0; pos < static_cast<size_t>(k_end_); ++pos) {
        rwl_[index(row, pos)] = w_[w_index(row, pos)];
      }
    }
  }

  void normalize_rwl() {
    std::vector<float> sums(n_, 0.0f);
    for (size_type row = 0; row < n_; ++row) {
      for (size_type pos = 0; pos < l_; ++pos) {
        sums[static_cast<size_t>(rk_[index(row, pos)])] +=
            rwl_[index(row, pos)];
      }
    }
    #pragma omp parallel for schedule(static)
    for (long long row_ll = 0; row_ll < static_cast<long long>(n_); ++row_ll) {
      const size_type row = static_cast<size_type>(row_ll);
      for (size_type pos = 0; pos < l_; ++pos) {
        const size_t col = static_cast<size_t>(rk_[index(row, pos)]);
        rwl_[index(row, pos)] /= sums[col];
      }
    }
  }

  void normalize_w() {
    std::vector<float> sums(n_, 0.0f);
    for (size_type row = 0; row < n_; ++row) {
      for (size_type pos = 0; pos < static_cast<size_t>(k_end_); ++pos) {
        sums[static_cast<size_t>(rk_[index(row, pos)])] +=
            w_[w_index(row, pos)];
      }
    }
    #pragma omp parallel for schedule(static)
    for (long long row_ll = 0; row_ll < static_cast<long long>(n_); ++row_ll) {
      const size_type row = static_cast<size_type>(row_ll);
      for (size_type pos = 0; pos < static_cast<size_t>(k_end_); ++pos) {
        const size_t col = static_cast<size_t>(rk_[index(row, pos)]);
        w_[w_index(row, pos)] /= sums[col];
      }
    }
  }

  // ---- Phase S3: masked diffusion (multiplyByTranspostL[StoreList]) -------
  void multiply_by_transpose(
      bool store_list, std::vector<std::vector<int32_t>>& dense_idx_tls) {
    nonzero_count_ = 0;
    std::vector<size_type> nz_counts;
    if (store_list) {
      nz_counts.resize(n_, 0);
    }

    #pragma omp parallel
    {
      std::vector<int32_t>& dense_idx =
          dense_idx_tls[static_cast<size_type>(omp_get_thread_num())];
      std::vector<float> row_out(l_, 0.0f);
      #pragma omp for schedule(static)
      for (long long i_ll = 0; i_ll < static_cast<long long>(n_); ++i_ll) {
        const size_type i = static_cast<size_type>(i_ll);
        const size_type row_off = index(i, 0);
        const float* rwl_i = rwl_.data() + row_off;
        for (size_type pos = 0; pos < width_; ++pos) {
          dense_idx[static_cast<size_t>(rk_[row_off + pos])] =
              static_cast<int32_t>(pos);
        }

        for (size_type j = 0; j < l_; ++j) {
          const size_t jrow = static_cast<size_t>(rk_[row_off + j]);
          const size_type j_off = index(jrow, 0);
          const float* w_j = w_.data() + w_index(jrow, 0);
          float acc = 0.0f;
          for (int lk = 0; lk < k_end_; ++lk) {
            const size_t lidx =
                static_cast<size_t>(rk_[j_off + static_cast<size_t>(lk)]);
            const int32_t ipos = dense_idx[lidx];
            const float rw =
                (ipos >= 0) ? rwl_i[static_cast<size_t>(ipos)] : 0.0f;
            const float wv = w_j[static_cast<size_t>(lk)];
            acc += rw * wv;
          }
          row_out[j] = acc;
        }

        float* rwl_out = rwl_.data() + row_off;
        if (store_list) {
          size_type cnt = 0;
          for (size_type j = 0; j < l_; ++j) {
            const float val = row_out[j];
            rwl_out[j] = val;
            if (val > 0.0f) ++cnt;
          }
          nz_counts[i] = cnt;
        } else {
          for (size_type j = 0; j < l_; ++j) {
            rwl_out[j] = row_out[j];
          }
        }

        for (size_type pos = 0; pos < width_; ++pos) {
          dense_idx[static_cast<size_t>(rk_[row_off + pos])] = -1;
        }
      }
    }

    if (store_list) {
      nz_rowptr_.resize(n_ + 1);
      nz_rowptr_[0] = 0;
      for (size_type i = 0; i < n_; ++i) {
        nz_rowptr_[i + 1] = nz_rowptr_[i] + nz_counts[i];
      }
      nonzero_count_ = nz_rowptr_[n_];
      nz_col_.resize(nonzero_count_);
      const bool use_u16 = (l_ <= 65535);
      if (use_u16) {
        nz_pos16_.resize(nonzero_count_);
        std::vector<uint32_t>().swap(nz_pos32_);
      } else {
        nz_pos32_.resize(nonzero_count_);
        std::vector<uint16_t>().swap(nz_pos16_);
      }

      #pragma omp parallel for schedule(static)
      for (long long i_ll = 0; i_ll < static_cast<long long>(n_); ++i_ll) {
        const size_type i = static_cast<size_type>(i_ll);
        size_type out = nz_rowptr_[i];
        const size_type row_off = index(i, 0);
        const float* rwl_i = rwl_.data() + row_off;
        for (size_type j = 0; j < l_; ++j) {
          if (rwl_i[j] > 0.0f) {
            nz_col_[out] = static_cast<uint32_t>(rk_[row_off + j]);
            if (use_u16) {
              nz_pos16_[out] = static_cast<uint16_t>(j);
            } else {
              nz_pos32_[out] = static_cast<uint32_t>(j);
            }
            ++out;
          }
        }
      }
    }
  }

  void sum_identity_alpha(float alpha) {
    #pragma omp parallel for schedule(static)
    for (long long i_ll = 0; i_ll < static_cast<long long>(n_); ++i_ll) {
      const size_type i = static_cast<size_type>(i_ll);
      for (size_type jc = 0; jc < width_; ++jc) {
        const int j = rk_[index(i, jc)];
        float& cell = rwl_[index(i, jc)];
        if (static_cast<size_t>(j) != i) {
          cell *= alpha;
        } else {
          const float lhs = cell * alpha;
          const double rhs = 1.0 * (1.0 - static_cast<double>(alpha));
          cell = static_cast<float>(lhs + rhs);
        }
      }
    }
  }

  // ---- Phase S5: multiplyL1 (two calls) ------------------------------------
  // Call #1: out-of-place RWL x m2 -> prod_ via row-wise Gustavson scatter.
  void multiply_l1_out_of_place(const std::vector<float>& m2) {
    const size_type eff_w =
        std::min(width_, std::max(l_, static_cast<size_type>(k_end_)));

    #pragma omp parallel
    {
      std::vector<int32_t> pos_in_i(n_, -1);
      std::vector<float> row_acc(width_, 0.0f);

      #pragma omp for schedule(static)
      for (long long i_ll = 0; i_ll < static_cast<long long>(n_); ++i_ll) {
        const size_type i = static_cast<size_type>(i_ll);
        const NzRowView nz = nz_row_view(i);

        bool row_ok = true;
        for (size_type idx = 0; idx < nz.len; ++idx) {
          const float v1 = rwl_[index(i, nz.pos_at(idx))];
          if (!std::isfinite(v1) || std::signbit(v1)) {
            row_ok = false;
            break;
          }
        }

        if (!row_ok) {
          for (size_type jc = 0; jc < width_; ++jc) {
            const int j = rk_[index(i, jc)];
            float acc = 0.0f;
            for (size_type idx = 0; idx < nz.len; ++idx) {
              const size_type l = nz.cols[idx];
              const float v1 = rwl_[index(i, nz.pos_at(idx))];
              float v2 = 0.0f;
              const size_type l_off = index(l, 0);
              for (size_type pl = 0; pl < width_; ++pl) {
                if (rk_[l_off + pl] == j) {
                  v2 = m2[l_off + pl];
                  break;
                }
              }
              acc += v1 * v2;
            }
            prod_[index(i, jc)] = acc;
          }
          continue;
        }

        const size_type i_off = index(i, 0);
        for (size_type jc = 0; jc < width_; ++jc) {
          pos_in_i[static_cast<size_t>(rk_[i_off + jc])] =
              static_cast<int32_t>(jc);
          row_acc[jc] = 0.0f;
        }

        for (size_type idx = 0; idx < nz.len; ++idx) {
          const size_type l = nz.cols[idx];
          const float v1 = rwl_[i_off + nz.pos_at(idx)];
          const size_type l_off = index(l, 0);
          const float* m2_l = &m2[l_off];
          for (size_type pl = 0; pl < eff_w; ++pl) {
            const int32_t jc = pos_in_i[static_cast<size_t>(rk_[l_off + pl])];
            if (jc >= 0) {
              row_acc[static_cast<size_t>(jc)] += v1 * m2_l[pl];
            }
          }
        }

        for (size_type jc = 0; jc < width_; ++jc) {
          prod_[i_off + jc] = row_acc[jc];
          pos_in_i[static_cast<size_t>(rk_[i_off + jc])] = -1;
        }
      }
    }
  }

  // Call #2: in-place RWL x prod_ -> prod_.
  void multiply_l1_inplace(std::vector<float>& prod) {
    #pragma omp parallel
    {
      for (size_type jc = 0; jc < width_; ++jc) {
        #pragma omp for schedule(static)
        for (long long i_ll = 0; i_ll < static_cast<long long>(n_); ++i_ll) {
          const size_type i = static_cast<size_type>(i_ll);
          const int j = rk_[index(i, jc)];
          const NzRowView nz = nz_row_view(i);
          const float* vals = nz_val_.data() + nz_rowptr_[i];
          float acc = 0.0f;
          for (size_type idx = 0; idx < nz.len; ++idx) {
            const size_type l = nz.cols[idx];
            const float v1 = vals[idx];
            const int pj = find_pos_eytzinger(l, j);
            const float v2 =
                (pj >= 0) ? prod[index(l, static_cast<size_t>(pj))] : 0.0f;
            acc += v1 * v2;
          }
          tmp_col_[i] = acc;
        }

        #pragma omp for schedule(static)
        for (long long i_ll = 0; i_ll < static_cast<long long>(n_); ++i_ll) {
          const size_type i = static_cast<size_type>(i_ll);
          prod_[index(i, jc)] = tmp_col_[i];
        }
      }
    }
  }

  void copying_matrix_w_to_dbl() {
    #pragma omp parallel for schedule(static)
    for (long long i_ll = 0; i_ll < static_cast<long long>(n_); ++i_ll) {
      const size_type i = static_cast<size_type>(i_ll);
      for (size_type pos = 0; pos < width_; ++pos) {
        float& cell = prod_[index(i, pos)];
        if (cell < 0.0f) {
          cell = static_cast<float>(static_cast<long>(n_) -
                                    static_cast<long>(pos));
        }
      }
    }
  }

  RkView rk_;
  size_type n_, l_, width_;
  double p_, pl_;
  int k_start_, k_inc_, k_end_;
  std::vector<float> w_, rwl_, prod_;

  // Phase 2: 2-pass flat reverse top-L CSR (freed after post_fill)
  std::vector<size_type> rev_rowptr_;
  std::vector<uint32_t> rev_src_;
  std::vector<uint16_t> rev_pos16_;
  std::vector<uint32_t> rev_pos32_;
  std::vector<float> pow_pl_;
  size_type fill_nnz_ = 0;

  // Phase 3: 2-pass flat nonzero CSR (freed after post_mult2)
  std::vector<size_type> nz_rowptr_;
  std::vector<uint32_t> nz_col_;
  std::vector<uint16_t> nz_pos16_;
  std::vector<uint32_t> nz_pos32_;
  size_type nonzero_count_{0};

  // Phase 1: materialized nonzero RWL values + flat SoA Eytzinger inverse index
  std::vector<float> nz_val_;
  float rwl00_ = 0.0f;
  std::vector<int32_t> inv_col_;
  std::vector<uint16_t> inv_pos16_;
  std::vector<uint32_t> inv_pos32_;
  std::vector<float> tmp_col_;
};

#endif  // RDPAC_SPARSE_CORE_HPP
