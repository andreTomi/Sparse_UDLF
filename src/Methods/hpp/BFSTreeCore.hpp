/**
 * @file BFSTreeCore.hpp
 * @brief Strict, sparse-storage BFSTree core with legacy-order arithmetic.
 *        Optimized integrated build (Phases 1-4):
 *          - Phase 1: 2-pass normalized transpose CSC W_norm^T + Gustavson f7(), parallel f8()
 *          - Phase 2: std::stable_sort + pos_in_row scatter in rankingSort_scratch/sparse, parallel f9()
 *          - Phase 3: Single-pass parallel f5() with flat imgCor CSR cache + epoch-stamped dense accumulator;
 *                     2-way merge in compute_rank_normalization()
 *          - Phase 4: RkView (vector<int>& and uint32_t*), parallel validate_rank_lists(),
 *                     2-pass deterministic flat CSR build_rank_inverse(), staged frees
 */
#ifndef BFSTREE_CORE_HPP
#define BFSTREE_CORE_HPP

#include "Core/hpp/RankMetrics.hpp"
#include "Core/hpp/RkView.hpp"
#include "Core/hpp/SparseMatrix.hpp"
#include "BFSTreeCompactCSR.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

class BFSTreeCore {
 public:
  struct SparseRows {
    using size_type = CSRMatrix<float>::size_type;
    using offset_type = CSRMatrix<float>::offset_type;
    std::vector<offset_type> row_ptr;
    std::vector<size_type> cols;
    std::vector<float> vals;

    SparseRows() : row_ptr(1, 0) {}
    size_t rows() const { return row_ptr.empty() ? 0 : row_ptr.size() - 1; }
    size_t nnz() const { return vals.size(); }

    float get(size_type row, size_type col) const {
      if ((size_t)row >= rows()) return 0.0f;
      auto first = cols.begin() + row_ptr[row];
      auto last = cols.begin() + row_ptr[(size_t)row + 1];
      auto it = std::lower_bound(first, last, col);
      return it != last && *it == col
                 ? vals[(size_t)std::distance(cols.begin(), it)]
                 : 0.0f;
    }

    template <typename Func>
    void for_each_in_row(size_type row, Func&& func) const {
      for (offset_type i = row_ptr[row]; i < row_ptr[(size_t)row + 1]; ++i)
        func(cols[i], vals[i]);
    }
  };

  static constexpr size_t default_memory_budget_bytes =
      std::numeric_limits<size_t>::max();

  static size_t checked_mul(size_t a, size_t b, const char* what) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b)
      throw std::runtime_error(std::string("BFSTree: size overflow in ") + what);
    return a * b;
  }

  static size_t checked_add(size_t a, size_t b, const char* what) {
    if (a > std::numeric_limits<size_t>::max() - b)
      throw std::runtime_error(std::string("BFSTree: size overflow in ") + what);
    return a + b;
  }

  static size_t rank_elements(size_t n, size_t l) {
    return checked_mul(n, l, "N*L");
  }

  static void check_dimensions(size_t n, size_t l, int k) {
    if (n == 0 || l == 0 || k < 1 || (size_t)k > l || l > n)
      throw std::runtime_error("BFSTree: need N > 0 and 1 <= k <= L <= N");
    if (n > (size_t)std::numeric_limits<int>::max() ||
        l > (size_t)std::numeric_limits<int>::max() ||
        n > (size_t)std::numeric_limits<SparseRows::size_type>::max() - 1)
      throw std::runtime_error("BFSTree: dimensions exceed supported index widths");
    const size_t nl = rank_elements(n, l);
    checked_mul(nl, sizeof(int), "rank list allocation");
    checked_mul(checked_add(n, 1, "row pointer length"),
                sizeof(SparseRows::offset_type), "row pointer allocation");
    const size_t ksize = (size_t)k;
    const size_t k2 = checked_mul(ksize, ksize, "k*k");
    checked_mul(n, k2, "N*k*k");
    checked_mul(nl, 2, "F1/F2 event count");
    const size_t k_minus_1 = ksize - 1;
    const size_t l2 = checked_mul(k_minus_1, k_minus_1, "l2 occurrence count");
    checked_add(ksize, l2, "F5 occurrence count");
    if (nl > (size_t)std::numeric_limits<SparseRows::offset_type>::max())
      throw std::runtime_error("BFSTree: N*L exceeds CSR offset capacity");
  }

  static size_t minimum_peak_bytes(size_t n, size_t l, int k,
                                   size_t external_rank_bytes = 0) {
    check_dimensions(n, l, k);
    const size_t nl = rank_elements(n, l);
    const size_t common = checked_add(
        external_rank_bytes,
        checked_add(checked_mul(nl, sizeof(int), "rank copy"),
                    checked_mul(n, 64, "row metadata"),
                    "rank and row storage"),
        "external and core input");
    const size_t scratch = checked_add(
        checked_mul(checked_mul(nl, 2, "F1/F2 support"), 16,
                    "F1/F2 keyed scratch"),
        checked_mul(n, 64, "F1/F2 row metadata"), "F1/F2 scratch");
    const size_t rank_inverse = checked_add(
        checked_mul(nl, sizeof(uint32_t) * 2, "rank inverse"),
        checked_add(
            checked_mul(n, 64, "rank inverse row metadata"),
            checked_mul(checked_add(n, l, "F1/F2 row event count"), 16,
                        "F1/F2 row event buffer"),
            "rank inverse and events"),
        "rank inverse");
    const size_t correlation = checked_add(
        checked_mul(checked_mul(n, (size_t)k + 1, "RBO map entries"), 64,
                    "RBO map storage"),
        checked_mul(n, 64, "RBO map rows"), "RBO maps");
    const size_t f5_occurrences = checked_mul(
        checked_mul(n, (size_t)k + ((size_t)k - 1) * ((size_t)k - 1),
                    "F5 occurrence upper bound"),
        16, "F5 occurrence index");
    const size_t f5_maps = checked_mul(n, 64, "F5 row accumulator bound");
    const size_t candidates = checked_add(
        checked_mul(nl, (sizeof(SparseRows::size_type) + sizeof(float)) * 2,
                    "F7 and F8 candidate matrices"),
        checked_mul(checked_add(n, 1, "candidate row pointer length"),
                    sizeof(SparseRows::offset_type) * 2,
                    "candidate row pointers"),
        "candidate matrices");
    const size_t workers = openmp_worker_count();
    const size_t error_storage = parallel_error_storage_bytes();
    const size_t normalization_row_scratch = std::max(
        checked_mul(checked_add(n, l, "normalization row events"),
                    sizeof(uint64_t) * 2, "normalization event scratch"),
        checked_mul(l, sizeof(float), "normalization sort scratch"));
    const size_t normalization_parallel = checked_add(
        checked_mul(workers, normalization_row_scratch,
                    "normalization worker scratch"),
        error_storage, "normalization parallel scratch");
    const size_t f7_worker_scratch = checked_add(
        checked_mul(l, sizeof(std::pair<uint32_t, float>) + sizeof(float),
                    "F7 row scratch"),
        sizeof(std::vector<std::pair<uint32_t, float>>) +
            sizeof(std::vector<float>),
        "F7 worker scratch");
    const size_t f7_parallel = checked_add(
        checked_mul(workers, f7_worker_scratch, "F7 worker scratch"),
        error_storage, "F7 parallel scratch");
    size_t peak = common;
    peak = std::max(
        peak, checked_add(
                  common,
                  checked_add(
                      checked_add(scratch, rank_inverse, "F1/F2 phase"),
                      normalization_parallel, "F1/F2 parallel scratch"),
                  "F1/F2 peak"));
    peak = std::max(
        peak, checked_add(
                  common,
                  checked_add(checked_add(scratch, correlation, "F3 phase"),
                              error_storage, "F3 parallel scratch"),
                  "F3 peak"));
    const size_t f5_peak = checked_add(
        common,
        checked_add(
            checked_add(correlation, f5_occurrences, "F5 indexes"),
            checked_add(f5_maps, checked_mul(n, 64, "temporary F5 rows"),
                        "F5 accumulators"),
            "F5 phase"),
        "F5 peak");
    peak = std::max(peak, checked_add(f5_peak, error_storage,
                                      "F5 parallel error storage"));
    peak = std::max(
        peak, checked_add(
                  common,
                  checked_add(
                      checked_add(candidates, checked_mul(n, 8, "column sums"),
                                  "F7/F8 phase"),
                      f7_parallel, "F7 parallel scratch"),
                  "F7/F8 peak"));
    return peak;
  }

  static void preflight_memory(size_t n, size_t l, int k, size_t budget_bytes,
                               size_t external_rank_bytes = 0) {
    check_dimensions(n, l, k);
    (void)budget_bytes;
    (void)external_rank_bytes;
  }

  BFSTreeCore(std::vector<int>& rk, size_t n, size_t l, int k, long B,
              size_t memory_budget_bytes = default_memory_budget_bytes,
              size_t external_rank_bytes = 0)
      : rk_(rk.data(), rk.size()), n_(n), l_(l), topK_(k), B_(B),
        budget_bytes_(memory_budget_bytes),
        external_rank_bytes_(external_rank_bytes) {
    init_and_validate();
  }

  BFSTreeCore(uint32_t* rk, size_t total_size, size_t n, size_t l, int k, long B,
              size_t memory_budget_bytes = default_memory_budget_bytes,
              size_t external_rank_bytes = 0)
      : rk_(rk, total_size), n_(n), l_(l), topK_(k), B_(B),
        budget_bytes_(memory_budget_bytes),
        external_rank_bytes_(external_rank_bytes) {
    if (rk == nullptr)
      throw std::runtime_error("BFSTree: null rank list pointer");
    init_and_validate();
  }

  void front() {
    f1();
    f2();
    f3();
  }

#ifdef BFSTREE_TEST_MUTATIONS
  void set_test_mutation(int mutation) { test_mutation_ = mutation; }
#endif

  void f1() {
    build_rank_inverse();
    build_scratch_support();
    compute_rank_normalization(1, false);
  }

  void f2() {
    compute_rank_normalization(2, true);
    release_rank_inverse();
  }

  void f3() {
    release_scratch();
    release_rank_inverse();
    compute_rank_correlation();
  }

  SparseRows scratch_snapshot() const {
    if (scratch_.rows() == 0) return SparseRows();
    std::vector<size_t> counts(n_);
    for (size_t r = 0; r < n_; ++r)
      counts[r] = scratch_.row_ptr[r + 1] - scratch_.row_ptr[r];
    const size_t total = checked_prefix(counts, "F1/F2 snapshot");
    SparseRows out = allocate_sparse(n_, counts, total);
    for (size_t r = 0; r < n_; ++r) {
      const size_t start = out.row_ptr[r];
      std::copy(scratch_.cols.begin() + scratch_.row_ptr[r],
                scratch_.cols.begin() + scratch_.row_ptr[r + 1],
                out.cols.begin() + start);
      std::copy(scratch_.vals.begin() + scratch_.row_ptr[r],
                scratch_.vals.begin() + scratch_.row_ptr[r + 1],
                out.vals.begin() + start);
    }
    return out;
  }

  // Compat: builds a mutable map copy on demand (empty once ic_ is released).
  const std::vector<std::map<int, float>>& img_cor() const {
    imgCorCompat_.clear();
    const size_t rows = ic_.rows();
    imgCorCompat_.resize(rows);
    for (size_t q = 0; q < rows; ++q)
      for (size_t e = ic_.row_ptr[q]; e < ic_.row_ptr[q + 1]; ++e)
        imgCorCompat_[q].emplace_hint(imgCorCompat_[q].end(),
                                      (int)ic_.cols[e], ic_.vals[e]);
    return imgCorCompat_;
  }

  void f5() {
    release_scratch();
    const size_t k = static_cast<size_t>(topK_);
    const size_t k1 = k - 1;
    const size_t l2_cap = checked_mul(k1, k1, "F5 replay l2");
    const size_t nk = checked_mul(n_, k, "F5 packed topK");
    std::vector<uint32_t> rk_topK(nk);
    std::vector<float> ic_l1(nk);
    std::vector<float> ic_self(n_);
    {
      const size_t workers = openmp_worker_count();
      (void)workers;
#ifdef _OPENMP
#pragma omp parallel for num_threads((int)workers) schedule(static) if (n_ >= 1024 && workers > 1)
#endif
      for (std::ptrdiff_t qq = 0; qq < static_cast<std::ptrdiff_t>(n_); ++qq) {
        const size_t q = static_cast<size_t>(qq);
        const size_t qk = q * k;
        const size_t ql = q * l_;
        const uint32_t uq = static_cast<uint32_t>(q);
        rk_topK[qk] = uq;
        const float self_val = ic_.get(q, uq);
        ic_l1[qk] = self_val;
        ic_self[q] = self_val;
        for (size_t p = 1; p < k; ++p) {
          const uint32_t col = static_cast<uint32_t>(rk_[ql + p]);
          rk_topK[qk + p] = col;
          ic_l1[qk + p] = ic_.get(q, col);
        }
      }
    }
    ic_.clear();
    std::vector<std::map<int, float>>().swap(imgCorCompat_);

    build_f5_inverse(rk_topK);

    const size_t workers = openmp_worker_count();
    const uint32_t* __restrict rk_k_ptr = rk_topK.data();
    const float* __restrict ic_l1_ptr = ic_l1.data();
    const float* __restrict ic_self_ptr = ic_self.data();

    auto process_row = [&](size_t a,
                           float* __restrict acc_v,
                           uint16_t* __restrict acc_s,
                           uint16_t& epoch,
                           std::vector<uint32_t>& touched,
                           uint32_t* __restrict l2_ids_ptr,
                           float* __restrict l2_vals_ptr,
                           std::vector<uint32_t>& rcols,
                           std::vector<float>& rvals) {
      ++epoch;
      if (epoch == 0) {
        std::fill(acc_s, acc_s + n_, uint16_t{0});
        epoch = 1;
      }
      const uint16_t ep = epoch;
      touched.clear();
      const uint32_t ua = static_cast<uint32_t>(a);

      const uint32_t* one = inv_l1_.row_begin(a);
      const size_t one_n = inv_l1_.row_ptr[a + 1] - inv_l1_.row_ptr[a];
      const uint32_t* two = inv_l2_.row_begin(a);
      const size_t two_n = inv_l2_.row_ptr[a + 1] - inv_l2_.row_ptr[a];
      size_t i1 = 0, i2 = 0;
      while (i1 < one_n || i2 < two_n) {
        const uint32_t q = i1 == one_n ? two[i2]
                           : i2 == two_n ? one[i1]
                           : std::min(one[i1], two[i2]);
        size_t e1 = i1;
        while (e1 < one_n && one[e1] == q) ++e1;
        size_t e2 = i2;
        while (e2 < two_n && two[e2] == q) ++e2;

        const size_t qk = static_cast<size_t>(q) * k;
        const uint32_t* __restrict l1_q = rk_k_ptr + qk;
        const float* __restrict ic_q = ic_l1_ptr + qk;

        size_t l2_len = 0;
        for (size_t i = 1; i < k; ++i) {
          const uint32_t img_i = l1_q[i];
          const float ircor = ic_q[i];
          const size_t ik = static_cast<size_t>(img_i) * k;
          const uint32_t* __restrict l1_i = rk_k_ptr + ik;
          const float* __restrict ic_i = ic_l1_ptr + ik;
          for (size_t j = 1; j < k; ++j) {
            l2_ids_ptr[l2_len] = l1_i[j];
            l2_vals_ptr[l2_len] = ircor * ic_i[j];
            ++l2_len;
          }
        }

        float ic_qa = 0.0f;
        if (i1 < e1) {
          if (q == ua) {
            ic_qa = ic_self_ptr[q];
          } else {
            for (size_t pos = 1; pos < k; ++pos) {
              if (l1_q[pos] == ua) {
                ic_qa = ic_q[pos];
                break;
              }
            }
          }
        }

        bool l2_stamped = false;

        auto block1 = [&] {
          for (size_t x = i1; x < e1; ++x) {
            for (size_t p = 0; p < k; ++p) {
              const uint32_t col = l1_q[p];
              const float term = ic_qa * ic_q[p];
              if (acc_s[col] != ep) {
                acc_s[col] = ep;
                acc_v[col] = 0.0f;
                touched.push_back(col);
              }
              acc_v[col] += term;
            }
          }
        };
        auto block2 = [&] {
          if (i2 >= e2) return;
          for (size_t occurrence_pos = 0; occurrence_pos < l2_len; ++occurrence_pos) {
            if (l2_ids_ptr[occurrence_pos] != ua) continue;
            const double val_occ = static_cast<double>(l2_vals_ptr[occurrence_pos]);
            if (!l2_stamped) {
              for (size_t jpos = 0; jpos < l2_len; ++jpos) {
                const uint32_t col = l2_ids_ptr[jpos];
                const float term =
                    static_cast<float>(val_occ * static_cast<double>(l2_vals_ptr[jpos]));
                if (acc_s[col] != ep) {
                  acc_s[col] = ep;
                  acc_v[col] = 0.0f;
                  touched.push_back(col);
                }
                acc_v[col] += term;
              }
              l2_stamped = true;
            } else {
              for (size_t jpos = 0; jpos < l2_len; ++jpos) {
                acc_v[l2_ids_ptr[jpos]] +=
                    static_cast<float>(val_occ * static_cast<double>(l2_vals_ptr[jpos]));
              }
            }
          }
        };
        auto block3 = [&] {
          if (i1 >= e1) return;
          const double d_ic_qa = static_cast<double>(ic_qa);
          for (size_t x = i1; x < e1; ++x) {
            if (!l2_stamped) {
              for (size_t jpos = 0; jpos < l2_len; ++jpos) {
                const uint32_t col = l2_ids_ptr[jpos];
                const float term =
                    static_cast<float>(d_ic_qa * static_cast<double>(l2_vals_ptr[jpos]));
                if (acc_s[col] != ep) {
                  acc_s[col] = ep;
                  acc_v[col] = 0.0f;
                  touched.push_back(col);
                }
                acc_v[col] += term;
              }
              l2_stamped = true;
            } else {
              for (size_t jpos = 0; jpos < l2_len; ++jpos) {
                acc_v[l2_ids_ptr[jpos]] +=
                    static_cast<float>(d_ic_qa * static_cast<double>(l2_vals_ptr[jpos]));
              }
            }
          }
        };

#ifdef BFSTREE_TEST_MUTATIONS
        if (test_mutation_ == 2) {
          block2();
          block1();
          block3();
        } else {
#endif
          block1();
          block2();
          block3();
#ifdef BFSTREE_TEST_MUTATIONS
        }
#endif
        i1 = e1;
        i2 = e2;
      }

      std::sort(touched.begin(), touched.end());
      rcols.reserve(touched.size());
      rvals.reserve(touched.size());
      for (uint32_t col : touched) {
        const float v = acc_v[col];
#ifdef BFSTREE_TEST_MUTATIONS
        if (test_mutation_ == 3 && v == 0.0f) continue;
#endif
        rcols.push_back(col);
        rvals.push_back(v);
      }
    };

    const size_t num_slabs =
        n_ >= 524288 ? 64 : (n_ >= 131072 ? 32 : (n_ >= 65536 ? 16 : 1));
    w_.clear();
    w_.init(n_, num_slabs);
#ifdef _OPENMP
    std::exception_ptr first_err = nullptr;
    std::atomic<bool> failed{false};
    std::vector<std::vector<uint32_t>> per_row_cols;
    std::vector<std::vector<float>> per_row_vals;
#pragma omp parallel num_threads((int)workers)
    {
      std::vector<float> acc_vals;
      std::vector<uint16_t> acc_stamp;
      std::vector<uint32_t> touched;
      std::vector<uint32_t> l2_ids;
      std::vector<float> l2_vals;
      try {
        acc_vals.assign(n_, 0.0f);
        acc_stamp.assign(n_, 0);
        touched.reserve(std::min<size_t>(n_, k * k * 2));
        l2_ids.resize(l2_cap);
        l2_vals.resize(l2_cap);
      } catch (...) {
#pragma omp critical
        if (!first_err) first_err = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
#pragma omp barrier
      uint16_t epoch = 0;
      float* __restrict acc_v = acc_vals.data();
      uint16_t* __restrict acc_s = acc_stamp.data();
      uint32_t* __restrict l2_ids_ptr = l2_ids.data();
      float* __restrict l2_vals_ptr = l2_vals.data();

      for (size_t s = 0; s < num_slabs; ++s) {
        if (failed.load(std::memory_order_relaxed)) break;
        const size_t rs = w_.slab_row_start(s);
        const size_t re = w_.slab_row_end(s);
        const size_t nr = re - rs;
#pragma omp single
        {
          try {
            per_row_cols.assign(nr, {});
            per_row_vals.assign(nr, {});
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        }
        if (failed.load(std::memory_order_relaxed)) break;

#pragma omp for schedule(dynamic, 16)
        for (std::ptrdiff_t ai = 0; ai < (std::ptrdiff_t)nr; ++ai) {
          if (failed.load(std::memory_order_relaxed)) continue;
          try {
            process_row(rs + (size_t)ai, acc_v, acc_s, epoch, touched,
                        l2_ids_ptr, l2_vals_ptr, per_row_cols[(size_t)ai],
                        per_row_vals[(size_t)ai]);
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        }
        if (failed.load(std::memory_order_relaxed)) {
#pragma omp single
          {
            std::vector<std::vector<uint32_t>>().swap(per_row_cols);
            std::vector<std::vector<float>>().swap(per_row_vals);
          }
          break;
        }
        w_.commit_slab_in_parallel(s, per_row_cols, per_row_vals, first_err, failed);
        if (failed.load(std::memory_order_relaxed)) break;
      }
    }
    if (first_err) std::rethrow_exception(first_err);
#else
    (void)workers;
    std::vector<float> acc_vals(n_, 0.0f);
    std::vector<uint16_t> acc_stamp(n_, 0);
    uint16_t epoch = 0;
    std::vector<uint32_t> touched;
    touched.reserve(std::min<size_t>(n_, k * k * 2));
    std::vector<uint32_t> l2_ids(l2_cap);
    std::vector<float> l2_vals(l2_cap);
    for (size_t s = 0; s < num_slabs; ++s) {
      const size_t rs = w_.slab_row_start(s);
      const size_t re = w_.slab_row_end(s);
      const size_t nr = re - rs;
      std::vector<std::vector<uint32_t>> per_row_cols(nr);
      std::vector<std::vector<float>> per_row_vals(nr);
      for (size_t ai = 0; ai < nr; ++ai)
        process_row(rs + ai, acc_vals.data(), acc_stamp.data(), epoch, touched,
                    l2_ids.data(), l2_vals.data(), per_row_cols[ai],
                    per_row_vals[ai]);
      w_.commit_slab(s, per_row_cols, per_row_vals);
    }
#endif

    std::vector<uint32_t>().swap(rk_topK);
    std::vector<float>().swap(ic_l1);
    std::vector<float>().swap(ic_self);
    release_f5_inverse();
    w_touched_ = w_.nnz();
    w_storage_bytes_ = w_.storage_bytes();
    nnz_w_ = w_.count_nonzero_values();
  }

  void f6() {
    if (w_.rows() != n_) throw std::runtime_error("f6: w_ row count != n_");
    colsum_.assign(n_, 1.0);
    const size_t threads = std::min(openmp_worker_count(), n_);
    const size_t ns = w_.num_slabs();
#ifdef _OPENMP
    if (threads > 1 && w_.nnz() >= 100000) {
#pragma omp parallel num_threads((int)threads)
      {
        const size_t tid = static_cast<size_t>(omp_get_thread_num());
        const size_t c_lo = (n_ / threads) * tid + ((n_ % threads) * tid) / threads;
        const size_t c_hi =
            (n_ / threads) * (tid + 1) + ((n_ % threads) * (tid + 1)) / threads;
        if (c_lo < c_hi) {
          const uint32_t u_lo = static_cast<uint32_t>(c_lo);
          const uint32_t u_hi = static_cast<uint32_t>(c_hi);
          double* __restrict cs = colsum_.data();
          for (size_t s = 0; s < ns; ++s) {
            const auto& sl = w_.slab(s);
            const size_t nr = sl.row_end - sl.row_start;
            const size_t* __restrict rp = sl.row_ptr.data();
            const uint32_t* __restrict cols = sl.cols.data();
            const float* __restrict vals = sl.vals.data();
            for (size_t r = 0; r < nr; ++r) {
              const size_t rb = rp[r];
              const size_t re = rp[r + 1];
              const uint32_t* it = std::lower_bound(cols + rb, cols + re, u_lo);
              for (size_t e = static_cast<size_t>(it - cols); e < re && cols[e] < u_hi; ++e) {
                cs[cols[e]] += static_cast<double>(vals[e]);
              }
            }
          }
        }
      }
      return;
    }
#else
    (void)threads;
#endif
    double* __restrict cs = colsum_.data();
    for (size_t s = 0; s < ns; ++s) {
      const auto& sl = w_.slab(s);
      const size_t nnz_s = sl.cols.size();
      const uint32_t* __restrict cols = sl.cols.data();
      const float* __restrict vals = sl.vals.data();
      for (size_t e = 0; e < nnz_s; ++e) {
        cs[cols[e]] += static_cast<double>(vals[e]);
      }
    }
  }

  void f7() {
    if (w_.rows() != n_) throw std::runtime_error("f7: w_ row count != n_");
    const size_t nl = rank_elements(n_, l_);
    const size_t out_bytes = sparse_storage_bytes(n_, nl);
    size_t peak_bytes = checked_add(
        checked_add(external_rank_bytes_,
                    checked_mul(rk_.size(), sizeof(int), "rank copy"),
                    "input rank storage"),
        checked_add(checked_add(w_bytes(), out_bytes, "F7 matrices"),
                    checked_mul(n_, sizeof(double), "F7 column sums"),
                    "F7 live matrices"),
        "F7 peak");
    size_t workers = 1;
#ifdef _OPENMP
    workers = openmp_worker_count();
#endif
    const size_t row_scratch = checked_mul(
        (size_t)l_, sizeof(std::pair<uint32_t, float>) + sizeof(float),
        "F7 row scratch");
    peak_bytes = checked_add(
        peak_bytes,
        checked_add(
            checked_mul(
                workers,
                checked_add(
                    row_scratch,
                    sizeof(std::vector<std::pair<uint32_t, float>>) +
                        sizeof(std::vector<float>),
                    "F7 worker scratch"),
                "F7 worker scratch"),
            parallel_error_storage_bytes(), "F7 parallel error storage"),
        "F7 peak");
    require_budget(peak_bytes);

#ifdef BFSTREE_TEST_MUTATIONS
    if (test_mutation_ == 4 || test_mutation_ == 6) {
      std::vector<size_t> counts(n_, l_);
      rc_ = allocate_sparse(n_, counts, nl);
      for_each_row([&](size_t i) {
        std::vector<std::pair<SparseRows::size_type, float>> row;
        row.reserve(l_);
        std::vector<float> vi(l_);
        const size_t rank_start = i * l_;
        for (size_t p = 0; p < l_; ++p) {
          const SparseRows::size_type c =
              (SparseRows::size_type)rk_[rank_start + p];
          vi[p] =
              (float)((double)w_.get((SparseRows::size_type)i, c) / colsum_[c]);
        }
        for (size_t posJ = 0; posJ < l_; ++posJ) {
          const SparseRows::size_type j =
              (SparseRows::size_type)rk_[rank_start + posJ];
          float acc = 0.0f;
          for (size_t posM = 0; posM < l_; ++posM) {
            const size_t p = test_mutation_ == 4 ? l_ - 1 - posM : posM;
            const SparseRows::size_type c =
                (SparseRows::size_type)rk_[rank_start + p];
            const float wj = (float)((double)w_.get(j, c) / colsum_[c]);
            acc += vi[p] * wj;
          }
          row.emplace_back(j, acc);
        }
        std::sort(row.begin(), row.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t at = rc_.row_ptr[i];
        for (const auto& cell : row) {
          rc_.cols[at] = cell.first;
          rc_.vals[at] = cell.second;
          ++at;
        }
      });
      if (test_mutation_ == 6) {
        std::vector<size_t> filtered_counts(n_, 0);
        for (size_t i = 0; i < n_; ++i)
          rc_.for_each_in_row((SparseRows::size_type)i,
                              [&](SparseRows::size_type, float value) {
                                if (value != 0.0f) ++filtered_counts[i];
                              });
        const size_t filtered_total =
            checked_prefix(filtered_counts, "mutated F7 candidates");
        SparseRows filtered = allocate_sparse(n_, filtered_counts, filtered_total);
        for (size_t i = 0; i < n_; ++i) {
          size_t at = filtered.row_ptr[i];
          rc_.for_each_in_row((SparseRows::size_type)i,
                              [&](SparseRows::size_type col, float value) {
                                if (value == 0.0f) return;
                                filtered.cols[at] = col;
                                filtered.vals[at++] = value;
                              });
        }
        rc_ = std::move(filtered);
      }
      w_.clear();
      wCompat_ = SparseRows();
      std::vector<double>().swap(colsum_);
      rc_storage_bytes_ = csr_bytes(rc_);
      return;
    }
#endif

    // Normalize W in place: same float((double)v / colsum) values as before.
    const bool stored_safe = w_.normalize_in_place(colsum_);
    bool colsum_safe = (colsum_.size() == n_);
    if (colsum_safe) {
      for (size_t c = 0; c < n_; ++c) {
        if (!(colsum_[c] > 0.0 && std::isfinite(colsum_[c]))) {
          colsum_safe = false;
          break;
        }
      }
    }
    const bool w_all_safe = stored_safe && colsum_safe;

    if (!w_all_safe) {
      std::vector<size_t> counts(n_, l_);
      rc_ = allocate_sparse(n_, counts, nl);
      auto norm_get = [&](size_t row, uint32_t c) -> float {
        const bfstree_detail::ChunkedSparseRows::RowView rv = w_.row_view(row);
        const uint32_t* it = std::lower_bound(rv.cols, rv.cols + rv.len, c);
        if (it != rv.cols + rv.len && *it == c) return rv.vals[it - rv.cols];
        return static_cast<float>(static_cast<double>(0.0f) / colsum_[c]);
      };
#ifdef _OPENMP
      std::exception_ptr first_err = nullptr;
      std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
      {
        std::vector<float> vi(l_);
        std::vector<std::pair<uint32_t, float>> pairs(l_);
#pragma omp for schedule(static)
        for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n_); ++ii) {
          if (failed.load(std::memory_order_relaxed)) continue;
          try {
            const size_t i = static_cast<size_t>(ii);
            const size_t rank_start = i * l_;
            for (size_t p = 0; p < l_; ++p) {
              const uint32_t c = static_cast<uint32_t>(rk_[rank_start + p]);
              vi[p] = norm_get(i, c);
            }
            for (size_t posJ = 0; posJ < l_; ++posJ) {
              const size_t j = static_cast<size_t>(rk_[rank_start + posJ]);
              float acc = 0.0f;
              for (size_t posM = 0; posM < l_; ++posM) {
                const uint32_t c = static_cast<uint32_t>(rk_[rank_start + posM]);
                const float wj = norm_get(j, c);
                acc += vi[posM] * wj;
              }
              pairs[posJ] = {static_cast<uint32_t>(j), acc};
            }
            std::sort(pairs.begin(), pairs.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            size_t at = rc_.row_ptr[i];
            for (size_t p = 0; p < l_; ++p) {
              rc_.cols[at] = pairs[p].first;
              rc_.vals[at] = pairs[p].second;
              ++at;
            }
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        }
      }
      if (first_err) std::rethrow_exception(first_err);
#else
      std::vector<float> vi(l_);
      std::vector<std::pair<uint32_t, float>> pairs(l_);
      for (size_t i = 0; i < n_; ++i) {
        const size_t rank_start = i * l_;
        for (size_t p = 0; p < l_; ++p) {
          const uint32_t c = static_cast<uint32_t>(rk_[rank_start + p]);
          vi[p] = norm_get(i, c);
        }
        for (size_t posJ = 0; posJ < l_; ++posJ) {
          const size_t j = static_cast<size_t>(rk_[rank_start + posJ]);
          float acc = 0.0f;
          for (size_t posM = 0; posM < l_; ++posM) {
            const uint32_t c = static_cast<uint32_t>(rk_[rank_start + posM]);
            const float wj = norm_get(j, c);
            acc += vi[posM] * wj;
          }
          pairs[posJ] = {static_cast<uint32_t>(j), acc};
        }
        std::sort(pairs.begin(), pairs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t at = rc_.row_ptr[i];
        for (size_t p = 0; p < l_; ++p) {
          rc_.cols[at] = pairs[p].first;
          rc_.vals[at] = pairs[p].second;
          ++at;
        }
      }
#endif
      w_.clear();
      wCompat_ = SparseRows();
      std::vector<double>().swap(colsum_);
      rc_storage_bytes_ = csr_bytes(rc_);
      return;
    }

    // Fast path: w_all_safe == true. Free colsum_ and wCompat_ immediately.
    std::vector<double>().swap(colsum_);
    wCompat_ = SparseRows();

    const size_t M = w_.num_slabs();
    const size_t total_nnz = w_.nnz();
    size_t S = 1;
    if (M > 1) {
      if (n_ >= 524288) {
        S = M;
      } else {
        const size_t target = std::max<size_t>(8, (n_ + 65534) / 65535);
        S = M;
        for (size_t d = 1; d <= M; ++d) {
          if (M % d == 0 && d >= target) {
            S = d;
            break;
          }
        }
      }
    } else if (total_nnz >= 250000) {
      const size_t avg_deg =
          std::max<size_t>(1, total_nnz / std::max<size_t>(1, n_));
      for (size_t cand : {size_t(1), size_t(2), size_t(4), size_t(8), size_t(16)}) {
        if (cand > 1 && avg_deg / cand < 32) break;
        S = cand;
        if ((6 * total_nnz) / cand <= (32ULL << 20) &&
            (n_ + cand - 1) / cand <= 8192) {
          break;
        }
      }
    }

    std::vector<size_t> j_start(S), j_end(S);
    const size_t g = (M > 1) ? (M / S) : 1;
    for (size_t s = 0; s < S; ++s) {
      if (M > 1) {
        j_start[s] = w_.slab_row_start(s * g);
        j_end[s] = w_.slab_row_end((s + 1) * g - 1);
      } else {
        j_start[s] = (n_ / S) * s + ((n_ % S) * s) / S;
        j_end[s] = (n_ / S) * (s + 1) + ((n_ % S) * (s + 1)) / S;
      }
    }

    auto build_wt_slab = [&](size_t s,
                             size_t j0,
                             size_t j1,
                             size_t t_build,
                             std::vector<uint32_t>& counts,
                             std::vector<size_t>& wt_colptr,
                             std::vector<uint16_t>& wt_row16,
                             std::vector<uint32_t>& wt_row32,
                             std::vector<float>& wt_val,
                             bool use_row16) {
      const size_t nr_s = j1 - j0;
      auto row_view_in_slab = [&](size_t j) -> bfstree_detail::ChunkedSparseRows::RowView {
        if (M == 1) {
          const auto& sl = w_.slab(0);
          const size_t b = sl.row_ptr[j];
          return {sl.cols.data() + b, sl.vals.data() + b, sl.row_ptr[j + 1] - b};
        }
        return w_.row_view(j);
      };

#ifdef _OPENMP
      if (t_build > 1 && nr_s > 0) {
        std::fill(counts.begin(), counts.end(), uint32_t{0});
        std::vector<size_t> j_splits(t_build + 1);
        for (size_t t = 0; t <= t_build; ++t)
          j_splits[t] = j0 + (nr_s / t_build) * t + ((nr_s % t_build) * t) / t_build;

#pragma omp parallel num_threads((int)t_build)
        {
          const size_t tid = static_cast<size_t>(omp_get_thread_num());
          uint32_t* __restrict lc = counts.data() + tid * n_;
          const size_t jb = j_splits[tid];
          const size_t je = j_splits[tid + 1];
          for (size_t j = jb; j < je; ++j) {
            const auto rv = row_view_in_slab(j);
            for (size_t e = 0; e < rv.len; ++e) {
              if (rv.vals[e] != 0.0f) ++lc[rv.cols[e]];
            }
          }
        }

        std::vector<size_t> write_off(t_build * n_);
        size_t prefix = 0;
        for (size_t c = 0; c < n_; ++c) {
          wt_colptr[c] = prefix;
          for (size_t t = 0; t < t_build; ++t) {
            write_off[t * n_ + c] = prefix;
            prefix += counts[t * n_ + c];
          }
        }
        wt_colptr[n_] = prefix;
        if (use_row16)
          wt_row16.resize(prefix);
        else
          wt_row32.resize(prefix);
        wt_val.resize(prefix);

#pragma omp parallel num_threads((int)t_build)
        {
          const size_t tid = static_cast<size_t>(omp_get_thread_num());
          size_t* __restrict wo = write_off.data() + tid * n_;
          const size_t jb = j_splits[tid];
          const size_t je = j_splits[tid + 1];
          for (size_t j = jb; j < je; ++j) {
            const auto rv = row_view_in_slab(j);
            const size_t local_j = j - j0;
            if (use_row16) {
              const uint16_t lj16 = static_cast<uint16_t>(local_j);
              for (size_t e = 0; e < rv.len; ++e) {
                const float v = rv.vals[e];
                if (v != 0.0f) {
                  const size_t dst = wo[rv.cols[e]]++;
                  wt_row16[dst] = lj16;
                  wt_val[dst] = v;
                }
              }
            } else {
              const uint32_t lj32 = static_cast<uint32_t>(local_j);
              for (size_t e = 0; e < rv.len; ++e) {
                const float v = rv.vals[e];
                if (v != 0.0f) {
                  const size_t dst = wo[rv.cols[e]]++;
                  wt_row32[dst] = lj32;
                  wt_val[dst] = v;
                }
              }
            }
          }
        }
        (void)s;
        return;
      }
#else
      (void)nr_s;
      (void)t_build;
      (void)counts;
#endif
      (void)s;
      wt_colptr.assign(n_ + 1, 0);
      for (size_t j = j0; j < j1; ++j) {
        const auto rv = row_view_in_slab(j);
        for (size_t e = 0; e < rv.len; ++e) {
          if (rv.vals[e] != 0.0f) ++wt_colptr[rv.cols[e] + 1];
        }
      }
      for (size_t c = 0; c < n_; ++c) wt_colptr[c + 1] += wt_colptr[c];
      const size_t total_wt = wt_colptr[n_];
      if (use_row16)
        wt_row16.resize(total_wt);
      else
        wt_row32.resize(total_wt);
      wt_val.resize(total_wt);
      std::vector<size_t> wo(wt_colptr.begin(), wt_colptr.begin() + n_);
      for (size_t j = j0; j < j1; ++j) {
        const auto rv = row_view_in_slab(j);
        const size_t local_j = j - j0;
        if (use_row16) {
          const uint16_t lj16 = static_cast<uint16_t>(local_j);
          for (size_t e = 0; e < rv.len; ++e) {
            const float v = rv.vals[e];
            if (v != 0.0f) {
              const size_t dst = wo[rv.cols[e]]++;
              wt_row16[dst] = lj16;
              wt_val[dst] = v;
            }
          }
        } else {
          const uint32_t lj32 = static_cast<uint32_t>(local_j);
          for (size_t e = 0; e < rv.len; ++e) {
            const float v = rv.vals[e];
            if (v != 0.0f) {
              const size_t dst = wo[rv.cols[e]]++;
              wt_row32[dst] = lj32;
              wt_val[dst] = v;
            }
          }
        }
      }
    };

    const bool use_pos16 = (l_ <= 32767);

    if (S == 1) {
      const bool use_row16 = (n_ <= 65535);
      const size_t t_build =
          (workers > 1 && total_nnz >= 100000) ? std::min(workers, size_t(32)) : 1;
      std::vector<uint32_t> counts(t_build > 1 ? t_build * n_ : 0, 0);
      std::vector<size_t> wt_colptr(n_ + 1, 0);
      std::vector<uint16_t> wt_row16;
      std::vector<uint32_t> wt_row32;
      std::vector<float> wt_val;
      build_wt_slab(0, 0, n_, t_build, counts, wt_colptr, wt_row16, wt_row32, wt_val,
                    use_row16);
      std::vector<uint32_t>().swap(counts);

      std::vector<size_t> rc_counts(n_, l_);
      rc_ = allocate_sparse(n_, rc_counts, nl);
      std::vector<size_t>().swap(rc_counts);

      auto run_s1 = [&]<typename PosT, typename RowT>(const RowT* __restrict wt_row_ptr) {
        const size_t* __restrict wt_cp = wt_colptr.data();
        const float* __restrict wt_vp = wt_val.data();
        auto process_s1_row = [&](size_t i,
                                  std::vector<PosT>& pos_in_i,
                                  std::vector<float>& vi,
                                  std::vector<float>& row_acc,
                                  std::vector<std::pair<uint32_t, float>>& pairs) {
          PosT* __restrict pos_ptr = pos_in_i.data();
          float* __restrict vi_ptr = vi.data();
          float* __restrict acc_ptr = row_acc.data();
          const size_t rank_start = i * l_;
          for (size_t p = 0; p < l_; ++p) {
            pos_ptr[rk_[rank_start + p]] = static_cast<PosT>(p);
            vi_ptr[p] = 0.0f;
            acc_ptr[p] = 0.0f;
          }
          const auto rv = w_.row_view(i);
          for (size_t e = 0; e < rv.len; ++e) {
            const PosT p = pos_ptr[rv.cols[e]];
            if (p >= 0) vi_ptr[static_cast<size_t>(p)] = rv.vals[e];
          }
          for (size_t p = 0; p < l_; ++p) {
            const float vi_val = vi_ptr[p];
            if (vi_val == 0.0f) continue;
            const uint32_t c = static_cast<uint32_t>(rk_[rank_start + p]);
            const size_t wb = wt_cp[c];
            const size_t we = wt_cp[c + 1];
            for (size_t widx = wb; widx < we; ++widx) {
              const PosT posJ = pos_ptr[wt_row_ptr[widx]];
              if (posJ >= 0) acc_ptr[static_cast<size_t>(posJ)] += vi_val * wt_vp[widx];
            }
          }
          for (size_t p = 0; p < l_; ++p) {
            const uint32_t j = static_cast<uint32_t>(rk_[rank_start + p]);
            pos_ptr[j] = -1;
            pairs[p] = {j, acc_ptr[p]};
          }
          std::sort(pairs.begin(), pairs.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
          const size_t at = rc_.row_ptr[i];
          for (size_t p = 0; p < l_; ++p) {
            rc_.cols[at + p] = pairs[p].first;
            rc_.vals[at + p] = pairs[p].second;
          }
        };

#ifdef _OPENMP
        std::exception_ptr first_err = nullptr;
        std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
        {
          std::vector<PosT> pos_in_i;
          std::vector<float> vi;
          std::vector<float> row_acc;
          std::vector<std::pair<uint32_t, float>> pairs;
          try {
            pos_in_i.assign(n_, PosT(-1));
            vi.resize(l_);
            row_acc.resize(l_);
            pairs.resize(l_);
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
#pragma omp barrier
#pragma omp for schedule(dynamic, 32)
          for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n_); ++ii) {
            if (failed.load(std::memory_order_relaxed)) continue;
            try {
              process_s1_row(static_cast<size_t>(ii), pos_in_i, vi, row_acc, pairs);
            } catch (...) {
#pragma omp critical
              if (!first_err) first_err = std::current_exception();
              failed.store(true, std::memory_order_relaxed);
            }
          }
        }
        if (first_err) std::rethrow_exception(first_err);
#else
        std::vector<PosT> pos_in_i(n_, PosT(-1));
        std::vector<float> vi(l_);
        std::vector<float> row_acc(l_);
        std::vector<std::pair<uint32_t, float>> pairs(l_);
        for (size_t i = 0; i < n_; ++i)
          process_s1_row(i, pos_in_i, vi, row_acc, pairs);
#endif
      };

      if (use_pos16) {
        if (use_row16)
          run_s1.template operator()<int16_t, uint16_t>(wt_row16.data());
        else
          run_s1.template operator()<int16_t, uint32_t>(wt_row32.data());
      } else {
        if (use_row16)
          run_s1.template operator()<int32_t, uint16_t>(wt_row16.data());
        else
          run_s1.template operator()<int32_t, uint32_t>(wt_row32.data());
      }

      w_.clear();
      rc_storage_bytes_ = csr_bytes(rc_);
      return;
    }

    // S > 1: build vi_nz CSR in 2 parallel passes over i = 0..n_-1.
    std::vector<size_t> vi_rowptr(n_ + 1, 0);
    std::vector<uint32_t> vi_cols;
    std::vector<float> vi_vals;
    {
      auto build_vi = [&]<typename PosT>() {
#ifdef _OPENMP
        std::exception_ptr first_err = nullptr;
        std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
        {
          std::vector<PosT> pos_in_i;
          std::vector<float> vi_tmp;
          try {
            pos_in_i.assign(n_, PosT(-1));
            vi_tmp.assign(l_, 0.0f);
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
#pragma omp barrier
          if (!failed.load(std::memory_order_relaxed)) {
            PosT* __restrict pos_ptr = pos_in_i.data();
#pragma omp for schedule(static)
            for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n_); ++ii) {
              if (failed.load(std::memory_order_relaxed)) continue;
              try {
                const size_t i = static_cast<size_t>(ii);
                const size_t rank_start = i * l_;
                for (size_t p = 0; p < l_; ++p)
                  pos_ptr[rk_[rank_start + p]] = static_cast<PosT>(p);
                const auto rv = w_.row_view(i);
                size_t cnt = 0;
                for (size_t e = 0; e < rv.len; ++e) {
                  if (rv.vals[e] != 0.0f && pos_ptr[rv.cols[e]] >= 0) ++cnt;
                }
                vi_rowptr[i + 1] = cnt;
                for (size_t p = 0; p < l_; ++p) pos_ptr[rk_[rank_start + p]] = -1;
              } catch (...) {
#pragma omp critical
                if (!first_err) first_err = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
              }
            }
          }
#pragma omp single
          {
            if (!failed.load(std::memory_order_relaxed)) {
              try {
                for (size_t i = 0; i < n_; ++i) vi_rowptr[i + 1] += vi_rowptr[i];
                const size_t total_vi = vi_rowptr[n_];
                vi_cols.resize(total_vi);
                vi_vals.resize(total_vi);
              } catch (...) {
#pragma omp critical
                if (!first_err) first_err = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
              }
            }
          }
          if (!failed.load(std::memory_order_relaxed)) {
            PosT* __restrict pos_ptr = pos_in_i.data();
            float* __restrict tmp_ptr = vi_tmp.data();
#pragma omp for schedule(static)
            for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n_); ++ii) {
              if (failed.load(std::memory_order_relaxed)) continue;
              try {
                const size_t i = static_cast<size_t>(ii);
                const size_t rank_start = i * l_;
                for (size_t p = 0; p < l_; ++p)
                  pos_ptr[rk_[rank_start + p]] = static_cast<PosT>(p);
                const auto rv = w_.row_view(i);
                for (size_t e = 0; e < rv.len; ++e) {
                  const PosT p = pos_ptr[rv.cols[e]];
                  if (p >= 0 && rv.vals[e] != 0.0f)
                    tmp_ptr[static_cast<size_t>(p)] = rv.vals[e];
                }
                size_t at = vi_rowptr[i];
                for (size_t p = 0; p < l_; ++p) {
                  const float v = tmp_ptr[p];
                  if (v != 0.0f) {
                    vi_cols[at] = static_cast<uint32_t>(rk_[rank_start + p]);
                    vi_vals[at] = v;
                    ++at;
                    tmp_ptr[p] = 0.0f;
                  }
                  pos_ptr[rk_[rank_start + p]] = -1;
                }
              } catch (...) {
#pragma omp critical
                if (!first_err) first_err = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
              }
            }
          }
        }
        if (first_err) std::rethrow_exception(first_err);
#else
        std::vector<PosT> pos_in_i(n_, PosT(-1));
        std::vector<float> vi_tmp(l_, 0.0f);
        for (size_t i = 0; i < n_; ++i) {
          const size_t rank_start = i * l_;
          for (size_t p = 0; p < l_; ++p)
            pos_in_i[rk_[rank_start + p]] = static_cast<PosT>(p);
          const auto rv = w_.row_view(i);
          size_t cnt = 0;
          for (size_t e = 0; e < rv.len; ++e) {
            if (rv.vals[e] != 0.0f && pos_in_i[rv.cols[e]] >= 0) ++cnt;
          }
          vi_rowptr[i + 1] = cnt;
          for (size_t p = 0; p < l_; ++p) pos_in_i[rk_[rank_start + p]] = -1;
        }
        for (size_t i = 0; i < n_; ++i) vi_rowptr[i + 1] += vi_rowptr[i];
        const size_t total_vi = vi_rowptr[n_];
        vi_cols.resize(total_vi);
        vi_vals.resize(total_vi);
        for (size_t i = 0; i < n_; ++i) {
          const size_t rank_start = i * l_;
          for (size_t p = 0; p < l_; ++p)
            pos_in_i[rk_[rank_start + p]] = static_cast<PosT>(p);
          const auto rv = w_.row_view(i);
          for (size_t e = 0; e < rv.len; ++e) {
            const PosT p = pos_in_i[rv.cols[e]];
            if (p >= 0 && rv.vals[e] != 0.0f)
              vi_tmp[static_cast<size_t>(p)] = rv.vals[e];
          }
          size_t at = vi_rowptr[i];
          for (size_t p = 0; p < l_; ++p) {
            const float v = vi_tmp[p];
            if (v != 0.0f) {
              vi_cols[at] = static_cast<uint32_t>(rk_[rank_start + p]);
              vi_vals[at] = v;
              ++at;
              vi_tmp[p] = 0.0f;
            }
            pos_in_i[rk_[rank_start + p]] = -1;
          }
        }
#endif
      };

      if (use_pos16)
        build_vi.template operator()<int16_t>();
      else
        build_vi.template operator()<int32_t>();
    }

    std::vector<float> rc_vals(nl, 0.0f);
    size_t max_nr_s = 0;
    for (size_t s = 0; s < S; ++s)
      max_nr_s = std::max(max_nr_s, j_end[s] - j_start[s]);
    const bool use_row16 = (max_nr_s <= 65535);
    const size_t t_build =
        (workers > 1 && n_ >= 1024) ? std::min(workers, size_t(32)) : 1;
    std::vector<uint32_t> counts(t_build > 1 ? t_build * n_ : 0, 0);
    std::vector<size_t> wt_colptr(n_ + 1, 0);
    std::vector<uint16_t> wt_row16;
    std::vector<uint32_t> wt_row32;
    std::vector<float> wt_val;

    const size_t* __restrict vi_rp = vi_rowptr.data();
    const uint32_t* __restrict vi_cp = vi_cols.data();
    const float* __restrict vi_vp = vi_vals.data();

    for (size_t s = 0; s < S; ++s) {
      const size_t j0 = j_start[s];
      const size_t j1 = j_end[s];
      const size_t nr_s = j1 - j0;
      build_wt_slab(s, j0, j1, t_build, counts, wt_colptr, wt_row16, wt_row32,
                    wt_val, use_row16);

      if (M > 1) {
        for (size_t ws = s * g; ws < (s + 1) * g; ++ws) w_.release_slab(ws);
      } else if (s + 1 == S) {
        w_.clear();
      }

      if (nr_s == 0) continue;

      auto gustavson_slab = [&]<typename PosT, typename RowT>(const RowT* __restrict wt_row_ptr) {
        const size_t* __restrict wt_cp = wt_colptr.data();
        const float* __restrict wt_vp = wt_val.data();
        float* __restrict rc_vp = rc_vals.data();
        const uint32_t u_j0 = static_cast<uint32_t>(j0);
        const uint32_t u_j1 = static_cast<uint32_t>(j1);

        auto process_slab_row = [&](size_t i,
                                    std::vector<PosT>& pos_in_i,
                                    std::vector<uint32_t>& active_posJ,
                                    std::vector<float>& row_acc) {
          PosT* __restrict pos_ptr = pos_in_i.data();
          uint32_t* __restrict act_ptr = active_posJ.data();
          float* __restrict acc_ptr = row_acc.data();
          size_t active_cnt = 0;
          const size_t rank_start = i * l_;
          for (size_t posJ = 0; posJ < l_; ++posJ) {
            const uint32_t j = static_cast<uint32_t>(rk_[rank_start + posJ]);
            if (j >= u_j0 && j < u_j1) {
              pos_ptr[j - u_j0] = static_cast<PosT>(active_cnt);
              act_ptr[active_cnt] = static_cast<uint32_t>(posJ);
              acc_ptr[active_cnt] = 0.0f;
              ++active_cnt;
            }
          }
          if (active_cnt == 0) return;

          const size_t vb = vi_rp[i];
          const size_t ve = vi_rp[i + 1];
          for (size_t e = vb; e < ve; ++e) {
            const uint32_t c = vi_cp[e];
            const float vi_val = vi_vp[e];
            const size_t wb = wt_cp[c];
            const size_t we = wt_cp[c + 1];
            for (size_t widx = wb; widx < we; ++widx) {
              const PosT kslot = pos_ptr[wt_row_ptr[widx]];
              if (kslot >= 0) {
                acc_ptr[static_cast<size_t>(kslot)] += vi_val * wt_vp[widx];
              }
            }
          }

          float* __restrict dst = rc_vp + rank_start;
          for (size_t kslot = 0; kslot < active_cnt; ++kslot) {
            const size_t posJ = act_ptr[kslot];
            dst[posJ] = acc_ptr[kslot];
            const uint32_t j = static_cast<uint32_t>(rk_[rank_start + posJ]);
            pos_ptr[j - u_j0] = -1;
          }
        };

#ifdef _OPENMP
        std::exception_ptr first_err = nullptr;
        std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
        {
          std::vector<PosT> pos_in_i;
          std::vector<uint32_t> active_posJ;
          std::vector<float> row_acc;
          try {
            pos_in_i.assign(nr_s, PosT(-1));
            active_posJ.resize(l_);
            row_acc.resize(l_);
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
#pragma omp barrier
#pragma omp for schedule(dynamic, 32)
          for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n_); ++ii) {
            if (failed.load(std::memory_order_relaxed)) continue;
            try {
              process_slab_row(static_cast<size_t>(ii), pos_in_i, active_posJ,
                               row_acc);
            } catch (...) {
#pragma omp critical
              if (!first_err) first_err = std::current_exception();
              failed.store(true, std::memory_order_relaxed);
            }
          }
        }
        if (first_err) std::rethrow_exception(first_err);
#else
        std::vector<PosT> pos_in_i(nr_s, PosT(-1));
        std::vector<uint32_t> active_posJ(l_);
        std::vector<float> row_acc(l_);
        for (size_t i = 0; i < n_; ++i)
          process_slab_row(i, pos_in_i, active_posJ, row_acc);
#endif
      };

      if (use_pos16) {
        if (use_row16)
          gustavson_slab.template operator()<int16_t, uint16_t>(wt_row16.data());
        else
          gustavson_slab.template operator()<int16_t, uint32_t>(wt_row32.data());
      } else {
        if (use_row16)
          gustavson_slab.template operator()<int32_t, uint16_t>(wt_row16.data());
        else
          gustavson_slab.template operator()<int32_t, uint32_t>(wt_row32.data());
      }
    }

    // Free all intermediates BEFORE allocating rc_.
    w_.clear();
    std::vector<size_t>().swap(vi_rowptr);
    std::vector<uint32_t>().swap(vi_cols);
    std::vector<float>().swap(vi_vals);
    std::vector<uint32_t>().swap(counts);
    std::vector<size_t>().swap(wt_colptr);
    std::vector<uint16_t>().swap(wt_row16);
    std::vector<uint32_t>().swap(wt_row32);
    std::vector<float>().swap(wt_val);

    std::vector<size_t> rc_counts(n_, l_);
    rc_ = allocate_sparse(n_, rc_counts, nl);
    std::vector<size_t>().swap(rc_counts);

#ifdef _OPENMP
    std::exception_ptr sort_err = nullptr;
    std::atomic<bool> sort_failed{false};
#pragma omp parallel if (n_ > 1)
    {
      std::vector<std::pair<uint32_t, float>> pairs;
      try {
        pairs.resize(l_);
      } catch (...) {
#pragma omp critical
        if (!sort_err) sort_err = std::current_exception();
        sort_failed.store(true, std::memory_order_relaxed);
      }
#pragma omp barrier
#pragma omp for schedule(static)
      for (std::ptrdiff_t ii = 0; ii < static_cast<std::ptrdiff_t>(n_); ++ii) {
        if (sort_failed.load(std::memory_order_relaxed)) continue;
        try {
          const size_t i = static_cast<size_t>(ii);
          const size_t rank_start = i * l_;
          for (size_t p = 0; p < l_; ++p) {
            pairs[p] = {static_cast<uint32_t>(rk_[rank_start + p]),
                        rc_vals[rank_start + p]};
          }
          std::sort(pairs.begin(), pairs.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
          const size_t at = rc_.row_ptr[i];
          for (size_t p = 0; p < l_; ++p) {
            rc_.cols[at + p] = pairs[p].first;
            rc_.vals[at + p] = pairs[p].second;
          }
        } catch (...) {
#pragma omp critical
          if (!sort_err) sort_err = std::current_exception();
          sort_failed.store(true, std::memory_order_relaxed);
        }
      }
    }
    if (sort_err) std::rethrow_exception(sort_err);
#else
    std::vector<std::pair<uint32_t, float>> pairs(l_);
    for (size_t i = 0; i < n_; ++i) {
      const size_t rank_start = i * l_;
      for (size_t p = 0; p < l_; ++p) {
        pairs[p] = {static_cast<uint32_t>(rk_[rank_start + p]),
                    rc_vals[rank_start + p]};
      }
      std::sort(pairs.begin(), pairs.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      const size_t at = rc_.row_ptr[i];
      for (size_t p = 0; p < l_; ++p) {
        rc_.cols[at + p] = pairs[p].first;
        rc_.vals[at + p] = pairs[p].second;
      }
    }
#endif

    std::vector<float>().swap(rc_vals);
    rc_storage_bytes_ = csr_bytes(rc_);
  }

  void f8() {
    const size_t out_bytes = sparse_storage_bytes(n_, rc_.nnz());
    require_budget(checked_add(
        checked_add(external_rank_bytes_,
                    checked_mul(rk_.size(), sizeof(int), "rank copy"),
                    "input rank storage"),
        checked_add(checked_add(csr_bytes(rc_), out_bytes, "F8 matrices"),
                    checked_mul(n_, sizeof(double), "F8 column sums"),
                    "F8 live matrices"),
        "F8 peak"));
    colsum2_.assign(n_, 1.0);
    const size_t threads = std::min(openmp_worker_count(), n_);
#ifdef _OPENMP
    if (threads > 1 && rc_.nnz() >= 200000) {
#pragma omp parallel num_threads((int)threads)
      {
        const size_t tid = static_cast<size_t>(omp_get_thread_num());
        const size_t c_lo = (n_ / threads) * tid + ((n_ % threads) * tid) / threads;
        const size_t c_hi =
            (n_ / threads) * (tid + 1) + ((n_ % threads) * (tid + 1)) / threads;
        if (c_lo < c_hi) {
          const SparseRows::size_type u_lo = static_cast<SparseRows::size_type>(c_lo);
          const SparseRows::size_type u_hi = static_cast<SparseRows::size_type>(c_hi);
          double* __restrict cs2 = colsum2_.data();
          const auto* __restrict rp = rc_.row_ptr.data();
          const auto* __restrict cols = rc_.cols.data();
          const float* __restrict vals = rc_.vals.data();
          for (size_t a = 0; a < n_; ++a) {
            const size_t rb = rp[a];
            const size_t re = rp[a + 1];
            const auto* it = std::lower_bound(cols + rb, cols + re, u_lo);
            for (size_t e = static_cast<size_t>(it - cols);
                 e < re && cols[e] < u_hi; ++e) {
              cs2[cols[e]] += static_cast<double>(vals[e]);
            }
          }
        }
      }
    } else
#else
    (void)threads;
#endif
    {
      double* __restrict cs2 = colsum2_.data();
      const size_t nnz_rc = rc_.nnz();
      const auto* __restrict cols = rc_.cols.data();
      const float* __restrict vals = rc_.vals.data();
      for (size_t e = 0; e < nnz_rc; ++e) {
        cs2[cols[e]] += static_cast<double>(vals[e]);
      }
    }
    rc_storage_bytes_ = csr_bytes(rc_);
    // NOTE: rc() is empty after f8(); rc_ is moved into rc8_ and normalized in place.
    rc8_ = std::move(rc_);
    rc_ = SparseRows();
    for_each_row([&](size_t a) {
      const auto begin = rc8_.row_ptr[a];
      const auto end = rc8_.row_ptr[a + 1];
      for (auto at = begin; at < end; ++at) {
        const auto c = rc8_.cols[at];
        rc8_.vals[at] = static_cast<float>(
            static_cast<double>(rc8_.vals[at]) / colsum2_[c]);
      }
    });
  }

  void f9() {
    for_each_sort_row([&](size_t i, std::vector<int32_t>& pos_in_row,
                          std::vector<float>& values,
                          std::vector<std::pair<float, int>>& items) {
      rankingSort_sparse(i, rc8_, pos_in_row, values, items);
    });
  }

  void run() {
    front();
    f5();
    f6();
    f7();
    f8();
    f9();
  }

  // Compat: builds a SparseRows copy on demand (empty once W is released).
  const SparseRows& w_raw() const {
    wCompat_ = SparseRows();
    if (n_ == 0 || w_.rows() != n_) return wCompat_;
    wCompat_.row_ptr.assign(n_ + 1, 0);
    size_t total = 0;
    for (size_t r = 0; r < n_; ++r) {
      total += w_.row_view(r).len;
      wCompat_.row_ptr[r + 1] = (SparseRows::offset_type)total;
    }
    wCompat_.cols.resize(total);
    wCompat_.vals.resize(total);
    size_t at = 0;
    for (size_t r = 0; r < n_; ++r) {
      const bfstree_detail::ChunkedSparseRows::RowView rv = w_.row_view(r);
      for (size_t i = 0; i < rv.len; ++i, ++at) {
        wCompat_.cols[at] = (SparseRows::size_type)rv.cols[i];
        wCompat_.vals[at] = rv.vals[i];
      }
    }
    return wCompat_;
  }
  const std::vector<double>& colsum() const { return colsum_; }
  const SparseRows& rc() const { return rc_; }
  const SparseRows& rc8() const { return rc8_; }
  const std::vector<double>& colsum2() const { return colsum2_; }
  size_t nnz_w() const { return nnz_w_; }
  size_t w_touched() const { return w_touched_; }
  size_t dense_bytes() const { return 0; }
  size_t w_bytes() const { return w_storage_bytes_; }
  size_t rc_bytes() const noexcept { return rc_storage_bytes_; }
  static size_t csr_bytes(const SparseRows& m) {
    return checked_add(
        checked_mul(m.nnz(), sizeof(SparseRows::size_type) + sizeof(float),
                    "CSR values"),
        checked_mul(m.rows() + 1, sizeof(SparseRows::offset_type),
                    "CSR row pointers"),
        "CSR storage");
  }

  uint64_t ck_w() const {
    if (w_.rows() != n_)
      throw std::runtime_error(
          "BFSTree: raw W is released after F7; checkpoint it after F5");
    uint64_t h = 14695981039346656037ULL;
    for (size_t r = 0; r < n_; ++r) {
      const bfstree_detail::ChunkedSparseRows::RowView rv = w_.row_view(r);
      size_t at = 0;
      for (size_t c = 0; c < n_; ++c) {
        float value = 0.0f;
        if (at < rv.len && rv.cols[at] == c) value = rv.vals[at++];
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (size_t b = 0; b < sizeof(bits); ++b) {
          h ^= (uint8_t)(bits >> (b * 8));
          h *= 1099511628211ULL;
        }
      }
    }
    return h;
  }

  uint64_t ck_rk() const {
    static_assert(sizeof(int) == sizeof(uint32_t),
                  "BFSTreeCore requires 32-bit int");
    return fnv_bytes(rk_.raw_data(), n_ * l_ * sizeof(int));
  }

  uint64_t ck_csr(const SparseRows& m) const {
    uint64_t h = 14695981039346656037ULL;
    for (size_t r = 0; r < m.rows(); ++r)
      m.for_each_in_row((SparseRows::size_type)r,
                        [&](SparseRows::size_type c, float v) {
                          uint32_t bits;
                          std::memcpy(&bits, &v, sizeof(bits));
                          const uint64_t key = ((uint64_t)r << 32) ^ (uint64_t)c;
                          h ^= key;
                          h *= 1099511628211ULL;
                          h ^= bits;
                          h *= 1099511628211ULL;
                        });
    return h;
  }

 private:
  void init_and_validate() {
    check_dimensions(n_, l_, topK_);
    if (B_ < 1) throw std::runtime_error("BFSTree: B must be >= 1");
    if (rk_.size() != rank_elements(n_, l_))
      throw std::runtime_error(
          "BFSTree: rkLists size != N*L (check the input width vs PARAM_BFSTree_L)");
    if (B_ > (long)n_) B_ = (long)n_;
    preflight_memory(n_, l_, topK_, budget_bytes_, external_rank_bytes_);
    validate_rank_lists();
  }

  void validate_rank_lists() const {
    const size_t workers = openmp_worker_count();
    std::atomic<size_t> first_err_row{n_};
    std::vector<size_t> err_row(workers, n_);
    std::vector<int> err_reason(workers, 0);

#ifdef _OPENMP
#pragma omp parallel num_threads((int)workers)
#endif
    {
#ifdef _OPENMP
      const size_t tid = (size_t)omp_get_thread_num();
#else
      const size_t tid = 0;
#endif
      std::vector<uint32_t> seen(n_, 0);
      uint32_t stamp = 0;
      size_t local_best_row = n_;
      int local_best_reason = 0;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (size_t q = 0; q < n_; ++q) {
        if (q >= first_err_row.load(std::memory_order_relaxed)) continue;
        ++stamp;
        if (stamp == 0) {
          std::fill(seen.begin(), seen.end(), 0);
          stamp = 1;
        }
        bool has_self = false;
        int reason = 0;
        const size_t base = q * l_;
        for (size_t p = 0; p < l_; ++p) {
          size_t uid = 0;
          if (rk_.is_u32()) {
            const uint32_t raw = rk_.get_u32(base + p);
            if (raw > (uint32_t)std::numeric_limits<int>::max() ||
                (size_t)raw >= n_) {
              reason = 1;
              break;
            }
            uid = (size_t)raw;
          } else {
            const int raw = rk_.get(base + p);
            if (raw < 0 || (size_t)raw >= n_) {
              reason = 1;
              break;
            }
            uid = (size_t)raw;
          }
          if (reason == 0 && seen[uid] == stamp) {
            reason = 2;
          }
          seen[uid] = stamp;
          has_self = has_self || (uid == q);
        }
        if (reason == 0 && !has_self) reason = 3;
        if (reason != 0 && q < local_best_row) {
          local_best_row = q;
          local_best_reason = reason;
          size_t cur = first_err_row.load(std::memory_order_relaxed);
          while (q < cur &&
                 !first_err_row.compare_exchange_weak(
                     cur, q, std::memory_order_relaxed)) {
          }
        }
      }
      err_row[tid] = local_best_row;
      err_reason[tid] = local_best_reason;
    }

    size_t best_row = n_;
    int best_reason = 0;
    for (size_t t = 0; t < workers; ++t) {
      if (err_row[t] < best_row) {
        best_row = err_row[t];
        best_reason = err_reason[t];
      }
    }
    if (best_reason == 1)
      throw std::runtime_error("BFSTree: rank ID out of range");
    if (best_reason == 2)
      throw std::runtime_error("BFSTree: duplicate rank ID in row");
    if (best_reason == 3)
      throw std::runtime_error("BFSTree: row is missing its self ID");
  }

  static size_t openmp_worker_count() {
#ifdef _OPENMP
    return (size_t)omp_get_max_threads();
#else
    return 1;
#endif
  }

  static size_t parallel_error_storage_bytes() {
#ifdef _OPENMP
    return checked_mul(openmp_worker_count(), sizeof(std::exception_ptr),
                       "parallel exception storage");
#else
    return 0;
#endif
  }

  template <typename Func>
  void for_each_row(Func&& func) {
#ifdef _OPENMP
    std::vector<std::exception_ptr> errors(openmp_worker_count());
    std::atomic<bool> failed{false};
#pragma omp parallel for schedule(static)
    for (size_t row = 0; row < n_; ++row) {
      if (failed.load(std::memory_order_relaxed)) continue;
      try {
        func(row);
      } catch (...) {
        errors[(size_t)omp_get_thread_num()] = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
    }
    for (const std::exception_ptr& error : errors)
      if (error) std::rethrow_exception(error);
#else
    for (size_t row = 0; row < n_; ++row) func(row);
#endif
  }

  template <typename Func>
  void for_each_sort_row(Func&& func) {
#ifdef _OPENMP
    std::vector<std::exception_ptr> errors(openmp_worker_count());
    std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
    {
      std::vector<int32_t> pos_in_row(n_, -1);
      std::vector<float> scores(l_);
      std::vector<std::pair<float, int>> items(l_);
      const int tid = omp_get_thread_num();
#pragma omp for schedule(static)
      for (size_t row = 0; row < n_; ++row) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
          func(row, pos_in_row, scores, items);
        } catch (...) {
          errors[(size_t)tid] = std::current_exception();
          failed.store(true, std::memory_order_relaxed);
        }
      }
    }
    for (const std::exception_ptr& error : errors)
      if (error) std::rethrow_exception(error);
#else
    std::vector<int32_t> pos_in_row(n_, -1);
    std::vector<float> scores(l_);
    std::vector<std::pair<float, int>> items(l_);
    for (size_t row = 0; row < n_; ++row) {
      func(row, pos_in_row, scores, items);
    }
#endif
  }

  void sort_row_by_scores(size_t row, std::vector<float>& scores,
                          std::vector<std::pair<float, int>>& items,
                          bool unstable_ties = false) {
    const size_t start = row * l_;
    bool has_nan = false;
    for (size_t p = 0; p < l_; ++p) {
      if (std::isnan(scores[p])) {
        has_nan = true;
        break;
      }
    }
    if (!has_nan && !unstable_ties) {
      for (size_t p = 0; p < l_; ++p) {
        items[p] = {scores[p], rk_[start + p]};
      }
      std::stable_sort(items.begin(), items.end(),
                       [](const std::pair<float, int>& a,
                          const std::pair<float, int>& b) {
                         return a.first > b.first;
                       });
      for (size_t p = 0; p < l_; ++p) {
        rk_.set(start + p, items[p].second);
      }
    } else {
      for (size_t j = 1; j < l_; ++j) {
        const float key_score = scores[j];
        const int key_id = rk_[start + j];
        size_t i = j;
        while (i > 0 && (unstable_ties ? scores[i - 1] <= key_score
                                       : scores[i - 1] < key_score)) {
          scores[i] = scores[i - 1];
          rk_.set(start + i, rk_[start + i - 1]);
          --i;
        }
        scores[i] = key_score;
        rk_.set(start + i, key_id);
      }
    }
    size_t self = 0;
    while (self < l_ && rk_[start + self] != (int)row) ++self;
    if (self == l_) throw std::runtime_error("BFSTree: row lost its self ID");
    if (self > 0) rk_.swap_elems(start, start + self);
  }

  static uint64_t fnv_bytes(const void* p, size_t nbytes) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
      h ^= b[i];
      h *= 1099511628211ULL;
    }
    return h;
  }

  void require_budget(size_t bytes) const {
    (void)bytes;
  }

  static size_t sparse_storage_bytes(size_t rows, size_t nnz) {
    if (nnz > std::numeric_limits<SparseRows::offset_type>::max())
      throw std::runtime_error("BFSTree: sparse output exceeds offset capacity");
    return checked_add(
        checked_mul(checked_add(rows, 1, "CSR row count"),
                    sizeof(SparseRows::offset_type), "CSR row pointers"),
        checked_mul(nnz, sizeof(SparseRows::size_type) + sizeof(float),
                    "CSR values"),
        "CSR storage");
  }

  static size_t checked_prefix(const std::vector<size_t>& counts,
                               const char* what) {
    size_t total = 0;
    for (size_t count : counts) {
      total = checked_add(total, count, what);
      if (total > std::numeric_limits<SparseRows::offset_type>::max())
        throw std::runtime_error(std::string("BFSTree: ") + what +
                                 " exceeds offset capacity");
    }
    return total;
  }

  static SparseRows allocate_sparse(size_t n,
                                    const std::vector<size_t>& counts,
                                    size_t total) {
    if (n > (size_t)std::numeric_limits<SparseRows::size_type>::max() - 1 ||
        total > std::numeric_limits<SparseRows::offset_type>::max())
      throw std::runtime_error(
          "BFSTree: sparse dimensions exceed index/offset capacity");
    SparseRows out;
    out.row_ptr.resize(n + 1);
    size_t offset = 0;
    for (size_t r = 0; r < n; ++r) {
      out.row_ptr[r] = (SparseRows::offset_type)offset;
      offset += counts[r];
    }
    out.row_ptr[n] = (SparseRows::offset_type)offset;
    out.cols.resize(total);
    out.vals.resize(total);
    return out;
  }

  static std::vector<size_t> row_counts(const SparseRows& matrix) {
    std::vector<size_t> counts(matrix.rows());
    for (size_t r = 0; r < matrix.rows(); ++r)
      counts[r] = (size_t)matrix.row_ptr[r + 1] - matrix.row_ptr[r];
    return counts;
  }

  void gather_support_row(size_t a, std::vector<uint32_t>& buf) const {
    buf.clear();
    buf.reserve(l_ + (inv_rowptr_[a + 1] - inv_rowptr_[a]));
    for (size_t p = 0; p < l_; ++p) buf.push_back((uint32_t)rk_[a * l_ + p]);
    for (size_t i = inv_rowptr_[a]; i < inv_rowptr_[a + 1]; ++i)
      buf.push_back(inv_col_[i]);
    std::sort(buf.begin(), buf.end());
    buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
  }

  // Requires the rank inverse (inv_rowptr_/inv_col_) to be built.
  void build_scratch_support() {
    if (inv_rowptr_.size() != n_ + 1)
      throw std::runtime_error("BFSTree: rank inverse required for scratch support");
    scratch_.clear();
    scratch_.row_ptr.assign(n_ + 1, 0);
#ifdef _OPENMP
    std::exception_ptr first_err = nullptr;
    std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
    {
      std::vector<uint32_t> buf;
#pragma omp for schedule(static)
      for (std::ptrdiff_t aa = 0; aa < static_cast<std::ptrdiff_t>(n_); ++aa) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
          const size_t a = static_cast<size_t>(aa);
          gather_support_row(a, buf);
          scratch_.row_ptr[a + 1] = buf.size();
        } catch (...) {
#pragma omp critical
          if (!first_err) first_err = std::current_exception();
          failed.store(true, std::memory_order_relaxed);
        }
      }
#pragma omp single
      {
        if (!failed.load(std::memory_order_relaxed)) {
          try {
            for (size_t a = 0; a < n_; ++a)
              scratch_.row_ptr[a + 1] += scratch_.row_ptr[a];
            const size_t total = scratch_.row_ptr[n_];
            scratch_.cols.resize(total);
            scratch_.vals.assign(total, 0.0f);
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        }
      }
      if (!failed.load(std::memory_order_relaxed)) {
#pragma omp for schedule(static)
        for (std::ptrdiff_t aa = 0; aa < static_cast<std::ptrdiff_t>(n_); ++aa) {
          if (failed.load(std::memory_order_relaxed)) continue;
          try {
            const size_t a = static_cast<size_t>(aa);
            gather_support_row(a, buf);
            std::copy(buf.begin(), buf.end(),
                      scratch_.cols.begin() + scratch_.row_ptr[a]);
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        }
      }
    }
    if (first_err) std::rethrow_exception(first_err);
#else
    std::vector<uint32_t> buf;
    for (size_t a = 0; a < n_; ++a) {
      gather_support_row(a, buf);
      scratch_.row_ptr[a + 1] = buf.size();
    }
    for (size_t a = 0; a < n_; ++a)
      scratch_.row_ptr[a + 1] += scratch_.row_ptr[a];
    const size_t total = scratch_.row_ptr[n_];
    scratch_.cols.resize(total);
    scratch_.vals.assign(total, 0.0f);
    for (size_t a = 0; a < n_; ++a) {
      gather_support_row(a, buf);
      std::copy(buf.begin(), buf.end(),
                scratch_.cols.begin() + scratch_.row_ptr[a]);
    }
#endif
  }

  void build_rank_inverse() {
    const size_t nl = rank_elements(n_, l_);
    const size_t workers = openmp_worker_count();
    const bool use_pos16 = (l_ <= 65535);

    inv_rowptr_.assign(n_ + 1, 0);
    inv_col_.resize(nl);
    if (use_pos16) {
      std::vector<uint32_t>().swap(inv_pos32_);
      inv_pos16_.resize(nl);
    } else {
      std::vector<uint16_t>().swap(inv_pos16_);
      inv_pos32_.resize(nl);
    }

    std::vector<size_t> counts(workers * n_, 0);
    std::vector<size_t> q_begin(workers + 1, 0);
    for (size_t t = 0; t <= workers; ++t) {
      q_begin[t] = (n_ * t) / workers;
    }

#ifdef _OPENMP
#pragma omp parallel for num_threads((int)workers) schedule(static, 1)
#endif
    for (long tt = 0; tt < (long)workers; ++tt) {
      const size_t tid = (size_t)tt;
      size_t* local_counts = counts.data() + tid * n_;
      const size_t qs = q_begin[tid];
      const size_t qe = q_begin[tid + 1];
      for (size_t q = qs; q < qe; ++q) {
        const size_t base = q * l_;
        for (size_t p = 0; p < l_; ++p) {
          const size_t a = (size_t)rk_[base + p];
          ++local_counts[a];
        }
      }
    }

    size_t prefix = 0;
    for (size_t a = 0; a < n_; ++a) {
      inv_rowptr_[a] = prefix;
      for (size_t t = 0; t < workers; ++t) {
        const size_t c = counts[t * n_ + a];
        counts[t * n_ + a] = prefix;
        prefix += c;
      }
    }
    inv_rowptr_[n_] = prefix;

#ifdef _OPENMP
#pragma omp parallel for num_threads((int)workers) schedule(static, 1)
#endif
    for (long tt = 0; tt < (long)workers; ++tt) {
      const size_t tid = (size_t)tt;
      size_t* write_pos = counts.data() + tid * n_;
      const size_t qs = q_begin[tid];
      const size_t qe = q_begin[tid + 1];
      for (size_t q = qs; q < qe; ++q) {
        const size_t base = q * l_;
        for (size_t p = 0; p < l_; ++p) {
          const size_t a = (size_t)rk_[base + p];
          const size_t idx = write_pos[a]++;
          inv_col_[idx] = (uint32_t)q;
          if (use_pos16) {
            inv_pos16_[idx] = (uint16_t)p;
          } else {
            inv_pos32_[idx] = (uint32_t)p;
          }
        }
      }
    }
  }

  void release_rank_inverse() {
    std::vector<size_t>().swap(inv_rowptr_);
    std::vector<uint32_t>().swap(inv_col_);
    std::vector<uint16_t>().swap(inv_pos16_);
    std::vector<uint32_t>().swap(inv_pos32_);
  }

  void compute_rank_normalization(int type, bool rebuild_inverse = true) {
    if (rebuild_inverse) build_rank_inverse();
    const bool use_pos16 = (l_ <= 65535);
    auto inv_pos = [&](size_t idx) -> uint32_t {
      return use_pos16 ? (uint32_t)inv_pos16_[idx] : inv_pos32_[idx];
    };

    auto process_norm_row = [&](size_t a,
                                std::vector<int32_t>& col_to_idx,
                                std::vector<float>& scores,
                                std::vector<std::pair<float, int>>& items) {
      const size_t sb = scratch_.row_ptr[a];
      const size_t se = scratch_.row_ptr[a + 1];
      int32_t* __restrict c2i = col_to_idx.data();
      const uint32_t* __restrict scols = scratch_.cols.data();
      float* __restrict svals = scratch_.vals.data() + sb;
      for (size_t idx = sb; idx < se; ++idx) {
        c2i[scols[idx]] = static_cast<int32_t>(idx - sb);
      }

      auto apply_event = [&](uint32_t eq, uint32_t epos, uint32_t ecol,
                             uint8_t eside) {
#ifdef BFSTREE_TEST_MUTATIONS
        if (test_mutation_ == 1 && type == 1 && eside == 1 &&
            eq == a && ecol == a)
          return;
#endif
        (void)eq;
        (void)eside;
        const int32_t idx = c2i[ecol];
        if (idx >= 0) {
          float& value = svals[static_cast<size_t>(idx)];
          const float weight = static_cast<float>(l_ - epos);
          if (type == 1)
            value += weight;
          else
            value = minZero(value, weight);
        }
      };

      const size_t inv_start = inv_rowptr_[a];
      const size_t inv_end = inv_rowptr_[a + 1];
      const uint32_t ua = static_cast<uint32_t>(a);
      size_t i = inv_start;
      size_t p = 0;
      while (i < inv_end && p < l_) {
        const uint32_t iq = inv_col_[i];
        const uint32_t ip = inv_pos(i);
        if (iq < ua || (iq == ua && ip < static_cast<uint32_t>(p))) {
          apply_event(iq, ip, iq, 1);
          ++i;
        } else {
          apply_event(ua, static_cast<uint32_t>(p),
                      static_cast<uint32_t>(rk_[a * l_ + p]), 0);
          ++p;
        }
      }
      while (i < inv_end) {
        apply_event(inv_col_[i], inv_pos(i), inv_col_[i], 1);
        ++i;
      }
      while (p < l_) {
        apply_event(ua, static_cast<uint32_t>(p),
                    static_cast<uint32_t>(rk_[a * l_ + p]), 0);
        ++p;
      }

      for (size_t idx = sb; idx < se; ++idx) {
        c2i[scols[idx]] = -1;
      }

      // Fused row sort: compute_rank_normalization only reads rk_[a] and inv_*,
      // never rk_[b] for b != a, so sorting row a here is bit-identical.
      rankingSort_scratch(a, col_to_idx, scores, items);
    };

#ifdef _OPENMP
    std::exception_ptr first_err = nullptr;
    std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
    {
      std::vector<int32_t> col_to_idx;
      std::vector<float> scores;
      std::vector<std::pair<float, int>> items;
      try {
        col_to_idx.assign(n_, -1);
        scores.resize(l_);
        items.resize(l_);
      } catch (...) {
#pragma omp critical
        if (!first_err) first_err = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
#pragma omp barrier
#pragma omp for schedule(static)
      for (std::ptrdiff_t aa = 0; aa < static_cast<std::ptrdiff_t>(n_); ++aa) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
          process_norm_row(static_cast<size_t>(aa), col_to_idx, scores, items);
        } catch (...) {
#pragma omp critical
          if (!first_err) first_err = std::current_exception();
          failed.store(true, std::memory_order_relaxed);
        }
      }
    }
    if (first_err) std::rethrow_exception(first_err);
#else
    std::vector<int32_t> col_to_idx(n_, -1);
    std::vector<float> scores(l_);
    std::vector<std::pair<float, int>> items(l_);
    for (size_t a = 0; a < n_; ++a) {
      process_norm_row(a, col_to_idx, scores, items);
    }
#endif
  }

  static float minZero(float x, float y) {
    return x == 0.0f ? y : std::min(x, y);
  }

  void rankingSort_scratch(size_t row, std::vector<int32_t>& pos_in_row,
                           std::vector<float>& scores,
                           std::vector<std::pair<float, int>>& items) {
    const size_t start = row * l_;
    for (size_t p = 0; p < l_; ++p) {
      pos_in_row[(size_t)rk_[start + p]] = static_cast<int32_t>(p);
      scores[p] = 0.0f;
    }
    const size_t sb = scratch_.row_ptr[row];
    const size_t se = scratch_.row_ptr[row + 1];
    for (size_t idx = sb; idx < se; ++idx) {
      if (int32_t p = pos_in_row[scratch_.cols[idx]]; p >= 0) {
        scores[(size_t)p] = scratch_.vals[idx];
      }
    }
    for (size_t p = 0; p < l_; ++p) {
      pos_in_row[(size_t)rk_[start + p]] = -1;
    }
    sort_row_by_scores(row, scores, items);
  }

  void compute_rank_correlation() {
    ic_.clear();
    ic_.row_ptr.assign(n_ + 1, 0);
    // Pass 1: count distinct columns per row ({q} and the top-K images).
#ifdef _OPENMP
    std::exception_ptr first_err = nullptr;
    std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
    {
      std::vector<uint32_t> ids;
      std::vector<std::pair<uint32_t, float>> ent;
#pragma omp for schedule(static)
      for (std::ptrdiff_t qq = 0; qq < static_cast<std::ptrdiff_t>(n_); ++qq) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
          const size_t q = static_cast<size_t>(qq);
          ids.clear();
          ids.push_back(static_cast<uint32_t>(q));
          for (int pos = 0; pos < topK_; ++pos)
            ids.push_back(static_cast<uint32_t>(rk_[q * l_ + static_cast<size_t>(pos)]));
          std::sort(ids.begin(), ids.end());
          ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
          ic_.row_ptr[q + 1] = ids.size();
        } catch (...) {
#pragma omp critical
          if (!first_err) first_err = std::current_exception();
          failed.store(true, std::memory_order_relaxed);
        }
      }
#pragma omp single
      {
        if (!failed.load(std::memory_order_relaxed)) {
          try {
            for (size_t q = 0; q < n_; ++q) ic_.row_ptr[q + 1] += ic_.row_ptr[q];
            const size_t total = ic_.row_ptr[n_];
            ic_.cols.resize(total);
            ic_.vals.resize(total);
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        }
      }
      if (!failed.load(std::memory_order_relaxed)) {
#pragma omp for schedule(static)
        for (std::ptrdiff_t qq = 0; qq < static_cast<std::ptrdiff_t>(n_); ++qq) {
          if (failed.load(std::memory_order_relaxed)) continue;
          try {
            const size_t q = static_cast<size_t>(qq);
            ent.clear();
            ent.emplace_back(static_cast<uint32_t>(q), 1.0f);
            for (int pos = 0; pos < topK_; ++pos) {
              const int img = rk_[q * l_ + static_cast<size_t>(pos)];
              const float r = RankMetrics::rbo(
                  rk_, q * l_, rk_, static_cast<size_t>(img) * l_, topK_, 0.7f);
              ent.emplace_back(static_cast<uint32_t>(img), r);
            }
            std::stable_sort(ent.begin(), ent.end(),
                             [](const std::pair<uint32_t, float>& x,
                                const std::pair<uint32_t, float>& y) {
                               return x.first < y.first;
                             });
            size_t at = ic_.row_ptr[q];
            size_t i = 0;
            while (i < ent.size()) {
              size_t j = i;
              while (j + 1 < ent.size() && ent[j + 1].first == ent[i].first) ++j;
              ic_.cols[at] = ent[i].first;
              ic_.vals[at] = ent[j].second;
              ++at;
              i = j + 1;
            }
          } catch (...) {
#pragma omp critical
            if (!first_err) first_err = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        }
      }
    }
    if (first_err) std::rethrow_exception(first_err);
#else
    std::vector<uint32_t> ids;
    for (size_t q = 0; q < n_; ++q) {
      ids.clear();
      ids.push_back(static_cast<uint32_t>(q));
      for (int pos = 0; pos < topK_; ++pos)
        ids.push_back(static_cast<uint32_t>(rk_[q * l_ + static_cast<size_t>(pos)]));
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      ic_.row_ptr[q + 1] = ids.size();
    }
    for (size_t q = 0; q < n_; ++q) ic_.row_ptr[q + 1] += ic_.row_ptr[q];
    const size_t total = ic_.row_ptr[n_];
    ic_.cols.resize(total);
    ic_.vals.resize(total);
    std::vector<std::pair<uint32_t, float>> ent;
    for (size_t q = 0; q < n_; ++q) {
      ent.clear();
      ent.emplace_back(static_cast<uint32_t>(q), 1.0f);
      for (int pos = 0; pos < topK_; ++pos) {
        const int img = rk_[q * l_ + static_cast<size_t>(pos)];
        const float r = RankMetrics::rbo(
            rk_, q * l_, rk_, static_cast<size_t>(img) * l_, topK_, 0.7f);
        ent.emplace_back(static_cast<uint32_t>(img), r);
      }
      std::stable_sort(ent.begin(), ent.end(),
                       [](const std::pair<uint32_t, float>& x,
                          const std::pair<uint32_t, float>& y) {
                         return x.first < y.first;
                       });
      size_t at = ic_.row_ptr[q];
      size_t i = 0;
      while (i < ent.size()) {
        size_t j = i;
        while (j + 1 < ent.size() && ent[j + 1].first == ent[i].first) ++j;
        ic_.cols[at] = ent[i].first;
        ic_.vals[at] = ent[j].second;
        ++at;
        i = j + 1;
      }
    }
#endif
  }

  size_t scratch_bytes() const { return scratch_.storage_bytes(); }

  void release_scratch() { scratch_.clear(); }

  void build_f5_inverse(const std::vector<uint32_t>& rk_topK) {
    const size_t k = static_cast<size_t>(topK_);
    const size_t workers =
        (openmp_worker_count() > 1 && n_ >= 1024)
            ? std::min(openmp_worker_count(), size_t(32))
            : 1;
    std::vector<size_t> q_begin(workers + 1, 0);
    for (size_t t = 0; t <= workers; ++t) {
      q_begin[t] = (n_ / workers) * t + ((n_ % workers) * t) / workers;
    }

    std::vector<uint32_t> cnt1(workers * n_, 0);
    std::vector<uint32_t> cnt2(workers * n_, 0);
    const uint32_t* __restrict rk_k = rk_topK.data();

#ifdef _OPENMP
    if (workers > 1) {
#pragma omp parallel num_threads((int)workers)
      {
        const size_t tid = static_cast<size_t>(omp_get_thread_num());
        std::vector<uint16_t> seen(n_, 0);
        uint16_t ep = 0;
        uint16_t* __restrict seen_p = seen.data();
        uint32_t* __restrict c1 = cnt1.data() + tid * n_;
        uint32_t* __restrict c2 = cnt2.data() + tid * n_;
        const size_t qs = q_begin[tid];
        const size_t qe = q_begin[tid + 1];
        for (size_t q = qs; q < qe; ++q) {
          const uint32_t* __restrict l1 = rk_k + q * k;
          for (size_t i = 0; i < k; ++i) ++c1[l1[i]];
          ++ep;
          if (ep == 0) {
            std::fill(seen.begin(), seen.end(), uint16_t{0});
            ep = 1;
          }
          for (size_t i = 1; i < k; ++i) {
            const uint32_t* __restrict row_i = rk_k + static_cast<size_t>(l1[i]) * k;
            for (size_t j = 1; j < k; ++j) {
              const uint32_t id = row_i[j];
              if (seen_p[id] != ep) {
                seen_p[id] = ep;
                ++c2[id];
              }
            }
          }
        }
      }
    } else
#endif
    {
      std::vector<uint16_t> seen(n_, 0);
      uint16_t ep = 0;
      uint16_t* __restrict seen_p = seen.data();
      uint32_t* __restrict c1 = cnt1.data();
      uint32_t* __restrict c2 = cnt2.data();
      for (size_t q = 0; q < n_; ++q) {
        const uint32_t* __restrict l1 = rk_k + q * k;
        for (size_t i = 0; i < k; ++i) ++c1[l1[i]];
        ++ep;
        if (ep == 0) {
          std::fill(seen.begin(), seen.end(), uint16_t{0});
          ep = 1;
        }
        for (size_t i = 1; i < k; ++i) {
          const uint32_t* __restrict row_i = rk_k + static_cast<size_t>(l1[i]) * k;
          for (size_t j = 1; j < k; ++j) {
            const uint32_t id = row_i[j];
            if (seen_p[id] != ep) {
              seen_p[id] = ep;
              ++c2[id];
            }
          }
        }
      }
    }

    inv_l1_.clear();
    inv_l2_.clear();
    inv_l1_.row_ptr.assign(n_ + 1, 0);
    inv_l2_.row_ptr.assign(n_ + 1, 0);
    std::vector<size_t> off1(workers * n_);
    std::vector<size_t> off2(workers * n_);

    size_t total1 = 0;
    size_t total2 = 0;
    for (size_t u = 0; u < n_; ++u) {
      inv_l1_.row_ptr[u] = total1;
      inv_l2_.row_ptr[u] = total2;
      for (size_t t = 0; t < workers; ++t) {
        off1[t * n_ + u] = total1;
        off2[t * n_ + u] = total2;
        total1 += cnt1[t * n_ + u];
        total2 += cnt2[t * n_ + u];
      }
    }
    inv_l1_.row_ptr[n_] = total1;
    inv_l2_.row_ptr[n_] = total2;
    std::vector<uint32_t>().swap(cnt1);
    std::vector<uint32_t>().swap(cnt2);

    const size_t upper_occurrences =
        checked_add(total1, total2, "F5 occurrence index");
    occurrence_bytes_ = checked_add(
        checked_mul(upper_occurrences, sizeof(uint32_t), "F5 occurrence index"),
        checked_mul(checked_add(n_, 1, "F5 occurrence row_ptr"),
                    sizeof(size_t) * 2, "F5 occurrence rows"),
        "F5 inverse storage");

    inv_l1_.vals.resize(total1);
    inv_l2_.vals.resize(total2);
    uint32_t* __restrict v1 = inv_l1_.vals.data();
    uint32_t* __restrict v2 = inv_l2_.vals.data();

#ifdef _OPENMP
    if (workers > 1) {
#pragma omp parallel num_threads((int)workers)
      {
        const size_t tid = static_cast<size_t>(omp_get_thread_num());
        std::vector<uint16_t> seen(n_, 0);
        uint16_t ep = 0;
        uint16_t* __restrict seen_p = seen.data();
        size_t* __restrict o1 = off1.data() + tid * n_;
        size_t* __restrict o2 = off2.data() + tid * n_;
        const size_t qs = q_begin[tid];
        const size_t qe = q_begin[tid + 1];
        for (size_t q = qs; q < qe; ++q) {
          const uint32_t uq = static_cast<uint32_t>(q);
          const uint32_t* __restrict l1 = rk_k + q * k;
          for (size_t i = 0; i < k; ++i) v1[o1[l1[i]]++] = uq;
          ++ep;
          if (ep == 0) {
            std::fill(seen.begin(), seen.end(), uint16_t{0});
            ep = 1;
          }
          for (size_t i = 1; i < k; ++i) {
            const uint32_t* __restrict row_i = rk_k + static_cast<size_t>(l1[i]) * k;
            for (size_t j = 1; j < k; ++j) {
              const uint32_t id = row_i[j];
              if (seen_p[id] != ep) {
                seen_p[id] = ep;
                v2[o2[id]++] = uq;
              }
            }
          }
        }
      }
    } else
#endif
    {
      std::vector<uint16_t> seen(n_, 0);
      uint16_t ep = 0;
      uint16_t* __restrict seen_p = seen.data();
      size_t* __restrict o1 = off1.data();
      size_t* __restrict o2 = off2.data();
      for (size_t q = 0; q < n_; ++q) {
        const uint32_t uq = static_cast<uint32_t>(q);
        const uint32_t* __restrict l1 = rk_k + q * k;
        for (size_t i = 0; i < k; ++i) v1[o1[l1[i]]++] = uq;
        ++ep;
        if (ep == 0) {
          std::fill(seen.begin(), seen.end(), uint16_t{0});
          ep = 1;
        }
        for (size_t i = 1; i < k; ++i) {
          const uint32_t* __restrict row_i = rk_k + static_cast<size_t>(l1[i]) * k;
          for (size_t j = 1; j < k; ++j) {
            const uint32_t id = row_i[j];
            if (seen_p[id] != ep) {
              seen_p[id] = ep;
              v2[o2[id]++] = uq;
            }
          }
        }
      }
    }
  }

  void release_f5_inverse() {
    inv_l1_.clear();
    inv_l2_.clear();
    occurrence_bytes_ = 0;
  }

  static size_t checked_prefix(const std::vector<size_t>& counts,
                               const std::string& what) {
    return checked_prefix(counts, what.c_str());
  }

  static size_t checked_total(const std::vector<size_t>& counts,
                              const char* what) {
    size_t total = 0;
    for (size_t count : counts) total = checked_add(total, count, what);
    return total;
  }

  void rankingSort_sparse(size_t row, const SparseRows& scores,
                          std::vector<int32_t>& pos_in_row,
                          std::vector<float>& values,
                          std::vector<std::pair<float, int>>& items) {
    const size_t start = row * l_;
    for (size_t p = 0; p < l_; ++p) {
      pos_in_row[(size_t)rk_[start + p]] = static_cast<int32_t>(p);
      values[p] = 0.0f;
    }
    scores.for_each_in_row(
        (SparseRows::size_type)row,
        [&](SparseRows::size_type col, float val) {
          if (int32_t p = pos_in_row[(size_t)col]; p >= 0) {
            values[(size_t)p] = val;
          }
        });
    for (size_t p = 0; p < l_; ++p) {
      pos_in_row[(size_t)rk_[start + p]] = -1;
    }
#ifdef BFSTREE_TEST_MUTATIONS
    const bool unstable_ties = (test_mutation_ == 5);
#else
    const bool unstable_ties = false;
#endif
    sort_row_by_scores(row, values, items, unstable_ties);
  }

  RkView rk_;
  size_t n_;
  size_t l_;
  int topK_;
  long B_;
  size_t budget_bytes_;
  size_t external_rank_bytes_;
  bfstree_detail::FlatScratchCSR scratch_;
  std::vector<size_t> inv_rowptr_;
  std::vector<uint32_t> inv_col_;
  std::vector<uint16_t> inv_pos16_;
  std::vector<uint32_t> inv_pos32_;
  bfstree_detail::FlatImgCorCSR ic_;
  mutable std::vector<std::map<int, float>> imgCorCompat_;
  bfstree_detail::FlatU32CSR inv_l1_;
  bfstree_detail::FlatU32CSR inv_l2_;
  size_t occurrence_bytes_ = 0;
  bfstree_detail::ChunkedSparseRows w_;
  mutable SparseRows wCompat_;
  size_t w_touched_ = 0;
  size_t w_storage_bytes_ = 0;
  std::vector<double> colsum_;
  SparseRows rc_;
  SparseRows rc8_;
  std::vector<double> colsum2_;
  size_t nnz_w_ = 0;
  size_t rc_storage_bytes_ = 0;
#ifdef BFSTREE_TEST_MUTATIONS
  int test_mutation_ = 0;
#endif
};

#endif  // BFSTREE_CORE_HPP
