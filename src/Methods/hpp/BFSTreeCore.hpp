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

#include "Core/hpp/SparseMatrix.hpp"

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
    build_scratch_support();
    compute_rank_normalization(1);
  }

  void f2() {
    compute_rank_normalization(2);
    release_rank_inverse();
  }

  void f3() {
    compute_rank_correlation();
    release_scratch();
    release_rank_inverse();
  }

  SparseRows scratch_snapshot() const {
    if (scratch_.empty()) return SparseRows();
    std::vector<size_t> counts(n_);
    for (size_t r = 0; r < n_; ++r) counts[r] = scratch_[r].cols.size();
    const size_t total = checked_prefix(counts, "F1/F2 snapshot");
    SparseRows out = allocate_sparse(n_, counts, total);
    for (size_t r = 0; r < n_; ++r) {
      const size_t start = out.row_ptr[r];
      std::copy(scratch_[r].cols.begin(), scratch_[r].cols.end(),
                out.cols.begin() + start);
      std::copy(scratch_[r].vals.begin(), scratch_[r].vals.end(),
                out.vals.begin() + start);
    }
    return out;
  }

  const std::vector<std::map<int, float>>& img_cor() const { return imgCor_; }

  void f5() {
    release_scratch();
    build_f5_inverse();
    const size_t occurrence_bytes = occurrence_bytes_;
    const size_t correlation_bytes =
        checked_mul(checked_mul(n_, (size_t)topK_ + 1, "RBO map entries"),
                    64, "RBO map storage");
    const size_t live_base = checked_add(
        checked_add(external_rank_bytes_,
                    checked_mul(rk_.size(), sizeof(int), "rank copy"),
                    "input rank storage"),
        checked_add(correlation_bytes, occurrence_bytes, "F5 live indexes"),
        "F5 live storage");
    (void)live_base;

    // Build compact flat CSR cache of imgCor_ so replay avoids std::map pointer chasing.
    std::vector<size_t> ic_off(n_ + 1, 0);
    for (size_t q = 0; q < n_; ++q) {
      ic_off[q + 1] = ic_off[q] + imgCor_[q].size();
    }
    const size_t ic_nnz = ic_off[n_];
    std::vector<uint32_t> ic_col(ic_nnz);
    std::vector<float> ic_val(ic_nnz);
    for (size_t q = 0; q < n_; ++q) {
      size_t at = ic_off[q];
      for (const auto& kv : imgCor_[q]) {
        ic_col[at] = (uint32_t)kv.first;
        ic_val[at] = kv.second;
        ++at;
      }
    }

    auto ic_get = [&](size_t q, uint32_t col) -> float {
      const size_t beg = ic_off[q];
      const size_t end = ic_off[q + 1];
      if (end - beg <= 32) {
        for (size_t idx = beg; idx < end; ++idx) {
          if (ic_col[idx] == col) return ic_val[idx];
        }
        return 0.0f;
      }
      auto first = ic_col.begin() + beg;
      auto last = ic_col.begin() + end;
      auto it = std::lower_bound(first, last, col);
      if (it != last && *it == col)
        return ic_val[(size_t)(it - ic_col.begin())];
      return 0.0f;
    };

    // Single parallel pass over a in [0, n_) with thread-local epoch-stamped dense accumulator.
    std::vector<std::vector<SparseRows::size_type>> per_row_cols(n_);
    std::vector<std::vector<float>> per_row_vals(n_);
    const size_t l2_cap =
        checked_mul((size_t)topK_ - 1, (size_t)topK_ - 1, "F5 replay l2");

    {
#ifdef _OPENMP
      std::vector<std::exception_ptr> errors(openmp_worker_count());
      std::atomic<bool> failed{false};
#pragma omp parallel
      {
        const size_t tid = (size_t)omp_get_thread_num();
        try {
#endif
          std::vector<float> acc_vals(n_, 0.0f);
          std::vector<uint32_t> acc_stamp(n_, 0);
          uint32_t epoch = 0;
          std::vector<uint32_t> touched;
          touched.reserve(std::min<size_t>(n_, (size_t)topK_ * (size_t)topK_ * 2));

          std::vector<uint32_t> l1;
          std::vector<uint32_t> l2;
          std::vector<double> l2d;
          l1.reserve((size_t)topK_);
          l2.reserve(l2_cap);
          l2d.reserve(l2_cap);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
          for (size_t a = 0; a < n_; ++a) {
#ifdef _OPENMP
            if (failed.load(std::memory_order_relaxed)) continue;
#endif
            ++epoch;
            if (epoch == 0) {
              std::fill(acc_stamp.begin(), acc_stamp.end(), 0);
              epoch = 1;
            }
            touched.clear();

            auto acc_add = [&](uint32_t col, float term) {
              if (acc_stamp[col] != epoch) {
                acc_stamp[col] = epoch;
                acc_vals[col] = 0.0f;
                touched.push_back(col);
              }
              acc_vals[col] += term;
            };

            const auto& one = inv_l1_[a];
            const auto& two = inv_l2_[a];
            size_t i1 = 0, i2 = 0;
            while (i1 < one.size() || i2 < two.size()) {
              const uint32_t q = i1 == one.size() ? two[i2].q
                                 : i2 == two.size() ? one[i1].q
                                 : std::min(one[i1].q, two[i2].q);
              size_t e1 = i1;
              while (e1 < one.size() && one[e1].q == q) ++e1;
              size_t e2 = i2;
              while (e2 < two.size() && two[e2].q == q) ++e2;

              collect_l1(q, rk_, l_, topK_, l1);
              l2.clear();
              l2d.clear();
              for (int i = 1; i < topK_; ++i) {
                const uint32_t img_i = l1[(size_t)i];
                const float ircor = ic_get(q, img_i);
                for (int j = 1; j < topK_; ++j) {
                  const uint32_t img_j =
                      (uint32_t)rk_[(size_t)img_i * l_ + (size_t)j];
                  l2.push_back(img_j);
                  const float jcor = ircor * ic_get(img_i, img_j);
                  l2d.push_back((double)jcor);
                }
              }

              const float ic_qa =
                  (i1 < e1) ? ic_get(q, (uint32_t)a) : 0.0f;

              auto block1 = [&] {
                for (size_t x = i1; x < e1; ++x)
                  for (uint32_t b : l1)
                    acc_add(b, ic_qa * ic_get(q, b));
              };
              auto block2 = [&] {
                if (i2 >= e2) return;
                size_t occurrence_pos = 0;
                for (int i = 1; i < topK_; ++i) {
                  for (int j = 1; j < topK_; ++j, ++occurrence_pos) {
                    if (l2[occurrence_pos] != a) continue;
                    for (size_t jpos = 0; jpos < l2.size(); ++jpos) {
                      const float term =
                          (float)(l2d[occurrence_pos] * l2d[jpos]);
                      acc_add(l2[jpos], term);
                    }
                  }
                }
              };
              auto block3 = [&] {
                for (size_t x = i1; x < e1; ++x) {
                  for (size_t j = 0; j < l2.size(); ++j) {
                    const float term = (float)((double)ic_qa * l2d[j]);
                    acc_add(l2[j], term);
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
            auto& rcols = per_row_cols[a];
            auto& rvals = per_row_vals[a];
            rcols.reserve(touched.size());
            rvals.reserve(touched.size());
            for (uint32_t col : touched) {
              const float v = acc_vals[col];
#ifdef BFSTREE_TEST_MUTATIONS
              if (test_mutation_ == 3 && v == 0.0f) continue;
#endif
              rcols.push_back((SparseRows::size_type)col);
              rvals.push_back(v);
            }
          }
#ifdef _OPENMP
        } catch (...) {
          errors[tid] = std::current_exception();
          failed.store(true, std::memory_order_relaxed);
        }
      }
      for (const std::exception_ptr& error : errors)
        if (error) std::rethrow_exception(error);
#endif
    }

    std::vector<size_t> counts(n_, 0);
    for (size_t a = 0; a < n_; ++a) counts[a] = per_row_cols[a].size();
    const size_t total = checked_prefix(counts, "raw W");
    const size_t output_bytes = sparse_storage_bytes(n_, total);
    w_ = allocate_sparse(n_, counts, total);
    w_touched_ = total;
    w_storage_bytes_ = output_bytes;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t a = 0; a < n_; ++a) {
      const size_t start = w_.row_ptr[a];
      std::copy(per_row_cols[a].begin(), per_row_cols[a].end(),
                w_.cols.begin() + start);
      std::copy(per_row_vals[a].begin(), per_row_vals[a].end(),
                w_.vals.begin() + start);
    }

    {
      decltype(per_row_cols)().swap(per_row_cols);
      decltype(per_row_vals)().swap(per_row_vals);
      std::vector<size_t>().swap(ic_off);
      std::vector<uint32_t>().swap(ic_col);
      std::vector<float>().swap(ic_val);
    }

    nnz_w_ = 0;
    for (float value : w_.vals)
      if (value != 0.0f) ++nnz_w_;
    release_f5_inverse();
    imgCor_.clear();
    imgCor_.shrink_to_fit();
  }

  void f6() {
    colsum_.assign(n_, 1.0);
    for (size_t a = 0; a < n_; ++a)
      w_.for_each_in_row((SparseRows::size_type)a,
                         [&](SparseRows::size_type c, float v) {
                           colsum_[c] += (double)v;
                         });
  }

  void f7() {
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
    std::vector<size_t> counts(n_, l_);
    rc_ = allocate_sparse(n_, counts, nl);
#ifdef BFSTREE_TEST_MUTATIONS
    if (test_mutation_ == 4 || test_mutation_ == 6) {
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
    } else
#endif
    {
      const size_t nnz_w = w_.nnz();
      std::vector<size_t> wt_colptr_(n_ + 1, 0);
      for (size_t e = 0; e < nnz_w; ++e) {
        ++wt_colptr_[static_cast<size_t>(w_.cols[e]) + 1];
      }
      for (size_t c = 0; c < n_; ++c) {
        wt_colptr_[c + 1] += wt_colptr_[c];
      }

      std::vector<uint32_t> wt_row_(nnz_w);
      std::vector<float> wt_val_(nnz_w);
      std::vector<size_t> wt_cursor = wt_colptr_;
      bool wt_all_safe = true;
      for (size_t j = 0; j < n_; ++j) {
        const auto row_begin = w_.row_ptr[j];
        const auto row_end = w_.row_ptr[j + 1];
        for (auto e = row_begin; e < row_end; ++e) {
          const uint32_t c = w_.cols[e];
          const size_t dst = wt_cursor[c]++;
          const float val = static_cast<float>(
              static_cast<double>(w_.vals[e]) / colsum_[c]);
          if (!std::isfinite(val) || std::signbit(val)) {
            wt_all_safe = false;
          }
          wt_row_[dst] = static_cast<uint32_t>(j);
          wt_val_[dst] = val;
        }
      }
      std::vector<size_t>().swap(wt_cursor);

      auto process_row = [&](size_t i,
                             std::vector<int32_t>& pos_in_i,
                             std::vector<float>& vi,
                             std::vector<float>& row_acc,
                             std::vector<std::pair<uint32_t, float>>& pairs) {
        const size_t rank_start = i * l_;
        for (size_t p = 0; p < l_; ++p) {
          pos_in_i[rk_[rank_start + p]] = static_cast<int32_t>(p);
          vi[p] = 0.0f;
          row_acc[p] = 0.0f;
        }
        const auto w_row_begin = w_.row_ptr[i];
        const auto w_row_end = w_.row_ptr[i + 1];
        for (auto e = w_row_begin; e < w_row_end; ++e) {
          const uint32_t c = w_.cols[e];
          const int32_t p = pos_in_i[c];
          if (p >= 0) {
            vi[p] = static_cast<float>(
                static_cast<double>(w_.vals[e]) / colsum_[c]);
          }
        }
        bool fast_ok = wt_all_safe;
        if (fast_ok) {
          for (size_t p = 0; p < l_; ++p) {
            const float v = vi[p];
            if (!std::isfinite(v) || std::signbit(v)) {
              fast_ok = false;
              break;
            }
          }
        }
        if (fast_ok) {
          for (size_t p = 0; p < l_; ++p) {
            const float vp = vi[p];
            if (vp == 0.0f) continue;
            const uint32_t c = static_cast<uint32_t>(rk_[rank_start + p]);
            const size_t col_begin = wt_colptr_[c];
            const size_t col_end = wt_colptr_[c + 1];
            for (size_t e = col_begin; e < col_end; ++e) {
              const int32_t pj = pos_in_i[wt_row_[e]];
              if (pj >= 0) {
                row_acc[pj] += vp * wt_val_[e];
              }
            }
          }
          for (size_t p = 0; p < l_; ++p) {
            pairs[p] = {static_cast<uint32_t>(rk_[rank_start + p]), row_acc[p]};
          }
        } else {
          for (size_t p = 0; p < l_; ++p) {
            const SparseRows::size_type c =
                static_cast<SparseRows::size_type>(rk_[rank_start + p]);
            vi[p] = static_cast<float>(
                static_cast<double>(
                    w_.get(static_cast<SparseRows::size_type>(i), c)) /
                colsum_[c]);
          }
          for (size_t posJ = 0; posJ < l_; ++posJ) {
            const SparseRows::size_type j =
                static_cast<SparseRows::size_type>(rk_[rank_start + posJ]);
            float acc = 0.0f;
            for (size_t posM = 0; posM < l_; ++posM) {
              const SparseRows::size_type c =
                  static_cast<SparseRows::size_type>(rk_[rank_start + posM]);
              const float wj = static_cast<float>(
                  static_cast<double>(w_.get(j, c)) / colsum_[c]);
              acc += vi[posM] * wj;
            }
            pairs[posJ] = {j, acc};
          }
        }
        std::sort(pairs.begin(), pairs.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t at = rc_.row_ptr[i];
        for (size_t p = 0; p < l_; ++p) {
          rc_.cols[at] = pairs[p].first;
          rc_.vals[at] = pairs[p].second;
          ++at;
        }
        for (size_t p = 0; p < l_; ++p) {
          pos_in_i[rk_[rank_start + p]] = -1;
        }
      };

#ifdef _OPENMP
      std::vector<std::exception_ptr> errors(openmp_worker_count());
      std::atomic<bool> failed{false};
#pragma omp parallel if (n_ > 1)
      {
        std::vector<int32_t> pos_in_i(n_, -1);
        std::vector<float> vi(l_);
        std::vector<float> row_acc(l_);
        std::vector<std::pair<uint32_t, float>> pairs(l_);
#pragma omp for schedule(static)
        for (size_t i = 0; i < n_; ++i) {
          if (failed.load(std::memory_order_relaxed)) continue;
          try {
            process_row(i, pos_in_i, vi, row_acc, pairs);
          } catch (...) {
            errors[(size_t)omp_get_thread_num()] = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
          }
        }
      }
      for (const std::exception_ptr& error : errors)
        if (error) std::rethrow_exception(error);
#else
      {
        std::vector<int32_t> pos_in_i(n_, -1);
        std::vector<float> vi(l_);
        std::vector<float> row_acc(l_);
        std::vector<std::pair<uint32_t, float>> pairs(l_);
        for (size_t i = 0; i < n_; ++i) {
          process_row(i, pos_in_i, vi, row_acc, pairs);
        }
      }
#endif
    }
    w_ = SparseRows();
    std::vector<double>().swap(colsum_);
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
    for (size_t a = 0; a < n_; ++a)
      rc_.for_each_in_row((SparseRows::size_type)a,
                          [&](SparseRows::size_type c, float v) {
                            colsum2_[c] += (double)v;
                          });
    rc8_ = allocate_sparse(n_, row_counts(rc_), rc_.nnz());
    for_each_row([&](size_t a) {
      const auto begin = rc_.row_ptr[a];
      const auto end = rc_.row_ptr[a + 1];
      for (auto at = begin; at < end; ++at) {
        const auto c = rc_.cols[at];
        rc8_.cols[at] = c;
        rc8_.vals[at] = static_cast<float>(
            static_cast<double>(rc_.vals[at]) / colsum2_[c]);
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

  const SparseRows& w_raw() const { return w_; }
  const std::vector<double>& colsum() const { return colsum_; }
  const SparseRows& rc() const { return rc_; }
  const SparseRows& rc8() const { return rc8_; }
  const std::vector<double>& colsum2() const { return colsum2_; }
  size_t nnz_w() const { return nnz_w_; }
  size_t w_touched() const { return w_touched_; }
  size_t dense_bytes() const { return 0; }
  size_t w_bytes() const { return w_storage_bytes_; }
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
      size_t at = w_.row_ptr[r];
      for (size_t c = 0; c < n_; ++c) {
        float value = 0.0f;
        if (at < w_.row_ptr[r + 1] && w_.cols[at] == c)
          value = w_.vals[at++];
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
  struct RkView {
    int* iptr = nullptr;
    uint32_t* uptr = nullptr;
    size_t len = 0;

    RkView() = default;
    RkView(int* p, size_t n) : iptr(p), len(n) {}
    RkView(uint32_t* p, size_t n) : uptr(p), len(n) {}

    size_t size() const { return len; }
    bool is_u32() const { return uptr != nullptr; }

    int get(size_t idx) const {
      return iptr ? iptr[idx] : static_cast<int>(uptr[idx]);
    }
    void set(size_t idx, int val) {
      if (iptr) {
        iptr[idx] = val;
      } else {
        uptr[idx] = static_cast<uint32_t>(val);
      }
    }
    void swap_elems(size_t a, size_t b) {
      if (iptr) {
        std::swap(iptr[a], iptr[b]);
      } else {
        std::swap(uptr[a], uptr[b]);
      }
    }
    int operator[](size_t idx) const { return get(idx); }
    const void* raw_data() const {
      return iptr ? static_cast<const void*>(iptr)
                  : static_cast<const void*>(uptr);
    }
  };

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
            const uint32_t raw = rk_.uptr[base + p];
            if (raw > (uint32_t)std::numeric_limits<int>::max() ||
                (size_t)raw >= n_) {
              reason = 1;
              break;
            }
            uid = (size_t)raw;
          } else {
            const int raw = rk_.iptr[base + p];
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

  struct F5Occurrence {
    uint32_t q;
    uint32_t pos;
  };
  struct ScratchRow {
    std::vector<uint32_t> cols;
    std::vector<float> vals;
  };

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

  void build_scratch_support() {
    const size_t upper = checked_mul(rank_elements(n_, l_), 2,
                                     "F1/F2 support upper bound");
    const size_t workers = openmp_worker_count();
    const size_t error_storage = parallel_error_storage_bytes();
    const size_t normalization_row_scratch = std::max(
        checked_mul(checked_add(n_, l_, "normalization row events"),
                    sizeof(uint64_t) * 2, "normalization event scratch"),
        checked_mul(l_, sizeof(float), "normalization sort scratch"));
    const size_t normalization_parallel = checked_add(
        checked_mul(workers, normalization_row_scratch,
                    "normalization worker scratch"),
        error_storage, "normalization parallel scratch");
    const size_t estimate = checked_add(
        checked_add(external_rank_bytes_,
                    checked_mul(rk_.size(), sizeof(int), "rank copy"),
                    "input ranks"),
        checked_add(checked_mul(upper, 16, "keyed scratch capacity"),
                    checked_mul(n_, 64, "scratch row metadata"),
                    "keyed scratch"),
        "F1/F2 peak");
    require_budget(checked_add(estimate, normalization_parallel,
                               "F1/F2 parallel peak"));
    scratch_.resize(n_);
    for (size_t q = 0; q < n_; ++q)
      for (size_t p = 0; p < l_; ++p) {
        const uint32_t img = (uint32_t)rk_[q * l_ + p];
        scratch_[q].cols.push_back(img);
        scratch_[img].cols.push_back((uint32_t)q);
      }
    for (ScratchRow& row : scratch_) {
      std::sort(row.cols.begin(), row.cols.end());
      row.cols.erase(std::unique(row.cols.begin(), row.cols.end()), row.cols.end());
      row.vals.assign(row.cols.size(), 0.0f);
    }
  }

  size_t scratch_index(size_t row, uint32_t col) const {
    const auto& cols = scratch_[row].cols;
    const auto it = std::lower_bound(cols.begin(), cols.end(), col);
    if (it == cols.end() || *it != col)
      throw std::runtime_error("BFSTree: F1/F2 event escaped keyed support");
    return (size_t)std::distance(cols.begin(), it);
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
#pragma omp parallel num_threads((int)workers)
#endif
    {
#ifdef _OPENMP
      const size_t tid = (size_t)omp_get_thread_num();
#else
      const size_t tid = 0;
#endif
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
#pragma omp parallel num_threads((int)workers)
#endif
    {
#ifdef _OPENMP
      const size_t tid = (size_t)omp_get_thread_num();
#else
      const size_t tid = 0;
#endif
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

  void compute_rank_normalization(int type) {
    build_rank_inverse();
    const bool use_pos16 = (l_ <= 65535);
    auto inv_pos = [&](size_t idx) -> uint32_t {
      return use_pos16 ? (uint32_t)inv_pos16_[idx] : inv_pos32_[idx];
    };
    for_each_row([&](size_t a) {
      auto apply_event = [&](uint32_t eq, uint32_t epos, uint32_t ecol,
                             uint8_t eside) {
#ifdef BFSTREE_TEST_MUTATIONS
        if (test_mutation_ == 1 && type == 1 && eside == 1 &&
            eq == a && ecol == a)
          return;
#endif
        (void)eq;
        (void)eside;
        float& value = scratch_[a].vals[scratch_index(a, ecol)];
        const float weight = (float)(l_ - epos);
        if (type == 1)
          value += weight;
        else
          value = minZero(value, weight);
      };

      const size_t inv_start = inv_rowptr_[a];
      const size_t inv_end = inv_rowptr_[a + 1];
      const uint32_t ua = (uint32_t)a;
      size_t i = inv_start;
      size_t p = 0;
      while (i < inv_end && p < l_) {
        const uint32_t iq = inv_col_[i];
        const uint32_t ip = inv_pos(i);
        if (iq < ua || (iq == ua && ip < (uint32_t)p)) {
          apply_event(iq, ip, iq, 1);
          ++i;
        } else {
          apply_event(ua, (uint32_t)p, (uint32_t)rk_[a * l_ + p], 0);
          ++p;
        }
      }
      while (i < inv_end) {
        apply_event(inv_col_[i], inv_pos(i), inv_col_[i], 1);
        ++i;
      }
      while (p < l_) {
        apply_event(ua, (uint32_t)p, (uint32_t)rk_[a * l_ + p], 0);
        ++p;
      }
    });
    exec_sort_ranked_lists();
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
    const auto& srow = scratch_[row];
    const size_t m = srow.cols.size();
    for (size_t idx = 0; idx < m; ++idx) {
      if (int32_t p = pos_in_row[srow.cols[idx]]; p >= 0) {
        scores[(size_t)p] = srow.vals[idx];
      }
    }
    for (size_t p = 0; p < l_; ++p) {
      pos_in_row[(size_t)rk_[start + p]] = -1;
    }
    sort_row_by_scores(row, scores, items);
  }

  void exec_sort_ranked_lists() {
    for_each_sort_row([&](size_t i, std::vector<int32_t>& pos_in_row,
                          std::vector<float>& scores,
                          std::vector<std::pair<float, int>>& items) {
      rankingSort_scratch(i, pos_in_row, scores, items);
    });
  }

  float rbo(size_t i1, size_t i2) const {
    const float p = 0.7f;
    float result = 0.0f;
    for (int depth = 1; depth <= topK_; ++depth) {
      float inter = 0.0f;
      for (int i = 0; i < depth; ++i)
        for (int j = 0; j < depth; ++j)
          if (rk_[i1 * l_ + (size_t)i] == rk_[i2 * l_ + (size_t)j])
            inter += 1.0f;
      result += std::pow(p, depth - 1) * (inter / depth);
    }
    return (1.0f - p) * result;
  }

  void compute_rank_correlation() {
    const size_t map_bytes = checked_add(
        checked_mul(checked_mul(n_, (size_t)topK_ + 1, "RBO map entries"),
                    64, "RBO map nodes"),
        checked_mul(n_, 64, "RBO map rows"), "RBO maps");
    require_budget(checked_add(
        checked_add(external_rank_bytes_,
                    checked_mul(rk_.size(), sizeof(int), "rank copy"),
                    "input ranks"),
        checked_add(
            checked_add(map_bytes, scratch_bytes(), "F3 peak"),
            parallel_error_storage_bytes(), "F3 parallel error storage"),
        "F3 peak"));
    imgCor_.clear();
    imgCor_.resize(n_);
    for_each_row([&](size_t q) {
      imgCor_[q][(int)q] = 1.0f;
      for (int pos = 0; pos < topK_; ++pos) {
        const int img = rk_[q * l_ + (size_t)pos];
        imgCor_[q][img] = rbo(q, (size_t)img);
      }
    });
  }

  size_t scratch_bytes() const {
    size_t bytes = checked_mul(n_, sizeof(ScratchRow), "scratch rows");
    for (const ScratchRow& row : scratch_)
      bytes = checked_add(
          bytes, checked_mul(row.cols.size(),
                             sizeof(uint32_t) + sizeof(float),
                             "scratch values"),
          "scratch bytes");
    return bytes;
  }

  void release_scratch() {
    std::vector<ScratchRow>().swap(scratch_);
  }

  static void collect_l1(size_t q, const RkView& rk, size_t l,
                         int k, std::vector<uint32_t>& l1) {
    l1.clear();
    l1.reserve((size_t)k);
    l1.push_back((uint32_t)q);
    for (int i = 1; i < k; ++i)
      l1.push_back((uint32_t)rk[q * l + (size_t)i]);
  }

  void build_f5_inverse() {
    std::vector<size_t> count1(n_, 0), count2(n_, 0);
    std::vector<uint32_t> l1, l2;
    const size_t l2_bound = checked_mul((size_t)topK_ - 1,
                                        (size_t)topK_ - 1,
                                        "F5 l2 row buffer");
    l1.reserve((size_t)topK_);
    l2.reserve(l2_bound);
    for (size_t q = 0; q < n_; ++q) {
      collect_l1(q, rk_, l_, topK_, l1);
      for (uint32_t id : l1) ++count1[id];
      l2.clear();
      for (int i = 1; i < topK_; ++i) {
        const uint32_t img_i = l1[(size_t)i];
        for (int j = 1; j < topK_; ++j)
          l2.push_back((uint32_t)rk_[(size_t)img_i * l_ + (size_t)j]);
      }
      std::sort(l2.begin(), l2.end());
      l2.erase(std::unique(l2.begin(), l2.end()), l2.end());
      for (uint32_t id : l2) ++count2[id];
    }
    const size_t total1 = checked_total(count1, "F5 l1 index");
    const size_t total2 = checked_total(count2, "F5 l2 query schedule");
    const size_t upper_occurrences = checked_add(total1, total2,
                                                 "F5 occurrence index");
    occurrence_bytes_ = checked_add(
        checked_mul(upper_occurrences, sizeof(F5Occurrence),
                    "F5 occurrence index"),
        checked_mul(n_, sizeof(std::vector<F5Occurrence>) * 2,
                    "F5 occurrence rows"),
        "F5 inverse storage");
    const size_t map_bytes = checked_mul(
        checked_mul(n_, (size_t)topK_ + 1, "RBO map entries"),
        64, "RBO map nodes");
    require_budget(checked_add(
        checked_add(external_rank_bytes_,
                    checked_mul(rk_.size(), sizeof(int), "rank copy"),
                    "input ranks"),
        checked_add(checked_add(map_bytes, occurrence_bytes_,
                                "F5 indexes"),
                    checked_mul(l2_bound, sizeof(uint32_t) * 2 +
                                              sizeof(double),
                                "F5 replay buffers"),
                    "F5 live state"),
        "F5 preflight"));
    inv_l1_.resize(n_);
    inv_l2_.resize(n_);
    for (size_t a = 0; a < n_; ++a) {
      inv_l1_[a].reserve(count1[a]);
      inv_l2_[a].reserve(count2[a]);
    }
    for (size_t q = 0; q < n_; ++q) {
      collect_l1(q, rk_, l_, topK_, l1);
      for (size_t pos = 0; pos < l1.size(); ++pos)
        inv_l1_[l1[pos]].push_back({(uint32_t)q, (uint32_t)pos});
      l2.clear();
      for (int i = 1; i < topK_; ++i) {
        const uint32_t img_i = l1[(size_t)i];
        for (int j = 1; j < topK_; ++j)
          l2.push_back((uint32_t)rk_[(size_t)img_i * l_ + (size_t)j]);
      }
      std::vector<uint32_t> unique = l2;
      std::sort(unique.begin(), unique.end());
      unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
      for (uint32_t id : unique)
        inv_l2_[id].push_back({(uint32_t)q, 0});
    }
  }

  void release_f5_inverse() {
    std::vector<std::vector<F5Occurrence>>().swap(inv_l1_);
    std::vector<std::vector<F5Occurrence>>().swap(inv_l2_);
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
  std::vector<ScratchRow> scratch_;
  std::vector<size_t> inv_rowptr_;
  std::vector<uint32_t> inv_col_;
  std::vector<uint16_t> inv_pos16_;
  std::vector<uint32_t> inv_pos32_;
  std::vector<std::map<int, float>> imgCor_;
  std::vector<std::vector<F5Occurrence>> inv_l1_;
  std::vector<std::vector<F5Occurrence>> inv_l2_;
  size_t occurrence_bytes_ = 0;
  SparseRows w_;
  size_t w_touched_ = 0;
  size_t w_storage_bytes_ = 0;
  std::vector<double> colsum_;
  SparseRows rc_;
  SparseRows rc8_;
  std::vector<double> colsum2_;
  size_t nnz_w_ = 0;
#ifdef BFSTREE_TEST_MUTATIONS
  int test_mutation_ = 0;
#endif
};

#endif  // BFSTREE_CORE_HPP
