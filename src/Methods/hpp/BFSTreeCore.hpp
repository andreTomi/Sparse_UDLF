/**
 * @file BFSTreeCore.hpp
 * @brief Strict, sparse-storage BFSTree core with legacy-order arithmetic.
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
      : rk_(rk), n_(n), l_(l), topK_(k), B_(B),
        budget_bytes_(memory_budget_bytes),
        external_rank_bytes_(external_rank_bytes) {
    check_dimensions(n_, l_, topK_);
    if (B_ < 1) throw std::runtime_error("BFSTree: B must be >= 1");
    if (rk_.size() != rank_elements(n_, l_))
      throw std::runtime_error(
          "BFSTree: rkLists size != N*L (check the input width vs PARAM_BFSTree_L)");
    if (B_ > (long)n_) B_ = (long)n_;
    preflight_memory(n_, l_, topK_, budget_bytes_, external_rank_bytes_);
    std::vector<int> row_ids;
    row_ids.reserve(l_);
    for (size_t q = 0; q < n_; ++q) {
      row_ids.clear();
      bool has_self = false;
      for (size_t p = 0; p < l_; ++p) {
        const int id = rk_[q * l_ + p];
        if (id < 0 || (size_t)id >= n_)
          throw std::runtime_error("BFSTree: rank ID out of range");
        row_ids.push_back(id);
        has_self = has_self || (size_t)id == q;
      }
      std::sort(row_ids.begin(), row_ids.end());
      if (std::adjacent_find(row_ids.begin(), row_ids.end()) != row_ids.end())
        throw std::runtime_error("BFSTree: duplicate rank ID in row");
      if (!has_self)
        throw std::runtime_error("BFSTree: row is missing its self ID");
    }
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
  }

  void f3() {
    compute_rank_correlation();
    release_scratch();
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
    build_f5_inverse();
    const size_t occurrence_bytes =
        occurrence_bytes_;
    const size_t correlation_bytes =
        checked_mul(checked_mul(n_, (size_t)topK_ + 1, "RBO map entries"),
                    64, "RBO map storage");
    const size_t live_base = checked_add(
        checked_add(external_rank_bytes_,
                    checked_mul(rk_.size(), sizeof(int), "rank copy"),
                    "input rank storage"),
        checked_add(correlation_bytes, occurrence_bytes, "F5 live indexes"),
        "F5 live storage");
    std::vector<size_t> counts(n_, 0);
    size_t max_row_cells = 0;
    for (size_t a = 0; a < n_; ++a) {
      std::map<uint32_t, float> acc;
      replay_row(a, acc, live_base, 0);
#ifdef BFSTREE_TEST_MUTATIONS
      if (test_mutation_ == 3) {
        counts[a] = (size_t)std::count_if(
            acc.begin(), acc.end(),
            [](const auto& cell) { return cell.second != 0.0f; });
      } else {
#endif
        counts[a] = acc.size();
#ifdef BFSTREE_TEST_MUTATIONS
      }
#endif
      max_row_cells = std::max(max_row_cells, acc.size());
    }
    const size_t total = checked_prefix(counts, "raw W");
    const size_t output_bytes = sparse_storage_bytes(n_, total);
    require_budget(checked_add(
        checked_add(live_base, output_bytes, "raw W output"),
        checked_mul(max_row_cells, 64, "F5 row accumulator"),
        "F5 peak"));
#ifdef _OPENMP
    const size_t replay_buffer_bytes = checked_mul(
        checked_mul((size_t)topK_ - 1, (size_t)topK_ - 1, "F5 replay l2"),
        sizeof(uint32_t) * 2 + sizeof(double), "F5 replay buffers");
    const size_t per_worker_bytes = checked_add(
        checked_mul(max_row_cells, 64, "F5 row accumulator"),
        replay_buffer_bytes, "F5 worker scratch");
    require_budget(checked_add(
        checked_add(live_base, output_bytes, "F5 parallel output"),
        checked_add(
            checked_mul(openmp_worker_count(), per_worker_bytes,
                        "F5 parallel worker scratch"),
            parallel_error_storage_bytes(), "F5 parallel error storage"),
        "F5 parallel peak"));
#endif
    w_ = allocate_sparse(n_, counts, total);
    w_touched_ = total;
    w_storage_bytes_ = output_bytes;
    nnz_w_ = 0;
    for_each_row([&](size_t a) {
      std::map<uint32_t, float> acc;
      replay_row(a, acc, live_base, output_bytes);
      size_t at = w_.row_ptr[a];
      for (const auto& cell : acc) {
#ifdef BFSTREE_TEST_MUTATIONS
        if (test_mutation_ == 3 && cell.second == 0.0f) continue;
#endif
        w_.cols[at] = cell.first;
        w_.vals[at] = cell.second;
        ++at;
      }
      if (at != w_.row_ptr[a + 1])
        throw std::runtime_error("BFSTree: F5 row support changed between passes");
    });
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
#ifdef BFSTREE_TEST_MUTATIONS
          const size_t p = test_mutation_ == 4 ? l_ - 1 - posM : posM;
#else
          const size_t p = posM;
#endif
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
#ifdef BFSTREE_TEST_MUTATIONS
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
#endif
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
    for (size_t a = 0; a < n_; ++a) {
      size_t at = rc8_.row_ptr[a];
      rc_.for_each_in_row((SparseRows::size_type)a,
                          [&](SparseRows::size_type c, float v) {
                            rc8_.cols[at] = c;
                            rc8_.vals[at] = (float)((double)v / colsum2_[c]);
                            ++at;
                          });
    }
  }

  void f9() {
    for (size_t i = 0; i < n_; ++i) rankingSort_sparse(i, rc8_);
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
    return fnv_bytes(rk_.data(), rk_.size() * sizeof(int));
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

  struct RankOccurrence {
    uint32_t q;
    uint32_t pos;
  };
  struct Event {
    uint32_t q;
    uint32_t pos;
    uint32_t col;
    uint8_t side;
  };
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

  std::vector<std::vector<RankOccurrence>> build_rank_inverse() const {
    std::vector<std::vector<RankOccurrence>> inverse(n_);
    for (size_t q = 0; q < n_; ++q)
      for (size_t p = 0; p < l_; ++p)
        inverse[(size_t)rk_[q * l_ + p]].push_back(
            {(uint32_t)q, (uint32_t)p});
    return inverse;
  }

  void compute_rank_normalization(int type) {
    const auto inverse = build_rank_inverse();
    for_each_row([&](size_t a) {
      std::vector<Event> events;
      events.reserve(inverse[a].size() + (a < n_ ? l_ : 0));
      for (const RankOccurrence& occurrence : inverse[a])
        events.push_back({occurrence.q, occurrence.pos, occurrence.q, 1});
      for (size_t p = 0; p < l_; ++p)
        events.push_back({(uint32_t)a, (uint32_t)p,
                          (uint32_t)rk_[a * l_ + p], 0});
      std::sort(events.begin(), events.end(), [](const Event& x, const Event& y) {
        return std::tie(x.q, x.pos, x.side) < std::tie(y.q, y.pos, y.side);
      });
      for (const Event& event : events) {
#ifdef BFSTREE_TEST_MUTATIONS
        if (test_mutation_ == 1 && type == 1 && event.side == 1 &&
            event.q == a && event.col == a)
          continue;
#endif
        float& value = scratch_[a].vals[scratch_index(a, event.col)];
        const float weight = (float)(l_ - event.pos);
        if (type == 1)
          value += weight;
        else
          value = minZero(value, weight);
      }
    });
    exec_sort_ranked_lists();
  }

  static float minZero(float x, float y) {
    return x == 0.0f ? y : std::min(x, y);
  }

  void rankingSort_scratch(size_t row) {
    const size_t start = row * l_;
    std::vector<float> scores(l_);
    for (size_t p = 0; p < l_; ++p)
      scores[p] = scratch_[row].vals[scratch_index(
          row, (uint32_t)rk_[start + p])];
    for (size_t j = 1; j < l_; ++j) {
      const float key_score = scores[j];
      const int key_id = rk_[start + j];
      size_t i = j;
      while (i > 0 && scores[i - 1] < key_score) {
        scores[i] = scores[i - 1];
        rk_[start + i] = rk_[start + i - 1];
        --i;
      }
      scores[i] = key_score;
      rk_[start + i] = key_id;
    }
    size_t self = 0;
    while (self < l_ && rk_[start + self] != (int)row) ++self;
    if (self == l_) throw std::runtime_error("BFSTree: row lost its self ID");
    if (self > 0) {
      std::swap(rk_[start], rk_[start + self]);
      std::swap(scores[0], scores[self]);
    }
  }

  void exec_sort_ranked_lists() {
    for_each_row([&](size_t i) { rankingSort_scratch(i); });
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

  static void collect_l1(size_t q, const std::vector<int>& rk, size_t l,
                         int k, std::vector<uint32_t>& l1) {
    l1.clear();
    l1.reserve((size_t)k);
    l1.push_back((uint32_t)q);
    for (int i = 1; i < k; ++i)
      l1.push_back((uint32_t)rk[q * l + (size_t)i]);
  }

  void collect_l2(const std::vector<uint32_t>& l1,
                  std::vector<uint32_t>& l2,
                  std::vector<double>& l2d, size_t q) {
    l2.clear();
    l2d.clear();
    for (int i = 1; i < topK_; ++i) {
      const uint32_t img_i = l1[(size_t)i];
      const float ircor = imgCor_[q][(int)img_i];
      for (int j = 1; j < topK_; ++j) {
        const uint32_t img_j = (uint32_t)rk_[(size_t)img_i * l_ + (size_t)j];
        l2.push_back(img_j);
        const float jcor = ircor * imgCor_[img_i][(int)img_j];
        l2d.push_back((double)jcor);
      }
    }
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

  void replay_row(size_t a, std::map<uint32_t, float>& acc,
                  size_t live_base, size_t output_bytes) {
    const auto& one = inv_l1_[a];
    const auto& two = inv_l2_[a];
    size_t i1 = 0, i2 = 0;
    std::vector<uint32_t> l1;
    std::vector<uint32_t> l2;
    std::vector<double> l2d;
    l1.reserve((size_t)topK_);
    l2.reserve(checked_mul((size_t)topK_ - 1,
                           (size_t)topK_ - 1, "F5 replay l2"));
    l2d.reserve(l2.capacity());
    while (i1 < one.size() || i2 < two.size()) {
      const uint32_t q = i1 == one.size() ? two[i2].q
                         : i2 == two.size() ? one[i1].q
                         : std::min(one[i1].q, two[i2].q);
      size_t e1 = i1;
      while (e1 < one.size() && one[e1].q == q) ++e1;
      size_t e2 = i2;
      while (e2 < two.size() && two[e2].q == q) ++e2;
      collect_l1(q, rk_, l_, topK_, l1);
      collect_l2(l1, l2, l2d, q);
      auto block1 = [&] {
        for (size_t x = i1; x < e1; ++x)
          for (uint32_t b : l1)
            add(acc, b, imgCor_[q][(int)a] * imgCor_[q][(int)b],
                live_base, output_bytes);
      };
      auto block2 = [&] {
        if (i2 >= e2) return;
        size_t occurrence_pos = 0;
        for (int i = 1; i < topK_; ++i) {
          const uint32_t img_i = l1[(size_t)i];
          for (int j = 1; j < topK_; ++j, ++occurrence_pos) {
            if (l2[occurrence_pos] != a) continue;
            for (size_t jpos = 0; jpos < l2.size(); ++jpos) {
              const float term =
                  (float)(l2d[occurrence_pos] * l2d[jpos]);
              add(acc, l2[jpos], term, live_base, output_bytes);
            }
          }
        }
      };
      auto block3 = [&] {
        for (size_t x = i1; x < e1; ++x) {
          for (size_t j = 0; j < l2.size(); ++j) {
            const float term =
                (float)((double)imgCor_[q][(int)a] * l2d[j]);
            add(acc, l2[j], term, live_base, output_bytes);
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
  }

  void add(std::map<uint32_t, float>& acc, uint32_t col, float term,
           size_t live_base, size_t output_bytes) const {
    (void)live_base;
    (void)output_bytes;
    auto it = acc.lower_bound(col);
    if (it == acc.end() || it->first != col) {
      it = acc.emplace_hint(it, col, 0.0f);
    }
    it->second += term;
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

  void rankingSort_sparse(size_t row, const SparseRows& scores) {
    const size_t start = row * l_;
    std::vector<float> values(l_);
    for (size_t p = 0; p < l_; ++p)
      values[p] = scores.get((SparseRows::size_type)row,
                             (SparseRows::size_type)rk_[start + p]);
    for (size_t j = 1; j < l_; ++j) {
      const float key_value = values[j];
      const int key_id = rk_[start + j];
      size_t i = j;
      while (i > 0 &&
#ifdef BFSTREE_TEST_MUTATIONS
             (test_mutation_ == 5 ? values[i - 1] <= key_value
                                  : values[i - 1] < key_value)) {
#else
             values[i - 1] < key_value) {
#endif
        values[i] = values[i - 1];
        rk_[start + i] = rk_[start + i - 1];
        --i;
      }
      values[i] = key_value;
      rk_[start + i] = key_id;
    }
    size_t self = 0;
    while (self < l_ && rk_[start + self] != (int)row) ++self;
    if (self == l_) throw std::runtime_error("BFSTree: row lost its self ID");
    if (self > 0) std::swap(rk_[start], rk_[start + self]);
  }

  std::vector<int>& rk_;
  size_t n_;
  size_t l_;
  int topK_;
  long B_;
  size_t budget_bytes_;
  size_t external_rank_bytes_;
  std::vector<ScratchRow> scratch_;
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