#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bfstree_detail {

struct FlatU32CSR {
    std::vector<size_t> row_ptr;
    std::vector<uint32_t> vals;

    size_t rows() const { return row_ptr.empty() ? 0 : row_ptr.size() - 1; }
    size_t nnz() const { return vals.size(); }
    const uint32_t* row_begin(size_t r) const { return vals.data() + row_ptr[r]; }
    const uint32_t* row_end(size_t r) const { return vals.data() + row_ptr[r + 1]; }
    void clear() {
        std::vector<size_t>().swap(row_ptr);
        std::vector<uint32_t>().swap(vals);
    }
    size_t storage_bytes() const {
        return row_ptr.capacity() * sizeof(size_t) + vals.capacity() * sizeof(uint32_t);
    }
};

struct FlatScratchCSR {
    std::vector<size_t> row_ptr;
    std::vector<uint32_t> cols;
    std::vector<float> vals;

    size_t rows() const { return row_ptr.empty() ? 0 : row_ptr.size() - 1; }
    size_t nnz() const { return cols.size(); }
    size_t index(size_t row, uint32_t col) const {
        const uint32_t* b = cols.data() + row_ptr[row];
        const uint32_t* e = cols.data() + row_ptr[row + 1];
        const uint32_t* it = std::lower_bound(b, e, col);
        if (it == e || *it != col)
            throw std::runtime_error("BFSTreeCore: scratch support miss");
        return static_cast<size_t>(it - cols.data());
    }
    float& val_at(size_t idx) { return vals[idx]; }
    const float& val_at(size_t idx) const { return vals[idx]; }
    void clear() {
        std::vector<size_t>().swap(row_ptr);
        std::vector<uint32_t>().swap(cols);
        std::vector<float>().swap(vals);
    }
    size_t storage_bytes() const {
        return row_ptr.capacity() * sizeof(size_t) + cols.capacity() * sizeof(uint32_t) +
               vals.capacity() * sizeof(float);
    }
};

struct FlatImgCorCSR {
    std::vector<size_t> row_ptr;
    std::vector<uint32_t> cols;
    std::vector<float> vals;

    size_t rows() const { return row_ptr.empty() ? 0 : row_ptr.size() - 1; }
    size_t nnz() const { return cols.size(); }
    float get(size_t q, uint32_t col) const noexcept {
        const size_t b = row_ptr[q], e = row_ptr[q + 1];
        if (e - b <= 32) {
            for (size_t i = b; i < e; ++i) {
                if (cols[i] == col) return vals[i];
            }
            return 0.0f;
        }
        const uint32_t* it = std::lower_bound(cols.data() + b, cols.data() + e, col);
        if (it == cols.data() + e || *it != col) return 0.0f;
        return vals[static_cast<size_t>(it - cols.data())];
    }
    void clear() {
        std::vector<size_t>().swap(row_ptr);
        std::vector<uint32_t>().swap(cols);
        std::vector<float>().swap(vals);
    }
    size_t storage_bytes() const {
        return row_ptr.capacity() * sizeof(size_t) + cols.capacity() * sizeof(uint32_t) +
               vals.capacity() * sizeof(float);
    }
};

class ChunkedSparseRows {
public:
    struct Slab {
        size_t row_start = 0;
        size_t row_end = 0;
        std::vector<size_t> row_ptr;  // local offsets, size rows+1
        std::vector<uint32_t> cols;
        std::vector<float> vals;
    };
    struct RowView {
        const uint32_t* cols;
        const float* vals;
        size_t len;
    };

    void init(size_t n, size_t num_slabs) {
        if (num_slabs == 0) num_slabs = 1;
        n_ = n;
        slabs_.assign(num_slabs, Slab{});
        slab_starts_.assign(num_slabs + 1, 0);
        for (size_t s = 0; s <= num_slabs; ++s)
            slab_starts_[s] = (n / num_slabs) * s + ((n % num_slabs) * s) / num_slabs;
        for (size_t s = 0; s < num_slabs; ++s) {
            slabs_[s].row_start = slab_starts_[s];
            slabs_[s].row_end = slab_starts_[s + 1];
        }
    }

    size_t num_slabs() const { return slabs_.size(); }
    size_t slab_row_start(size_t s) const { return slabs_[s].row_start; }
    size_t slab_row_end(size_t s) const { return slabs_[s].row_end; }
    const Slab& slab(size_t s) const { return slabs_[s]; }

    void release_slab(size_t s) {
        if (s >= slabs_.size()) return;
        std::vector<size_t>().swap(slabs_[s].row_ptr);
        std::vector<uint32_t>().swap(slabs_[s].cols);
        std::vector<float>().swap(slabs_[s].vals);
    }

    void commit_slab(size_t s, std::vector<std::vector<uint32_t>>& per_row_cols,
                     std::vector<std::vector<float>>& per_row_vals) {
        Slab& sl = slabs_[s];
        const size_t nr = sl.row_end - sl.row_start;
        sl.row_ptr.assign(nr + 1, 0);
        for (size_t i = 0; i < nr; ++i)
            sl.row_ptr[i + 1] = sl.row_ptr[i] + per_row_cols[i].size();
        const size_t total = sl.row_ptr[nr];
        sl.cols.resize(total);
        sl.vals.resize(total);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(nr); ++i) {
            const size_t off = sl.row_ptr[i];
            std::copy(per_row_cols[i].begin(), per_row_cols[i].end(), sl.cols.begin() + off);
            std::copy(per_row_vals[i].begin(), per_row_vals[i].end(), sl.vals.begin() + off);
        }
        std::vector<std::vector<uint32_t>>().swap(per_row_cols);
        std::vector<std::vector<float>>().swap(per_row_vals);
    }

#ifdef _OPENMP
    void commit_slab_in_parallel(size_t s,
                                 std::vector<std::vector<uint32_t>>& per_row_cols,
                                 std::vector<std::vector<float>>& per_row_vals,
                                 std::exception_ptr& first_err,
                                 std::atomic<bool>& failed) {
        Slab& sl = slabs_[s];
        const size_t nr = sl.row_end - sl.row_start;
#pragma omp single
        {
            try {
                sl.row_ptr.assign(nr + 1, 0);
                for (size_t i = 0; i < nr; ++i)
                    sl.row_ptr[i + 1] = sl.row_ptr[i] + per_row_cols[i].size();
                const size_t total = sl.row_ptr[nr];
                sl.cols.resize(total);
                sl.vals.resize(total);
            } catch (...) {
#pragma omp critical
                if (!first_err) first_err = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
            }
        }
        if (!failed.load(std::memory_order_relaxed)) {
#pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)nr; ++i) {
                const size_t off = sl.row_ptr[i];
                std::copy(per_row_cols[i].begin(), per_row_cols[i].end(), sl.cols.begin() + off);
                std::copy(per_row_vals[i].begin(), per_row_vals[i].end(), sl.vals.begin() + off);
            }
        }
#pragma omp single
        {
            std::vector<std::vector<uint32_t>>().swap(per_row_cols);
            std::vector<std::vector<float>>().swap(per_row_vals);
        }
    }
#endif

    size_t rows() const { return n_; }
    size_t nnz() const {
        size_t t = 0;
        for (const Slab& s : slabs_) t += s.cols.size();
        return t;
    }
    size_t storage_bytes() const {
        size_t t = slab_starts_.capacity() * sizeof(size_t);
        for (const Slab& s : slabs_)
            t += s.row_ptr.capacity() * sizeof(size_t) + s.cols.capacity() * sizeof(uint32_t) +
                 s.vals.capacity() * sizeof(float);
        return t;
    }

    RowView row_view(size_t row) const {
        if (slabs_.empty() || row >= n_) return RowView{nullptr, nullptr, 0};
        const size_t si = slab_of(row);
        const Slab& s = slabs_[si];
        const size_t lr = row - s.row_start;
        const size_t b = s.row_ptr[lr];
        return RowView{s.cols.data() + b, s.vals.data() + b, s.row_ptr[lr + 1] - b};
    }

    template <class Fn>
    void for_each_in_row(size_t row, Fn&& fn) const {
        const RowView v = row_view(row);
        for (size_t i = 0; i < v.len; ++i) fn(v.cols[i], v.vals[i]);
    }

    float get(size_t row, uint32_t col) const {
        if (slabs_.empty() || row >= n_) return 0.0f;
        const RowView v = row_view(row);
        const uint32_t* it = std::lower_bound(v.cols, v.cols + v.len, col);
        if (it == v.cols + v.len || *it != col) return 0.0f;
        return v.vals[it - v.cols];
    }

    bool normalize_in_place(const std::vector<double>& colsum) {
        bool ok = true;
        const std::ptrdiff_t ns = static_cast<std::ptrdiff_t>(slabs_.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) reduction(&& : ok)
#endif
        for (std::ptrdiff_t si = 0; si < ns; ++si) {
            Slab& s = slabs_[si];
            for (size_t i = 0; i < s.vals.size(); ++i) {
                const float v = static_cast<float>(static_cast<double>(s.vals[i]) / colsum[s.cols[i]]);
                s.vals[i] = v;
                if (!std::isfinite(v) || std::signbit(v)) ok = false;
            }
        }
        return ok;
    }

    size_t count_nonzero_values() const {
        size_t c = 0;
        for (const Slab& s : slabs_)
            for (float v : s.vals)
                if (v != 0.0f) ++c;
        return c;
    }

    void clear() {
        n_ = 0;
        std::vector<Slab>().swap(slabs_);
        std::vector<size_t>().swap(slab_starts_);
    }

private:
    size_t slab_of(size_t row) const {
        if (slabs_.size() == 1) return 0;
        if (n_ >= slabs_.size() &&
            row <= std::numeric_limits<size_t>::max() / slabs_.size()) {
            size_t s = (row * slabs_.size()) / n_;
            if (s >= slabs_.size()) s = slabs_.size() - 1;
            while (s + 1 < slabs_.size() && row >= slab_starts_[s + 1]) ++s;
            while (s > 0 && row < slab_starts_[s]) --s;
            return s;
        }
        auto it = std::upper_bound(slab_starts_.begin(), slab_starts_.end(), row);
        size_t si = static_cast<size_t>(it - slab_starts_.begin()) - 1;
        // skip empty slabs sharing the same start
        if (si >= slabs_.size()) si = slabs_.size() - 1;
        return si;
    }

    size_t n_ = 0;
    std::vector<Slab> slabs_;
    std::vector<size_t> slab_starts_;
};

}  // namespace bfstree_detail
