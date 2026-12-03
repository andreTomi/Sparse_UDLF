#ifndef UDLF_CORE_RK_VIEW_HPP
#define UDLF_CORE_RK_VIEW_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

/**
 * @file RkView.hpp
 * @brief Non-owning, zero-copy view over ranked-list storage backed by either
 *        int (std::vector<int>& / int*) or uint32_t (uint32_t* / std::vector<uint32_t>&).
 *
 * Integration target: UDLF-CSR-DEV-main/Source/src/Core/hpp/RkView.hpp.
 * Intended for zero-copy adaptation of framework VirtualArray<uint32_t> buffers
 * via `RkView(&(*rkLists)[0], total)` as well as legacy `std::vector<int>&`
 * test and core buffers.
 */
class RkView {
  static_assert(sizeof(int) == sizeof(std::uint32_t),
                "RkView requires 32-bit int");

 public:
  RkView() noexcept = default;

  explicit RkView(std::vector<int>& v) noexcept
      : i_ptr_(v.data()), u_ptr_(nullptr), len_(v.size()) {}

  RkView(int* ptr, std::size_t len) noexcept
      : i_ptr_(ptr), u_ptr_(nullptr), len_(len) {}

  RkView(std::uint32_t* ptr, std::size_t len) noexcept
      : i_ptr_(nullptr), u_ptr_(ptr), len_(len) {}

  explicit RkView(std::vector<std::uint32_t>& v) noexcept
      : i_ptr_(nullptr), u_ptr_(v.data()), len_(v.size()) {}

  // Element access
  int get(std::size_t idx) const noexcept {
    return u_ptr_ != nullptr ? static_cast<int>(u_ptr_[idx]) : i_ptr_[idx];
  }

  int operator[](std::size_t idx) const noexcept { return get(idx); }

  std::uint32_t get_u32(std::size_t idx) const noexcept {
    return u_ptr_ != nullptr ? u_ptr_[idx]
                             : static_cast<std::uint32_t>(i_ptr_[idx]);
  }

  bool fits_int(std::size_t idx) const noexcept {
    if (u_ptr_ != nullptr) {
      return u_ptr_[idx] <=
             static_cast<std::uint32_t>(std::numeric_limits<int>::max());
    }
    return true;
  }

  bool try_get_int(std::size_t idx, int& out) const noexcept {
    if (u_ptr_ != nullptr) {
      const std::uint32_t v = u_ptr_[idx];
      if (v > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
        return false;
      }
      out = static_cast<int>(v);
      return true;
    }
    out = i_ptr_[idx];
    return true;
  }

  void set(std::size_t idx, int val) noexcept {
    if (u_ptr_ != nullptr) {
      u_ptr_[idx] = static_cast<std::uint32_t>(val);
    } else {
      i_ptr_[idx] = val;
    }
  }

  void set_u32(std::size_t idx, std::uint32_t val) noexcept {
    if (u_ptr_ != nullptr) {
      u_ptr_[idx] = val;
    } else {
      i_ptr_[idx] = static_cast<int>(val);
    }
  }

  void swap_elems(std::size_t a, std::size_t b) noexcept {
    if (u_ptr_ != nullptr) {
      std::swap(u_ptr_[a], u_ptr_[b]);
    } else {
      std::swap(i_ptr_[a], i_ptr_[b]);
    }
  }

  // Row-indexed helpers
  int get(std::size_t row, std::size_t pos, std::size_t stride) const noexcept {
    return get(row * stride + pos);
  }

  void set(std::size_t row, std::size_t pos, std::size_t stride,
           int val) noexcept {
    set(row * stride + pos, val);
  }

  void swap_in_row(std::size_t row, std::size_t p1, std::size_t p2,
                   std::size_t stride) noexcept {
    const std::size_t base = row * stride;
    swap_elems(base + p1, base + p2);
  }

  // Metadata & raw-byte access
  std::size_t size() const noexcept { return len_; }
  bool empty() const noexcept { return len_ == 0; }
  bool is_null() const noexcept { return i_ptr_ == nullptr && u_ptr_ == nullptr; }
  bool is_u32() const noexcept { return u_ptr_ != nullptr; }

  const void* raw_data() const noexcept {
    return u_ptr_ != nullptr ? static_cast<const void*>(u_ptr_)
                             : static_cast<const void*>(i_ptr_);
  }

  std::size_t raw_bytes() const noexcept {
    return len_ * sizeof(std::uint32_t);
  }

 private:
  int* i_ptr_ = nullptr;
  std::uint32_t* u_ptr_ = nullptr;
  std::size_t len_ = 0;
};

#endif  // UDLF_CORE_RK_VIEW_HPP
