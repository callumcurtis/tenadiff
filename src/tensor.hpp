#pragma once

#include "shape.hpp"

#include <cassert>
#include <span>
#include <stdexcept>
#include <vector>

// Tensor describes a multi-dimensional array of elements of type T.
//
// Elements are stored in row-major order in a contiguous memory block.
template <typename T> class Tensor {
public:
  // No default constructor.
  Tensor() = delete;

  // Constructs a tensor with the given shape.
  explicit Tensor(const Shape &shape) : shape_(shape), data_(shape.numel()) {
    if (shape.numel() == 0) {
      throw std::invalid_argument("The tensor is empty.");
    }
  }

  // Default destructor.
  ~Tensor() = default;

  // Copy operations are allowed.
  Tensor(const Tensor &) = default;
  auto operator=(const Tensor &) -> Tensor & = default;

  // Move operations are allowed.
  Tensor(Tensor &&) = default;
  auto operator=(Tensor &&) -> Tensor & = default;

  // Returns the shape of the tensor.
  [[nodiscard]] auto shape() const -> const Shape & { return shape_; }

  // Iterators.
  using iterator = typename std::vector<T>::iterator;
  using const_iterator = typename std::vector<T>::const_iterator;

  // Container interface.
  [[nodiscard]] auto begin() -> iterator { return data_.begin(); }
  [[nodiscard]] auto begin() const -> const_iterator { return data_.begin(); }
  [[nodiscard]] auto end() -> iterator { return data_.end(); }
  [[nodiscard]] auto end() const -> const_iterator { return data_.end(); }

  // Return a reference to the element at the given index in multi-dimensional
  // space.
  //
  // The index is a span of indices, one for each dimension of the tensor.
  // The number of dimensions in the index must match the number of dimensions
  // in the shape. In other words, the index must be fully specified.
  auto at(std::span<const DimensionSize> index) -> T & {
    // Check that the dimensionality of the index matches the dimensionality of
    // the shape.
    if (index.size() != shape_.numdim()) {
      throw std::invalid_argument("The dimensionality of the index does not "
                                  "match the dimensionality of the shape.");
    }
    // Check that the tensor is not empty; this invariant should be maintained
    // by the constructor.
    assert(shape_.numel() > 0);
    // Derive the flattened index from the multi-dimensional index.
    // In row-major order, the last dimension is contiguous in memory.
    // The index is calculated as: sum_{k=1}^d (product_{l=k+1}^d dimension_l) *
    // index_k Where dimension_l is the size of the l-th dimension and index_k
    // is the k-th element of the index. The sum will be accumulated into
    // flat_index, which will contain the final result. The product will be
    // accumulated into dimension_product. If we iterate over the dimensions in
    // reverse order, we can accumulate the dimension_product as we go.
    DimensionSize flat_index = 0;
    DimensionSize dimension_product = 1;
    for (DimensionCount i = shape_.numdim(); i-- > 0;) {
      flat_index += index[i] * dimension_product;
      dimension_product *= shape_.at(i);
    }
    return data_.at(flat_index);
  }

private:
  Shape shape_;
  std::vector<T> data_;
};
