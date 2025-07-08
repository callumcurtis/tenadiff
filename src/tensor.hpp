#pragma once

#include "shape.hpp"

#include <cassert>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// Tensor describes a multi-dimensional array of elements of type T.
//
// Elements are stored in row-major order in a contiguous memory block.
template <typename T> class Tensor {
public:
  // No default constructor.
  Tensor() = delete;

  // Constructs a tensor with the given shape.
  explicit Tensor(Shape &&shape)
      : shape_(std::move(shape)), data_(shape_.numel()) {
    if (shape_.numel() == 0) {
      throw std::invalid_argument("The tensor is empty.");
    }
  }

  // Constructs a tensor with the given shape and data.
  Tensor(Shape &&shape, std::vector<T> &&data)
      : shape_(std::move(shape)), data_(std::move(data)) {
    if (shape_.numel() == 0) {
      throw std::invalid_argument("The tensor is empty.");
    }
    if (data_.size() != shape_.numel()) {
      throw std::invalid_argument("The size of the data does not match the "
                                  "shape of the tensor.");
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

  // Return a const reference to the element at the given index in
  // multi-dimensional space.
  //
  // The index is a span of indices, one for each dimension of the tensor.
  // The number of dimensions in the index must match the number of dimensions
  // in the shape. In other words, the index must be fully specified.
  auto at(const std::span<const dimension_size_t> index) const -> const T & {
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
    // The index is calculated as:
    // sum_{k=1}^d (product_{l=k+1}^d dimension_l) * index_k
    // Where dimension_l is the size of the l-th dimension and index_k
    // is the k-th element of the index. The sum will be accumulated into
    // flat_index, which will contain the final result. The product will be
    // accumulated into dimension_product. If we iterate over the dimensions in
    // reverse order, we can accumulate the dimension_product as we go.
    dimension_size_t flat_index = 0;
    dimension_size_t dimension_product = 1;
    for (dimension_count_t i = shape_.numdim(); i-- > 0;) {
      flat_index += index[i] * dimension_product;
      dimension_product *= shape_[i];
    }
    return data_.at(flat_index);
  }

  // Return a reference to the element at the given index in multi-dimensional
  // space.
  //
  // The index is a span of indices, one for each dimension of the tensor.
  // The number of dimensions in the index must match the number of dimensions
  // in the shape. In other words, the index must be fully specified.
  auto at(const std::span<const dimension_size_t> index) -> T & {
    return const_cast<T &>(const_cast<const Tensor<T> *>(this)->at(index));
  }

  // Matrix multiply the tensor with another tensor.
  auto matmul(const Tensor &other, Tensor &out) const -> Tensor & {
    // The output tensor must not be either of the input tensors.
    if (&other == &out || &out == this) {
      throw std::invalid_argument("The output tensor must not be either of the "
                                  "input tensors.");
    }
    // Both tensors must be 2-dimensional.
    // TODO: allow tensors of greater dimensionality.
    if (shape_.numdim() != 2 || other.shape().numdim() != 2) {
      throw std::invalid_argument("The tensors must be 2-dimensional.");
    }
    // The two tensors must have compatible dimensions for matrix
    // multiplication.
    if (shape_[1] != other.shape_[0]) {
      throw std::invalid_argument("The tensors must have compatible dimensions "
                                  "for matrix multiplication.");
    }
    // The output tensor must have the same shape as the matrix product of the
    // two input tensors.
    if (out.shape_[0] != shape_[0] || out.shape_[1] != other.shape_[1]) {
      throw std::invalid_argument(
          "The output tensor must have the same shape as the matrix product of "
          "the two input tensors.");
    }

    // TODO: implement more efficient matrix multiplications on the CPU using
    // cache-aware chunking.
    // TODO: implement matrix multiplications on the GPU using CUDA.
    // TODO: allow swapping between matrix multiplication algorithms at runtime.

    // Use naive matrix multiplication on the CPU. The algorithm is:
    // out_{ij} = sum_{k=0}^{shape_[1]} this_{ik} * other_{kj}
    // For all i in [0, shape_[0]) and j in [0, other.shape_[1]).
    for (dimension_size_t i = 0; i < shape_[0]; ++i) {
      for (dimension_size_t j = 0; j < other.shape_[1]; ++j) {
        const dimension_size_t out_index = (i * other.shape_[1]) + j;
        out.data_[out_index] = 0;
        for (dimension_size_t k = 0; k < shape_[1]; ++k) {
          out.data_[out_index] += data_[(i * shape_[1]) + k] *
                                  other.data_[(k * other.shape_[1]) + j];
        }
      }
    }
    return out;
  }

private:
  Shape shape_;
  std::vector<T> data_;
};
