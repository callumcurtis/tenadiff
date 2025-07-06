#pragma once

#include "shape.hpp"

#include <vector>

// Tensor describes a multi-dimensional array of elements of type T.
//
// Elements are stored in row-major order in a contiguous memory block.
template <typename T> class Tensor {
public:
  // No default constructor.
  Tensor() = delete;

  // Constructs a tensor with the given shape.
  explicit Tensor(const Shape &shape) : shape_(shape), data_(shape.numel()) {}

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

private:
  Shape shape_;
  std::vector<T> data_;
};
