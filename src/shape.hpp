#pragma once

#include <cstddef>
#include <memory>
#include <vector>

// Dimensions are components of a tensor's shape.
using Dimension = size_t;

// Shape describes the dimensions of a tensor.
class Shape {
public:
  // No default constructor.
  Shape() = delete;

  // Constructs a shape from a vector of dimensions.
  explicit Shape(const std::vector<Dimension> &dimensions);

  // Destroys the shape.
  ~Shape();

  // Copy operations are allowed.
  Shape(const Shape &);
  auto operator=(const Shape &) -> Shape &;

  // Move operations are allowed.
  Shape(Shape &&) = default;
  auto operator=(Shape &&) -> Shape & = default;

  // Returns the total number of elements in the tensor.
  [[nodiscard]] auto numel() const -> Dimension;

  // Compare two shapes for equality.
  [[nodiscard]] auto operator==(const Shape &) const -> bool;

  // Compare two shapes for inequality.
  [[nodiscard]] auto operator!=(const Shape &) const -> bool;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
