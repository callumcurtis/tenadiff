#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

// The number of elements in a dimension.
using DimensionSize = size_t;

// The number of dimensions in a shape.
using DimensionCount = uint8_t;

// Shape describes the dimensions of a tensor.
class Shape {
public:
  // No default constructor.
  Shape() = delete;

  // Constructs a shape from a span of dimensions.
  explicit Shape(const std::span<const DimensionSize> &dimensions);

  // Destroys the shape.
  ~Shape();

  // Copy operations are allowed.
  Shape(const Shape &);
  auto operator=(const Shape &) -> Shape &;

  // Move operations are allowed.
  Shape(Shape &&) = default;
  auto operator=(Shape &&) -> Shape & = default;

  // Returns the total number of elements in the tensor.
  [[nodiscard]] auto numel() const -> DimensionSize;

  // Returns the number of dimensions in the shape.
  [[nodiscard]] auto numdim() const -> DimensionCount;

  // Compare two shapes for equality.
  [[nodiscard]] auto operator==(const Shape &) const -> bool;

  // Compare two shapes for inequality.
  [[nodiscard]] auto operator!=(const Shape &) const -> bool;

  // Returns the size of the given dimension.
  [[nodiscard]] auto at(DimensionCount index) const -> DimensionSize;

  // Returns the size of the given dimension.
  [[nodiscard]] auto operator[](DimensionCount index) const -> DimensionSize;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
