#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// The number of elements in a dimension.
using dimension_size_t = size_t;

// The number of dimensions in a shape.
using dimension_count_t = uint8_t;

// Shape describes the dimensions of a tensor.
class Shape {
public:
  // No default constructor.
  Shape() = delete;

  // Constructs a shape from a vector of dimensions.
  explicit Shape(std::vector<dimension_size_t> &&dimensions);

  // Destroys the shape.
  ~Shape();

  // Copy operations are allowed.
  Shape(const Shape &);
  auto operator=(const Shape &) -> Shape &;

  // Move operations are allowed.
  Shape(Shape &&) noexcept;
  auto operator=(Shape &&) noexcept -> Shape &;

  // Returns the total number of elements in the tensor.
  [[nodiscard]] auto numel() const -> dimension_size_t;

  // Returns the number of dimensions in the shape.
  [[nodiscard]] auto numdim() const -> dimension_count_t;

  // Compare two shapes for equality.
  [[nodiscard]] auto operator==(const Shape &) const -> bool;

  // Compare two shapes for inequality.
  [[nodiscard]] auto operator!=(const Shape &) const -> bool;

  // Returns the size of the given dimension.
  [[nodiscard]] auto at(dimension_count_t index) const -> dimension_size_t;

  // Returns the size of the given dimension.
  [[nodiscard]] auto operator[](dimension_count_t index) const
      -> dimension_size_t;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
