#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

// The number of elements in a dimension.
using dimension_size_t = size_t;

// The number of dimensions in a shape.
using dimension_count_t = uint8_t;

// Shape describes the dimensions of a tensor.
class Shape {
public:
  // Rule of 5.
  // PIMPL requires a destructor.
  ~Shape();
  Shape(const Shape &);
  Shape(Shape &&) noexcept;
  auto operator=(const Shape &) -> Shape &;
  auto operator=(Shape &&) noexcept -> Shape &;

  // No default constructor.
  Shape() = delete;

  // Constructs a shape from an initializer list of dimensions.
  Shape(std::initializer_list<dimension_size_t> dimensions);

  // Constructs a shape from a vector of dimensions.
  explicit Shape(std::vector<dimension_size_t> dimensions);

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

  // Returns the shape as a string.
  [[nodiscard]] auto to_string() const -> std::string;

  // Returns the strides of the shape.
  //
  // The stride is the number of elements to skip in each dimension to reach
  // the next element.
  [[nodiscard]] auto strides() const -> const std::vector<dimension_size_t> &;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Print the shape as a string.
auto operator<<(std::ostream &ostream, const Shape &shape) -> std::ostream &;
