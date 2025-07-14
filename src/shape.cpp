#include "shape.hpp"

#include <initializer_list>
#include <limits>
#include <memory>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class Shape::Impl {
public:
  // No default constructor.
  Impl() = delete;

  // Create a shape from an initializer list of dimensions.
  Impl(std::initializer_list<dimension_size_t> dimensions)
      : Impl(std::vector<dimension_size_t>(dimensions)) {}

  // Create a shape from a vector of dimensions.
  explicit Impl(std::vector<dimension_size_t> dimensions)
      : dimensions_(std::move(dimensions)), strides_(dimensions_.size()) {
    if (dimensions_.size() > std::numeric_limits<dimension_count_t>::max()) {
      throw std::invalid_argument(
          "The number of dimensions in the shape is too large.");
    }
    update_strides();
  }

  // Returns the total number of elements in the tensor.
  [[nodiscard]] auto numel() const -> dimension_size_t {
    // If there are no dimensions, the number of elements is 0.
    if (dimensions_.empty()) {
      return 0;
    }

    // Otherwise, the number of elements is the product of the dimensions.
    dimension_size_t numel = 1;
    for (auto dimension : dimensions_) {
      numel *= dimension;
    }
    return numel;
  }

  // Returns the number of dimensions in the shape.
  [[nodiscard]] auto numdim() const -> dimension_count_t {
    return dimensions_.size();
  }

  // Compare two shapes for equality.
  [[nodiscard]] auto operator==(const Impl &other) const -> bool {
    return dimensions_ == other.dimensions_;
  }

  // Compare two shapes for inequality.
  [[nodiscard]] auto operator!=(const Impl &other) const -> bool {
    return !operator==(other);
  }

  // Returns the size of the given dimension.
  [[nodiscard]] auto at(dimension_count_t index) const -> dimension_size_t {
    return dimensions_.at(index);
  }

  // Returns the size of the given dimension.
  [[nodiscard]] auto operator[](dimension_count_t index) const
      -> dimension_size_t {
    return dimensions_[index];
  }

  // Returns the shape as a string.
  [[nodiscard]] auto to_string() const -> std::string {
    std::stringstream sstream;
    sstream << "Shape(";
    for (dimension_count_t i = 0; i < numdim(); ++i) {
      sstream << at(i);
      if (i < numdim() - 1) {
        sstream << ", ";
      }
    }
    sstream << ")";
    return sstream.str();
  }

  // Returns the strides of the shape.
  [[nodiscard]] auto strides() const -> const std::vector<dimension_size_t> & {
    return strides_;
  }

private:
  // The dimensions of the shape.
  std::vector<dimension_size_t> dimensions_;
  // The strides of the shape.
  std::vector<dimension_size_t> strides_;

  // Update the strides of the shape in-place based on the dimensions.
  //
  // The stride for a given dimension is the number of elements to skip in
  // memory to reach the next element in that dimension, assuming row-major
  // order. The stride can be calculated by taking the product of the sizes
  // of all dimensions from the given dimension to the last dimension.
  // The last dimension has a stride of 1, as it is contiguous in memory.
  void update_strides() {
    dimension_size_t dimension_product = 1;
    for (dimension_count_t i = numdim(); i-- > 0;) {
      strides_[i] = dimension_product;
      dimension_product *= dimensions_[i];
    }
  }
};

// Rule of 5.
// PIMPL requires a destructor.
Shape::~Shape() = default;
Shape::Shape(const Shape &other)
    : impl_(std::make_unique<Impl>(*other.impl_)) {}
auto Shape::operator=(const Shape &other) -> Shape & {
  if (this != &other) {
    impl_ = std::make_unique<Impl>(*other.impl_);
  }
  return *this;
}
Shape::Shape(Shape &&other) noexcept = default;
auto Shape::operator=(Shape &&other) noexcept -> Shape & = default;

// Create a shape from an initializer list of dimensions.
Shape::Shape(std::initializer_list<dimension_size_t> dimensions)
    : impl_(std::make_unique<Impl>(dimensions)) {}

// Create a shape from a vector of dimensions.
Shape::Shape(std::vector<dimension_size_t> dimensions)
    : impl_(std::make_unique<Impl>(std::move(dimensions))) {}

// Returns the total number of elements in the tensor.
auto Shape::numel() const -> dimension_size_t { return impl_->numel(); }

// Returns the number of dimensions in the shape.
auto Shape::numdim() const -> dimension_count_t { return impl_->numdim(); }

// Compare two shapes for equality.
auto Shape::operator==(const Shape &other) const -> bool {
  return impl_->operator==(*other.impl_);
}

// Compare two shapes for inequality.
auto Shape::operator!=(const Shape &other) const -> bool {
  return impl_->operator!=(*other.impl_);
}

// Returns the size of the given dimension.
auto Shape::at(dimension_count_t index) const -> dimension_size_t {
  return impl_->at(index);
}

// Returns the size of the given dimension.
auto Shape::operator[](dimension_count_t index) const -> dimension_size_t {
  return impl_->operator[](index);
}

// Returns the shape as a string.
auto Shape::to_string() const -> std::string { return impl_->to_string(); }

// Returns the strides of the shape.
auto Shape::strides() const -> const std::vector<dimension_size_t> & {
  return impl_->strides();
}

// Output the shape as a string.
auto operator<<(std::ostream &ostream, const Shape &shape) -> std::ostream & {
  return ostream << shape.to_string();
}
