#include "shape.hpp"
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

class Shape::Impl {
public:
  // No default constructor.
  Impl() = delete;

  // Move the dimensions into the member.
  explicit Impl(const std::span<const DimensionSize> &dimensions)
      : dimensions_(dimensions.begin(), dimensions.end()) {
    if (dimensions.size() > std::numeric_limits<DimensionCount>::max()) {
      throw std::invalid_argument(
          "The number of dimensions in the shape is too large.");
    }
  }

  // Default destructor.
  ~Impl() = default;

  // Copy operations are allowed.
  Impl(const Impl &) = default;
  auto operator=(const Impl &) -> Impl & = default;

  // Move operations are allowed.
  Impl(Impl &&) = default;
  auto operator=(Impl &&) -> Impl & = default;

  // Returns the total number of elements in the tensor.
  [[nodiscard]] auto numel() const -> DimensionSize {
    // If there are no dimensions, the number of elements is 0.
    if (dimensions_.empty()) {
      return 0;
    }

    // Otherwise, the number of elements is the product of the dimensions.
    DimensionSize numel = 1;
    for (auto dimension : dimensions_) {
      numel *= dimension;
    }
    return numel;
  }

  // Returns the number of dimensions in the shape.
  [[nodiscard]] auto numdim() const -> DimensionCount {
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
  [[nodiscard]] auto at(DimensionCount index) const -> DimensionSize {
    return dimensions_.at(index);
  }

  // Returns the size of the given dimension.
  [[nodiscard]] auto operator[](DimensionCount index) const -> DimensionSize {
    return dimensions_[index];
  }

private:
  // The dimensions of the shape.
  std::vector<DimensionSize> dimensions_;
};

// Destroys the implementation.
Shape::~Shape() = default;

// Construction requires a span of dimensions.
Shape::Shape(const std::span<const DimensionSize> &dimensions)
    : impl_(std::make_unique<Impl>(dimensions)) {}

// Copy construction is allowed.
Shape::Shape(const Shape &other)
    : impl_(std::make_unique<Impl>(*other.impl_)) {}

// Copy assignment is allowed.
auto Shape::operator=(const Shape &other) -> Shape & {
  if (this != &other) {
    impl_ = std::make_unique<Impl>(*other.impl_);
  }
  return *this;
}

// Returns the total number of elements in the tensor.
auto Shape::numel() const -> DimensionSize { return impl_->numel(); }

// Returns the number of dimensions in the shape.
auto Shape::numdim() const -> DimensionCount { return impl_->numdim(); }

// Compare two shapes for equality.
auto Shape::operator==(const Shape &other) const -> bool {
  return impl_->operator==(*other.impl_);
}

// Compare two shapes for inequality.
auto Shape::operator!=(const Shape &other) const -> bool {
  return impl_->operator!=(*other.impl_);
}

// Returns the size of the given dimension.
auto Shape::at(DimensionCount index) const -> DimensionSize {
  return impl_->at(index);
}

// Returns the size of the given dimension.
auto Shape::operator[](DimensionCount index) const -> DimensionSize {
  return impl_->operator[](index);
}
