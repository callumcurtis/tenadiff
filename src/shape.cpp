#include "shape.hpp"

#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

class Shape::Impl {
public:
  // No default constructor.
  Impl() = delete;

  // Move the dimensions into the member.
  explicit Impl(std::vector<dimension_size_t> &&dimensions)
      : dimensions_(std::move(dimensions)) {
    if (dimensions_.size() > std::numeric_limits<dimension_count_t>::max()) {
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

private:
  // The dimensions of the shape.
  std::vector<dimension_size_t> dimensions_;
};

// Destroys the implementation.
Shape::~Shape() = default;

// Construction requires a vector of dimensions.
Shape::Shape(std::vector<dimension_size_t> &&dimensions)
    : impl_(std::make_unique<Impl>(std::move(dimensions))) {}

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

// Move construction is allowed.
Shape::Shape(Shape &&other) noexcept = default;

// Move assignment is allowed.
auto Shape::operator=(Shape &&other) noexcept -> Shape & = default;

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
