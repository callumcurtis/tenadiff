#include "shape.hpp"
#include <memory>
#include <vector>

class Shape::Impl {
public:
  // No default constructor.
  Impl() = delete;

  // Move the dimensions into the member.
  explicit Impl(const std::vector<Dimension> &dimensions)
      : dimensions_(dimensions) {}

  // Default destructor.
  ~Impl() = default;

  // Copy operations are allowed.
  Impl(const Impl &) = default;
  auto operator=(const Impl &) -> Impl & = default;

  // Move operations are allowed.
  Impl(Impl &&) = default;
  auto operator=(Impl &&) -> Impl & = default;

  // Returns the total number of elements in the tensor.
  [[nodiscard]] auto numel() const -> Dimension {
    // If there are no dimensions, the number of elements is 0.
    if (dimensions_.empty()) {
      return 0;
    }

    // Otherwise, the number of elements is the product of the dimensions.
    Dimension numel = 1;
    for (auto dimension : dimensions_) {
      numel *= dimension;
    }
    return numel;
  }

  // Compare two shapes for equality.
  [[nodiscard]] auto operator==(const Impl &other) const -> bool {
    return dimensions_ == other.dimensions_;
  }

  // Compare two shapes for inequality.
  [[nodiscard]] auto operator!=(const Impl &other) const -> bool {
    return !operator==(other);
  }

private:
  // The dimensions of the shape.
  std::vector<Dimension> dimensions_;
};

// Destroys the implementation.
Shape::~Shape() = default;

// Construction requires a vector of dimensions.
Shape::Shape(const std::vector<Dimension> &dimensions)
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
auto Shape::numel() const -> Dimension { return impl_->numel(); }

// Compare two shapes for equality.
auto Shape::operator==(const Shape &other) const -> bool {
  return impl_->operator==(*other.impl_);
}

// Compare two shapes for inequality.
auto Shape::operator!=(const Shape &other) const -> bool {
  return impl_->operator!=(*other.impl_);
}
