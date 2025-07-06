#include <catch2/catch_all.hpp>

#include "shape.hpp"

TEST_CASE("shape with zero dimensions") {
  std::vector<Dimension> dimensions = {};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 0);
}

TEST_CASE("shape with one dimension") {
  std::vector<Dimension> dimensions = {10};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 10);
}

TEST_CASE("shape with two dimensions") {
  std::vector<Dimension> dimensions = {10, 17};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 170);
}

TEST_CASE("shape with three dimensions") {
  std::vector<Dimension> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 10 * 17 * 23);
}

TEST_CASE("shape copy construction") {
  std::vector<Dimension> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape copy(shape);
  REQUIRE(shape.numel() == copy.numel());
}

TEST_CASE("shape copy assignment") {
  std::vector<Dimension> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape copy(dimensions);
  copy = shape;
  REQUIRE(shape.numel() == copy.numel());
}

TEST_CASE("shape copy assignment to self") {
  std::vector<Dimension> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape copy(dimensions);
  copy = shape;
  REQUIRE(shape.numel() == copy.numel());
}

TEST_CASE("shape equality when equal") {
  std::vector<Dimension> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape other(dimensions);
  REQUIRE(shape == other);
}

TEST_CASE("shape equality when not equal") {
  std::vector<Dimension> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  std::vector<Dimension> other_dimensions = {10, 17, 24};
  Shape other(other_dimensions);
  REQUIRE(!(shape == other));
}

TEST_CASE("shape inequality when not equal") {
  std::vector<Dimension> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  std::vector<Dimension> other_dimensions = {10, 17, 24};
  Shape other(other_dimensions);
  REQUIRE(shape != other);
}

TEST_CASE("shape inequality when equal") {
  std::vector<Dimension> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape other(dimensions);
  REQUIRE(!(shape != other));
}
