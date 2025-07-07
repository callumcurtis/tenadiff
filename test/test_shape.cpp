#include <catch2/catch_all.hpp>

#include "shape.hpp"

TEST_CASE("shape with zero dimensions") {
  std::vector<DimensionSize> dimensions = {};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 0);
  REQUIRE(shape.numdim() == 0);
}

TEST_CASE("shape with empty dimension") {
  std::vector<DimensionSize> dimensions = {0};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 0);
  REQUIRE(shape.numdim() == 1);
}

TEST_CASE("shape with multiple dimensions and one empty dimension") {
  std::vector<DimensionSize> dimensions = {10, 0, 17};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 0);
  REQUIRE(shape.numdim() == 3);
}

TEST_CASE("shape with one dimension") {
  std::vector<DimensionSize> dimensions = {10};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 10);
  REQUIRE(shape.numdim() == 1);
}

TEST_CASE("shape with two dimensions") {
  std::vector<DimensionSize> dimensions = {10, 17};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 170);
  REQUIRE(shape.numdim() == 2);
}

TEST_CASE("shape with three dimensions") {
  std::vector<DimensionSize> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  REQUIRE(shape.numel() == 10 * 17 * 23);
  REQUIRE(shape.numdim() == 3);
}

TEST_CASE("shape copy construction") {
  std::vector<DimensionSize> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape copy(shape);
  REQUIRE(shape.numel() == copy.numel());
  REQUIRE(shape.numdim() == copy.numdim());
}

TEST_CASE("shape copy assignment") {
  std::vector<DimensionSize> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape copy(dimensions);
  copy = shape;
  REQUIRE(shape.numel() == copy.numel());
  REQUIRE(shape.numdim() == copy.numdim());
}

TEST_CASE("shape copy assignment to self") {
  std::vector<DimensionSize> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape copy(dimensions);
  copy = shape;
  REQUIRE(shape.numel() == copy.numel());
  REQUIRE(shape.numdim() == copy.numdim());
}

TEST_CASE("shape equality when equal") {
  std::vector<DimensionSize> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape other(dimensions);
  REQUIRE(shape == other);
}

TEST_CASE("shape equality when not equal") {
  std::vector<DimensionSize> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  std::vector<DimensionSize> other_dimensions = {10, 17, 24};
  Shape other(other_dimensions);
  REQUIRE(!(shape == other));
}

TEST_CASE("shape inequality when not equal") {
  std::vector<DimensionSize> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  std::vector<DimensionSize> other_dimensions = {10, 17, 24};
  Shape other(other_dimensions);
  REQUIRE(shape != other);
}

TEST_CASE("shape inequality when equal") {
  std::vector<DimensionSize> dimensions = {10, 17, 23};
  Shape shape(dimensions);
  Shape other(dimensions);
  REQUIRE(!(shape != other));
}

TEST_CASE("shape with too many dimensions") {
  std::vector<DimensionSize> dimensions(300);
  REQUIRE_THROWS_AS(Shape(dimensions), std::invalid_argument);
}

TEST_CASE("indexing a shape ") {
  Shape shape(std::vector<DimensionSize>{10, 17, 23});
  REQUIRE(shape[0] == 10);
  REQUIRE(shape[1] == 17);
  REQUIRE(shape[2] == 23);
  REQUIRE(shape.at(0) == 10);
  REQUIRE(shape.at(1) == 17);
  REQUIRE(shape.at(2) == 23);
}
