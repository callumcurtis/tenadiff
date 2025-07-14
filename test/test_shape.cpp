#include <catch2/catch_all.hpp>

#include "shape.hpp"

TEST_CASE("shape with zero dimensions") {
  Shape shape(std::vector<dimension_size_t>{});
  REQUIRE(shape.numel() == 0);
  REQUIRE(shape.numdim() == 0);
}

TEST_CASE("shape with empty dimension") {
  Shape shape(std::vector<dimension_size_t>{0});
  REQUIRE(shape.numel() == 0);
  REQUIRE(shape.numdim() == 1);
}

TEST_CASE("shape with multiple dimensions and one empty dimension") {
  Shape shape(std::vector<dimension_size_t>{10, 0, 17});
  REQUIRE(shape.numel() == 0);
  REQUIRE(shape.numdim() == 3);
}

TEST_CASE("shape with one dimension") {
  Shape shape(std::vector<dimension_size_t>{10});
  REQUIRE(shape.numel() == 10);
  REQUIRE(shape.numdim() == 1);
}

TEST_CASE("shape with two dimensions") {
  Shape shape(std::vector<dimension_size_t>{10, 17});
  REQUIRE(shape.numel() == 170);
  REQUIRE(shape.numdim() == 2);
}

TEST_CASE("shape with three dimensions") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  REQUIRE(shape.numel() == 10 * 17 * 23);
  REQUIRE(shape.numdim() == 3);
}

TEST_CASE("shape from initializer list") {
  Shape shape{10, 17, 23};
  REQUIRE(shape.numel() == 10 * 17 * 23);
  REQUIRE(shape.numdim() == 3);
}

TEST_CASE("shape copy construction") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  Shape copy(shape);
  REQUIRE(shape.numel() == copy.numel());
  REQUIRE(shape.numdim() == copy.numdim());
}

TEST_CASE("shape copy assignment") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  Shape copy(std::vector<dimension_size_t>{3});
  copy = shape;
  REQUIRE(shape.numel() == copy.numel());
  REQUIRE(shape.numdim() == copy.numdim());
}

TEST_CASE("shape copy assignment to self") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  Shape copy(std::vector<dimension_size_t>{3});
  copy = shape;
  REQUIRE(shape.numel() == copy.numel());
  REQUIRE(shape.numdim() == copy.numdim());
}

TEST_CASE("shape move assignment") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  Shape copy(std::vector<dimension_size_t>{3});
  copy = std::move(shape);
  REQUIRE(copy.numel() == 10 * 17 * 23);
  REQUIRE(copy.numdim() == 3);
}

TEST_CASE("shape equality when equal") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  Shape other(std::vector<dimension_size_t>{10, 17, 23});
  REQUIRE(shape == other);
}

TEST_CASE("shape equality when not equal") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  Shape other(std::vector<dimension_size_t>{10, 17, 24});
  REQUIRE(!(shape == other));
}

TEST_CASE("shape inequality when not equal") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  Shape other(std::vector<dimension_size_t>{10, 17, 24});
  REQUIRE(shape != other);
}

TEST_CASE("shape inequality when equal") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  Shape other(std::vector<dimension_size_t>{10, 17, 23});
  REQUIRE(!(shape != other));
}

TEST_CASE("shape with too many dimensions") {
  REQUIRE_THROWS_AS(Shape(std::vector<dimension_size_t>(300)),
                    std::invalid_argument);
}

TEST_CASE("indexing a shape ") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  REQUIRE(shape[0] == 10);
  REQUIRE(shape[1] == 17);
  REQUIRE(shape[2] == 23);
  REQUIRE(shape.at(0) == 10);
  REQUIRE(shape.at(1) == 17);
  REQUIRE(shape.at(2) == 23);
}

TEST_CASE("creating a string from a shape") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  REQUIRE(shape.to_string() == "Shape(10, 17, 23)");
}

TEST_CASE("sending a shape to an ostream") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  std::ostringstream oss;
  oss << shape;
  REQUIRE(oss.str() == "Shape(10, 17, 23)");
}

TEST_CASE("shape strides") {
  Shape shape(std::vector<dimension_size_t>{10, 17, 23});
  REQUIRE(shape.strides() == std::vector<dimension_size_t>{17 * 23, 23, 1});
}
