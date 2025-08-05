#include <catch2/catch_all.hpp>

#include <memory>

#include "compute_graph.hpp"

TEST_CASE("ComputeGraphData<double> basic functionality") {

  SECTION("create with null data throws") {
    REQUIRE_THROWS_AS(ComputeGraphData<double>::create(nullptr, []() {}),
                      std::invalid_argument);
  }

  SECTION("Default state") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});

    REQUIRE(data->is_leaf());
    REQUIRE(data->is_root());
    REQUIRE(data->usages().empty());
    REQUIRE(!data->creator());
    REQUIRE(!data->requires_backward());
    REQUIRE(data->data() == data_owner);
  }

  SECTION("set_requires_backward on leaf") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});

    data->set_requires_backward(true);
    REQUIRE(data->requires_backward());

    data->set_requires_backward(false);
    REQUIRE(!data->requires_backward());
  }

  SECTION("set_requires_backward on non-leaf throws") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});
    auto operation = ComputeGraphOperation<double>::create({}, {data});

    REQUIRE_THROWS_AS(data->set_requires_backward(true), std::logic_error);
  }

  SECTION("requires_backward on non-leaf throws") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});
    auto operation = ComputeGraphOperation<double>::create({}, {data});

    REQUIRE_THROWS_AS(data->requires_backward(), std::logic_error);
  }

  SECTION("passing result to operation sets creator") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});
    auto operation = ComputeGraphOperation<double>::create({}, {data});

    REQUIRE(!data->is_leaf());
    REQUIRE(data->creator() == operation);
  }

  SECTION("passing result to operation twice throws") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});
    auto operation1 = ComputeGraphOperation<double>::create({}, {data});
    auto operation2 = ComputeGraphOperation<double>::create({}, {});

    REQUIRE_THROWS_AS(data->result_of(operation2), std::logic_error);
  }

  SECTION("passing result to operation after set_requires_backward throws") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});
    data->set_requires_backward(true);

    REQUIRE_THROWS_AS(ComputeGraphOperation<double>::create({}, {data}),
                      std::logic_error);
  }

  SECTION("passing operand to operation adds usage") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});
    auto operation =
        ComputeGraphOperation<double>::create({{data, []() {}}}, {});

    REQUIRE(data->usages().size() == 1);
    REQUIRE(data->usages()[0] == operation);
    REQUIRE(!data->is_root());
  }
}

class Lifetime {
public:
  // Static member declarations.
  static int creation_count;
  static int destruction_count;

  // Constructors and assignment operators.
  Lifetime();
  Lifetime(const Lifetime &other);
  Lifetime(Lifetime &&other) noexcept;
  Lifetime &operator=(const Lifetime &other) = default;
  Lifetime &operator=(Lifetime &&other) noexcept = default;

  // Destructor declaration.
  ~Lifetime();

  // Static helper function declaration.
  static void reset_counts();

  void set_data_node(std::shared_ptr<ComputeGraphData<Lifetime>> data_node);

private:
  std::shared_ptr<ComputeGraphData<Lifetime>> data_node_;
};

//
// Static member variable definitions.
// Memory is allocated for the static members here.
//
int Lifetime::creation_count = 0;
int Lifetime::destruction_count = 0;

//
// Member function definitions.
//
Lifetime::Lifetime() { creation_count++; }

Lifetime::Lifetime(const Lifetime &other) { creation_count++; }

Lifetime::Lifetime(Lifetime &&other) noexcept { creation_count++; }

Lifetime::~Lifetime() { destruction_count++; }

void Lifetime::reset_counts() {
  creation_count = 0;
  destruction_count = 0;
}

void Lifetime::set_data_node(
    std::shared_ptr<ComputeGraphData<Lifetime>> data_node) {
  data_node_ = data_node;
}

class LifetimeFixture {
public:
  LifetimeFixture() { Lifetime::reset_counts(); }

  ~LifetimeFixture() {
    REQUIRE(Lifetime::creation_count == Lifetime::destruction_count);
  }
};

TEST_CASE("lifetimes") {

  SECTION("single data") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto data_owner = std::make_shared<Lifetime>();
      auto data = ComputeGraphData<Lifetime>::create(data_owner, []() {});
      data_owner->set_data_node(data);

      REQUIRE(Lifetime::creation_count == 1);
      REQUIRE(Lifetime::destruction_count == 0);
    }

    REQUIRE(Lifetime::creation_count == 1);
    REQUIRE(Lifetime::destruction_count == 1);
  }

  SECTION("two data, keeping reference to input") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto input_owner = std::make_shared<Lifetime>();
      auto input = ComputeGraphData<Lifetime>::create(input_owner, []() {});
      input_owner->set_data_node(input);

      {
        auto output_owner = std::make_shared<Lifetime>();
        auto output = ComputeGraphData<Lifetime>::create(output_owner, []() {});
        output_owner->set_data_node(output);

        auto operation = ComputeGraphOperation<Lifetime>::create(
            {{input, []() {}}}, {output});

        REQUIRE(Lifetime::creation_count == 2);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 2);
      // Should not destroy output because it is derived from the input
      REQUIRE(Lifetime::destruction_count == 0);
    }

    REQUIRE(Lifetime::creation_count == 2);
    REQUIRE(Lifetime::destruction_count == 2);
  }

  SECTION("two data, keeping reference to output") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto output_owner = std::make_shared<Lifetime>();
      auto output = ComputeGraphData<Lifetime>::create(output_owner, []() {});
      output_owner->set_data_node(output);

      {
        auto input_owner = std::make_shared<Lifetime>();
        auto input = ComputeGraphData<Lifetime>::create(input_owner, []() {});
        input_owner->set_data_node(input);

        auto operation = ComputeGraphOperation<Lifetime>::create(
            {{input, []() {}}}, {output});

        REQUIRE(Lifetime::creation_count == 2);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 2);
      // The input should be destroyed because it has fallen out of scope
      // and it is not derived from the output
      REQUIRE(Lifetime::destruction_count == 1);
    }

    REQUIRE(Lifetime::creation_count == 2);
    REQUIRE(Lifetime::destruction_count == 2);
  }

  SECTION(
      "four data, two input and two output, keeping reference to one input") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto input1_owner = std::make_shared<Lifetime>();
      auto input1 = ComputeGraphData<Lifetime>::create(input1_owner, []() {});
      input1_owner->set_data_node(input1);

      {
        auto input2_owner = std::make_shared<Lifetime>();
        auto input2 = ComputeGraphData<Lifetime>::create(input2_owner, []() {});
        input2_owner->set_data_node(input2);

        auto output1_owner = std::make_shared<Lifetime>();
        auto output1 =
            ComputeGraphData<Lifetime>::create(output1_owner, []() {});
        output1_owner->set_data_node(output1);

        auto output2_owner = std::make_shared<Lifetime>();
        auto output2 =
            ComputeGraphData<Lifetime>::create(output2_owner, []() {});
        output2_owner->set_data_node(output2);

        auto operation = ComputeGraphOperation<Lifetime>::create(
            {{input1, []() {}}, {input2, []() {}}}, {output1, output2});

        REQUIRE(Lifetime::creation_count == 4);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 4);
      // The second input is destroyed because it has fallen out of scope
      // and is not derived from an object that is in scope
      REQUIRE(Lifetime::destruction_count == 1);
    }

    REQUIRE(Lifetime::creation_count == 4);
    REQUIRE(Lifetime::destruction_count == 4);
  }

  SECTION(
      "four data, two input and two output, keeping reference to one output") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto output1_owner = std::make_shared<Lifetime>();
      auto output1 = ComputeGraphData<Lifetime>::create(output1_owner, []() {});
      output1_owner->set_data_node(output1);

      {
        auto input1_owner = std::make_shared<Lifetime>();
        auto input1 = ComputeGraphData<Lifetime>::create(input1_owner, []() {});
        input1_owner->set_data_node(input1);

        auto input2_owner = std::make_shared<Lifetime>();
        auto input2 = ComputeGraphData<Lifetime>::create(input2_owner, []() {});
        input2_owner->set_data_node(input2);

        auto output2_owner = std::make_shared<Lifetime>();
        auto output2 =
            ComputeGraphData<Lifetime>::create(output2_owner, []() {});
        output2_owner->set_data_node(output2);

        auto operation = ComputeGraphOperation<Lifetime>::create(
            {{input1, []() {}}, {input2, []() {}}}, {output1, output2});

        REQUIRE(Lifetime::creation_count == 4);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 4);
      // All objects are destroyed except for output1
      REQUIRE(Lifetime::destruction_count == 3);
    }

    REQUIRE(Lifetime::creation_count == 4);
    REQUIRE(Lifetime::destruction_count == 4);
  }

  SECTION(
      "four data, two input and two output, keeping reference to both inputs") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto input1_owner = std::make_shared<Lifetime>();
      auto input1 = ComputeGraphData<Lifetime>::create(input1_owner, []() {});
      input1_owner->set_data_node(input1);

      auto input2_owner = std::make_shared<Lifetime>();
      auto input2 = ComputeGraphData<Lifetime>::create(input2_owner, []() {});
      input2_owner->set_data_node(input2);

      {
        auto output1_owner = std::make_shared<Lifetime>();
        auto output1 =
            ComputeGraphData<Lifetime>::create(output1_owner, []() {});
        output1_owner->set_data_node(output1);

        auto output2_owner = std::make_shared<Lifetime>();
        auto output2 =
            ComputeGraphData<Lifetime>::create(output2_owner, []() {});
        output2_owner->set_data_node(output2);

        auto operation = ComputeGraphOperation<Lifetime>::create(
            {{input1, []() {}}, {input2, []() {}}}, {output1, output2});

        REQUIRE(Lifetime::creation_count == 4);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 4);
      // No objects should be destroyed
      REQUIRE(Lifetime::destruction_count == 0);
    }

    REQUIRE(Lifetime::creation_count == 4);
    REQUIRE(Lifetime::destruction_count == 4);
  }

  SECTION("four data, two input and two output, different operations, keeping "
          "reference to one input") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto input1_owner = std::make_shared<Lifetime>();
      auto input1 = ComputeGraphData<Lifetime>::create(input1_owner, []() {});
      input1_owner->set_data_node(input1);

      {
        auto output1_owner = std::make_shared<Lifetime>();
        auto output1 =
            ComputeGraphData<Lifetime>::create(output1_owner, []() {});
        output1_owner->set_data_node(output1);

        auto operation1 = ComputeGraphOperation<Lifetime>::create(
            {{input1, []() {}}}, {output1});

        auto input2_owner = std::make_shared<Lifetime>();
        auto input2 = ComputeGraphData<Lifetime>::create(input2_owner, []() {});
        input2_owner->set_data_node(input2);

        auto output2_owner = std::make_shared<Lifetime>();
        auto output2 =
            ComputeGraphData<Lifetime>::create(output2_owner, []() {});
        output2_owner->set_data_node(output2);

        auto operation2 = ComputeGraphOperation<Lifetime>::create(
            {{input2, []() {}}}, {output2});

        REQUIRE(Lifetime::creation_count == 4);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 4);
      // Input2 and output2 should be destroyed
      REQUIRE(Lifetime::destruction_count == 2);
    }

    REQUIRE(Lifetime::creation_count == 4);
    REQUIRE(Lifetime::destruction_count == 4);
  }

  SECTION("five data, two input, one intermediate, two output, keeping "
          "reference to intermediate") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto intermediate_owner = std::make_shared<Lifetime>();
      auto intermediate =
          ComputeGraphData<Lifetime>::create(intermediate_owner, []() {});
      intermediate_owner->set_data_node(intermediate);

      {
        auto input1_owner = std::make_shared<Lifetime>();
        auto input1 = ComputeGraphData<Lifetime>::create(input1_owner, []() {});
        input1_owner->set_data_node(input1);

        auto input2_owner = std::make_shared<Lifetime>();
        auto input2 = ComputeGraphData<Lifetime>::create(input2_owner, []() {});
        input2_owner->set_data_node(input2);

        auto output1_owner = std::make_shared<Lifetime>();
        auto output1 =
            ComputeGraphData<Lifetime>::create(output1_owner, []() {});
        output1_owner->set_data_node(output1);

        auto output2_owner = std::make_shared<Lifetime>();
        auto output2 =
            ComputeGraphData<Lifetime>::create(output2_owner, []() {});
        output2_owner->set_data_node(output2);

        auto operation1 = ComputeGraphOperation<Lifetime>::create(
            {{input1, []() {}}, {input2, []() {}}}, {intermediate});
        auto operation2 = ComputeGraphOperation<Lifetime>::create(
            {{intermediate, []() {}}}, {output1, output2});

        REQUIRE(Lifetime::creation_count == 5);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 5);
      // The inputs should be destroyed
      REQUIRE(Lifetime::destruction_count == 2);
    }

    REQUIRE(Lifetime::creation_count == 5);
    REQUIRE(Lifetime::destruction_count == 5);
  }

  SECTION("five data, two input, one intermediate, two output, keeping "
          "reference to one input") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto input1_owner = std::make_shared<Lifetime>();
      auto input1 = ComputeGraphData<Lifetime>::create(input1_owner, []() {});
      input1_owner->set_data_node(input1);

      {
        auto input2_owner = std::make_shared<Lifetime>();
        auto input2 = ComputeGraphData<Lifetime>::create(input2_owner, []() {});
        input2_owner->set_data_node(input2);

        auto intermediate_owner = std::make_shared<Lifetime>();
        auto intermediate =
            ComputeGraphData<Lifetime>::create(intermediate_owner, []() {});
        intermediate_owner->set_data_node(intermediate);

        auto output1_owner = std::make_shared<Lifetime>();
        auto output1 =
            ComputeGraphData<Lifetime>::create(output1_owner, []() {});
        output1_owner->set_data_node(output1);

        auto output2_owner = std::make_shared<Lifetime>();
        auto output2 =
            ComputeGraphData<Lifetime>::create(output2_owner, []() {});
        output2_owner->set_data_node(output2);

        auto operation1 = ComputeGraphOperation<Lifetime>::create(
            {{input1, []() {}}, {input2, []() {}}}, {intermediate});
        auto operation2 = ComputeGraphOperation<Lifetime>::create(
            {{intermediate, []() {}}}, {output1, output2});

        REQUIRE(Lifetime::creation_count == 5);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 5);
      // Input2 should be destroyed
      REQUIRE(Lifetime::destruction_count == 1);
    }

    REQUIRE(Lifetime::creation_count == 5);
    REQUIRE(Lifetime::destruction_count == 5);
  }

  SECTION("five data, two input, one intermediate, two output, keeping "
          "reference to one output") {
    auto tracked_type_fixture = LifetimeFixture();

    {
      auto output2_owner = std::make_shared<Lifetime>();
      auto output2 = ComputeGraphData<Lifetime>::create(output2_owner, []() {});
      output2_owner->set_data_node(output2);

      {
        auto input1_owner = std::make_shared<Lifetime>();
        auto input1 = ComputeGraphData<Lifetime>::create(input1_owner, []() {});
        input1_owner->set_data_node(input1);

        auto input2_owner = std::make_shared<Lifetime>();
        auto input2 = ComputeGraphData<Lifetime>::create(input2_owner, []() {});
        input2_owner->set_data_node(input2);

        auto intermediate_owner = std::make_shared<Lifetime>();
        auto intermediate =
            ComputeGraphData<Lifetime>::create(intermediate_owner, []() {});
        intermediate_owner->set_data_node(intermediate);

        auto output1_owner = std::make_shared<Lifetime>();
        auto output1 =
            ComputeGraphData<Lifetime>::create(output1_owner, []() {});
        output1_owner->set_data_node(output1);

        auto operation1 = ComputeGraphOperation<Lifetime>::create(
            {{input1, []() {}}, {input2, []() {}}}, {intermediate});
        auto operation2 = ComputeGraphOperation<Lifetime>::create(
            {{intermediate, []() {}}}, {output1, output2});

        REQUIRE(Lifetime::creation_count == 5);
        REQUIRE(Lifetime::destruction_count == 0);
      }

      REQUIRE(Lifetime::creation_count == 5);
      // Everything except for output2 should be destroyed
      REQUIRE(Lifetime::destruction_count == 4);
    }

    REQUIRE(Lifetime::creation_count == 5);
    REQUIRE(Lifetime::destruction_count == 5);
  }
}

TEST_CASE("ComputeGraphOperation<double> basic functionality") {
  SECTION("Constructor with operands and results") {
    auto operand1_owner = std::make_shared<double>(0.0);
    auto operand1 = ComputeGraphData<double>::create(operand1_owner, []() {});
    auto operand2_owner = std::make_shared<double>(0.0);
    auto operand2 = ComputeGraphData<double>::create(operand2_owner, []() {});
    auto result1_owner = std::make_shared<double>(0.0);
    auto result1 = ComputeGraphData<double>::create(result1_owner, []() {});
    auto result2_owner = std::make_shared<double>(0.0);
    auto result2 = ComputeGraphData<double>::create(result2_owner, []() {});

    bool handler1_called = false;
    bool handler2_called = false;

    auto operation = ComputeGraphOperation<double>::create(
        {{operand1, [&handler1_called]() { handler1_called = true; }},
         {operand2, [&handler2_called]() { handler2_called = true; }}},
        {result1, result2});

    auto operands = operation->operands();
    REQUIRE(operands.size() == 2);
    REQUIRE(std::find(operands.begin(), operands.end(), operand1) !=
            operands.end());
    REQUIRE(std::find(operands.begin(), operands.end(), operand2) !=
            operands.end());

    auto results = operation->results();
    REQUIRE(results.size() == 2);
    REQUIRE(std::find(results.begin(), results.end(), result1) !=
            results.end());
    REQUIRE(std::find(results.begin(), results.end(), result2) !=
            results.end());

    // Test that operands are linked to operation
    REQUIRE(operand1->usages().size() == 1);
    REQUIRE(operand1->usages()[0] == operation);
    REQUIRE(operand2->usages().size() == 1);
    REQUIRE(operand2->usages()[0] == operation);

    // Test that results are linked to operation
    REQUIRE(result1->creator() == operation);
    REQUIRE(result2->creator() == operation);

    // Test backward handlers
    operation->invoke_backward_into(operand1);
    REQUIRE(handler1_called);
    REQUIRE(!handler2_called);

    operation->invoke_backward_into(operand2);
    REQUIRE(handler2_called);

    // Test the owners
    REQUIRE(operand1->data() == operand1_owner);
    REQUIRE(operand2->data() == operand2_owner);
    REQUIRE(result1->data() == result1_owner);
    REQUIRE(result2->data() == result2_owner);
  }

  SECTION("Empty operation") {
    auto operation = ComputeGraphOperation<double>::create({}, {});

    REQUIRE(operation->operands().empty());
    REQUIRE(operation->results().empty());
  }
}

TEST_CASE("ComputeGraph basic functionality") {
  SECTION("Constructor with valid root") {
    auto root_owner = std::make_shared<double>(0.0);
    auto root = ComputeGraphData<double>::create(root_owner, []() {});
    auto graph = ComputeGraph<double>(root, []() {});

    REQUIRE(graph.root() == root);
    REQUIRE(graph.leaves().size() == 1);
    REQUIRE(graph.leaves()[0] == root);
  }

  SECTION("Constructor with non-root throws") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});
    auto operation =
        ComputeGraphOperation<double>::create({{data, []() {}}}, {});

    REQUIRE_THROWS_AS(ComputeGraph<double>(data, []() {}), std::logic_error);
  }

  SECTION("Simple linear graph") {
    auto input_owner = std::make_shared<double>(0.0);
    auto input = ComputeGraphData<double>::create(input_owner, []() {});
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(output_owner, []() {});

    auto operation =
        ComputeGraphOperation<double>::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph<double>(output, []() {});

    REQUIRE(graph.root() == output);
    REQUIRE(graph.leaves().size() == 1);
    REQUIRE(graph.leaves()[0] == input);
    REQUIRE(!graph.requires_backward(input));
  }

  SECTION("Graph with backward requirements") {
    auto input_owner = std::make_shared<double>(0.0);
    auto input = ComputeGraphData<double>::create(input_owner, []() {});
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(output_owner, []() {});

    input->set_requires_backward(true);

    auto operation =
        ComputeGraphOperation<double>::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph<double>(output, []() {});

    REQUIRE(graph.requires_backward(input));
    REQUIRE(graph.requires_backward(output));
  }

  SECTION("Backward pass with no requirements throws") {
    auto input_owner = std::make_shared<double>(0.0);
    auto input = ComputeGraphData<double>::create(input_owner, []() {});
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(output_owner, []() {});

    auto operation =
        ComputeGraphOperation<double>::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph<double>(output, []() {});

    REQUIRE_THROWS_AS(graph.backward(), std::logic_error);
  }

  SECTION("Backward pass with requirements") {
    auto zero_input_called = false;
    auto input_owner = std::make_shared<double>(0.0);
    auto input = ComputeGraphData<double>::create(
        input_owner, [&zero_input_called]() { zero_input_called = true; });
    auto zero_output_called = false;
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(
        output_owner, [&zero_output_called]() { zero_output_called = true; });

    input->set_requires_backward(true);

    bool backward_called = false;
    auto operation = ComputeGraphOperation<double>::create(
        {{input, [&backward_called]() { backward_called = true; }}}, {output});

    bool init_root_grad_called = false;
    auto graph = ComputeGraph<double>(
        output, [&init_root_grad_called]() { init_root_grad_called = true; });

    REQUIRE_NOTHROW(graph.backward());
    REQUIRE(init_root_grad_called);
    REQUIRE(backward_called);
    REQUIRE(!zero_input_called);
    REQUIRE(zero_output_called);
  }

  SECTION("Complex graph with multiple operations") {
    auto zero_input1_called = false;
    auto input1_owner = std::make_shared<double>(0.0);
    auto input1 = ComputeGraphData<double>::create(
        input1_owner, [&zero_input1_called]() { zero_input1_called = true; });
    auto zero_input2_called = false;
    auto input2_owner = std::make_shared<double>(0.0);
    auto input2 = ComputeGraphData<double>::create(
        input2_owner, [&zero_input2_called]() { zero_input2_called = true; });
    auto zero_intermediate_called = false;
    auto intermediate_owner = std::make_shared<double>(0.0);
    auto intermediate = ComputeGraphData<double>::create(
        intermediate_owner,
        [&zero_intermediate_called]() { zero_intermediate_called = true; });
    auto zero_output_called = false;
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(
        output_owner, [&zero_output_called]() { zero_output_called = true; });

    input1->set_requires_backward(true);
    input2->set_requires_backward(true);

    bool op1_called = false;
    bool op2_called = false;

    auto operation1 = ComputeGraphOperation<double>::create(
        {{input1, [&op1_called]() { op1_called = true; }},
         {input2, [&op2_called]() { op2_called = true; }}},
        {intermediate});

    auto operation2 = ComputeGraphOperation<double>::create(
        {{intermediate, []() {}}}, {output});

    bool init_root_grad_called = false;
    auto graph = ComputeGraph<double>(
        output, [&init_root_grad_called]() { init_root_grad_called = true; });

    REQUIRE(graph.leaves().size() == 2);
    REQUIRE(graph.requires_backward(input1));
    REQUIRE(graph.requires_backward(input2));
    REQUIRE(graph.requires_backward(intermediate));
    REQUIRE(graph.requires_backward(output));

    REQUIRE_NOTHROW(graph.backward());
    REQUIRE(init_root_grad_called);
    REQUIRE(op1_called);
    REQUIRE(op2_called);
    REQUIRE(!zero_input1_called);
    REQUIRE(!zero_input2_called);
    REQUIRE(zero_intermediate_called);
    REQUIRE(zero_output_called);
  }

  SECTION("Multiple root nodes error") {
    auto root1_owner = std::make_shared<double>(0.0);
    auto root1 = ComputeGraphData<double>::create(root1_owner, []() {});
    auto root2_owner = std::make_shared<double>(0.0);
    auto root2 = ComputeGraphData<double>::create(root2_owner, []() {});
    auto leaf_owner = std::make_shared<double>(0.0);
    auto leaf = ComputeGraphData<double>::create(leaf_owner, []() {});

    leaf->set_requires_backward(true);

    auto operation1 =
        ComputeGraphOperation<double>::create({{leaf, []() {}}}, {root1});

    auto operation2 =
        ComputeGraphOperation<double>::create({{leaf, []() {}}}, {root2});

    REQUIRE_THROWS_AS(ComputeGraph<double>(root1, []() {}), std::logic_error);
  }

  SECTION("Memoization caching") {
    auto input_owner = std::make_shared<double>(0.0);
    auto input = ComputeGraphData<double>::create(input_owner, []() {});
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(output_owner, []() {});

    auto operation =
        ComputeGraphOperation<double>::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph<double>(output, []() {});

    // Call multiple times to test memoization
    auto leaves1 = graph.leaves();
    auto leaves2 = graph.leaves();
    REQUIRE(leaves1 == leaves2);

    auto requires1 = graph.requires_backward(input);
    auto requires2 = graph.requires_backward(input);
    REQUIRE(requires1 == requires2);
  }

  SECTION("Backward pass with skipped nodes") {
    auto zero_input1_called = false;
    auto input1_owner = std::make_shared<double>(0.0);
    auto input1 = ComputeGraphData<double>::create(
        input1_owner, [&zero_input1_called]() { zero_input1_called = true; });
    auto zero_input2_called = false;
    auto input2_owner = std::make_shared<double>(0.0);
    auto input2 = ComputeGraphData<double>::create(
        input2_owner, [&zero_input2_called]() { zero_input2_called = true; });
    auto zero_output_called = false;
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(
        output_owner, [&zero_output_called]() { zero_output_called = true; });

    input1->set_requires_backward(true);
    // input2 does not require backward

    bool op1_called = false;
    bool op2_called = false;

    auto operation = ComputeGraphOperation<double>::create(
        {{input1, [&op1_called]() { op1_called = true; }},
         {input2, [&op2_called]() { op2_called = true; }}},
        {output});

    bool init_root_grad_called = false;
    auto graph = ComputeGraph<double>(
        output, [&init_root_grad_called]() { init_root_grad_called = true; });

    REQUIRE_NOTHROW(graph.backward());
    REQUIRE(init_root_grad_called);

    REQUIRE(op1_called);
    REQUIRE(!op2_called); // Should not be called since input2 doesn't require
                          // backward
    REQUIRE(!zero_input1_called);
    REQUIRE(!zero_input2_called);
    REQUIRE(zero_output_called);
  }
}

TEST_CASE("ComputeGraph null input handling") {
  SECTION("Constructor with null root throws") {
    REQUIRE_THROWS_AS(ComputeGraph<double>(nullptr, []() {}),
                      std::invalid_argument);
  }

  SECTION("requires_backward with null data throws") {
    auto root_owner = std::make_shared<double>(0.0);
    auto root = ComputeGraphData<double>::create(root_owner, []() {});
    auto graph = ComputeGraph<double>(root, []() {});

    REQUIRE_THROWS_AS(graph.requires_backward(nullptr), std::invalid_argument);
  }

  SECTION("Constructor with null init_root_derivative throws") {
    auto root_owner = std::make_shared<double>(0.0);
    auto root = ComputeGraphData<double>::create(root_owner, []() {});
    REQUIRE_THROWS_AS(ComputeGraph<double>(root, nullptr),
                      std::invalid_argument);
  }

  SECTION("Backward pass with root as leaf returns early") {
    auto zero_root_called = false;
    auto root_owner = std::make_shared<double>(0.0);
    auto root = ComputeGraphData<double>::create(
        root_owner, [&zero_root_called]() { zero_root_called = true; });
    root->set_requires_backward(true);
    auto graph = ComputeGraph<double>(root, []() {});

    REQUIRE_NOTHROW(graph.backward());
    REQUIRE(!zero_root_called);
  }
}

TEST_CASE("ComputeGraphOperation<double> null input handling") {
  SECTION("Constructor with null operand throws") {
    auto result_owner = std::make_shared<double>(0.0);
    auto result = ComputeGraphData<double>::create(result_owner, []() {});

    REQUIRE_THROWS_AS(
        ComputeGraphOperation<double>::create({{nullptr, []() {}}}, {result}),
        std::invalid_argument);
  }

  SECTION("Constructor with null result throws") {
    auto operand_owner = std::make_shared<double>(0.0);
    auto operand = ComputeGraphData<double>::create(operand_owner, []() {});

    REQUIRE_THROWS_AS(
        ComputeGraphOperation<double>::create({{operand, []() {}}}, {nullptr}),
        std::invalid_argument);
  }

  SECTION("invoke_backward_into with null operand throws") {
    auto operand_owner = std::make_shared<double>(0.0);
    auto operand = ComputeGraphData<double>::create(operand_owner, []() {});
    auto result_owner = std::make_shared<double>(0.0);
    auto result = ComputeGraphData<double>::create(result_owner, []() {});

    auto operation =
        ComputeGraphOperation<double>::create({{operand, []() {}}}, {result});

    REQUIRE_THROWS_AS(operation->invoke_backward_into(nullptr),
                      std::invalid_argument);
  }
}

TEST_CASE("ComputeGraphData<double> null input handling") {
  SECTION("operand_of with null operation throws") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});

    REQUIRE_THROWS_AS(data->operand_of(nullptr), std::invalid_argument);
  }

  SECTION("result_of with null operation throws") {
    auto data_owner = std::make_shared<double>(0.0);
    auto data = ComputeGraphData<double>::create(data_owner, []() {});

    REQUIRE_THROWS_AS(data->result_of(nullptr), std::invalid_argument);
  }
}

TEST_CASE("ComputeGraph edge cases") {
  SECTION("Complex graph with multiple roots error") {
    auto input1_owner = std::make_shared<double>(0.0);
    auto input1 = ComputeGraphData<double>::create(input1_owner, []() {});
    auto input2_owner = std::make_shared<double>(0.0);
    auto input2 = ComputeGraphData<double>::create(input2_owner, []() {});
    auto intermediate1_owner = std::make_shared<double>(0.0);
    auto intermediate1 =
        ComputeGraphData<double>::create(intermediate1_owner, []() {});
    auto intermediate2_owner = std::make_shared<double>(0.0);
    auto intermediate2 =
        ComputeGraphData<double>::create(intermediate2_owner, []() {});
    auto output1_owner = std::make_shared<double>(0.0);
    auto output1 = ComputeGraphData<double>::create(output1_owner, []() {});
    auto output2_owner = std::make_shared<double>(0.0);
    auto output2 = ComputeGraphData<double>::create(output2_owner, []() {});

    input1->set_requires_backward(true);
    input2->set_requires_backward(true);

    auto operation1 = ComputeGraphOperation<double>::create({{input1, []() {}}},
                                                            {intermediate1});

    auto operation2 = ComputeGraphOperation<double>::create(
        {{intermediate1, []() {}}}, {output1});

    auto operation3 = ComputeGraphOperation<double>::create({{input2, []() {}}},
                                                            {intermediate2});

    auto operation4 = ComputeGraphOperation<double>::create(
        {{intermediate1, []() {}}, {intermediate2, []() {}}}, {output2});

    REQUIRE_THROWS_AS(ComputeGraph<double>(output1, []() {}), std::logic_error);
  }

  SECTION("Graph with in-degree tracking in backward pass") {
    auto zero_input1_called = false;
    auto input1_owner = std::make_shared<double>(0.0);
    auto input1 = ComputeGraphData<double>::create(
        input1_owner, [&zero_input1_called]() { zero_input1_called = true; });
    auto zero_input2_called = false;
    auto input2_owner = std::make_shared<double>(0.0);
    auto input2 = ComputeGraphData<double>::create(
        input2_owner, [&zero_input2_called]() { zero_input2_called = true; });
    auto zero_intermediate_called = false;
    auto intermediate_owner = std::make_shared<double>(0.0);
    auto intermediate = ComputeGraphData<double>::create(
        intermediate_owner,
        [&zero_intermediate_called]() { zero_intermediate_called = true; });
    auto zero_output_called = false;
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(
        output_owner, [&zero_output_called]() { zero_output_called = true; });

    input1->set_requires_backward(true);
    input2->set_requires_backward(true);

    bool op1_called = false;
    bool op2_called = false;

    auto operation1 = ComputeGraphOperation<double>::create(
        {{input1, [&op1_called]() { op1_called = true; }},
         {input2, [&op2_called]() { op2_called = true; }}},
        {intermediate});

    auto operation2 = ComputeGraphOperation<double>::create(
        {{intermediate, []() {}}}, {output});

    bool init_root_grad_called = false;
    auto graph = ComputeGraph<double>(
        output, [&init_root_grad_called]() { init_root_grad_called = true; });

    REQUIRE_NOTHROW(graph.backward());
    REQUIRE(init_root_grad_called);
    REQUIRE(op1_called);
    REQUIRE(op2_called);
    REQUIRE(!zero_input1_called);
    REQUIRE(!zero_input2_called);
    REQUIRE(zero_intermediate_called);
    REQUIRE(zero_output_called);
  }

  SECTION("Memoization with existing leaves returns early") {
    auto input_owner = std::make_shared<double>(0.0);
    auto input = ComputeGraphData<double>::create(input_owner, []() {});
    auto output_owner = std::make_shared<double>(0.0);
    auto output = ComputeGraphData<double>::create(output_owner, []() {});

    auto operation =
        ComputeGraphOperation<double>::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph<double>(output, []() {});

    auto leaves1 = graph.leaves();
    REQUIRE(leaves1.size() == 1);
    REQUIRE(leaves1[0] == input);

    auto leaves2 = graph.leaves();
    REQUIRE(leaves2.size() == 1);
    REQUIRE(leaves2[0] == input);
  }
}

TEST_CASE("ComputeGraph only calls required handlers during backward pass on "
          "large graph") {
  // d11 --+
  //       |
  // d12 --+--> o11
  //       |      |
  // d13 --+      |
  //              V
  //             d21 --+
  //                   |
  // d14 --------------+--> o21
  //                        |
  //                        V
  //                       d31 --+
  //                             |
  // d15 --+                     |
  //       |                     |
  // d16 --+--> o12              |
  //              |              |
  //              V              |
  //             d22 ------------+--> o31
  //                                  |
  //                                  V
  //                                 d41

  auto zero_d11_called = false;
  auto d11_owner = std::make_shared<double>(0.0);
  auto d11 = ComputeGraphData<double>::create(
      d11_owner, [&zero_d11_called]() { zero_d11_called = true; });
  bool d11_called = false;
  auto zero_d12_called = false;
  auto d12_owner = std::make_shared<double>(0.0);
  auto d12 = ComputeGraphData<double>::create(
      d12_owner, [&zero_d12_called]() { zero_d12_called = true; });
  bool d12_called = false;
  auto zero_d13_called = false;
  auto d13_owner = std::make_shared<double>(0.0);
  auto d13 = ComputeGraphData<double>::create(
      d13_owner, [&zero_d13_called]() { zero_d13_called = true; });
  bool d13_called = false;
  auto zero_d14_called = false;
  auto d14_owner = std::make_shared<double>(0.0);
  auto d14 = ComputeGraphData<double>::create(
      d14_owner, [&zero_d14_called]() { zero_d14_called = true; });
  bool d14_called = false;
  auto zero_d15_called = false;
  auto d15_owner = std::make_shared<double>(0.0);
  auto d15 = ComputeGraphData<double>::create(
      d15_owner, [&zero_d15_called]() { zero_d15_called = true; });
  bool d15_called = false;
  auto zero_d16_called = false;
  auto d16_owner = std::make_shared<double>(0.0);
  auto d16 = ComputeGraphData<double>::create(
      d16_owner, [&zero_d16_called]() { zero_d16_called = true; });
  bool d16_called = false;

  auto zero_d21_called = false;
  auto d21_owner = std::make_shared<double>(0.0);
  auto d21 = ComputeGraphData<double>::create(
      d21_owner, [&zero_d21_called]() { zero_d21_called = true; });
  bool d21_called = false;
  auto zero_d22_called = false;
  auto d22_owner = std::make_shared<double>(0.0);
  auto d22 = ComputeGraphData<double>::create(
      d22_owner, [&zero_d22_called]() { zero_d22_called = true; });
  bool d22_called = false;

  auto zero_d31_called = false;
  auto d31_owner = std::make_shared<double>(0.0);
  auto d31 = ComputeGraphData<double>::create(
      d31_owner, [&zero_d31_called]() { zero_d31_called = true; });
  bool d31_called = false;

  auto zero_d41_called = false;
  auto d41_owner = std::make_shared<double>(0.0);
  auto d41 = ComputeGraphData<double>::create(
      d41_owner, [&zero_d41_called]() { zero_d41_called = true; });
  bool d41_called = false;

  auto o11 = ComputeGraphOperation<double>::create(
      {{d11, [&d11_called]() { d11_called = true; }},
       {d12, [&d12_called]() { d12_called = true; }},
       {d13, [&d13_called]() { d13_called = true; }}},
      {d21});

  auto o12 = ComputeGraphOperation<double>::create(
      {{d15, [&d15_called]() { d15_called = true; }},
       {d16, [&d16_called]() { d16_called = true; }}},
      {d22});

  auto o21 = ComputeGraphOperation<double>::create(
      {{d21, [&d21_called]() { d21_called = true; }},
       {d14, [&d14_called]() { d14_called = true; }}},
      {d31}

  );

  auto o31 = ComputeGraphOperation<double>::create(
      {{d31, [&d31_called]() { d31_called = true; }},
       {d22, [&d22_called]() { d22_called = true; }}},
      {d41});

  d11->set_requires_backward(true);
  d12->set_requires_backward(true);

  bool init_root_grad_called = false;
  auto graph = ComputeGraph<double>(
      d41, [&init_root_grad_called]() { init_root_grad_called = true; });

  REQUIRE(!init_root_grad_called);
  REQUIRE_NOTHROW(graph.backward());
  REQUIRE(init_root_grad_called);

  // Only the path from the root to the d12 (backwards enabled) node should be
  // called.
  REQUIRE(d11_called);
  REQUIRE(d12_called);
  REQUIRE(d21_called);
  REQUIRE(d31_called);

  // The root node should not be called as there is no operator that propagates
  // into it.
  REQUIRE(!d41_called);

  // The other nodes should not be called.
  REQUIRE(!d13_called);
  REQUIRE(!d14_called);
  REQUIRE(!d15_called);
  REQUIRE(!d16_called);
  REQUIRE(!d22_called);

  // None of the leaves should have their zero grad handler called.
  REQUIRE(!zero_d11_called);
  REQUIRE(!zero_d12_called);
  REQUIRE(!zero_d13_called);
  REQUIRE(!zero_d14_called);
  REQUIRE(!zero_d15_called);
  REQUIRE(!zero_d16_called);

  // The nodes that do not require a backward pass should not have their zero
  // grad handler called.
  REQUIRE(!zero_d22_called);

  // All other nodes should have their zero grad handler called.
  REQUIRE(zero_d21_called);
  REQUIRE(zero_d31_called);
  REQUIRE(zero_d41_called);
}

TEST_CASE(
    "ComputeGraphOperation<double> with empty function as backward handler") {
  auto data_owner = std::make_shared<double>(0.0);
  auto data = ComputeGraphData<double>::create(data_owner, []() {});
  auto operation = ComputeGraphOperation<double>::create({{data, nullptr}}, {});
  REQUIRE_NOTHROW(operation->invoke_backward_into(data));
}

TEST_CASE("ComputeGraphData<double> with empty function as zero grad handler") {
  auto data_owner = std::make_shared<double>(0.0);
  auto data = ComputeGraphData<double>::create(data_owner, nullptr);
  REQUIRE_NOTHROW(data->zero_grad());
}

TEST_CASE("ComputeGraph reset") {
  // d11 --+
  //       |
  // d12 --+--> o11
  //       |      |
  // d13 --+      |
  //              V
  //             d21 --+
  //                   |
  // d14 --------------+--> o21
  //                        |
  //                        V
  //                       d31 --+
  //                             |
  // d15 --+                     |
  //       |                     |
  // d16 --+--> o12              |
  //              |              |
  //              V              |
  //             d22 ------------+--> o31
  //                                  |
  //                                  V
  //                                 d41

  bool d11_zero_grad_called = false;
  auto d11_owner = std::make_shared<double>(0.0);
  auto d11 = ComputeGraphData<double>::create(
      d11_owner, [&d11_zero_grad_called]() { d11_zero_grad_called = true; });
  bool d12_zero_grad_called = false;
  auto d12_owner = std::make_shared<double>(0.0);
  auto d12 = ComputeGraphData<double>::create(
      d12_owner, [&d12_zero_grad_called]() { d12_zero_grad_called = true; });
  bool d13_zero_grad_called = false;
  auto d13_owner = std::make_shared<double>(0.0);
  auto d13 = ComputeGraphData<double>::create(
      d13_owner, [&d13_zero_grad_called]() { d13_zero_grad_called = true; });
  bool d14_zero_grad_called = false;
  auto d14_owner = std::make_shared<double>(0.0);
  auto d14 = ComputeGraphData<double>::create(
      d14_owner, [&d14_zero_grad_called]() { d14_zero_grad_called = true; });
  bool d15_zero_grad_called = false;
  auto d15_owner = std::make_shared<double>(0.0);
  auto d15 = ComputeGraphData<double>::create(
      d15_owner, [&d15_zero_grad_called]() { d15_zero_grad_called = true; });
  bool d16_zero_grad_called = false;
  auto d16_owner = std::make_shared<double>(0.0);
  auto d16 = ComputeGraphData<double>::create(
      d16_owner, [&d16_zero_grad_called]() { d16_zero_grad_called = true; });

  bool d21_zero_grad_called = false;
  auto d21_owner = std::make_shared<double>(0.0);
  auto d21 = ComputeGraphData<double>::create(
      d21_owner, [&d21_zero_grad_called]() { d21_zero_grad_called = true; });
  bool d22_zero_grad_called = false;
  auto d22_owner = std::make_shared<double>(0.0);
  auto d22 = ComputeGraphData<double>::create(
      d22_owner, [&d22_zero_grad_called]() { d22_zero_grad_called = true; });

  bool d31_zero_grad_called = false;
  auto d31_owner = std::make_shared<double>(0.0);
  auto d31 = ComputeGraphData<double>::create(
      d31_owner, [&d31_zero_grad_called]() { d31_zero_grad_called = true; });

  bool d41_zero_grad_called = false;
  auto d41_owner = std::make_shared<double>(0.0);
  auto d41 = ComputeGraphData<double>::create(
      d41_owner, [&d41_zero_grad_called]() { d41_zero_grad_called = true; });

  auto o11 = ComputeGraphOperation<double>::create(
      {{d11, nullptr}, {d12, nullptr}, {d13, nullptr}}, {d21});

  auto o12 = ComputeGraphOperation<double>::create(
      {{d15, nullptr}, {d16, nullptr}}, {d22});

  auto o21 = ComputeGraphOperation<double>::create(
      {{d21, nullptr}, {d14, nullptr}}, {d31}

  );

  auto o31 = ComputeGraphOperation<double>::create(
      {{d31, nullptr}, {d22, nullptr}}, {d41});

  d12->set_requires_backward(true);
  d14->set_requires_backward(true);

  bool init_root_grad_called = false;
  auto graph = ComputeGraph<double>(
      d41, [&init_root_grad_called]() { init_root_grad_called = true; });

  REQUIRE(!init_root_grad_called);
  graph.reset();
  REQUIRE(!init_root_grad_called);

  // The data nodes should not be linked to any operations.
  // In other words, the data nodes should be a leaf and a root.
  for (const auto &data : {d11, d12, d13, d14, d15, d16, d21, d22, d31, d41}) {
    REQUIRE(data->is_leaf());
    REQUIRE(data->is_root());
  }

  // The leaf data nodes that require a backward pass should have their zero
  // grad handler called.
  const std::initializer_list<
      std::pair<std::shared_ptr<ComputeGraphData<double>>, bool>>
      data_zero_grad_called = {{d12, d12_zero_grad_called},
                               {d14, d14_zero_grad_called}};
  for (const auto &[data, zero_grad_called] : data_zero_grad_called) {
    REQUIRE(zero_grad_called);
  }

  // The data nodes that do not require a backward pass should not have their
  // zero grad handler called.
  const std::initializer_list<
      std::pair<std::shared_ptr<ComputeGraphData<double>>, bool>>
      data_zero_grad_not_called = {
          {d11, d11_zero_grad_called}, {d13, d13_zero_grad_called},
          {d15, d15_zero_grad_called}, {d16, d16_zero_grad_called},
          {d21, d21_zero_grad_called}, {d22, d22_zero_grad_called},
          {d31, d31_zero_grad_called}, {d41, d41_zero_grad_called}};
  for (const auto &[data, zero_grad_called] : data_zero_grad_not_called) {
    REQUIRE(!zero_grad_called);
  }

  // The operations should not be linked to any data nodes.
  for (const auto &operation : {o11, o12, o21, o31}) {
    REQUIRE(operation->operands().empty());
    REQUIRE(operation->results().empty());
  }
}
