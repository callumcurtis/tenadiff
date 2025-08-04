#include <catch2/catch_all.hpp>

#include "compute_graph.hpp"

TEST_CASE("ComputeGraphData basic functionality") {
  SECTION("Default state") {
    auto data = ComputeGraphData::create();

    REQUIRE(data->is_leaf());
    REQUIRE(data->is_root());
    REQUIRE(data->usages().empty());
    REQUIRE(!data->creator());
    REQUIRE(!data->requires_backward());
  }

  SECTION("set_requires_backward on leaf") {
    auto data = ComputeGraphData::create();

    data->set_requires_backward(true);
    REQUIRE(data->requires_backward());

    data->set_requires_backward(false);
    REQUIRE(!data->requires_backward());
  }

  SECTION("set_requires_backward on non-leaf throws") {
    auto data = ComputeGraphData::create();
    auto operation = ComputeGraphOperation::create({}, {data});

    REQUIRE_THROWS_AS(data->set_requires_backward(true), std::logic_error);
  }

  SECTION("requires_backward on non-leaf throws") {
    auto data = ComputeGraphData::create();
    auto operation = ComputeGraphOperation::create({}, {data});

    REQUIRE_THROWS_AS(data->requires_backward(), std::logic_error);
  }

  SECTION("passing result to operation sets creator") {
    auto data = ComputeGraphData::create();
    auto operation = ComputeGraphOperation::create({}, {data});

    REQUIRE(!data->is_leaf());
    REQUIRE(data->creator() == operation);
  }

  SECTION("passing result to operation twice throws") {
    auto data = ComputeGraphData::create();
    auto operation1 = ComputeGraphOperation::create({}, {data});
    auto operation2 = ComputeGraphOperation::create({}, {});

    REQUIRE_THROWS_AS(data->result_of(operation2), std::logic_error);
  }

  SECTION("passing result to operation after set_requires_backward throws") {
    auto data = ComputeGraphData::create();
    data->set_requires_backward(true);

    REQUIRE_THROWS_AS(ComputeGraphOperation::create({}, {data}),
                      std::logic_error);
  }

  SECTION("passing operand to operation adds usage") {
    auto data = ComputeGraphData::create();
    auto operation = ComputeGraphOperation::create({{data, []() {}}}, {});

    REQUIRE(data->usages().size() == 1);
    REQUIRE(data->usages()[0] == operation);
    REQUIRE(!data->is_root());
  }
}

TEST_CASE("ComputeGraphOperation basic functionality") {
  SECTION("Constructor with operands and results") {
    auto operand1 = ComputeGraphData::create();
    auto operand2 = ComputeGraphData::create();
    auto result1 = ComputeGraphData::create();
    auto result2 = ComputeGraphData::create();

    bool handler1_called = false;
    bool handler2_called = false;

    auto operation = ComputeGraphOperation::create(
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
  }

  SECTION("Empty operation") {
    auto operation = ComputeGraphOperation::create({}, {});

    REQUIRE(operation->operands().empty());
    REQUIRE(operation->results().empty());
  }
}

TEST_CASE("ComputeGraph basic functionality") {
  SECTION("Constructor with valid root") {
    auto root = ComputeGraphData::create();
    auto graph = ComputeGraph(root, []() {});

    REQUIRE(graph.root() == root);
    REQUIRE(graph.leaves().size() == 1);
    REQUIRE(graph.leaves()[0] == root);
  }

  SECTION("Constructor with non-root throws") {
    auto data = ComputeGraphData::create();
    auto operation = ComputeGraphOperation::create({{data, []() {}}}, {});

    REQUIRE_THROWS_AS(ComputeGraph(data, []() {}), std::logic_error);
  }

  SECTION("Simple linear graph") {
    auto input = ComputeGraphData::create();
    auto output = ComputeGraphData::create();

    auto operation =
        ComputeGraphOperation::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph(output, []() {});

    REQUIRE(graph.root() == output);
    REQUIRE(graph.leaves().size() == 1);
    REQUIRE(graph.leaves()[0] == input);
    REQUIRE(!graph.requires_backward(input));
  }

  SECTION("Graph with backward requirements") {
    auto input = ComputeGraphData::create();
    auto output = ComputeGraphData::create();

    input->set_requires_backward(true);

    auto operation =
        ComputeGraphOperation::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph(output, []() {});

    REQUIRE(graph.requires_backward(input));
    REQUIRE(graph.requires_backward(output));
  }

  SECTION("Backward pass with no requirements throws") {
    auto input = ComputeGraphData::create();
    auto output = ComputeGraphData::create();

    auto operation =
        ComputeGraphOperation::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph(output, []() {});

    REQUIRE_THROWS_AS(graph.backward(), std::logic_error);
  }

  SECTION("Backward pass with requirements") {
    auto zero_input_called = false;
    auto input = ComputeGraphData::create(
        [&zero_input_called]() { zero_input_called = true; });
    auto zero_output_called = false;
    auto output = ComputeGraphData::create(
        [&zero_output_called]() { zero_output_called = true; });

    input->set_requires_backward(true);

    bool backward_called = false;
    auto operation = ComputeGraphOperation::create(
        {{input, [&backward_called]() { backward_called = true; }}}, {output});

    bool init_root_grad_called = false;
    auto graph = ComputeGraph(
        output, [&init_root_grad_called]() { init_root_grad_called = true; });

    REQUIRE_NOTHROW(graph.backward());
    REQUIRE(init_root_grad_called);
    REQUIRE(backward_called);
    REQUIRE(!zero_input_called);
    REQUIRE(zero_output_called);
  }

  SECTION("Complex graph with multiple operations") {
    auto zero_input1_called = false;
    auto input1 = ComputeGraphData::create(
        [&zero_input1_called]() { zero_input1_called = true; });
    auto zero_input2_called = false;
    auto input2 = ComputeGraphData::create(
        [&zero_input2_called]() { zero_input2_called = true; });
    auto zero_intermediate_called = false;
    auto intermediate = ComputeGraphData::create(
        [&zero_intermediate_called]() { zero_intermediate_called = true; });
    auto zero_output_called = false;
    auto output = ComputeGraphData::create(
        [&zero_output_called]() { zero_output_called = true; });

    input1->set_requires_backward(true);
    input2->set_requires_backward(true);

    bool op1_called = false;
    bool op2_called = false;

    auto operation1 = ComputeGraphOperation::create(
        {{input1, [&op1_called]() { op1_called = true; }},
         {input2, [&op2_called]() { op2_called = true; }}},
        {intermediate});

    auto operation2 =
        ComputeGraphOperation::create({{intermediate, []() {}}}, {output});

    bool init_root_grad_called = false;
    auto graph = ComputeGraph(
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
    auto root1 = ComputeGraphData::create();
    auto root2 = ComputeGraphData::create();
    auto leaf = ComputeGraphData::create();

    leaf->set_requires_backward(true);

    auto operation1 = ComputeGraphOperation::create({{leaf, []() {}}}, {root1});

    auto operation2 = ComputeGraphOperation::create({{leaf, []() {}}}, {root2});

    REQUIRE_THROWS_AS(ComputeGraph(root1, []() {}), std::logic_error);
  }

  SECTION("Memoization caching") {
    auto input = ComputeGraphData::create();
    auto output = ComputeGraphData::create();

    auto operation =
        ComputeGraphOperation::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph(output, []() {});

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
    auto input1 = ComputeGraphData::create(
        [&zero_input1_called]() { zero_input1_called = true; });
    auto zero_input2_called = false;
    auto input2 = ComputeGraphData::create(
        [&zero_input2_called]() { zero_input2_called = true; });
    auto zero_output_called = false;
    auto output = ComputeGraphData::create(
        [&zero_output_called]() { zero_output_called = true; });

    input1->set_requires_backward(true);
    // input2 does not require backward

    bool op1_called = false;
    bool op2_called = false;

    auto operation = ComputeGraphOperation::create(
        {{input1, [&op1_called]() { op1_called = true; }},
         {input2, [&op2_called]() { op2_called = true; }}},
        {output});

    bool init_root_grad_called = false;
    auto graph = ComputeGraph(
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
    REQUIRE_THROWS_AS(ComputeGraph(nullptr, []() {}), std::invalid_argument);
  }

  SECTION("requires_backward with null data throws") {
    auto root = ComputeGraphData::create();
    auto graph = ComputeGraph(root, []() {});

    REQUIRE_THROWS_AS(graph.requires_backward(nullptr), std::invalid_argument);
  }

  SECTION("Constructor with null init_root_derivative throws") {
    auto root = ComputeGraphData::create();
    REQUIRE_THROWS_AS(ComputeGraph(root, nullptr), std::invalid_argument);
  }

  SECTION("Backward pass with root as leaf returns early") {
    auto zero_root_called = false;
    auto root = ComputeGraphData::create(
        [&zero_root_called]() { zero_root_called = true; });
    root->set_requires_backward(true);
    auto graph = ComputeGraph(root, []() {});

    REQUIRE_NOTHROW(graph.backward());
    REQUIRE(!zero_root_called);
  }
}

TEST_CASE("ComputeGraphOperation null input handling") {
  SECTION("Constructor with null operand throws") {
    auto result = ComputeGraphData::create();

    REQUIRE_THROWS_AS(
        ComputeGraphOperation::create({{nullptr, []() {}}}, {result}),
        std::invalid_argument);
  }

  SECTION("Constructor with null result throws") {
    auto operand = ComputeGraphData::create();

    REQUIRE_THROWS_AS(
        ComputeGraphOperation::create({{operand, []() {}}}, {nullptr}),
        std::invalid_argument);
  }

  SECTION("invoke_backward_into with null operand throws") {
    auto operand = ComputeGraphData::create();
    auto result = ComputeGraphData::create();

    auto operation =
        ComputeGraphOperation::create({{operand, []() {}}}, {result});

    REQUIRE_THROWS_AS(operation->invoke_backward_into(nullptr),
                      std::invalid_argument);
  }
}

TEST_CASE("ComputeGraphData null input handling") {
  SECTION("operand_of with null operation throws") {
    auto data = ComputeGraphData::create();

    REQUIRE_THROWS_AS(data->operand_of(nullptr), std::invalid_argument);
  }

  SECTION("result_of with null operation throws") {
    auto data = ComputeGraphData::create();

    REQUIRE_THROWS_AS(data->result_of(nullptr), std::invalid_argument);
  }
}

TEST_CASE("ComputeGraph edge cases") {
  SECTION("Complex graph with multiple roots error") {
    auto input1 = ComputeGraphData::create();
    auto input2 = ComputeGraphData::create();
    auto intermediate1 = ComputeGraphData::create();
    auto intermediate2 = ComputeGraphData::create();
    auto output1 = ComputeGraphData::create();
    auto output2 = ComputeGraphData::create();

    input1->set_requires_backward(true);
    input2->set_requires_backward(true);

    auto operation1 =
        ComputeGraphOperation::create({{input1, []() {}}}, {intermediate1});

    auto operation2 =
        ComputeGraphOperation::create({{intermediate1, []() {}}}, {output1});

    auto operation3 =
        ComputeGraphOperation::create({{input2, []() {}}}, {intermediate2});

    auto operation4 = ComputeGraphOperation::create(
        {{intermediate1, []() {}}, {intermediate2, []() {}}}, {output2});

    REQUIRE_THROWS_AS(ComputeGraph(output1, []() {}), std::logic_error);
  }

  SECTION("Graph with in-degree tracking in backward pass") {
    auto zero_input1_called = false;
    auto input1 = ComputeGraphData::create(
        [&zero_input1_called]() { zero_input1_called = true; });
    auto zero_input2_called = false;
    auto input2 = ComputeGraphData::create(
        [&zero_input2_called]() { zero_input2_called = true; });
    auto zero_intermediate_called = false;
    auto intermediate = ComputeGraphData::create(
        [&zero_intermediate_called]() { zero_intermediate_called = true; });
    auto zero_output_called = false;
    auto output = ComputeGraphData::create(
        [&zero_output_called]() { zero_output_called = true; });

    input1->set_requires_backward(true);
    input2->set_requires_backward(true);

    bool op1_called = false;
    bool op2_called = false;

    auto operation1 = ComputeGraphOperation::create(
        {{input1, [&op1_called]() { op1_called = true; }},
         {input2, [&op2_called]() { op2_called = true; }}},
        {intermediate});

    auto operation2 =
        ComputeGraphOperation::create({{intermediate, []() {}}}, {output});

    bool init_root_grad_called = false;
    auto graph = ComputeGraph(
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
    auto input = ComputeGraphData::create();
    auto output = ComputeGraphData::create();

    auto operation =
        ComputeGraphOperation::create({{input, []() {}}}, {output});

    auto graph = ComputeGraph(output, []() {});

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
  auto d11 = ComputeGraphData::create(
      [&zero_d11_called]() { zero_d11_called = true; });
  bool d11_called = false;
  auto zero_d12_called = false;
  auto d12 = ComputeGraphData::create(
      [&zero_d12_called]() { zero_d12_called = true; });
  bool d12_called = false;
  auto zero_d13_called = false;
  auto d13 = ComputeGraphData::create(
      [&zero_d13_called]() { zero_d13_called = true; });
  bool d13_called = false;
  auto zero_d14_called = false;
  auto d14 = ComputeGraphData::create(
      [&zero_d14_called]() { zero_d14_called = true; });
  bool d14_called = false;
  auto zero_d15_called = false;
  auto d15 = ComputeGraphData::create(
      [&zero_d15_called]() { zero_d15_called = true; });
  bool d15_called = false;
  auto zero_d16_called = false;
  auto d16 = ComputeGraphData::create(
      [&zero_d16_called]() { zero_d16_called = true; });
  bool d16_called = false;

  auto zero_d21_called = false;
  auto d21 = ComputeGraphData::create(
      [&zero_d21_called]() { zero_d21_called = true; });
  bool d21_called = false;
  auto zero_d22_called = false;
  auto d22 = ComputeGraphData::create(
      [&zero_d22_called]() { zero_d22_called = true; });
  bool d22_called = false;

  auto zero_d31_called = false;
  auto d31 = ComputeGraphData::create(
      [&zero_d31_called]() { zero_d31_called = true; });
  bool d31_called = false;

  auto zero_d41_called = false;
  auto d41 = ComputeGraphData::create(
      [&zero_d41_called]() { zero_d41_called = true; });
  bool d41_called = false;

  auto o11 = ComputeGraphOperation::create(
      {{d11, [&d11_called]() { d11_called = true; }},
       {d12, [&d12_called]() { d12_called = true; }},
       {d13, [&d13_called]() { d13_called = true; }}},
      {d21});

  auto o12 = ComputeGraphOperation::create(
      {{d15, [&d15_called]() { d15_called = true; }},
       {d16, [&d16_called]() { d16_called = true; }}},
      {d22});

  auto o21 = ComputeGraphOperation::create(
      {{d21, [&d21_called]() { d21_called = true; }},
       {d14, [&d14_called]() { d14_called = true; }}},
      {d31}

  );

  auto o31 = ComputeGraphOperation::create(
      {{d31, [&d31_called]() { d31_called = true; }},
       {d22, [&d22_called]() { d22_called = true; }}},
      {d41});

  d11->set_requires_backward(true);
  d12->set_requires_backward(true);

  bool init_root_grad_called = false;
  auto graph = ComputeGraph(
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

TEST_CASE("ComputeGraphOperation with empty function as backward handler") {
  auto data = ComputeGraphData::create();
  auto operation = ComputeGraphOperation::create({{data, nullptr}}, {});
  REQUIRE_NOTHROW(operation->invoke_backward_into(data));
}

TEST_CASE("ComputeGraphData with empty function as zero grad handler") {
  auto data = ComputeGraphData::create(nullptr);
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
  auto d11 = ComputeGraphData::create(
      [&d11_zero_grad_called]() { d11_zero_grad_called = true; });
  bool d12_zero_grad_called = false;
  auto d12 = ComputeGraphData::create(
      [&d12_zero_grad_called]() { d12_zero_grad_called = true; });
  bool d13_zero_grad_called = false;
  auto d13 = ComputeGraphData::create(
      [&d13_zero_grad_called]() { d13_zero_grad_called = true; });
  bool d14_zero_grad_called = false;
  auto d14 = ComputeGraphData::create(
      [&d14_zero_grad_called]() { d14_zero_grad_called = true; });
  bool d15_zero_grad_called = false;
  auto d15 = ComputeGraphData::create(
      [&d15_zero_grad_called]() { d15_zero_grad_called = true; });
  bool d16_zero_grad_called = false;
  auto d16 = ComputeGraphData::create(
      [&d16_zero_grad_called]() { d16_zero_grad_called = true; });

  bool d21_zero_grad_called = false;
  auto d21 = ComputeGraphData::create(
      [&d21_zero_grad_called]() { d21_zero_grad_called = true; });
  bool d22_zero_grad_called = false;
  auto d22 = ComputeGraphData::create(
      [&d22_zero_grad_called]() { d22_zero_grad_called = true; });

  bool d31_zero_grad_called = false;
  auto d31 = ComputeGraphData::create(
      [&d31_zero_grad_called]() { d31_zero_grad_called = true; });

  bool d41_zero_grad_called = false;
  auto d41 = ComputeGraphData::create(
      [&d41_zero_grad_called]() { d41_zero_grad_called = true; });

  auto o11 = ComputeGraphOperation::create(
      {{d11, nullptr}, {d12, nullptr}, {d13, nullptr}}, {d21});

  auto o12 =
      ComputeGraphOperation::create({{d15, nullptr}, {d16, nullptr}}, {d22});

  auto o21 =
      ComputeGraphOperation::create({{d21, nullptr}, {d14, nullptr}}, {d31}

      );

  auto o31 =
      ComputeGraphOperation::create({{d31, nullptr}, {d22, nullptr}}, {d41});

  d12->set_requires_backward(true);
  d14->set_requires_backward(true);

  bool init_root_grad_called = false;
  auto graph = ComputeGraph(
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
      std::pair<std::shared_ptr<ComputeGraphData>, bool>>
      data_zero_grad_called = {{d12, d12_zero_grad_called},
                               {d14, d14_zero_grad_called}};
  for (const auto &[data, zero_grad_called] : data_zero_grad_called) {
    REQUIRE(zero_grad_called);
  }

  // The data nodes that do not require a backward pass should not have their
  // zero grad handler called.
  const std::initializer_list<
      std::pair<std::shared_ptr<ComputeGraphData>, bool>>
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
