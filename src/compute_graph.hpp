#pragma once

#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// TODO: consider using a namespace for the compute graph

class ComputeGraphData;

// ComputeGraph represents the compute graph of a neural network.
//
// The compute graph is a directed acyclic graph (DAG) that represents the
// computation of a neural network. The compute graph is constructed during the
// forward pass and is used to compute the gradients during the backward pass.
//
// The nodes in the graph alternate between operations and data.
// The root and leaves of the graph are data nodes.
// The root represents the output of the neural network during the forward pass.
// The leaves represent the inputs to the neural network during the forward
// pass.
class ComputeGraph {
public:
  // No default constructor.
  ComputeGraph() = delete;

  // Constructs a compute graph with the given root data node and handler for
  // initializing the derivative of the root with respect to itself.
  //
  // The provided node must be a non-null root data node.
  // The provided handler must not be null.
  explicit ComputeGraph(std::shared_ptr<ComputeGraphData> root,
                        std::function<void()> init_root_derivative);

  // Propagate the backward pass.
  //
  // The derivative of the root with respect to itself is initialized.
  // Next, the handler for each data operand is invoked in topological order
  // from root to leaves. Only data nodes that are required during the backward
  // pass are considered. As data nodes are visited, their gradients are zeroed.
  // At the end of the backward pass, the only data nodes that will have
  // gradients are the leaf data nodes that require a backward pass.
  //
  // The compute graph must include at least one data node that requires a
  // backward pass.
  auto backward() const -> void;

  // Root of the compute graph.
  //
  // The root is the data node that is the result of the forward pass.
  [[nodiscard]] auto root() const -> std::shared_ptr<ComputeGraphData>;

  // Leaves of the graph.
  //
  // Leaves are data nodes that are the inputs to the forward pass.
  [[nodiscard]] auto leaves() const
      -> std::vector<std::shared_ptr<ComputeGraphData>>;

  // Returns whether the given data node is required during the backward pass.
  [[nodiscard]] auto
  requires_backward(const std::shared_ptr<ComputeGraphData> &data) const
      -> bool;

  // Reset the compute graph for the next forward pass.
  //
  // The gradients of the leaf data nodes requiring a backward pass are
  // reset to zero. The links between all nodes in the graph are removed.
  //
  // The compute graph should be reset before the next forward pass.
  auto reset() -> void;

private:
  // Root of the compute graph.
  std::shared_ptr<ComputeGraphData> root_;

  // Handler for initializing the derivative of the root with respect to itself.
  std::function<void()> init_root_derivative_;

  // Contains the data nodes that are required during the backward pass.
  std::unordered_set<std::shared_ptr<ComputeGraphData>> requires_backward_;

  // Contains the leaves of the compute graph.
  std::vector<std::shared_ptr<ComputeGraphData>> leaves_;
};

// ComputeGraphOperation represents an operation in the compute graph.
//
// An operation takes one or more operands and produces one or more results.
class ComputeGraphOperation {
  // Private type to only allow construction of ComputeGraphOperation through
  // create.
  // https://en.cppreference.com/w/cpp/memory/enable_shared_from_this.html
  struct Private {
    explicit Private() = default;
  };

public:
  // A pair consisting of a data node and a backward handler for the data node.
  //
  // The backward handler is a function that is invoked during the backward pass
  // to update the data node.
  using OperandWithBackwardHandler =
      std::pair<std::shared_ptr<ComputeGraphData>, std::function<void()>>;

  // No default constructor.
  ComputeGraphOperation() = delete;

  // Default destructor.
  ~ComputeGraphOperation() = default;

  // No copying allowed.
  ComputeGraphOperation(const ComputeGraphOperation &) = delete;
  auto operator=(const ComputeGraphOperation &)
      -> ComputeGraphOperation & = delete;

  // Moving is allowed.
  ComputeGraphOperation(ComputeGraphOperation &&) = default;
  auto operator=(ComputeGraphOperation &&) -> ComputeGraphOperation & = default;

  // Constructs a compute graph operation with the given operands, backward
  // handlers, and results.
  explicit ComputeGraphOperation(
      Private,
      std::initializer_list<OperandWithBackwardHandler>
          operands_with_backward_handlers,
      std::initializer_list<std::shared_ptr<ComputeGraphData>> results);

  // Create a new operation with the given operands, backward handlers, and
  // results.
  //
  // The operands and results are linked to the new operation.
  static auto
  create(std::initializer_list<OperandWithBackwardHandler>
             operands_with_backward_handlers,
         std::initializer_list<std::shared_ptr<ComputeGraphData>> results)
      -> std::shared_ptr<ComputeGraphOperation>;

  // Get the operands of this operation.
  [[nodiscard]] auto operands() const
      -> std::vector<std::shared_ptr<ComputeGraphData>>;

  // Get the results of this operation.
  [[nodiscard]] auto results() const
      -> std::vector<std::shared_ptr<ComputeGraphData>>;

  // Invoke the backward handler for the given operand.
  auto
  invoke_backward_into(const std::shared_ptr<ComputeGraphData> &operand) const
      -> void;

  // Detach the operation from its associated data nodes.
  auto detach() -> void;

private:
  // The backward handlers and operands of this operation.
  //
  // During the forward pass, execution flows from operands to results.
  std::unordered_map<std::shared_ptr<ComputeGraphData>, std::function<void()>>
      backward_handler_by_operand_;

  // The results of this operation.
  //
  // During the forward pass, execution flows from operands to results.
  std::vector<std::shared_ptr<ComputeGraphData>> results_;
};

// ComputeGraphData represents a data node in the compute graph.
class ComputeGraphData {
  // Private type to only allow construction of ComputeGraphData through create.
  // https://en.cppreference.com/w/cpp/memory/enable_shared_from_this.html
  struct Private {
    explicit Private() = default;
  };

public:
  // No default constructor.
  ComputeGraphData() = delete;

  // Default destructor.
  ~ComputeGraphData() = default;

  // No copying allowed.
  ComputeGraphData(const ComputeGraphData &) = delete;
  auto operator=(const ComputeGraphData &) -> ComputeGraphData & = delete;

  // Moving is allowed.
  ComputeGraphData(ComputeGraphData &&) = default;
  auto operator=(ComputeGraphData &&) -> ComputeGraphData & = default;

  // Constructs a compute graph data node with the given zero gradient handler.
  //
  // The zero gradient handler is responsible for zeroing the gradient of the
  // data node.
  explicit ComputeGraphData(Private, std::function<void()> zero_grad_handler);

  // Create a new data node with a null zero gradient handler.
  static auto create() -> std::shared_ptr<ComputeGraphData>;

  // Create a new data node with the given zero gradient handler.
  //
  // The zero gradient handler is responsible for zeroing the gradient of the
  // data node.
  static auto create(std::function<void()> zero_grad_handler)
      -> std::shared_ptr<ComputeGraphData>;

  // Register this data node as an operand of the given operation.
  auto operand_of(std::shared_ptr<ComputeGraphOperation> operation) -> void;

  // Register this data node as the result of the given operation.
  //
  // If the data node has been marked as either being required or not
  // required during the backward pass, a logic error is thrown.
  //
  // The data node must not already be the result of a different operation.
  auto result_of(std::shared_ptr<ComputeGraphOperation> operation) -> void;

  // Set whether the data node is required during the backward pass.
  //
  // If the data node is not a leaf, a logic error is thrown.
  auto set_requires_backward(bool requires_backward) -> void;

  // Check whether the data node is required during the backward pass.
  //
  // If the data node is not a leaf, a logic error is thrown.
  // If a leaf does not have a requires_backward_ value set, it is assumed to be
  // false.
  [[nodiscard]] auto requires_backward() const -> bool;

  // Get the operations that this node is an operand of.
  [[nodiscard]] auto usages() const
      -> std::vector<std::shared_ptr<ComputeGraphOperation>>;

  // Get the operation that this node is a result of.
  [[nodiscard]] auto creator() const -> std::shared_ptr<ComputeGraphOperation>;

  // Whether the data node is a leaf.
  [[nodiscard]] auto is_leaf() const -> bool;

  // Whether the data node is a root.
  [[nodiscard]] auto is_root() const -> bool;

  // Detach the data node from its associated operations.
  auto detach() -> void;

  // Zero the gradient of the data node.
  auto zero_grad() -> void;

private:
  // The operations that this node is an operand of.
  //
  // During the forward pass, execution flows from operands to results.
  std::vector<std::shared_ptr<ComputeGraphOperation>> operand_of_;

  // The operation that this node is a result of.
  //
  // During the forward pass, execution flows from operands to results.
  std::shared_ptr<ComputeGraphOperation> result_of_;

  // Whether the data node is required during the backward pass.
  //
  // Only leaves are permitted to have a requires_backward_ value set.
  // If a leaf does not have a requires_backward_ value set, it is assumed to be
  // false.
  std::optional<bool> maybe_requires_backward_;

  // The handler that is invoked to zero the gradient of the data node.
  std::function<void()> zero_grad_handler_;
};
