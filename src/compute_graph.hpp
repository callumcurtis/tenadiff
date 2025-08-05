#pragma once

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

template <typename T> class ComputeGraphData;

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
//
// Data nodes do not contain the data that they represent. Instead, they
// have a weak pointer to the data that they represent, plus a callback to
// zero the gradient of the data.
//
// The ownership model of the compute graph is as follows:
// - data nodes have shared ownership of the operations that they are an operand
//   of
// - data nodes have weak ownership of the operation that they are a result of
// - data nodes have weak ownership of the data that they represent
// - the data being represented by a data node should have shared ownership of
//   the data node
// - operations have weak ownership of their operand and result data nodes
// - operations have shared ownership of the data being represented by their
//   result data nodes
//
// This ownership model avoids cycles and ensures that the data corresponding
// to a data node is not destroyed while the data node has links in the compute
// graph. As long as the data corresponding to a data node is alive, all data
// derived from it in the compute graph will also be kept alive.
//
// Here is an example of the ownership model:
//
//             . . . . . .
//             ▼         .
//   C ──────► T ──────► D ◄ . .    (leaf)
//                       │     .
//                       │     .
//                       │     .
//                       ▼     .
//             ┌──────── O . . .
//             │         ▲
//             │         .
//             │         .
//             ▼ ◄ . . ► ▼
//             T ──────► D ◄ . .
//                       │     .
//                       │     .
//                       │     .
//                       ▼     .
//             ┌──────── O . . .
//             │         ▲
//             │         .
//             │         .
//             ▼ ◄ . . ► ▼
//             T ──────► D          (root)
//                       ▲
//                       │
//                       │
//                       G
//
// Where T represents the data being represented by a data node,
// D represents an instance of ComputeGraphData,
// O represents an instance of ComputeGraphOperation,
// G represents an instance of ComputeGraph,
// and C represents use of the data from client code.
//
// The shared pointers flow in the direction of the forward pass.
// This way, only the inputs of the forward pass need to be
// managed by the client. Memory for derived data is
// automatically kept alive by the compute graph. To avoid
// reallocating memory for derived data, the client should
// still maintain its own references to the derived data
// and reuse them in the next pass. Otherwise, derived data
// will be deallocated after the graph is reset.
template <typename T> class ComputeGraph {
public:
  // No default constructor.
  ComputeGraph() = delete;

  // Constructs a compute graph with the given root data node and handler for
  // initializing the derivative of the root with respect to itself.
  //
  // The provided node must be a non-null root data node.
  // The provided handler must not be null.
  ComputeGraph(std::shared_ptr<ComputeGraphData<T>> root,
               std::function<void()> init_root_derivative)
      : root_(std::move(root)),
        init_root_derivative_(std::move(init_root_derivative)) {
    if (!root_) {
      throw std::invalid_argument(
          "The starting node of a compute graph must not be null.");
    }
    if (!init_root_derivative_) {
      throw std::invalid_argument("The handler for initializing the derivative "
                                  "of the root with respect "
                                  "to itself must not be null.");
    }
    if (!root_->is_root()) {
      throw std::invalid_argument(
          "The starting node of a compute graph must be a root node.");
    }

    // Populate leaves using DFS from the root.
    // While visiting the leaves, populate parameters_ with the leaves that
    // require a gradient during the backward pass.
    std::vector<std::shared_ptr<ComputeGraphData<T>>> leaves;
    std::vector<std::shared_ptr<ComputeGraphData<T>>> frontier;
    frontier.push_back(root_);
    while (!frontier.empty()) {
      auto data = frontier.back();
      frontier.pop_back();

      if (data->is_leaf()) {
        leaves.push_back(data);
        if (data->requires_backward()) {
          parameters_.push_back(data);
        }
      } else {
        const auto &operands = data->creator()->operands();
        frontier.insert(frontier.begin(), operands.begin(), operands.end());
      }
    }

    // Populate requires_backward_ using DFS from each of the leaves to the
    // root. At the same time, check that there is exactly one root node.
    for (const auto &leaf : leaves) {
      std::vector<std::shared_ptr<ComputeGraphData<T>>> frontier;
      frontier.push_back(leaf);

      while (!frontier.empty()) {
        auto data = frontier.back();
        frontier.pop_back();
        if (leaf->requires_backward()) {
          requires_backward_.insert(data);
        }
        if (data->is_root() && data != root_) {
          throw std::logic_error(
              "There must be exactly one root node in the computation graph.");
        }
        if (!data->is_root()) {
          for (const auto &usage : data->usages()) {
            const auto &results = usage->results();
            frontier.insert(frontier.end(), results.begin(), results.end());
          }
        }
      }
    }
  }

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
  auto backward() const -> void {
    if (requires_backward_.empty()) {
      throw std::logic_error(
          "Cannot perform a backward pass on a compute graph "
          "that does not require it.");
    }

    // Initialize the derivative of the root with respect to itself.
    init_root_derivative_();

    // When we visit a node, we backpropagate into its parents.
    // We only need to visit nodes that have ancestors.
    // Therefore, if the root is a leaf, we can return early.
    // In the frontier below, we only consider nodes that have ancestors.
    if (root_->is_leaf()) {
      return;
    }

    // Topological ordering from the root to the leaves.
    std::unordered_map<ComputeGraphData<T> *, size_t> in_degree_by_data;

    for (const auto &data : requires_backward_) {
      if (!data->is_leaf()) {
        in_degree_by_data[data.get()] = data->usages().size();
      }
    }

    std::vector<ComputeGraphData<T> *> frontier;
    frontier.push_back(root_.get());

    while (!frontier.empty()) {
      auto *data = frontier.back();
      frontier.pop_back();
      for (const auto &parent : data->creator()->operands()) {
        if (!requires_backward(parent)) {
          continue;
        }
        data->creator()->invoke_backward_into(parent);
        if (parent->is_leaf()) {
          continue;
        }
        in_degree_by_data[parent.get()]--;
        if (in_degree_by_data[parent.get()] == 0) {
          frontier.push_back(parent.get());
        }
      }
      data->zero_grad();
    }
  }

  // Root of the compute graph.
  //
  // The root is the data node that is the result of the forward pass.
  [[nodiscard]] auto root() const -> std::shared_ptr<ComputeGraphData<T>> {
    return root_;
  }

  // Parameters of the graph.
  //
  // Parameters are data nodes that are inputs to the forward pass and require
  // a gradient during the backward pass.
  [[nodiscard]] auto parameters() const
      -> std::vector<std::shared_ptr<ComputeGraphData<T>>> {
    return parameters_;
  }

  // Returns whether the given data node is required during the backward pass.
  [[nodiscard]] auto
  requires_backward(const std::shared_ptr<ComputeGraphData<T>> &data) const
      -> bool {
    // TODO: consider if the node is not in the graph
    if (!data) {
      throw std::invalid_argument("The provided node must not be null.");
    }
    return requires_backward_.contains(data);
  }

  // Reset the compute graph for the next forward pass.
  //
  // The gradients of the leaf data nodes requiring a backward pass are
  // reset to zero. The links between all nodes in the graph are removed.
  //
  // The compute graph should be reset before the next forward pass.
  auto reset() -> void {
    // DFS from the root to the leaves.
    // At each data node, detach the node.
    // If the data node is a leaf and requires a gradient, zero the gradient.
    // At each operation, detach the operation.
    std::vector<std::shared_ptr<ComputeGraphData<T>>> frontier;
    frontier.push_back(root_);
    while (!frontier.empty()) {
      auto data = frontier.back();
      frontier.pop_back();
      if (data->is_leaf() && data->requires_backward()) {
        // Non-leaf data nodes have their gradients zeroed during the backward
        // pass.
        data->zero_grad();
      }
      if (!data->is_leaf()) {
        const auto &operands = data->creator()->operands();
        frontier.insert(frontier.end(), operands.begin(), operands.end());
        data->creator()->detach();
      }
      data->detach();
    }
  }

private:
  // Root of the compute graph.
  std::shared_ptr<ComputeGraphData<T>> root_;

  // Handler for initializing the derivative of the root with respect to itself.
  std::function<void()> init_root_derivative_;

  // Contains the data nodes that are required during the backward pass.
  std::unordered_set<std::shared_ptr<ComputeGraphData<T>>> requires_backward_;

  // Contains the parameters of the compute graph.
  std::vector<std::shared_ptr<ComputeGraphData<T>>> parameters_;
};

// ComputeGraphOperation represents an operation in the compute graph.
//
// An operation takes one or more operands and produces one or more results.
template <typename T> class ComputeGraphOperation {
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
      std::pair<std::shared_ptr<ComputeGraphData<T>>, std::function<void()>>;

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
  ComputeGraphOperation(
      Private /*unused*/,
      std::initializer_list<OperandWithBackwardHandler>
          operands_with_backward_handlers,
      std::initializer_list<std::shared_ptr<ComputeGraphData<T>>> results)
      : backward_handler_by_operand_(operands_with_backward_handlers.begin(),
                                     operands_with_backward_handlers.end()),
        results_(results.begin(), results.end()) {
    for (const auto &[operand, backward_handler] :
         backward_handler_by_operand_) {
      if (!operand.lock()) {
        throw std::invalid_argument("Operands must not be null.");
      }
    }
    for (const auto &result : results_) {
      if (!result.lock()) {
        throw std::invalid_argument("Results must not be null.");
      }
    }
    results_data_.reserve(results.size());
    for (const auto &result : results) {
      results_data_.push_back(result->data());
    }
  }

  // Create a new operation with the given operands, backward handlers, and
  // results.
  //
  // The operands and results are linked to the new operation.
  static auto
  create(std::initializer_list<OperandWithBackwardHandler>
             operands_with_backward_handlers,
         std::initializer_list<std::shared_ptr<ComputeGraphData<T>>> results)
      -> std::shared_ptr<ComputeGraphOperation> {
    auto operation = std::make_shared<ComputeGraphOperation>(
        Private(), operands_with_backward_handlers, results);
    for (const auto &[operand, backward_handler] :
         operands_with_backward_handlers) {
      operand->operand_of(operation);
    }
    for (const auto &result : results) {
      result->result_of(operation);
    }
    return operation;
  }

  // Get the operands of this operation.
  [[nodiscard]] auto operands() const
      -> std::vector<std::shared_ptr<ComputeGraphData<T>>> {
    std::vector<std::shared_ptr<ComputeGraphData<T>>> result;
    for (const auto &pair : backward_handler_by_operand_) {
      if (auto operand = pair.first.lock()) {
        result.push_back(operand);
      }
    }
    return result;
  }

  // Get the results of this operation.
  [[nodiscard]] auto results() const
      -> std::vector<std::shared_ptr<ComputeGraphData<T>>> {
    std::vector<std::shared_ptr<ComputeGraphData<T>>> result;
    for (const auto &weak_result : results_) {
      if (auto shared_result = weak_result.lock()) {
        result.push_back(shared_result);
      }
    }
    return result;
  }

  // Invoke the backward handler for the given operand.
  auto invoke_backward_into(
      const std::shared_ptr<ComputeGraphData<T>> &operand) const -> void {
    if (!operand) {
      throw std::invalid_argument("The provided operand must not be null.");
    }
    const auto &backward_handler = backward_handler_by_operand_.at(operand);
    // The backward handler is permitted to be null.
    if (backward_handler) {
      backward_handler();
    }
  }

  // Detach the operation from its associated data nodes.
  auto detach() -> void {
    backward_handler_by_operand_.clear();
    results_.clear();
  }

private:
  // The backward handlers and operands of this operation.
  //
  // During the forward pass, execution flows from operands to results.
  //
  // Use a map instead of an unordered_map as weak_ptr is not hashable.
  // TODO: try using owner_hash to hash the weak_ptr in C++ 26.
  // The number of operands is expected to be small, so a map may be
  // more efficient than an unordered_map anyway.
  std::map<std::weak_ptr<ComputeGraphData<T>>, std::function<void()>,
           std::owner_less<std::weak_ptr<ComputeGraphData<T>>>>
      backward_handler_by_operand_;

  // The results of this operation.
  //
  // During the forward pass, execution flows from operands to results.
  std::vector<std::weak_ptr<ComputeGraphData<T>>> results_;

  // The data represented by the results of this operation.
  //
  // These shared pointers keep the data alive, thereby keeping
  // the result data nodes alive. See the ComputeGraph documentation
  // for more details on the ownership model.
  std::vector<std::shared_ptr<T>> results_data_;
};

// ComputeGraphData represents a data node in the compute graph.
template <typename T> class ComputeGraphData {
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

  // Constructs a compute graph data node with the given data and zero gradient
  // handler.
  //
  // The zero gradient handler is responsible for zeroing the gradient of the
  // data node.
  ComputeGraphData(Private /*unused*/, std::shared_ptr<T> data,
                   std::function<void()> zero_grad_handler)
      : data_(std::move(data)),
        zero_grad_handler_(std::move(zero_grad_handler)) {
    if (!data_.lock()) {
      throw std::invalid_argument("The provided data must not be null.");
    }
  }

  // Create a new data node with the given data and zero gradient handler.
  //
  // The zero gradient handler is responsible for zeroing the gradient of the
  // data node.
  static auto create(std::shared_ptr<T> data,
                     std::function<void()> zero_grad_handler)
      -> std::shared_ptr<ComputeGraphData> {
    return std::make_shared<ComputeGraphData>(Private(), std::move(data),
                                              std::move(zero_grad_handler));
  }

  // Register this data node as an operand of the given operation.
  auto operand_of(std::shared_ptr<ComputeGraphOperation<T>> operation) -> void {
    if (!operation) {
      throw std::invalid_argument("The provided operation must not be null.");
    }
    operand_of_.push_back(std::move(operation));
  }

  // Register this data node as the result of the given operation.
  //
  // If the data node has been marked as either being required or not
  // required during the backward pass, a logic error is thrown.
  //
  // The data node must not already be the result of a different operation.
  auto result_of(std::shared_ptr<ComputeGraphOperation<T>> operation) -> void {
    if (!operation) {
      throw std::invalid_argument("The provided operation must not be null.");
    }
    auto result_of = result_of_.lock();
    if (result_of && result_of != operation) {
      throw std::logic_error(
          "The data node is already a result of an operator.");
    }
    if (maybe_requires_backward_) {
      throw std::logic_error(
          "A data node that is marked as either being required or not required "
          "during the backward pass must be a leaf.");
    }
    result_of_ = std::move(operation);
  }

  // Set whether the data node is required during the backward pass.
  //
  // If the data node is not a leaf, a logic error is thrown.
  auto set_requires_backward(bool requires_backward) -> void {
    if (!is_leaf()) {
      throw std::logic_error(
          "A data node must be a leaf to be marked as either being required or "
          "not required during the backward pass.");
    }
    maybe_requires_backward_ = requires_backward;
  }

  // Check whether the data node is required during the backward pass.
  //
  // If the data node is not a leaf, a logic error is thrown.
  // If a leaf does not have a requires_backward_ value set, it is assumed to be
  // false.
  [[nodiscard]] auto requires_backward() const -> bool {
    if (!is_leaf()) {
      throw std::logic_error(
          "A data node must be a leaf to be marked as either being required or "
          "not required during the backward pass.");
    }
    return maybe_requires_backward_.value_or(false);
  }

  // Get the operations that this node is an operand of.
  [[nodiscard]] auto usages() const
      -> std::vector<std::shared_ptr<ComputeGraphOperation<T>>> {
    return operand_of_;
  }

  // Get the operation that this node is a result of.
  [[nodiscard]] auto creator() const
      -> std::shared_ptr<ComputeGraphOperation<T>> {
    return result_of_.lock();
  }

  // Whether the data node is a leaf.
  [[nodiscard]] auto is_leaf() const -> bool { return !result_of_.lock(); }

  // Whether the data node is a root.
  [[nodiscard]] auto is_root() const -> bool { return operand_of_.empty(); }

  // Detach the data node from its associated operations.
  auto detach() -> void {
    result_of_.reset();
    operand_of_.clear();
  }

  // Zero the gradient of the data node.
  auto zero_grad() -> void {
    // The zero gradient handler is permitted to be null.
    if (zero_grad_handler_) {
      zero_grad_handler_();
    }
  }

  // The data that this node represents.
  [[nodiscard]] auto data() const -> std::shared_ptr<T> { return data_.lock(); }

private:
  // The operations that this node is an operand of.
  //
  // During the forward pass, execution flows from operands to results.
  std::vector<std::shared_ptr<ComputeGraphOperation<T>>> operand_of_;

  // The operation that this node is a result of.
  //
  // During the forward pass, execution flows from operands to results.
  std::weak_ptr<ComputeGraphOperation<T>> result_of_;

  // Whether the data node is required during the backward pass.
  //
  // Only leaves are permitted to have a requires_backward_ value set.
  // If a leaf does not have a requires_backward_ value set, it is assumed to be
  // false.
  std::optional<bool> maybe_requires_backward_;

  // The handler that is invoked to zero the gradient of the data node.
  std::function<void()> zero_grad_handler_;

  // The data that this node represents.
  //
  // The data should have a shared pointer to this node.
  // A weak pointer is used back to the data to avoid a cycle.
  std::weak_ptr<T> data_;
};
