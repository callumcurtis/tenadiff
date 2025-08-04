#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compute_graph.hpp"

ComputeGraph::ComputeGraph(std::shared_ptr<ComputeGraphData> root,
                           std::function<void()> init_root_derivative)
    : root_(std::move(root)),
      init_root_derivative_(std::move(init_root_derivative)) {
  if (!root_) {
    throw std::invalid_argument(
        "The starting node of a compute graph must not be null.");
  }
  if (!init_root_derivative_) {
    throw std::invalid_argument(
        "The handler for initializing the derivative of the root with respect "
        "to itself must not be null.");
  }
  if (!root_->is_root()) {
    throw std::invalid_argument(
        "The starting node of a compute graph must be a root node.");
  }

  // Populate leaves_ using DFS from the root to the leaves.
  std::vector<std::shared_ptr<ComputeGraphData>> frontier;
  frontier.push_back(root_);
  while (!frontier.empty()) {
    auto data = frontier.back();
    frontier.pop_back();

    if (data->is_leaf()) {
      leaves_.push_back(data);
    } else {
      const auto &operands = data->creator()->operands();
      frontier.insert(frontier.begin(), operands.begin(), operands.end());
    }
  }

  // Populate requires_backward_ using DFS from each of the leaves to the root.
  // At the same time, check that there is exactly one root node.
  for (const auto &leaf : leaves_) {
    std::vector<std::shared_ptr<ComputeGraphData>> frontier;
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

auto ComputeGraph::backward() const -> void {
  if (requires_backward_.empty()) {
    throw std::logic_error("Cannot perform a backward pass on a compute graph "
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
  std::unordered_map<ComputeGraphData *, size_t> in_degree_by_data;

  for (const auto &data : requires_backward_) {
    if (!data->is_leaf()) {
      in_degree_by_data[data.get()] = data->usages().size();
    }
  }

  std::vector<ComputeGraphData *> frontier;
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

auto ComputeGraph::root() const -> std::shared_ptr<ComputeGraphData> {
  return root_;
}

auto ComputeGraph::leaves() const
    -> std::vector<std::shared_ptr<ComputeGraphData>> {
  return leaves_;
}

auto ComputeGraph::requires_backward(
    const std::shared_ptr<ComputeGraphData> &data) const -> bool {
  // TODO: consider if the node is not in the graph
  if (!data) {
    throw std::invalid_argument("The provided node must not be null.");
  }
  return requires_backward_.contains(data);
}

auto ComputeGraph::reset() -> void {
  // DFS from the root to the leaves.
  // At each data node, detach the node.
  // If the data node is a leaf and requires a gradient, zero the gradient.
  // At each operation, detach the operation.
  std::vector<std::shared_ptr<ComputeGraphData>> frontier;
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

auto ComputeGraphOperation::operands() const
    -> std::vector<std::shared_ptr<ComputeGraphData>> {
  return backward_handler_by_operand_ | std::views::keys |
         std::ranges::to<std::vector>();
}

auto ComputeGraphOperation::results() const
    -> std::vector<std::shared_ptr<ComputeGraphData>> {
  return results_;
}

auto ComputeGraphOperation::invoke_backward_into(
    const std::shared_ptr<ComputeGraphData> &operand) const -> void {
  if (!operand) {
    throw std::invalid_argument("The provided operand must not be null.");
  }
  const auto &backward_handler = backward_handler_by_operand_.at(operand);
  // The backward handler is permitted to be null.
  if (backward_handler) {
    backward_handler();
  }
}

auto ComputeGraphOperation::detach() -> void {
  backward_handler_by_operand_.clear();
  results_.clear();
}

auto ComputeGraphOperation::create(
    std::initializer_list<OperandWithBackwardHandler>
        operands_with_backward_handlers,
    std::initializer_list<std::shared_ptr<ComputeGraphData>> results)
    -> std::shared_ptr<ComputeGraphOperation> {
  auto operation = std::make_shared<ComputeGraphOperation>(
      Private(), operands_with_backward_handlers, results);
  for (const auto &[operand, backward_handler] :
       operation->backward_handler_by_operand_) {
    operand->operand_of(operation);
  }
  for (const auto &result : results) {
    result->result_of(operation);
  }
  return operation;
}

ComputeGraphOperation::ComputeGraphOperation(
    Private /*unused*/,
    std::initializer_list<OperandWithBackwardHandler>
        operands_with_backward_handlers,
    std::initializer_list<std::shared_ptr<ComputeGraphData>> results)
    : backward_handler_by_operand_(operands_with_backward_handlers.begin(),
                                   operands_with_backward_handlers.end()),
      results_(results) {
  for (const auto &[operand, backward_handler] : backward_handler_by_operand_) {
    if (!operand) {
      throw std::invalid_argument("Operands must not be null.");
    }
  }
  for (const auto &result : results_) {
    if (!result) {
      throw std::invalid_argument("Results must not be null.");
    }
  }
}

ComputeGraphData::ComputeGraphData(Private /*unused*/,
                                   std::function<void()> zero_grad_handler)
    : zero_grad_handler_(std::move(zero_grad_handler)) {}

auto ComputeGraphData::create() -> std::shared_ptr<ComputeGraphData> {
  return create(nullptr);
}

auto ComputeGraphData::create(std::function<void()> zero_grad_handler)
    -> std::shared_ptr<ComputeGraphData> {
  return std::make_shared<ComputeGraphData>(Private(),
                                            std::move(zero_grad_handler));
}

auto ComputeGraphData::operand_of(
    std::shared_ptr<ComputeGraphOperation> operation) -> void {
  if (!operation) {
    throw std::invalid_argument("The provided operation must not be null.");
  }
  operand_of_.push_back(std::move(operation));
}

auto ComputeGraphData::result_of(
    std::shared_ptr<ComputeGraphOperation> operation) -> void {
  if (!operation) {
    throw std::invalid_argument("The provided operation must not be null.");
  }
  if (result_of_ && result_of_ != operation) {
    throw std::logic_error("The data node is already a result of an operator.");
  }
  if (maybe_requires_backward_) {
    throw std::logic_error(
        "A data node that is marked as either being required or not required "
        "during the backward pass must be a leaf.");
  }
  result_of_ = std::move(operation);
}

auto ComputeGraphData::set_requires_backward(bool requires_backward) -> void {
  if (result_of_) {
    throw std::logic_error(
        "A data node must be a leaf to be marked as either being required or "
        "not required during the backward pass.");
  }
  maybe_requires_backward_ = requires_backward;
}

auto ComputeGraphData::requires_backward() const -> bool {
  if (!is_leaf()) {
    throw std::logic_error(
        "A data node must be a leaf to be marked as either being required or "
        "not required during the backward pass.");
  }
  return maybe_requires_backward_.value_or(false);
}

auto ComputeGraphData::usages() const
    -> std::vector<std::shared_ptr<ComputeGraphOperation>> {
  return operand_of_;
}

auto ComputeGraphData::creator() const
    -> std::shared_ptr<ComputeGraphOperation> {
  return result_of_;
}

auto ComputeGraphData::is_leaf() const -> bool { return !result_of_; }

auto ComputeGraphData::is_root() const -> bool { return operand_of_.empty(); }

auto ComputeGraphData::detach() -> void {
  result_of_ = nullptr;
  operand_of_.clear();
}

auto ComputeGraphData::zero_grad() -> void {
  // The zero gradient handler is permitted to be null.
  if (zero_grad_handler_) {
    zero_grad_handler_();
  }
}
