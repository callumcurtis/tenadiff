// Fit a line.
//
// Usage:
//   line <bias> <slope>
//
// The line is defined by the bias and slope.
//   y = bias + slope * x
//
// We sample points from the line and fit our learned bias and slope
// parameters to the sampled points in mini-batches.
//
// Stochastic gradient descent with mean squared error loss is used to
// optimize the bias and slope parameters.
//
// During training, the loss, learned bias, and learned slope are reported
// regularly to stdout.

#include <exception>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tenodiff/loss.hpp>
#include <tenodiff/optimizer.hpp>
#include <tenodiff/tensor.hpp>

auto main(int argc, char *argv[]) -> int {
  try {
    // Configuration.
    const auto args = std::span(argv, argc);

    if (args.size() < 3) {
      throw std::runtime_error("Usage: " + std::string(args[0]) +
                               " <bias> <slope>");
    }

    const int max_batches = 10'000;
    const int batch_size = 100;
    const double initial_bias = 0.01;
    const double initial_slope = -0.03;
    const double actual_bias = std::stod(args[1]);
    const double actual_slope = std::stod(args[2]);
    const double acceptable_mse = 1e-4;
    const int min_consecutive_batches_with_acceptable_mse = 100;
    const double learning_rate = 0.2;
    const int report_loss_every_n_batches = 10;

    // Sampling.
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> uniform_distribution(-1.0, 1.0);

    // Samples a random x and y pair from the actual line.
    //
    // The x value will be used as the input to the model.
    // The y value will be used as the target.
    auto get_sample = [actual_bias, actual_slope, &uniform_distribution,
                       &rng]() {
      const auto x = uniform_distribution(rng);
      const auto y = actual_bias + (actual_slope * x);
      return std::make_pair(x, y);
    };

    // Samples a batch of x and y pairs from the actual line.
    //
    // The inputs to the model consist of the x values of the sampled points.
    // The targets are the y values of the sampled points.
    auto get_batch = [get_sample, batch_size]() {
      std::vector<double> inputs;
      std::vector<double> targets;
      for (auto i = 0; i < batch_size; ++i) {
        const auto [x, y] = get_sample();
        inputs.push_back(x);
        targets.push_back(y);
      }
      return std::make_pair(
          Tensor<double>::create({batch_size}, std::move(inputs)),
          Tensor<double>::create({batch_size}, std::move(targets)));
    };

    // Model.
    //
    // The parameters of the model are `bias` and `slope`.
    //
    // `bias_broadcasted`, `slope_broadcasted`, `mul_out`, and `add_out` are
    // used to store intermediate results during the forward and backward
    // passes.
    auto bias = Tensor<double>::create({1}, {initial_bias});
    bias->set_requires_grad(true);
    auto slope = Tensor<double>::create({1}, {initial_slope});
    slope->set_requires_grad(true);
    auto bias_broadcasted = Tensor<double>::create({batch_size});
    auto slope_broadcasted = Tensor<double>::create({batch_size});
    auto mul_out = Tensor<double>::create({batch_size});
    auto add_out = Tensor<double>::create({batch_size});

    // Loss.
    auto mse = MeanSquaredErrorLoss<double>(Shape{batch_size});

    // Optimizer.
    auto optimizer = SGD<double>(learning_rate);

    // Training.
    int consecutive_batches_with_acceptable_mse = 0;
    for (auto i = 0; i < max_batches; ++i) {
      auto [inputs, targets] = get_batch();

      // The bias and slope parameters must be broadcasted to match the shape
      // of the inputs.
      //   predictions = bias.broadcast() + slope.broadcast() * inputs
      bias->broadcast(*bias_broadcasted);
      slope->broadcast(*slope_broadcasted);
      inputs->mul(*slope_broadcasted, *mul_out);
      auto &predictions = mul_out->add(*bias_broadcasted, *add_out);

      auto &loss = mse(MeanSquaredErrorLoss<double>::Predictions(predictions),
                       MeanSquaredErrorLoss<double>::Targets(*targets));

      auto compute_graph = loss.compute_graph();
      compute_graph.backward();
      optimizer.step(compute_graph);

      if (loss.at({0}) <= acceptable_mse) {
        ++consecutive_batches_with_acceptable_mse;
      } else {
        consecutive_batches_with_acceptable_mse = 0;
      }

      if (consecutive_batches_with_acceptable_mse >=
          min_consecutive_batches_with_acceptable_mse) {
        std::cout << "----------------------------------------" << "\n";
        std::cout << "Converged after " << i << " batches." << "\n";
        std::cout << "Loss: " << loss.at({0}) << "\n";
        std::cout << "Bias: " << bias->at({0}) << "\n";
        std::cout << "Slope: " << slope->at({0}) << "\n";
        return 0;
      }

      if (i % report_loss_every_n_batches == 0) {
        std::cout << "Batch " << i << " | Loss: " << loss.at({0})
                  << " | Bias: " << bias->at({0})
                  << " | Slope: " << slope->at({0}) << "\n";
      }

      compute_graph.reset();
    }
    std::cout << "----------------------------------------" << "\n";
    std::cout << "Reached max batches before convergence." << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
