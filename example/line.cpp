#include <exception>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

#include <nanonet/loss.hpp>
#include <nanonet/optimizer.hpp>
#include <nanonet/tensor.hpp>

auto main() -> int {
  // Fit a line.
  //
  // The line is defined by a bias and a slope.
  // We sample points from the line and fit our learned bias and slope
  // parameters to the sampled points.

  try {
    // Configuration.
    const int max_batches = 10'000;
    const int batch_size = 100;
    const double initial_bias = 0.01;
    const double initial_slope = -0.03;
    const double actual_bias = 0.86;
    const double actual_slope = 4.3;
    const double acceptable_mse = 1e-4;
    const int min_consecutive_batches_with_acceptable_mse = 100;
    const double learning_rate = 0.2;
    const int report_loss_every_n_batches = 10;

    // Sampling.
    std::random_device random_device;
    std::uniform_real_distribution<double> uniform_distribution(-1.0, 1.0);

    auto get_sample = [actual_bias, actual_slope, &uniform_distribution,
                       &random_device]() {
      const auto x = // NOLINT(readability-identifier-length)
          uniform_distribution(random_device);
      const auto y = actual_bias + // NOLINT(readability-identifier-length)
                     (actual_slope * x);
      return std::make_pair(x, y);
    };

    auto get_batch = [get_sample, batch_size]() {
      std::vector<double> inputs;
      std::vector<double> targets;
      for (auto i = 0; i < batch_size; ++i) {
        const auto [x, y] = // NOLINT(readability-identifier-length)
            get_sample();
        inputs.push_back(x);
        targets.push_back(y);
      }
      return std::make_pair(
          Tensor<double>::create({batch_size}, std::move(inputs)),
          Tensor<double>::create({batch_size}, std::move(targets)));
    };

    // Parameters.
    auto bias = Tensor<double>::create({1}, {initial_bias});
    bias->set_requires_grad(true);
    auto slope = Tensor<double>::create({1}, {initial_slope});
    slope->set_requires_grad(true);

    // Loss.
    auto mse = MeanSquaredErrorLoss<double>(Shape{batch_size});

    // Optimizer.
    auto optimizer = SGD<double>(learning_rate);

    // Training.
    int consecutive_batches_with_acceptable_mse = 0;
    for (auto i = 0; i < max_batches; ++i) {
      auto [inputs, targets] = get_batch();
      auto broadcast_bias = Tensor<double>::create({batch_size});
      auto broadcast_slope = Tensor<double>::create({batch_size});
      auto mul_output = Tensor<double>::create({batch_size});
      auto add_output = Tensor<double>::create({batch_size});

      bias->broadcast(*broadcast_bias);
      slope->broadcast(*broadcast_slope);
      inputs->mul(*broadcast_slope, *mul_output);
      mul_output->add(*broadcast_bias, *add_output);
      auto &loss = mse(MeanSquaredErrorLoss<double>::Predictions(*add_output),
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
