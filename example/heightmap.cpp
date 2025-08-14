#include <algorithm>
#include <array>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nanonet/linear.hpp>
#include <nanonet/loss.hpp>
#include <nanonet/optimizer.hpp>
#include <nanonet/shape.hpp>
#include <nanonet/tensor.hpp>

class PGM {
public:
  static auto read(const std::string &filename)
      -> std::shared_ptr<Tensor<int>> {
    std::ifstream file(filename);

    if (!file.is_open()) {
      throw std::runtime_error("Could not open file " + filename);
    }

    std::string line;
    std::getline(file, line);
    if (line != "P2") {
      throw std::runtime_error("File is not a valid PGM (P2) file.");
    }

    std::getline(file, line);
    std::stringstream string_stream(line);
    int width = 0;
    int height = 0;
    string_stream >> width >> height;

    if (width <= 0 || height <= 0) {
      throw std::runtime_error("Invalid image dimensions in PGM header.");
    }

    int max_pixel_value = 0;
    file >> max_pixel_value;
    if (max_pixel_value != max_pixel_value_) {
      throw std::runtime_error(
          "Invalid max pixel value in PGM header. Expected " +
          std::to_string(max_pixel_value_) + " but got " +
          std::to_string(max_pixel_value));
    }

    std::vector<int> image(static_cast<dimension_size_t>(height * width));
    for (dimension_size_t y = 0; std::cmp_less(y, height); ++y) {
      for (dimension_size_t x = 0; std::cmp_less(x, width); ++x) {
        if (!(file >> image[(y * width) + x])) {
          throw std::runtime_error("Malformed PGM pixel data.");
        }
      }
    }

    file.close();
    return Tensor<int>::create({static_cast<dimension_size_t>(height),
                                static_cast<dimension_size_t>(width)},
                               std::move(image));
  }

  static auto write(const std::string &filename, const Tensor<int> &image)
      -> void {
    if (image.shape().numdim() != 2) {
      throw std::runtime_error("Image data is not 2D.");
    }

    if (image.shape().numel() == 0) {
      throw std::runtime_error("Image data is empty, cannot write PGM file.");
    }

    std::ofstream file(filename);
    if (!file.is_open()) {
      throw std::runtime_error("Could not open file " + filename +
                               " for writing.");
    }

    const auto height = image.shape().at(0);
    const auto width = image.shape().at(1);

    file << "P2" << '\n';
    file << width << " " << height << '\n';
    file << max_pixel_value_ << '\n';

    for (dimension_size_t y = 0; y < height; ++y) {
      for (dimension_size_t x = 0; x < width; ++x) {
        file << image.at({y, x}) << (x == width - 1 ? "" : " ");
      }
      file << '\n';
    }

    file.close();
  }

  [[nodiscard]] static auto max_pixel_value() -> int {
    return max_pixel_value_;
  }

private:
  static constexpr int max_pixel_value_ = 255;
};

namespace {

auto get_scaled_inputs_and_targets(const Tensor<int> &image,
                                   int max_pixel_value)
    -> std::pair<std::shared_ptr<Tensor<double>>,
                 std::shared_ptr<Tensor<double>>> {
  std::vector<double> inputs(image.shape().numel() * 2);
  std::vector<double> targets(image.shape().numel());
  for (auto i = 0; i < image.shape().at(0); ++i) {
    for (auto j = 0; j < image.shape().at(1); ++j) {
      inputs[(i * image.shape().at(1) * 2) +
             (static_cast<dimension_size_t>(j * 2))] =
          i / static_cast<double>(image.shape().at(0) - 1) * 2 - 1;
      inputs[(i * image.shape().at(1) * 2) +
             (static_cast<dimension_size_t>(j * 2)) + 1] =
          j / static_cast<double>(image.shape().at(1) - 1) * 2 - 1;
      targets[(i * image.shape().at(1)) + j] =
          (image.at({static_cast<dimension_size_t>(i),
                     static_cast<dimension_size_t>(j)}) /
           static_cast<double>(max_pixel_value) * 2) -
          1;
    }
  }
  return std::make_pair(
      Tensor<double>::create({image.shape().numel(), 2}, std::move(inputs)),
      Tensor<double>::create({image.shape().numel(), 1}, std::move(targets)));
}

auto get_scaled_output(Shape shape, const Tensor<double> &output,
                       int max_pixel_value) -> std::shared_ptr<Tensor<int>> {
  std::vector<int> output_vec(output.shape().numel());
  for (auto i = 0; i < output.shape().numel(); ++i) {
    output_vec[i] = static_cast<int>(
        (output.at({static_cast<dimension_size_t>(i), 0}) + 1) / 2 *
        max_pixel_value);
  }
  return Tensor<int>::create(std::move(shape), std::move(output_vec));
}

} // namespace

auto main(int argc, char *argv[]) -> int {
  try {
    const auto args = std::span(argv, argc);

    if (argc < 3) {
      throw std::runtime_error("Usage: " + std::string(args[0]) +
                               " <input_file> <output_dir>");
    }

    const std::string input_file = args[1];
    const std::string output_dir = args[2];

    if (output_dir.empty() || output_dir.back() != '/') {
      throw std::runtime_error("Output directory must end with a slash.");
    }

    const auto image = PGM::read(input_file);
    auto [inputs, targets] =
        get_scaled_inputs_and_targets(*image, PGM::max_pixel_value());

    const int max_batches = 5000;
    const dimension_size_t batch_size = inputs->shape().at(0);
    const double learning_rate = 0.05;
    const double momentum = 0.9;
    const int report_loss_every_n_batches = 10;
    const int report_pgm_growth_rate = 10;
    const int report_pgm_every_n_batches_initial = 1;
    const int report_pgm_every_n_batches_max = 100;
    const auto hidden_layer_sizes =
        std::array<dimension_size_t, 3>{128, 64, 32};

    // Model.
    auto lin1 = Linear<double>(batch_size, 2, hidden_layer_sizes[0]);
    auto lin1relu =
        Tensor<double>::create(Shape{batch_size, hidden_layer_sizes[0]});
    auto lin2 = Linear<double>(batch_size, hidden_layer_sizes[0],
                               hidden_layer_sizes[1]);
    auto lin2relu =
        Tensor<double>::create(Shape{batch_size, hidden_layer_sizes[1]});
    auto lin3 = Linear<double>(batch_size, hidden_layer_sizes[1],
                               hidden_layer_sizes[2]);
    auto lin3relu =
        Tensor<double>::create(Shape{batch_size, hidden_layer_sizes[2]});
    auto lin4 = Linear<double>(batch_size, hidden_layer_sizes[2], 1);

    // Loss.
    auto mse = MeanSquaredErrorLoss<double>(Shape{batch_size, 1});

    // Optimizer.
    auto optimizer = SGDWithMomentum<double>(
        SGDWithMomentum<double>::LearningRate(learning_rate),
        SGDWithMomentum<double>::Momentum(momentum));

    // Training.
    int report_pgm_every_n_batches = report_pgm_every_n_batches_initial;
    for (auto i = 0; i < max_batches; ++i) {
      lin1(*inputs).relu(*lin1relu);
      lin2(*lin1relu).relu(*lin2relu);
      lin3(*lin2relu).relu(*lin3relu);
      auto &predictions = lin4(*lin3relu);
      auto &loss = mse(MeanSquaredErrorLoss<double>::Predictions(predictions),
                       MeanSquaredErrorLoss<double>::Targets(*targets));

      auto compute_graph = loss.compute_graph();
      compute_graph.backward();
      optimizer.step(compute_graph);

      if (i % report_loss_every_n_batches == 0) {
        std::cout << "Batch " << i << " | Loss: " << loss.at({0}) << "\n"
                  << std::flush;
      }

      if (i > report_pgm_every_n_batches * report_pgm_growth_rate) {
        report_pgm_every_n_batches =
            std::min(report_pgm_every_n_batches * report_pgm_growth_rate,
                     report_pgm_every_n_batches_max);
      }

      if (i % report_pgm_every_n_batches == 0) {
        PGM::write(output_dir + "batch_" + std::to_string(i) + ".pgm",
                   *get_scaled_output(image->shape(), predictions,
                                      PGM::max_pixel_value()));
      }

      compute_graph.reset();
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
