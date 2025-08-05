#include <catch2/catch_all.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "linear.hpp"
#include "loss.hpp"
#include "tensor.hpp"

TEST_CASE("multi-class classifier forward and backward pass") {
  // Architecture:
  // - Linear (32, 16)
  // - ReLU
  // - Linear (16, 8)
  // - ReLU
  // - Linear (8, 4)
  // - CrossEntropyLoss
  //
  // Perform a single forward and backward pass with hard-coded inputs and
  // targets.
  // Use a batch size of 3.

  const dimension_size_t batch_size = 3;
  const dimension_size_t i_dim = 32;
  const dimension_size_t h1_dim = 16;
  const dimension_size_t h2_dim = 8;
  const dimension_size_t o_dim = 4;

  auto inputs = Tensor<double>::create(
      Shape{batch_size, i_dim},
      std::vector<double>{
          -1.3925e-01, 8.7893e-01,  -3.4438e-01, -1.2527e-01, -8.4756e-01,
          8.6326e-04,  -8.5128e-01, 2.8559e-01,  -4.0986e-01, -3.0478e-01,
          3.0879e-02,  -4.7160e-01, -5.5172e-01, 5.4832e-01,  1.2661e+00,
          -2.0513e+00, 2.8629e-01,  7.6620e-01,  5.1900e-01,  6.9624e-01,
          8.3514e-01,  -2.2283e-01, 2.4369e-01,  -3.8061e-01, -2.7614e-01,
          -1.1406e+00, -3.0663e-01, 8.6154e-02,  6.4751e-02,  -4.1157e-01,
          -1.0230e+00, 1.7422e+00,  1.3382e-01,  -4.0032e-01, -1.0403e+00,
          3.1743e-01,  -1.0657e+00, 8.5464e-01,  -7.7922e-01, 8.7934e-01,
          1.0374e-01,  7.5831e-01,  -6.1686e-01, -6.5049e-01, -7.1944e-01,
          1.4552e+00,  -2.3133e+00, 9.4042e-01,  -8.5171e-01, -1.5900e+00,
          -2.3615e-01, -7.8212e-01, -1.6833e-02, 7.9864e-01,  -1.5166e+00,
          -1.7977e-01, 6.0227e-01,  3.2002e-01,  -2.9200e-02, -1.2798e-01,
          -1.2477e-01, -1.9872e-01, -3.3493e-01, -8.4203e-01, -2.2012e-01,
          -6.4713e-01, 5.2355e-01,  1.4226e+00,  -1.0838e+00, -9.2467e-01,
          1.5387e+00,  1.9444e-01,  -2.5181e-02, 1.3648e-01,  -1.3806e-01,
          1.4350e+00,  -6.3866e-01, -1.8505e+00, 1.3576e-01,  9.6729e-01,
          -9.4612e-02, 9.4756e-01,  5.6353e-01,  5.2873e-01,  1.3761e+00,
          -6.4897e-01, 3.8407e-01,  4.4023e-01,  -5.4484e-01, -2.2076e-01,
          1.1918e-01,  -2.6108e-01, -7.1283e-01, -3.9326e-01, 2.9311e-01,
          -1.4442e-01});

  auto targets = Tensor<double>::create(
      Shape{batch_size, o_dim},
      std::vector<double>{0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0});

  Linear<double>::Weights weights1(Tensor<double>::create(
      Shape{i_dim, h1_dim},
      std::vector<double>{
          0.1045,  -0.1201, 0.0213,  0.1162,  -0.1521, 0.0742,  -0.0203,
          0.0533,  0.1257,  0.0848,  -0.0529, -0.0105, 0.0398,  0.0075,
          0.1323,  0.0485,  0.1157,  -0.0015, 0.1149,  0.1217,  0.1075,
          0.0543,  -0.0600, -0.0534, 0.1074,  0.1374,  -0.1321, 0.1275,
          -0.0632, 0.0858,  -0.1646, 0.0737,  -0.0919, 0.0956,  -0.1303,
          -0.0790, -0.1758, 0.1400,  0.1724,  -0.0301, -0.1381, 0.0764,
          -0.1268, -0.0011, 0.1351,  -0.0763, 0.0155,  0.0673,  -0.0436,
          -0.0376, 0.0229,  -0.1486, -0.1571, -0.1262, 0.1448,  0.1370,
          -0.0228, -0.1648, 0.0925,  0.0264,  0.1689,  0.1284,  0.1192,
          -0.0137, 0.1445,  0.1196,  -0.1515, 0.1419,  -0.0258, -0.0644,
          -0.1265, -0.0083, 0.0607,  0.0794,  -0.0060, -0.0186, -0.1438,
          0.0498,  0.1021,  -0.1112, 0.0186,  -0.0007, 0.0655,  0.1675,
          0.0488,  -0.0571, 0.0999,  -0.0562, -0.1701, 0.0929,  0.0653,
          0.0233,  0.1674,  -0.0745, -0.0656, -0.1655, 0.1524,  0.0965,
          0.0407,  0.0980,  -0.0733, 0.1028,  -0.0991, -0.1696, -0.0352,
          -0.1628, 0.0386,  0.0482,  0.1069,  -0.0129, 0.0544,  -0.0702,
          -0.0045, -0.1355, 0.1467,  0.0033,  -0.0904, -0.0630, 0.0708,
          -0.1157, 0.1245,  0.0373,  0.0621,  0.0283,  -0.1671, 0.1349,
          0.0211,  -0.1656, -0.0495, 0.1665,  -0.1216, -0.1304, 0.0262,
          0.1247,  0.0542,  0.0535,  -0.0320, -0.1340, 0.1616,  -0.1315,
          -0.0680, -0.0156, -0.0449, 0.0755,  0.0196,  -0.1348, 0.0089,
          -0.0283, 0.0760,  0.0580,  0.1551,  -0.1371, 0.1600,  0.1567,
          0.1050,  0.0230,  -0.0224, -0.0596, 0.1433,  0.1312,  0.1491,
          -0.0519, 0.1080,  0.0518,  -0.1259, 0.0031,  0.0474,  -0.1385,
          -0.0301, 0.0060,  -0.1711, 0.0318,  0.0190,  0.1078,  -0.0598,
          0.1268,  -0.0815, -0.0075, -0.0089, -0.0703, 0.0624,  0.1446,
          -0.0508, -0.1677, -0.1431, -0.1644, -0.0316, -0.0976, -0.1007,
          -0.0328, 0.0403,  0.1751,  0.1572,  -0.1360, -0.1357, 0.0603,
          0.1717,  -0.0876, 0.0647,  0.0165,  -0.0223, 0.0892,  0.0278,
          0.1479,  0.1463,  -0.0686, -0.1431, -0.1663, 0.0606,  -0.0716,
          0.1476,  0.1615,  -0.0087, 0.0451,  0.1585,  -0.0590, -0.0490,
          -0.0455, 0.0573,  -0.0647, 0.0670,  -0.0420, -0.1543, -0.1588,
          -0.0586, 0.0648,  0.1371,  -0.0166, 0.0813,  -0.1303, 0.0526,
          -0.1571, 0.0837,  0.0768,  0.1053,  0.1302,  0.0188,  0.1112,
          -0.0861, 0.1478,  0.0694,  0.0325,  0.1027,  0.0615,  0.1154,
          -0.0966, -0.1200, 0.0343,  0.0537,  -0.1039, 0.1355,  -0.1592,
          -0.0330, -0.0604, -0.1750, -0.0825, -0.1049, -0.0215, -0.0034,
          -0.0939, 0.0641,  -0.1545, -0.1576, -0.0191, 0.0710,  -0.0767,
          0.1113,  0.0419,  0.0237,  0.0231,  -0.1243, -0.1606, 0.0725,
          0.0149,  -0.1021, 0.0244,  -0.0950, -0.0844, 0.0291,  -0.0698,
          -0.0655, -0.1026, 0.0209,  -0.0921, -0.0581, 0.1079,  -0.1057,
          -0.0724, -0.1724, 0.0317,  -0.0859, -0.0237, 0.0061,  -0.0592,
          -0.0931, -0.0993, 0.1324,  -0.1382, 0.0112,  0.1569,  -0.1576,
          0.1412,  0.0586,  0.0172,  -0.1067, -0.1359, -0.1513, 0.0741,
          0.1383,  -0.1060, 0.1107,  -0.0867, 0.0667,  -0.0200, 0.0846,
          0.1339,  0.1209,  -0.1475, -0.1515, -0.0994, 0.1505,  -0.1486,
          0.0314,  0.0788,  0.1361,  -0.0083, -0.1231, 0.0142,  -0.0625,
          -0.1446, -0.0660, -0.0349, 0.1538,  0.1748,  -0.0064, -0.0189,
          0.0062,  0.0533,  -0.1466, -0.1765, -0.0545, 0.0722,  -0.0834,
          -0.0205, -0.0022, -0.0024, 0.1566,  0.0420,  -0.1600, -0.1269,
          -0.0872, -0.1094, -0.1675, -0.0086, 0.1233,  -0.0753, -0.0621,
          -0.1416, -0.0707, 0.1340,  -0.0449, -0.1708, 0.0272,  0.1716,
          -0.0074, -0.1677, 0.0336,  0.0216,  -0.0924, -0.1276, -0.1610,
          -0.0573, 0.1714,  -0.0714, -0.0938, 0.1298,  -0.0129, -0.0071,
          -0.1213, 0.1078,  -0.0479, -0.1183, 0.0686,  -0.0591, -0.1280,
          0.1222,  0.0673,  -0.1216, 0.0849,  0.1322,  0.0418,  0.0357,
          -0.0965, -0.0917, 0.1108,  -0.0766, 0.0302,  0.0114,  0.1750,
          0.0232,  -0.1681, -0.1041, 0.1510,  0.1091,  0.1266,  0.1110,
          -0.1262, 0.0559,  -0.0704, 0.1377,  0.1743,  -0.0777, -0.1611,
          0.0208,  0.0788,  -0.0626, -0.1179, -0.0372, -0.0628, 0.0107,
          0.0935,  0.1533,  0.0236,  0.1056,  0.0127,  -0.1091, -0.1265,
          0.0623,  -0.1319, 0.0435,  -0.1627, 0.1497,  0.1340,  -0.1310,
          0.0334,  0.0817,  -0.0125, 0.0023,  -0.0916, 0.1712,  -0.0240,
          -0.0433, 0.1381,  -0.1004, 0.1056,  -0.1257, -0.1403, -0.0994,
          0.0566,  -0.0955, 0.1368,  0.0526,  -0.1033, -0.0941, -0.1457,
          0.1082,  -0.0904, 0.0311,  -0.1628, -0.0157, 0.1731,  -0.0247,
          0.1133,  -0.0202, -0.0888, 0.0413,  0.0815,  -0.1012, -0.0208,
          0.1357,  0.0047,  -0.1123, 0.0380,  0.0641,  -0.0526, -0.0462,
          -0.0831, -0.1421, 0.0156,  0.1198,  -0.0033, 0.0644,  -0.0459,
          -0.1393, 0.1672,  -0.0979, 0.0414,  0.1242,  0.0556,  0.1520,
          0.1213,  0.1709,  0.1566,  0.1736,  -0.1148, -0.1738, -0.0840,
          -0.1042, -0.1013, 0.0098,  0.0221,  -0.1363, -0.1619, 0.0511,
          -0.0153, 0.0317,  0.0175,  0.0431,  -0.0613, -0.0492, -0.0463,
          -0.0641}));

  Linear<double>::Biases biases1(Tensor<double>::create(
      Shape{1, h1_dim},
      std::vector<double>{-0.0360, -0.0541, -0.0594, -0.1563, 0.0824, 0.0322,
                          -0.0800, 0.1143, 0.0287, 0.0907, 0.0151, 0.0178,
                          0.0738, 0.0142, 0.1302, -0.0767}));

  Linear<double> linear1(std::move(weights1), std::move(biases1), batch_size);
  auto activated_linear1 = Tensor<double>::create(Shape{batch_size, h1_dim});

  Linear<double>::Weights weights2(Tensor<double>::create(
      Shape{h1_dim, h2_dim},
      std::vector<double>{
          0.1293,  0.0088,  0.1697,  0.1316,  -0.0678, -0.1540, 0.0226,
          -0.0448, -0.0366, -0.1960, -0.0071, -0.0398, 0.0653,  -0.0729,
          -0.1100, 0.0796,  0.0466,  0.1214,  0.0566,  0.2165,  -0.1457,
          0.0778,  -0.2146, 0.1034,  0.0643,  0.2315,  0.1121,  0.0497,
          0.1543,  0.2439,  0.1277,  0.0195,  0.1024,  -0.1854, -0.0855,
          0.0881,  0.1665,  -0.0058, -0.1386, -0.0444, -0.0627, -0.0445,
          0.0568,  -0.2089, 0.2249,  -0.2396, -0.0041, 0.1791,  0.0154,
          0.1572,  -0.1328, -0.0762, -0.1697, 0.0560,  -0.0080, 0.1451,
          -0.1267, -0.1167, -0.2113, 0.2117,  -0.1456, 0.0019,  0.1423,
          -0.0994, 0.0535,  -0.1029, -0.1149, 0.0636,  -0.0244, -0.0345,
          0.2308,  -0.0638, -0.0471, -0.0415, 0.1071,  0.0265,  -0.2095,
          -0.2047, 0.0353,  0.0493,  0.0418,  0.1376,  0.2460,  -0.0932,
          -0.0732, 0.1564,  0.1632,  -0.0300, 0.1493,  0.1937,  0.2325,
          -0.1735, -0.1597, 0.0381,  0.1579,  0.0679,  0.0499,  -0.0246,
          0.0507,  -0.0578, -0.0420, 0.1239,  0.1589,  -0.1982, 0.1530,
          -0.0859, 0.1691,  0.1951,  0.1344,  0.2184,  0.0185,  0.0402,
          0.2429,  -0.1658, 0.1113,  0.1404,  0.0312,  -0.1187, -0.1955,
          -0.0812, 0.2178,  -0.1075, 0.0122,  0.2234,  -0.1226, 0.0114,
          -0.0019, -0.1272}));

  Linear<double>::Biases biases2(Tensor<double>::create(
      Shape{1, h2_dim}, std::vector<double>{-0.1909, -0.1755, 0.1311, -0.1313,
                                            0.0415, 0.1971, 0.0854, -0.1206}));

  Linear<double> linear2(std::move(weights2), std::move(biases2), batch_size);
  auto activated_linear2 = Tensor<double>::create(Shape{batch_size, h2_dim});

  Linear<double>::Weights weights3(Tensor<double>::create(
      Shape{h2_dim, o_dim},
      std::vector<double>{-0.1982, 0.0187,  0.0851,  0.1373,  0.1376,  -0.2069,
                          -0.0260, -0.0569, -0.2169, 0.0365,  -0.1478, -0.0726,
                          0.2399,  0.2948,  -0.0695, -0.1255, -0.1599, 0.0554,
                          -0.1668, -0.0019, -0.1698, 0.2562,  -0.1882, -0.2104,
                          0.0978,  0.3277,  0.1953,  -0.3347, 0.1364,  0.3069,
                          -0.1745, 0.1306}));

  Linear<double>::Biases biases3(Tensor<double>::create(
      Shape{1, o_dim}, std::vector<double>{-0.1510, -0.3314, 0.0146, -0.1361}));

  Linear<double> linear3(std::move(weights3), std::move(biases3), batch_size);

  auto &linear3_output =
      linear3(linear2(linear1(*inputs).relu(*activated_linear1))
                  .relu(*activated_linear2));

  CrossEntropyLoss<double> loss_fn(batch_size, o_dim);
  auto &loss_tensor =
      loss_fn(CrossEntropyLoss<double>::Predictions(linear3_output),
              CrossEntropyLoss<double>::Targets(*targets));

  auto loss_tensor_sum = Tensor<double>::create(Shape{1});
  loss_tensor.sum(*loss_tensor_sum);

  const double margin = 1e-6;

  REQUIRE_THAT(linear3_output.at({0, 0}),
               Catch::Matchers::WithinAbs(-0.26191723346710205, margin));
  REQUIRE_THAT(linear3_output.at({0, 1}),
               Catch::Matchers::WithinAbs(-0.13870956003665924, margin));
  REQUIRE_THAT(linear3_output.at({0, 2}),
               Catch::Matchers::WithinAbs(-0.042114853858947754, margin));
  REQUIRE_THAT(linear3_output.at({0, 3}),
               Catch::Matchers::WithinAbs(-0.32257533073425293, margin));
  REQUIRE_THAT(linear3_output.at({1, 0}),
               Catch::Matchers::WithinAbs(-0.20117458701133728, margin));
  REQUIRE_THAT(linear3_output.at({1, 1}),
               Catch::Matchers::WithinAbs(-0.29927048087120056, margin));
  REQUIRE_THAT(linear3_output.at({1, 2}),
               Catch::Matchers::WithinAbs(-0.03288628160953522, margin));
  REQUIRE_THAT(linear3_output.at({1, 3}),
               Catch::Matchers::WithinAbs(-0.1534038633108139, margin));
  REQUIRE_THAT(linear3_output.at({2, 0}),
               Catch::Matchers::WithinAbs(-0.2791324853897095, margin));
  REQUIRE_THAT(linear3_output.at({2, 1}),
               Catch::Matchers::WithinAbs(-0.1686992347240448, margin));
  REQUIRE_THAT(linear3_output.at({2, 2}),
               Catch::Matchers::WithinAbs(-0.08729535341262817, margin));
  REQUIRE_THAT(linear3_output.at({2, 3}),
               Catch::Matchers::WithinAbs(-0.24713394045829773, margin));

  REQUIRE_THAT(loss_tensor.at({0, 0}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss_tensor.at({0, 1}),
               Catch::Matchers::WithinAbs(1.3396066427230835, margin));
  REQUIRE_THAT(loss_tensor.at({0, 2}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss_tensor.at({0, 3}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss_tensor.at({1, 0}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss_tensor.at({1, 1}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss_tensor.at({1, 2}),
               Catch::Matchers::WithinAbs(1.2521103620529175, margin));
  REQUIRE_THAT(loss_tensor.at({1, 3}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss_tensor.at({2, 0}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss_tensor.at({2, 1}),
               Catch::Matchers::WithinAbs(1.362210988998413, margin));
  REQUIRE_THAT(loss_tensor.at({2, 2}), Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(loss_tensor.at({2, 3}), Catch::Matchers::WithinAbs(0.0, margin));

  REQUIRE_THAT(loss_tensor_sum->at({0}),
               Catch::Matchers::WithinAbs(3.953927993774414, margin));

  auto compute_graph = loss_tensor_sum->compute_graph();

  compute_graph.backward();

  const auto &linear1_weights_grad = linear1.weights().grad();
  const auto &linear1_biases_grad = linear1.biases().grad();
  const auto &linear2_weights_grad = linear2.weights().grad();
  const auto &linear2_biases_grad = linear2.biases().grad();
  const auto &linear3_weights_grad = linear3.weights().grad();
  const auto &linear3_biases_grad = linear3.biases().grad();

  REQUIRE_THAT(linear1_weights_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(-0.000965443963650614, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(0.0075932275503873825, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(0.01662805676460266, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(-0.001334983273409307, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 5}),
               Catch::Matchers::WithinAbs(0.00657641002908349, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 6}),
               Catch::Matchers::WithinAbs(0.004188545513898134, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 7}),
               Catch::Matchers::WithinAbs(-0.007092888001352549, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 8}),
               Catch::Matchers::WithinAbs(-0.00297031388618052, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 9}),
               Catch::Matchers::WithinAbs(-0.004512920510023832, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 10}),
               Catch::Matchers::WithinAbs(0.01878565363585949, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 11}),
               Catch::Matchers::WithinAbs(0.01726404018700123, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 12}),
               Catch::Matchers::WithinAbs(0.02721818909049034, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 13}),
               Catch::Matchers::WithinAbs(0.04883851855993271, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 14}),
               Catch::Matchers::WithinAbs(-0.0071287392638623714, margin));
  REQUIRE_THAT(linear1_weights_grad.at({0, 15}),
               Catch::Matchers::WithinAbs(0.009219279512763023, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(0.0028881074395030737, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(-0.022714996710419655, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(-0.10790425539016724, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 4}),
               Catch::Matchers::WithinAbs(-0.006114497780799866, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 5}),
               Catch::Matchers::WithinAbs(-0.01967320591211319, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 6}),
               Catch::Matchers::WithinAbs(-0.011874029412865639, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 7}),
               Catch::Matchers::WithinAbs(0.02121824026107788, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 8}),
               Catch::Matchers::WithinAbs(-0.0039612227119505405, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 9}),
               Catch::Matchers::WithinAbs(0.03414638713002205, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 10}),
               Catch::Matchers::WithinAbs(0.06971973925828934, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 11}),
               Catch::Matchers::WithinAbs(-0.05497504025697708, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 12}),
               Catch::Matchers::WithinAbs(-0.029896827414631844, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 13}),
               Catch::Matchers::WithinAbs(0.014933603815734386, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 14}),
               Catch::Matchers::WithinAbs(-0.028110476210713387, margin));
  REQUIRE_THAT(linear1_weights_grad.at({1, 15}),
               Catch::Matchers::WithinAbs(0.01925775408744812, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 0}),
               Catch::Matchers::WithinAbs(0.0075052413158118725, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 2}),
               Catch::Matchers::WithinAbs(-0.059028804302215576, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 3}),
               Catch::Matchers::WithinAbs(0.05022643879055977, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 4}),
               Catch::Matchers::WithinAbs(0.0011833150638267398, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 5}),
               Catch::Matchers::WithinAbs(-0.05112419277429581, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 6}),
               Catch::Matchers::WithinAbs(-0.034585461020469666, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 7}),
               Catch::Matchers::WithinAbs(0.05513922870159149, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 8}),
               Catch::Matchers::WithinAbs(0.06273709237575531, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 9}),
               Catch::Matchers::WithinAbs(-0.028632232919335365, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 10}),
               Catch::Matchers::WithinAbs(-0.031498879194259644, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 11}),
               Catch::Matchers::WithinAbs(0.014381867833435535, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 12}),
               Catch::Matchers::WithinAbs(-0.007098738104104996, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 13}),
               Catch::Matchers::WithinAbs(-0.048699673265218735, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 14}),
               Catch::Matchers::WithinAbs(0.010449152439832687, margin));
  REQUIRE_THAT(linear1_weights_grad.at({2, 15}),
               Catch::Matchers::WithinAbs(-0.017813444137573242, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 0}),
               Catch::Matchers::WithinAbs(-0.002290097763761878, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 2}),
               Catch::Matchers::WithinAbs(0.01801164448261261, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 3}),
               Catch::Matchers::WithinAbs(0.01365053839981556, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 4}),
               Catch::Matchers::WithinAbs(0.011889510788023472, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 5}),
               Catch::Matchers::WithinAbs(0.015599684789776802, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 6}),
               Catch::Matchers::WithinAbs(0.010226386599242687, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 7}),
               Catch::Matchers::WithinAbs(-0.01682480424642563, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 8}),
               Catch::Matchers::WithinAbs(-0.01274283416569233, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 9}),
               Catch::Matchers::WithinAbs(-0.0015492693055421114, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 10}),
               Catch::Matchers::WithinAbs(-0.14299456775188446, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 11}),
               Catch::Matchers::WithinAbs(-0.02743656374514103, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 12}),
               Catch::Matchers::WithinAbs(-0.08843749016523361, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 13}),
               Catch::Matchers::WithinAbs(-0.2132602334022522, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 14}),
               Catch::Matchers::WithinAbs(0.056726012378931046, margin));
  REQUIRE_THAT(linear1_weights_grad.at({3, 15}),
               Catch::Matchers::WithinAbs(-0.053338997066020966, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 0}),
               Catch::Matchers::WithinAbs(0.007688489742577076, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 2}),
               Catch::Matchers::WithinAbs(-0.06047005578875542, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 3}),
               Catch::Matchers::WithinAbs(0.1136908307671547, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 4}),
               Catch::Matchers::WithinAbs(-0.011330869048833847, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 5}),
               Catch::Matchers::WithinAbs(-0.05237244442105293, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 6}),
               Catch::Matchers::WithinAbs(-0.03613179922103882, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 7}),
               Catch::Matchers::WithinAbs(0.05648551136255264, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 8}),
               Catch::Matchers::WithinAbs(0.07801612466573715, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 9}),
               Catch::Matchers::WithinAbs(-0.05142439156770706, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 10}),
               Catch::Matchers::WithinAbs(0.12398160248994827, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 11}),
               Catch::Matchers::WithinAbs(0.09829255193471909, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 12}),
               Catch::Matchers::WithinAbs(0.14782972633838654, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 13}),
               Catch::Matchers::WithinAbs(0.25663572549819946, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 14}),
               Catch::Matchers::WithinAbs(-0.050640638917684555, margin));
  REQUIRE_THAT(linear1_weights_grad.at({4, 15}),
               Catch::Matchers::WithinAbs(0.04637898504734039, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 0}),
               Catch::Matchers::WithinAbs(-0.00616579782217741, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 2}),
               Catch::Matchers::WithinAbs(0.048494067043066025, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 3}),
               Catch::Matchers::WithinAbs(-0.005782394204288721, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 4}),
               Catch::Matchers::WithinAbs(-0.004800992086529732, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 5}),
               Catch::Matchers::WithinAbs(0.0420001745223999, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 6}),
               Catch::Matchers::WithinAbs(0.028012938797473907, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 7}),
               Catch::Matchers::WithinAbs(-0.045298654586076736, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 8}),
               Catch::Matchers::WithinAbs(-0.043703608214855194, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 9}),
               Catch::Matchers::WithinAbs(0.010927636176347733, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 10}),
               Catch::Matchers::WithinAbs(0.07357360422611237, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 11}),
               Catch::Matchers::WithinAbs(0.02444484457373619, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 12}),
               Catch::Matchers::WithinAbs(0.06435634195804596, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 13}),
               Catch::Matchers::WithinAbs(0.1466606706380844, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 14}),
               Catch::Matchers::WithinAbs(-0.02731027640402317, margin));
  REQUIRE_THAT(linear1_weights_grad.at({5, 15}),
               Catch::Matchers::WithinAbs(0.03516022115945816, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 0}),
               Catch::Matchers::WithinAbs(0.005621680058538914, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 2}),
               Catch::Matchers::WithinAbs(-0.04421457648277283, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 3}),
               Catch::Matchers::WithinAbs(0.11225687712430954, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 4}),
               Catch::Matchers::WithinAbs(0.009762885980308056, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 5}),
               Catch::Matchers::WithinAbs(-0.0382937528192997, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 6}),
               Catch::Matchers::WithinAbs(-0.02674739435315132, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 7}),
               Catch::Matchers::WithinAbs(0.04130115360021591, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 8}),
               Catch::Matchers::WithinAbs(0.06347783654928207, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 9}),
               Catch::Matchers::WithinAbs(-0.047940414398908615, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 10}),
               Catch::Matchers::WithinAbs(-0.13416914641857147, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 11}),
               Catch::Matchers::WithinAbs(0.029067741706967354, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 12}),
               Catch::Matchers::WithinAbs(-0.03458582982420921, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 13}),
               Catch::Matchers::WithinAbs(-0.15918847918510437, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 14}),
               Catch::Matchers::WithinAbs(0.051239628344774246, margin));
  REQUIRE_THAT(linear1_weights_grad.at({6, 15}),
               Catch::Matchers::WithinAbs(-0.053332820534706116, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 0}),
               Catch::Matchers::WithinAbs(-0.006343995686620474, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 2}),
               Catch::Matchers::WithinAbs(0.049895595759153366, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 3}),
               Catch::Matchers::WithinAbs(-0.041762575507164, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 4}),
               Catch::Matchers::WithinAbs(0.003931304905563593, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 5}),
               Catch::Matchers::WithinAbs(0.04321402311325073, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 6}),
               Catch::Matchers::WithinAbs(0.029226427897810936, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 7}),
               Catch::Matchers::WithinAbs(-0.04660783335566521, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 8}),
               Catch::Matchers::WithinAbs(-0.05287713557481766, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 9}),
               Catch::Matchers::WithinAbs(0.023956265300512314, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 10}),
               Catch::Matchers::WithinAbs(-0.034807052463293076, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 11}),
               Catch::Matchers::WithinAbs(-0.028593072667717934, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 12}),
               Catch::Matchers::WithinAbs(-0.037914201617240906, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 13}),
               Catch::Matchers::WithinAbs(-0.059376101940870285, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 14}),
               Catch::Matchers::WithinAbs(0.015286427922546864, margin));
  REQUIRE_THAT(linear1_weights_grad.at({7, 15}),
               Catch::Matchers::WithinAbs(-0.009133891202509403, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 0}),
               Catch::Matchers::WithinAbs(-0.0007484318921342492, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 2}),
               Catch::Matchers::WithinAbs(0.005886425264179707, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 3}),
               Catch::Matchers::WithinAbs(0.05086818337440491, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 4}),
               Catch::Matchers::WithinAbs(9.124964708462358e-05, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 5}),
               Catch::Matchers::WithinAbs(0.005098167806863785, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 6}),
               Catch::Matchers::WithinAbs(0.0028187474235892296, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 7}),
               Catch::Matchers::WithinAbs(-0.0054985517635941505, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 8}),
               Catch::Matchers::WithinAbs(0.006085944827646017, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 9}),
               Catch::Matchers::WithinAbs(-0.01697973906993866, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 10}),
               Catch::Matchers::WithinAbs(0.0005344560486264527, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 11}),
               Catch::Matchers::WithinAbs(0.03430415689945221, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 12}),
               Catch::Matchers::WithinAbs(0.036722831428050995, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 13}),
               Catch::Matchers::WithinAbs(0.044923584908246994, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 14}),
               Catch::Matchers::WithinAbs(-1.860890188254416e-05, margin));
  REQUIRE_THAT(linear1_weights_grad.at({8, 15}),
               Catch::Matchers::WithinAbs(0.0034537401515990496, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 0}),
               Catch::Matchers::WithinAbs(-0.005470825359225273, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 2}),
               Catch::Matchers::WithinAbs(0.043028101325035095, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 3}),
               Catch::Matchers::WithinAbs(0.03330444544553757, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 4}),
               Catch::Matchers::WithinAbs(0.0031486772932112217, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 5}),
               Catch::Matchers::WithinAbs(0.03726616129279137, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 6}),
               Catch::Matchers::WithinAbs(0.02442202903330326, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 7}),
               Catch::Matchers::WithinAbs(-0.0401928573846817, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 8}),
               Catch::Matchers::WithinAbs(-0.03028799034655094, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 9}),
               Catch::Matchers::WithinAbs(-0.003947627730667591, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 10}),
               Catch::Matchers::WithinAbs(-0.027007510885596275, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 11}),
               Catch::Matchers::WithinAbs(0.021394312381744385, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 12}),
               Catch::Matchers::WithinAbs(0.0164933018386364, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 13}),
               Catch::Matchers::WithinAbs(0.008774727582931519, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 14}),
               Catch::Matchers::WithinAbs(0.012001167051494122, margin));
  REQUIRE_THAT(linear1_weights_grad.at({9, 15}),
               Catch::Matchers::WithinAbs(-0.0033342267852276564, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 0}),
               Catch::Matchers::WithinAbs(0.00445033423602581, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 2}),
               Catch::Matchers::WithinAbs(-0.035001929849386215, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 3}),
               Catch::Matchers::WithinAbs(0.00021090844529680908, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 4}),
               Catch::Matchers::WithinAbs(-0.0027706727851182222, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 5}),
               Catch::Matchers::WithinAbs(-0.03031478263437748, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 6}),
               Catch::Matchers::WithinAbs(-0.02017442137002945, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 7}),
               Catch::Matchers::WithinAbs(0.032695550471544266, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 8}),
               Catch::Matchers::WithinAbs(0.030668996274471283, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 9}),
               Catch::Matchers::WithinAbs(-0.006480657961219549, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 10}),
               Catch::Matchers::WithinAbs(0.02457732893526554, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 11}),
               Catch::Matchers::WithinAbs(0.0011261834297329187, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 12}),
               Catch::Matchers::WithinAbs(0.006985350511968136, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 13}),
               Catch::Matchers::WithinAbs(0.018826903775334358, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 14}),
               Catch::Matchers::WithinAbs(-0.010786322876811028, margin));
  REQUIRE_THAT(linear1_weights_grad.at({10, 15}),
               Catch::Matchers::WithinAbs(0.005062406416982412, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 0}),
               Catch::Matchers::WithinAbs(0.004692957736551762, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 2}),
               Catch::Matchers::WithinAbs(-0.03691016510128975, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 3}),
               Catch::Matchers::WithinAbs(0.063641756772995, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 4}),
               Catch::Matchers::WithinAbs(0.009315184317529202, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 5}),
               Catch::Matchers::WithinAbs(-0.031967487186193466, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 6}),
               Catch::Matchers::WithinAbs(-0.02198950946331024, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 7}),
               Catch::Matchers::WithinAbs(0.03447804972529411, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 8}),
               Catch::Matchers::WithinAbs(0.0463491789996624, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 9}),
               Catch::Matchers::WithinAbs(-0.029346372932195663, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 10}),
               Catch::Matchers::WithinAbs(-0.1265183836221695, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 11}),
               Catch::Matchers::WithinAbs(0.0006574140279553831, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 12}),
               Catch::Matchers::WithinAbs(-0.059753481298685074, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 13}),
               Catch::Matchers::WithinAbs(-0.18064472079277039, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 14}),
               Catch::Matchers::WithinAbs(0.048473160713911057, margin));
  REQUIRE_THAT(linear1_weights_grad.at({11, 15}),
               Catch::Matchers::WithinAbs(-0.0517013743519783, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 0}),
               Catch::Matchers::WithinAbs(0.00519039761275053, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 2}),
               Catch::Matchers::WithinAbs(-0.04082253575325012, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 3}),
               Catch::Matchers::WithinAbs(0.07417791336774826, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 4}),
               Catch::Matchers::WithinAbs(-0.006929321214556694, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 5}),
               Catch::Matchers::WithinAbs(-0.03535594418644905, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 6}),
               Catch::Matchers::WithinAbs(-0.02436307817697525, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 7}),
               Catch::Matchers::WithinAbs(0.038132619112730026, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 8}),
               Catch::Matchers::WithinAbs(0.05209926888346672, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 9}),
               Catch::Matchers::WithinAbs(-0.03380247950553894, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 10}),
               Catch::Matchers::WithinAbs(0.07472929358482361, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 11}),
               Catch::Matchers::WithinAbs(0.06221149489283562, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 12}),
               Catch::Matchers::WithinAbs(0.09157253056764603, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 13}),
               Catch::Matchers::WithinAbs(0.156449556350708, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 14}),
               Catch::Matchers::WithinAbs(-0.030665500089526176, margin));
  REQUIRE_THAT(linear1_weights_grad.at({12, 15}),
               Catch::Matchers::WithinAbs(0.027648476883769035, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 0}),
               Catch::Matchers::WithinAbs(-0.010498535819351673, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 2}),
               Catch::Matchers::WithinAbs(0.08257109671831131, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 3}),
               Catch::Matchers::WithinAbs(-0.07863480597734451, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 4}),
               Catch::Matchers::WithinAbs(-0.010311928577721119, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 5}),
               Catch::Matchers::WithinAbs(0.07151391357183456, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 6}),
               Catch::Matchers::WithinAbs(0.048473551869392395, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 7}),
               Catch::Matchers::WithinAbs(-0.07713025063276291, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 8}),
               Catch::Matchers::WithinAbs(-0.08960860222578049, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 9}),
               Catch::Matchers::WithinAbs(0.04302508011460304, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 10}),
               Catch::Matchers::WithinAbs(0.15189801156520844, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 11}),
               Catch::Matchers::WithinAbs(0.00406241649761796, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 12}),
               Catch::Matchers::WithinAbs(0.08215951174497604, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 13}),
               Catch::Matchers::WithinAbs(0.23892433941364288, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 14}),
               Catch::Matchers::WithinAbs(-0.05695410445332527, margin));
  REQUIRE_THAT(linear1_weights_grad.at({13, 15}),
               Catch::Matchers::WithinAbs(0.0670357346534729, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 0}),
               Catch::Matchers::WithinAbs(0.016689294949173927, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 2}),
               Catch::Matchers::WithinAbs(-0.13126148283481598, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 3}),
               Catch::Matchers::WithinAbs(-0.14390702545642853, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 4}),
               Catch::Matchers::WithinAbs(-0.005330947227776051, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 5}),
               Catch::Matchers::WithinAbs(-0.11368411779403687, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 6}),
               Catch::Matchers::WithinAbs(-0.07402468472719193, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 7}),
               Catch::Matchers::WithinAbs(0.12261229753494263, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 8}),
               Catch::Matchers::WithinAbs(0.08305134624242783, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 9}),
               Catch::Matchers::WithinAbs(0.02706117182970047, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 10}),
               Catch::Matchers::WithinAbs(0.02914266660809517, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 11}),
               Catch::Matchers::WithinAbs(-0.1075061485171318, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 12}),
               Catch::Matchers::WithinAbs(-0.11748014390468597, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 13}),
               Catch::Matchers::WithinAbs(-0.14797408878803253, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 14}),
               Catch::Matchers::WithinAbs(-0.01570574939250946, margin));
  REQUIRE_THAT(linear1_weights_grad.at({14, 15}),
               Catch::Matchers::WithinAbs(-0.012873702682554722, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 0}),
               Catch::Matchers::WithinAbs(-0.0067846570163965225, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 2}),
               Catch::Matchers::WithinAbs(0.053361400961875916, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 3}),
               Catch::Matchers::WithinAbs(0.2517927885055542, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 4}),
               Catch::Matchers::WithinAbs(0.010083221830427647, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 5}),
               Catch::Matchers::WithinAbs(0.04621572047472, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 6}),
               Catch::Matchers::WithinAbs(0.027913210913538933, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 7}),
               Catch::Matchers::WithinAbs(-0.049845267087221146, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 8}),
               Catch::Matchers::WithinAbs(0.008931700140237808, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 9}),
               Catch::Matchers::WithinAbs(-0.07961481809616089, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 10}),
               Catch::Matchers::WithinAbs(-0.11045777052640915, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 11}),
               Catch::Matchers::WithinAbs(0.1427011638879776, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 12}),
               Catch::Matchers::WithinAbs(0.10761216282844543, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 13}),
               Catch::Matchers::WithinAbs(0.05132555216550827, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 14}),
               Catch::Matchers::WithinAbs(0.0451001338660717, margin));
  REQUIRE_THAT(linear1_weights_grad.at({15, 15}),
               Catch::Matchers::WithinAbs(-0.024293651804327965, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 0}),
               Catch::Matchers::WithinAbs(0.006144659128040075, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 2}),
               Catch::Matchers::WithinAbs(-0.048327814787626266, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 3}),
               Catch::Matchers::WithinAbs(-0.030358491465449333, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 4}),
               Catch::Matchers::WithinAbs(-0.0030822097323834896, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 5}),
               Catch::Matchers::WithinAbs(-0.04185618460178375, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 6}),
               Catch::Matchers::WithinAbs(-0.027509542182087898, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 7}),
               Catch::Matchers::WithinAbs(0.045143354684114456, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 8}),
               Catch::Matchers::WithinAbs(0.035575296729803085, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 9}),
               Catch::Matchers::WithinAbs(0.0019319691928103566, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 10}),
               Catch::Matchers::WithinAbs(0.02467493526637554, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 11}),
               Catch::Matchers::WithinAbs(-0.02098691090941429, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 12}),
               Catch::Matchers::WithinAbs(-0.01783309504389763, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 13}),
               Catch::Matchers::WithinAbs(-0.013572903349995613, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 14}),
               Catch::Matchers::WithinAbs(-0.011257542297244072, margin));
  REQUIRE_THAT(linear1_weights_grad.at({16, 15}),
               Catch::Matchers::WithinAbs(0.001854580594226718, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 0}),
               Catch::Matchers::WithinAbs(0.01147104986011982, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 2}),
               Catch::Matchers::WithinAbs(-0.09021993726491928, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 3}),
               Catch::Matchers::WithinAbs(-0.08582571148872375, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 4}),
               Catch::Matchers::WithinAbs(0.002949473448097706, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 5}),
               Catch::Matchers::WithinAbs(-0.07813848555088043, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 6}),
               Catch::Matchers::WithinAbs(-0.051026951521635056, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 7}),
               Catch::Matchers::WithinAbs(0.08427508920431137, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 8}),
               Catch::Matchers::WithinAbs(0.05997409671545029, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 9}),
               Catch::Matchers::WithinAbs(0.013954767026007175, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 10}),
               Catch::Matchers::WithinAbs(-0.06235514208674431, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 11}),
               Catch::Matchers::WithinAbs(-0.08800335228443146, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 12}),
               Catch::Matchers::WithinAbs(-0.13139525055885315, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 13}),
               Catch::Matchers::WithinAbs(-0.22688984870910645, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 14}),
               Catch::Matchers::WithinAbs(0.02155032940208912, margin));
  REQUIRE_THAT(linear1_weights_grad.at({17, 15}),
               Catch::Matchers::WithinAbs(-0.04070224612951279, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 0}),
               Catch::Matchers::WithinAbs(0.0017037034267559648, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 2}),
               Catch::Matchers::WithinAbs(-0.013399646617472172, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 3}),
               Catch::Matchers::WithinAbs(-0.06371802091598511, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 4}),
               Catch::Matchers::WithinAbs(0.003711353987455368, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 5}),
               Catch::Matchers::WithinAbs(-0.011605285108089447, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 6}),
               Catch::Matchers::WithinAbs(-0.007003793492913246, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 7}),
               Catch::Matchers::WithinAbs(0.012516705319285393, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 8}),
               Catch::Matchers::WithinAbs(-0.0023510882165282965, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 9}),
               Catch::Matchers::WithinAbs(0.020166123285889626, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 10}),
               Catch::Matchers::WithinAbs(-0.050036635249853134, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 11}),
               Catch::Matchers::WithinAbs(-0.05753429979085922, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 12}),
               Catch::Matchers::WithinAbs(-0.08354596048593521, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 13}),
               Catch::Matchers::WithinAbs(-0.14125896990299225, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 14}),
               Catch::Matchers::WithinAbs(0.019209519028663635, margin));
  REQUIRE_THAT(linear1_weights_grad.at({18, 15}),
               Catch::Matchers::WithinAbs(-0.024591991677880287, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 0}),
               Catch::Matchers::WithinAbs(0.0056426022201776505, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 2}),
               Catch::Matchers::WithinAbs(-0.04437913000583649, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 3}),
               Catch::Matchers::WithinAbs(-0.08238871395587921, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 4}),
               Catch::Matchers::WithinAbs(0.001935693435370922, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 5}),
               Catch::Matchers::WithinAbs(-0.038436271250247955, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 6}),
               Catch::Matchers::WithinAbs(-0.024647090584039688, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 7}),
               Catch::Matchers::WithinAbs(0.04145486280322075, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 8}),
               Catch::Matchers::WithinAbs(0.02062816172838211, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 9}),
               Catch::Matchers::WithinAbs(0.021124152466654778, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 10}),
               Catch::Matchers::WithinAbs(-0.03671224042773247, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 11}),
               Catch::Matchers::WithinAbs(-0.07115744799375534, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 12}),
               Catch::Matchers::WithinAbs(-0.09624280780553818, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 13}),
               Catch::Matchers::WithinAbs(-0.15343475341796875, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 14}),
               Catch::Matchers::WithinAbs(0.012971864081919193, margin));
  REQUIRE_THAT(linear1_weights_grad.at({19, 15}),
               Catch::Matchers::WithinAbs(-0.024347949773073196, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 0}),
               Catch::Matchers::WithinAbs(0.00012144162610638887, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 2}),
               Catch::Matchers::WithinAbs(-0.0009551397524774075, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 3}),
               Catch::Matchers::WithinAbs(-0.10494175553321838, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 4}),
               Catch::Matchers::WithinAbs(0.010607331991195679, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 5}),
               Catch::Matchers::WithinAbs(-0.0008272359264083207, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 6}),
               Catch::Matchers::WithinAbs(0.0006330339820124209, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 7}),
               Catch::Matchers::WithinAbs(0.0008922028355300426, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 8}),
               Catch::Matchers::WithinAbs(-0.02234407514333725, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 9}),
               Catch::Matchers::WithinAbs(0.03707709163427353, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 10}),
               Catch::Matchers::WithinAbs(-0.132407084107399, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 11}),
               Catch::Matchers::WithinAbs(-0.10502298176288605, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 12}),
               Catch::Matchers::WithinAbs(-0.1671372354030609, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 13}),
               Catch::Matchers::WithinAbs(-0.30178406834602356, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 14}),
               Catch::Matchers::WithinAbs(0.05195313319563866, margin));
  REQUIRE_THAT(linear1_weights_grad.at({20, 15}),
               Catch::Matchers::WithinAbs(-0.05741960182785988, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 0}),
               Catch::Matchers::WithinAbs(-0.00576178589835763, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 2}),
               Catch::Matchers::WithinAbs(0.045316509902477264, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 3}),
               Catch::Matchers::WithinAbs(0.0227280892431736, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 4}),
               Catch::Matchers::WithinAbs(-0.0028210163582116365, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 5}),
               Catch::Matchers::WithinAbs(0.03924812749028206, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 6}),
               Catch::Matchers::WithinAbs(0.025860143825411797, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 7}),
               Catch::Matchers::WithinAbs(-0.04233047738671303, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 8}),
               Catch::Matchers::WithinAbs(-0.03462619334459305, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 9}),
               Catch::Matchers::WithinAbs(0.0002255414001410827, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 10}),
               Catch::Matchers::WithinAbs(0.04800686240196228, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 11}),
               Catch::Matchers::WithinAbs(0.03549337759613991, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 12}),
               Catch::Matchers::WithinAbs(0.06423082947731018, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 13}),
               Catch::Matchers::WithinAbs(0.12524385750293732, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 14}),
               Catch::Matchers::WithinAbs(-0.017375778406858444, margin));
  REQUIRE_THAT(linear1_weights_grad.at({21, 15}),
               Catch::Matchers::WithinAbs(0.026037586852908134, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 0}),
               Catch::Matchers::WithinAbs(0.01094150636345148, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 2}),
               Catch::Matchers::WithinAbs(-0.08605507016181946, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 3}),
               Catch::Matchers::WithinAbs(-0.020585689693689346, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 4}),
               Catch::Matchers::WithinAbs(-0.00121057010255754, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 5}),
               Catch::Matchers::WithinAbs(-0.07453133910894394, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 6}),
               Catch::Matchers::WithinAbs(-0.049362435936927795, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 7}),
               Catch::Matchers::WithinAbs(0.08038464933633804, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 8}),
               Catch::Matchers::WithinAbs(0.07074066996574402, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 9}),
               Catch::Matchers::WithinAbs(-0.00844170805066824, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 10}),
               Catch::Matchers::WithinAbs(-0.009350916370749474, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 11}),
               Catch::Matchers::WithinAbs(-0.03018205240368843, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 12}),
               Catch::Matchers::WithinAbs(-0.04755261167883873, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 13}),
               Catch::Matchers::WithinAbs(-0.08528673648834229, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 14}),
               Catch::Matchers::WithinAbs(0.0008757123723626137, margin));
  REQUIRE_THAT(linear1_weights_grad.at({22, 15}),
               Catch::Matchers::WithinAbs(-0.016090400516986847, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 0}),
               Catch::Matchers::WithinAbs(0.001296950038522482, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 2}),
               Catch::Matchers::WithinAbs(-0.01020052656531334, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 3}),
               Catch::Matchers::WithinAbs(0.04907095804810524, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 4}),
               Catch::Matchers::WithinAbs(0.0029123076237738132, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 5}),
               Catch::Matchers::WithinAbs(-0.008834563195705414, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 6}),
               Catch::Matchers::WithinAbs(-0.006432092282921076, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 7}),
               Catch::Matchers::WithinAbs(0.009528384543955326, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 8}),
               Catch::Matchers::WithinAbs(0.01976308785378933, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 9}),
               Catch::Matchers::WithinAbs(-0.01928587816655636, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 10}),
               Catch::Matchers::WithinAbs(-0.039174653589725494, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 11}),
               Catch::Matchers::WithinAbs(0.01956425979733467, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 12}),
               Catch::Matchers::WithinAbs(0.0017979599069803953, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 13}),
               Catch::Matchers::WithinAbs(-0.03185882791876793, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 14}),
               Catch::Matchers::WithinAbs(0.015048936940729618, margin));
  REQUIRE_THAT(linear1_weights_grad.at({23, 15}),
               Catch::Matchers::WithinAbs(-0.014424116350710392, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 0}),
               Catch::Matchers::WithinAbs(-0.004345075227320194, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 2}),
               Catch::Matchers::WithinAbs(0.03417406231164932, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 3}),
               Catch::Matchers::WithinAbs(0.030737699940800667, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 4}),
               Catch::Matchers::WithinAbs(-0.0025565926916897297, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 5}),
               Catch::Matchers::WithinAbs(0.029597777873277664, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 6}),
               Catch::Matchers::WithinAbs(0.01934828609228134, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 7}),
               Catch::Matchers::WithinAbs(-0.03192223608493805, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 8}),
               Catch::Matchers::WithinAbs(-0.02310873754322529, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 9}),
               Catch::Matchers::WithinAbs(-0.004656891338527203, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 10}),
               Catch::Matchers::WithinAbs(0.04154958575963974, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 11}),
               Catch::Matchers::WithinAbs(0.03710765019059181, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 12}),
               Catch::Matchers::WithinAbs(0.0615234412252903, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 13}),
               Catch::Matchers::WithinAbs(0.11404158920049667, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 14}),
               Catch::Matchers::WithinAbs(-0.015202564187347889, margin));
  REQUIRE_THAT(linear1_weights_grad.at({24, 15}),
               Catch::Matchers::WithinAbs(0.02240215614438057, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 0}),
               Catch::Matchers::WithinAbs(-0.002308783121407032, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 2}),
               Catch::Matchers::WithinAbs(0.018158605322241783, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 3}),
               Catch::Matchers::WithinAbs(0.14135320484638214, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 4}),
               Catch::Matchers::WithinAbs(-0.0008262440678663552, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 5}),
               Catch::Matchers::WithinAbs(0.01572696678340435, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 6}),
               Catch::Matchers::WithinAbs(0.008870900608599186, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 7}),
               Catch::Matchers::WithinAbs(-0.0169620830565691, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 8}),
               Catch::Matchers::WithinAbs(0.015335766598582268, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 9}),
               Catch::Matchers::WithinAbs(-0.046853870153427124, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 10}),
               Catch::Matchers::WithinAbs(0.01544778048992157, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 11}),
               Catch::Matchers::WithinAbs(0.0994601622223854, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 12}),
               Catch::Matchers::WithinAbs(0.11269550025463104, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 13}),
               Catch::Matchers::WithinAbs(0.14893171191215515, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 14}),
               Catch::Matchers::WithinAbs(-0.00547504099085927, margin));
  REQUIRE_THAT(linear1_weights_grad.at({25, 15}),
               Catch::Matchers::WithinAbs(0.015341967344284058, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 0}),
               Catch::Matchers::WithinAbs(0.00021066331828478724, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 2}),
               Catch::Matchers::WithinAbs(-0.0016568693099543452, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 3}),
               Catch::Matchers::WithinAbs(0.03876529633998871, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 4}),
               Catch::Matchers::WithinAbs(0.0008421342354267836, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 5}),
               Catch::Matchers::WithinAbs(-0.001434996142052114, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 6}),
               Catch::Matchers::WithinAbs(-0.0013920542551204562, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 7}),
               Catch::Matchers::WithinAbs(0.001547693507745862, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 8}),
               Catch::Matchers::WithinAbs(0.010012099519371986, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 9}),
               Catch::Matchers::WithinAbs(-0.014064011164009571, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 10}),
               Catch::Matchers::WithinAbs(-0.010960882529616356, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 11}),
               Catch::Matchers::WithinAbs(0.022004812955856323, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 12}),
               Catch::Matchers::WithinAbs(0.017856581136584282, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 13}),
               Catch::Matchers::WithinAbs(0.011705003678798676, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 14}),
               Catch::Matchers::WithinAbs(0.0042495122179389, margin));
  REQUIRE_THAT(linear1_weights_grad.at({26, 15}),
               Catch::Matchers::WithinAbs(-0.002665035892277956, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 0}),
               Catch::Matchers::WithinAbs(0.0009233112796209753, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 2}),
               Catch::Matchers::WithinAbs(-0.007261853199452162, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 3}),
               Catch::Matchers::WithinAbs(-0.009987803176045418, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 4}),
               Catch::Matchers::WithinAbs(-0.002374357543885708, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 5}),
               Catch::Matchers::WithinAbs(-0.006289410870522261, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 6}),
               Catch::Matchers::WithinAbs(-0.004072456620633602, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 7}),
               Catch::Matchers::WithinAbs(0.006783348973840475, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 8}),
               Catch::Matchers::WithinAbs(0.004147111903876066, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 9}),
               Catch::Matchers::WithinAbs(0.002216429216787219, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 10}),
               Catch::Matchers::WithinAbs(0.027515819296240807, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 11}),
               Catch::Matchers::WithinAbs(-0.00014852725144010037, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 12}),
               Catch::Matchers::WithinAbs(0.010841322131454945, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 13}),
               Catch::Matchers::WithinAbs(0.032830823212862015, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 14}),
               Catch::Matchers::WithinAbs(-0.011038850992918015, margin));
  REQUIRE_THAT(linear1_weights_grad.at({27, 15}),
               Catch::Matchers::WithinAbs(0.009404261596500874, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 0}),
               Catch::Matchers::WithinAbs(0.0009001527796499431, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 2}),
               Catch::Matchers::WithinAbs(-0.007079711649566889, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 3}),
               Catch::Matchers::WithinAbs(-0.0073167989030480385, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 4}),
               Catch::Matchers::WithinAbs(-0.005862952210009098, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 5}),
               Catch::Matchers::WithinAbs(-0.0061316597275435925, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 6}),
               Catch::Matchers::WithinAbs(-0.00399760901927948, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 7}),
               Catch::Matchers::WithinAbs(0.006613209377974272, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 8}),
               Catch::Matchers::WithinAbs(0.0045777359046041965, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 9}),
               Catch::Matchers::WithinAbs(0.0013016185257583857, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 10}),
               Catch::Matchers::WithinAbs(0.07102508097887039, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 11}),
               Catch::Matchers::WithinAbs(0.01358518935739994, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 12}),
               Catch::Matchers::WithinAbs(0.04414482042193413, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 13}),
               Catch::Matchers::WithinAbs(0.10666163265705109, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 14}),
               Catch::Matchers::WithinAbs(-0.0281150434166193, margin));
  REQUIRE_THAT(linear1_weights_grad.at({28, 15}),
               Catch::Matchers::WithinAbs(0.02671479806303978, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 0}),
               Catch::Matchers::WithinAbs(0.0014336648164317012, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 2}),
               Catch::Matchers::WithinAbs(-0.011275789700448513, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 3}),
               Catch::Matchers::WithinAbs(0.053091272711753845, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 4}),
               Catch::Matchers::WithinAbs(-0.0035928552970290184, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 5}),
               Catch::Matchers::WithinAbs(-0.009765836410224438, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 6}),
               Catch::Matchers::WithinAbs(-0.007097118999809027, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 7}),
               Catch::Matchers::WithinAbs(0.010532795451581478, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 8}),
               Catch::Matchers::WithinAbs(0.021591823548078537, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 9}),
               Catch::Matchers::WithinAbs(-0.020909784361720085, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 10}),
               Catch::Matchers::WithinAbs(0.04155513271689415, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 11}),
               Catch::Matchers::WithinAbs(0.044203341007232666, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 12}),
               Catch::Matchers::WithinAbs(0.06251607090234756, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 13}),
               Catch::Matchers::WithinAbs(0.10350917279720306, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 14}),
               Catch::Matchers::WithinAbs(-0.01668120175600052, margin));
  REQUIRE_THAT(linear1_weights_grad.at({29, 15}),
               Catch::Matchers::WithinAbs(0.017462309449911118, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 0}),
               Catch::Matchers::WithinAbs(0.002416351344436407, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 2}),
               Catch::Matchers::WithinAbs(-0.01900463178753853, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 3}),
               Catch::Matchers::WithinAbs(0.13090823590755463, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 4}),
               Catch::Matchers::WithinAbs(0.0013452438870444894, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 5}),
               Catch::Matchers::WithinAbs(-0.016459699720144272, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 6}),
               Catch::Matchers::WithinAbs(-0.01242893561720848, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 7}),
               Catch::Matchers::WithinAbs(0.01775236241519451, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 8}),
               Catch::Matchers::WithinAbs(0.045541953295469284, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 9}),
               Catch::Matchers::WithinAbs(-0.049947481602430344, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 10}),
               Catch::Matchers::WithinAbs(-0.02215316891670227, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 11}),
               Catch::Matchers::WithinAbs(0.07618473470211029, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 12}),
               Catch::Matchers::WithinAbs(0.0668562576174736, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 13}),
               Catch::Matchers::WithinAbs(0.055636413395404816, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 14}),
               Catch::Matchers::WithinAbs(0.008080150000751019, margin));
  REQUIRE_THAT(linear1_weights_grad.at({30, 15}),
               Catch::Matchers::WithinAbs(-0.0049168625846505165, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 0}),
               Catch::Matchers::WithinAbs(0.006074822507798672, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 2}),
               Catch::Matchers::WithinAbs(-0.047778546810150146, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 3}),
               Catch::Matchers::WithinAbs(-0.21356385946273804, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 4}),
               Catch::Matchers::WithinAbs(-0.003441117936745286, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 5}),
               Catch::Matchers::WithinAbs(-0.04138047248125076, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 6}),
               Catch::Matchers::WithinAbs(-0.025126874446868896, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 7}),
               Catch::Matchers::WithinAbs(0.04463028162717819, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 8}),
               Catch::Matchers::WithinAbs(-0.0053719389252364635, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 9}),
               Catch::Matchers::WithinAbs(0.06706615537405014, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 10}),
               Catch::Matchers::WithinAbs(0.029301803559064865, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 11}),
               Catch::Matchers::WithinAbs(-0.13915051519870758, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 12}),
               Catch::Matchers::WithinAbs(-0.1385771930217743, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 13}),
               Catch::Matchers::WithinAbs(-0.15105082094669342, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 14}),
               Catch::Matchers::WithinAbs(-0.013056246563792229, margin));
  REQUIRE_THAT(linear1_weights_grad.at({31, 15}),
               Catch::Matchers::WithinAbs(-0.005117882043123245, margin));

  REQUIRE_THAT(linear1_biases_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(-0.007214496843516827, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(0.056742098182439804, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(-0.1324303150177002, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(0.010500834323465824, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 5}),
               Catch::Matchers::WithinAbs(0.049143701791763306, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 6}),
               Catch::Matchers::WithinAbs(0.034194666892290115, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 7}),
               Catch::Matchers::WithinAbs(-0.05300319939851761, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 8}),
               Catch::Matchers::WithinAbs(-0.07889382541179657, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 9}),
               Catch::Matchers::WithinAbs(0.05739421024918556, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 10}),
               Catch::Matchers::WithinAbs(-0.11470019817352295, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 11}),
               Catch::Matchers::WithinAbs(-0.10858127474784851, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 12}),
               Catch::Matchers::WithinAbs(-0.15499645471572876, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 13}),
               Catch::Matchers::WithinAbs(-0.2585586905479431, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 14}),
               Catch::Matchers::WithinAbs(0.04687557369470596, margin));
  REQUIRE_THAT(linear1_biases_grad.at({0, 15}),
               Catch::Matchers::WithinAbs(-0.0441204272210598, margin));

  REQUIRE_THAT(linear2_weights_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(0.008906540460884571, margin));
  REQUIRE_THAT(linear2_weights_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({0, 5}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({0, 6}),
               Catch::Matchers::WithinAbs(-0.0268620103597641, margin));
  REQUIRE_THAT(linear2_weights_grad.at({0, 7}),
               Catch::Matchers::WithinAbs(0.05375116318464279, margin));
  REQUIRE_THAT(linear2_weights_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({1, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({1, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({1, 5}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({1, 6}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({1, 7}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({2, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({2, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({2, 2}),
               Catch::Matchers::WithinAbs(0.02402195893228054, margin));
  REQUIRE_THAT(linear2_weights_grad.at({2, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({2, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({2, 5}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({2, 6}),
               Catch::Matchers::WithinAbs(-0.07244991511106491, margin));
  REQUIRE_THAT(linear2_weights_grad.at({2, 7}),
               Catch::Matchers::WithinAbs(0.1449730396270752, margin));
  REQUIRE_THAT(linear2_weights_grad.at({3, 0}),
               Catch::Matchers::WithinAbs(-0.00020826581749133766, margin));
  REQUIRE_THAT(linear2_weights_grad.at({3, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({3, 2}),
               Catch::Matchers::WithinAbs(-0.005212411750108004, margin));
  REQUIRE_THAT(linear2_weights_grad.at({3, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({3, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({3, 5}),
               Catch::Matchers::WithinAbs(-0.013099427334964275, margin));
  REQUIRE_THAT(linear2_weights_grad.at({3, 6}),
               Catch::Matchers::WithinAbs(-0.009989977814257145, margin));
  REQUIRE_THAT(linear2_weights_grad.at({3, 7}),
               Catch::Matchers::WithinAbs(0.0011776293395087123, margin));
  REQUIRE_THAT(linear2_weights_grad.at({4, 0}),
               Catch::Matchers::WithinAbs(-0.00016558944480493665, margin));
  REQUIRE_THAT(linear2_weights_grad.at({4, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({4, 2}),
               Catch::Matchers::WithinAbs(-0.0019326837500557303, margin));
  REQUIRE_THAT(linear2_weights_grad.at({4, 3}),
               Catch::Matchers::WithinAbs(-0.01100093126296997, margin));
  REQUIRE_THAT(linear2_weights_grad.at({4, 4}),
               Catch::Matchers::WithinAbs(-0.006429417058825493, margin));
  REQUIRE_THAT(linear2_weights_grad.at({4, 5}),
               Catch::Matchers::WithinAbs(-0.017102660611271858, margin));
  REQUIRE_THAT(linear2_weights_grad.at({4, 6}),
               Catch::Matchers::WithinAbs(-0.027895325794816017, margin));
  REQUIRE_THAT(linear2_weights_grad.at({4, 7}),
               Catch::Matchers::WithinAbs(0.030397413298487663, margin));
  REQUIRE_THAT(linear2_weights_grad.at({5, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({5, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({5, 2}),
               Catch::Matchers::WithinAbs(0.03888452798128128, margin));
  REQUIRE_THAT(linear2_weights_grad.at({5, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({5, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({5, 5}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({5, 6}),
               Catch::Matchers::WithinAbs(-0.11727523058652878, margin));
  REQUIRE_THAT(linear2_weights_grad.at({5, 7}),
               Catch::Matchers::WithinAbs(0.23466897010803223, margin));
  REQUIRE_THAT(linear2_weights_grad.at({6, 0}),
               Catch::Matchers::WithinAbs(-0.0002404948609182611, margin));
  REQUIRE_THAT(linear2_weights_grad.at({6, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({6, 2}),
               Catch::Matchers::WithinAbs(0.013525412417948246, margin));
  REQUIRE_THAT(linear2_weights_grad.at({6, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({6, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({6, 5}),
               Catch::Matchers::WithinAbs(-0.015126558020710945, margin));
  REQUIRE_THAT(linear2_weights_grad.at({6, 6}),
               Catch::Matchers::WithinAbs(-0.07048170268535614, margin));
  REQUIRE_THAT(linear2_weights_grad.at({6, 7}),
               Catch::Matchers::WithinAbs(0.11931100487709045, margin));
  REQUIRE_THAT(linear2_weights_grad.at({7, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({7, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({7, 2}),
               Catch::Matchers::WithinAbs(0.022085027769207954, margin));
  REQUIRE_THAT(linear2_weights_grad.at({7, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({7, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({7, 5}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({7, 6}),
               Catch::Matchers::WithinAbs(-0.06660816073417664, margin));
  REQUIRE_THAT(linear2_weights_grad.at({7, 7}),
               Catch::Matchers::WithinAbs(0.13328363001346588, margin));
  REQUIRE_THAT(linear2_weights_grad.at({8, 0}),
               Catch::Matchers::WithinAbs(-0.0010740746511146426, margin));
  REQUIRE_THAT(linear2_weights_grad.at({8, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({8, 2}),
               Catch::Matchers::WithinAbs(-0.02587662823498249, margin));
  REQUIRE_THAT(linear2_weights_grad.at({8, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({8, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({8, 5}),
               Catch::Matchers::WithinAbs(-0.06755675375461578, margin));
  REQUIRE_THAT(linear2_weights_grad.at({8, 6}),
               Catch::Matchers::WithinAbs(-0.05455159395933151, margin));
  REQUIRE_THAT(linear2_weights_grad.at({8, 7}),
               Catch::Matchers::WithinAbs(0.012138345278799534, margin));
  REQUIRE_THAT(linear2_weights_grad.at({9, 0}),
               Catch::Matchers::WithinAbs(-0.00013100868090987206, margin));
  REQUIRE_THAT(linear2_weights_grad.at({9, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({9, 2}),
               Catch::Matchers::WithinAbs(0.009974045678973198, margin));
  REQUIRE_THAT(linear2_weights_grad.at({9, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({9, 4}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({9, 5}),
               Catch::Matchers::WithinAbs(-0.008240136317908764, margin));
  REQUIRE_THAT(linear2_weights_grad.at({9, 6}),
               Catch::Matchers::WithinAbs(-0.04625469446182251, margin));
  REQUIRE_THAT(linear2_weights_grad.at({9, 7}),
               Catch::Matchers::WithinAbs(0.08072226494550705, margin));
  REQUIRE_THAT(linear2_weights_grad.at({10, 0}),
               Catch::Matchers::WithinAbs(-0.00016000134928617626, margin));
  REQUIRE_THAT(linear2_weights_grad.at({10, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({10, 2}),
               Catch::Matchers::WithinAbs(0.013454120606184006, margin));
  REQUIRE_THAT(linear2_weights_grad.at({10, 3}),
               Catch::Matchers::WithinAbs(-0.010629686526954174, margin));
  REQUIRE_THAT(linear2_weights_grad.at({10, 4}),
               Catch::Matchers::WithinAbs(-0.006212445441633463, margin));
  REQUIRE_THAT(linear2_weights_grad.at({10, 5}),
               Catch::Matchers::WithinAbs(-0.016525503247976303, margin));
  REQUIRE_THAT(linear2_weights_grad.at({10, 6}),
               Catch::Matchers::WithinAbs(-0.07316364347934723, margin));
  REQUIRE_THAT(linear2_weights_grad.at({10, 7}),
               Catch::Matchers::WithinAbs(0.12183768302202225, margin));
  REQUIRE_THAT(linear2_weights_grad.at({11, 0}),
               Catch::Matchers::WithinAbs(-0.0036807467695325613, margin));
  REQUIRE_THAT(linear2_weights_grad.at({11, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({11, 2}),
               Catch::Matchers::WithinAbs(-0.09948515892028809, margin));
  REQUIRE_THAT(linear2_weights_grad.at({11, 3}),
               Catch::Matchers::WithinAbs(-0.016134124249219894, margin));
  REQUIRE_THAT(linear2_weights_grad.at({11, 4}),
               Catch::Matchers::WithinAbs(-0.009429476223886013, margin));
  REQUIRE_THAT(linear2_weights_grad.at({11, 5}),
               Catch::Matchers::WithinAbs(-0.2413182258605957, margin));
  REQUIRE_THAT(linear2_weights_grad.at({11, 6}),
               Catch::Matchers::WithinAbs(-0.17382434010505676, margin));
  REQUIRE_THAT(linear2_weights_grad.at({11, 7}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({12, 0}),
               Catch::Matchers::WithinAbs(-0.002058162819594145, margin));
  REQUIRE_THAT(linear2_weights_grad.at({12, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({12, 2}),
               Catch::Matchers::WithinAbs(-0.06917716562747955, margin));
  REQUIRE_THAT(linear2_weights_grad.at({12, 3}),
               Catch::Matchers::WithinAbs(-0.06484135240316391, margin));
  REQUIRE_THAT(linear2_weights_grad.at({12, 4}),
               Catch::Matchers::WithinAbs(-0.03789607435464859, margin));
  REQUIRE_THAT(linear2_weights_grad.at({12, 5}),
               Catch::Matchers::WithinAbs(-0.1688707023859024, margin));
  REQUIRE_THAT(linear2_weights_grad.at({12, 6}),
               Catch::Matchers::WithinAbs(-0.12373131513595581, margin));
  REQUIRE_THAT(linear2_weights_grad.at({12, 7}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({13, 0}),
               Catch::Matchers::WithinAbs(-0.00405468326061964, margin));
  REQUIRE_THAT(linear2_weights_grad.at({13, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({13, 2}),
               Catch::Matchers::WithinAbs(-0.1361495852470398, margin));
  REQUIRE_THAT(linear2_weights_grad.at({13, 3}),
               Catch::Matchers::WithinAbs(-0.12719321250915527, margin));
  REQUIRE_THAT(linear2_weights_grad.at({13, 4}),
               Catch::Matchers::WithinAbs(-0.0743371769785881, margin));
  REQUIRE_THAT(linear2_weights_grad.at({13, 5}),
               Catch::Matchers::WithinAbs(-0.33235087990760803, margin));
  REQUIRE_THAT(linear2_weights_grad.at({13, 6}),
               Catch::Matchers::WithinAbs(-0.2434966117143631, margin));
  REQUIRE_THAT(linear2_weights_grad.at({13, 7}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({14, 0}),
               Catch::Matchers::WithinAbs(-0.0014509093016386032, margin));
  REQUIRE_THAT(linear2_weights_grad.at({14, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({14, 2}),
               Catch::Matchers::WithinAbs(-0.03825791925191879, margin));
  REQUIRE_THAT(linear2_weights_grad.at({14, 3}),
               Catch::Matchers::WithinAbs(-0.09639112651348114, margin));
  REQUIRE_THAT(linear2_weights_grad.at({14, 4}),
               Catch::Matchers::WithinAbs(-0.05633511766791344, margin));
  REQUIRE_THAT(linear2_weights_grad.at({14, 5}),
               Catch::Matchers::WithinAbs(-0.14985501766204834, margin));
  REQUIRE_THAT(linear2_weights_grad.at({14, 6}),
               Catch::Matchers::WithinAbs(-0.1801096796989441, margin));
  REQUIRE_THAT(linear2_weights_grad.at({14, 7}),
               Catch::Matchers::WithinAbs(0.137656569480896, margin));
  REQUIRE_THAT(linear2_weights_grad.at({15, 0}),
               Catch::Matchers::WithinAbs(-0.0025563284289091825, margin));
  REQUIRE_THAT(linear2_weights_grad.at({15, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_weights_grad.at({15, 2}),
               Catch::Matchers::WithinAbs(-0.0925549864768982, margin));
  REQUIRE_THAT(linear2_weights_grad.at({15, 3}),
               Catch::Matchers::WithinAbs(-0.10786832123994827, margin));
  REQUIRE_THAT(linear2_weights_grad.at({15, 4}),
               Catch::Matchers::WithinAbs(-0.06304288655519485, margin));
  REQUIRE_THAT(linear2_weights_grad.at({15, 5}),
               Catch::Matchers::WithinAbs(-0.2263602763414383, margin));
  REQUIRE_THAT(linear2_weights_grad.at({15, 6}),
               Catch::Matchers::WithinAbs(-0.16667228937149048, margin));
  REQUIRE_THAT(linear2_weights_grad.at({15, 7}),
               Catch::Matchers::WithinAbs(0.0, margin));

  REQUIRE_THAT(linear2_biases_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(-0.008434701710939407, margin));
  REQUIRE_THAT(linear2_biases_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear2_biases_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(-0.22804522514343262, margin));
  REQUIRE_THAT(linear2_biases_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(-0.21331331133842468, margin));
  REQUIRE_THAT(linear2_biases_grad.at({0, 4}),
               Catch::Matchers::WithinAbs(-0.12466946989297867, margin));
  REQUIRE_THAT(linear2_biases_grad.at({0, 5}),
               Catch::Matchers::WithinAbs(-0.6601961851119995, margin));
  REQUIRE_THAT(linear2_biases_grad.at({0, 6}),
               Catch::Matchers::WithinAbs(-0.6110351085662842, margin));
  REQUIRE_THAT(linear2_biases_grad.at({0, 7}),
               Catch::Matchers::WithinAbs(0.2578900158405304, margin));

  REQUIRE_THAT(linear3_weights_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(0.04281938076019287, margin));
  REQUIRE_THAT(linear3_weights_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(-0.13847844302654266, margin));
  REQUIRE_THAT(linear3_weights_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(0.05213195085525513, margin));
  REQUIRE_THAT(linear3_weights_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(0.043527111411094666, margin));
  REQUIRE_THAT(linear3_weights_grad.at({1, 0}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear3_weights_grad.at({1, 1}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear3_weights_grad.at({1, 2}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear3_weights_grad.at({1, 3}),
               Catch::Matchers::WithinAbs(0.0, margin));
  REQUIRE_THAT(linear3_weights_grad.at({2, 0}),
               Catch::Matchers::WithinAbs(0.2211311310529709, margin));
  REQUIRE_THAT(linear3_weights_grad.at({2, 1}),
               Catch::Matchers::WithinAbs(-0.4385242760181427, margin));
  REQUIRE_THAT(linear3_weights_grad.at({2, 2}),
               Catch::Matchers::WithinAbs(-0.004744802135974169, margin));
  REQUIRE_THAT(linear3_weights_grad.at({2, 3}),
               Catch::Matchers::WithinAbs(0.2221379578113556, margin));
  REQUIRE_THAT(linear3_weights_grad.at({3, 0}),
               Catch::Matchers::WithinAbs(0.029960935935378075, margin));
  REQUIRE_THAT(linear3_weights_grad.at({3, 1}),
               Catch::Matchers::WithinAbs(-0.09719295799732208, margin));
  REQUIRE_THAT(linear3_weights_grad.at({3, 2}),
               Catch::Matchers::WithinAbs(0.03629687428474426, margin));
  REQUIRE_THAT(linear3_weights_grad.at({3, 3}),
               Catch::Matchers::WithinAbs(0.030935149639844894, margin));
  REQUIRE_THAT(linear3_weights_grad.at({4, 0}),
               Catch::Matchers::WithinAbs(0.01234524231404066, margin));
  REQUIRE_THAT(linear3_weights_grad.at({4, 1}),
               Catch::Matchers::WithinAbs(-0.04004783183336258, margin));
  REQUIRE_THAT(linear3_weights_grad.at({4, 2}),
               Catch::Matchers::WithinAbs(0.014955931343138218, margin));
  REQUIRE_THAT(linear3_weights_grad.at({4, 3}),
               Catch::Matchers::WithinAbs(0.012746660970151424, margin));
  REQUIRE_THAT(linear3_weights_grad.at({5, 0}),
               Catch::Matchers::WithinAbs(0.1537054032087326, margin));
  REQUIRE_THAT(linear3_weights_grad.at({5, 1}),
               Catch::Matchers::WithinAbs(-0.49413707852363586, margin));
  REQUIRE_THAT(linear3_weights_grad.at({5, 2}),
               Catch::Matchers::WithinAbs(0.18891066312789917, margin));
  REQUIRE_THAT(linear3_weights_grad.at({5, 3}),
               Catch::Matchers::WithinAbs(0.15152102708816528, margin));
  REQUIRE_THAT(linear3_weights_grad.at({6, 0}),
               Catch::Matchers::WithinAbs(0.08460792154073715, margin));
  REQUIRE_THAT(linear3_weights_grad.at({6, 1}),
               Catch::Matchers::WithinAbs(-0.25620338320732117, margin));
  REQUIRE_THAT(linear3_weights_grad.at({6, 2}),
               Catch::Matchers::WithinAbs(0.0901574194431305, margin));
  REQUIRE_THAT(linear3_weights_grad.at({6, 3}),
               Catch::Matchers::WithinAbs(0.08143802732229233, margin));
  REQUIRE_THAT(linear3_weights_grad.at({7, 0}),
               Catch::Matchers::WithinAbs(0.013696698471903801, margin));
  REQUIRE_THAT(linear3_weights_grad.at({7, 1}),
               Catch::Matchers::WithinAbs(0.012416905723512173, margin));
  REQUIRE_THAT(linear3_weights_grad.at({7, 2}),
               Catch::Matchers::WithinAbs(-0.040480487048625946, margin));
  REQUIRE_THAT(linear3_weights_grad.at({7, 3}),
               Catch::Matchers::WithinAbs(0.014366880059242249, margin));

  REQUIRE_THAT(linear3_biases_grad.at({0, 0}),
               Catch::Matchers::WithinAbs(0.7025195360183716, margin));
  REQUIRE_THAT(linear3_biases_grad.at({0, 1}),
               Catch::Matchers::WithinAbs(-1.262916088104248, margin));
  REQUIRE_THAT(linear3_biases_grad.at({0, 2}),
               Catch::Matchers::WithinAbs(-0.14777225255966187, margin));
  REQUIRE_THAT(linear3_biases_grad.at({0, 3}),
               Catch::Matchers::WithinAbs(0.708168625831604, margin));
}
