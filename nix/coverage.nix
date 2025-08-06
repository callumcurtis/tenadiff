{ lib, stdenv, cmake, catch2_3, lcov }:

stdenv.mkDerivation {
  name = "coverage";

  src = lib.sourceByRegex ./.. [
    "^include.*$"
    "^src.*$"
    "^test.*$"
    "^CMakeLists\.txt$"
  ];

  nativeBuildInputs = [ cmake ];
  buildInputs = [ catch2_3 ];
  checkInputs = [ lcov ];
  doCheck = true;

  configurePhase = ''
    cmake -S . -B build -DENABLE_COVERAGE=ON
  '';

  buildPhase = ''
    cmake --build build --target test
  '';

  checkPhase = ''
    ./build/test/test
  '';

  # Builds the coverage report; does not install an executable.
  installPhase = ''
    lcov --capture --directory build --output-file coverage.info --ignore-errors inconsistent
    lcov --extract coverage.info /build/source/src --output-file src-coverage.info --ignore-errors inconsistent
    genhtml src-coverage.info --output-directory $out --ignore-errors inconsistent
    cp src-coverage.info $out/coverage.info
  '';
}
