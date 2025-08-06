{ lib, stdenv, cmake, catch2_3 }:

stdenv.mkDerivation {
  name = "test";

  src = lib.sourceByRegex ./.. [
    "^include.*$"
    "^src.*$"
    "^test.*$"
    "^CMakeLists\.txt$"
  ];

  nativeBuildInputs = [ cmake ];
  buildInputs = [ catch2_3 ];
  doCheck = true;

  configurePhase = ''
    cmake -S . -B build
  '';

  buildPhase = ''
    cmake --build build --target test
  '';

  checkPhase = ''
    ./build/test/test
  '';

  installPhase = ''
    mkdir -p $out/bin
    cp build/test/test $out/bin/test
  '';
}
