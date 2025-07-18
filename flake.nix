{
  description = "NanoNet";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
      in
      {
        packages = {
          test = pkgs.callPackage ./nix/test.nix { };
          coverage = pkgs.callPackage ./nix/coverage.nix { };
        };
        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            cmake
            catch2_3
            python313
            llvmPackages_20.clang-tools
            lcov
            python313Packages.numpy
            python313Packages.torch
          ];
        };
      }
    );
}
