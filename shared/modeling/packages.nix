{ peregrineLib, ... }:

peregrineLib.buildRustPackage {
  needsGpu = true;
  needsPython = "optional";
  cratePath = ./.;
}
