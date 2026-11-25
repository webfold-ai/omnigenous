{ peregrineLib, ... }:

peregrineLib.buildRustPackage {
  needsPython = "optional";
  needsGpu = true;
  cratePath = ./.;
}
