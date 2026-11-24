{ peregrineLib, ... }:

peregrineLib.buildRustPackage {
  needsPython = "optional";
  cratePath = ./.;
}
