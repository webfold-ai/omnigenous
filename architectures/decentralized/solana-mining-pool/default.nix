{ peregrineLib }:
peregrineLib.buildSolanaIdl {
  src = peregrineLib.src;
  workspaceDir = ./.;
  sourceRoot = "source/architectures/decentralized/solana-mining-pool";
  programName = "solana-mining-pool";
  keypair = ../local-dev-keypair.json;
}
