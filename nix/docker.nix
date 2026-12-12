{
  pkgs,
  lib ? pkgs.lib,
  rustPackages,
  inputs,
  externalRustPackages,
}:
let
  # We need this because the solana validator require the compiled .so files of the Solana programs,
  # but since nix can't copy those files using a relative path because they're not tracked by git,
  # we have to use an absolute path and mark it impure to make this work as expected.
  peregrineHome = builtins.getEnv "PEREGRINE_HOME";
  coordinatorSrc = builtins.path {
    path = "${peregrineHome}/architectures/decentralized/solana-coordinator";
    name = "solana-coordinator";
  };
  authorizerSrc = builtins.path {
    path = "${peregrineHome}/architectures/decentralized/solana-authorizer";
    name = "solana-authorizer";
  };

  solana = inputs.solana-pkgs.packages.${pkgs.stdenv.hostPlatform.system}.default;


  dockerPackages = {

    docker-peregrine-solana-test-validator = pkgs.dockerTools.streamLayeredImage {
      name = "peregrine-solana-test-validator";
      tag = "latest";

      contents = with pkgs; [
        bashInteractive
        bzip2
        gnutar
        solana
        gnugrep
        coreutils

        (pkgs.runCommand "copy-solana-programs" { } ''
          mkdir -p $out/bin
          mkdir -p $out/local
          chmod 755 $out/local
          cp ${../docker/test/peregrine_solana_validator_entrypoint.sh} $out/bin/peregrine_solana_validator_entrypoint.sh
          cp -r ${coordinatorSrc} $out/local
          cp -r ${authorizerSrc} $out/local
          mv $out/local/*solana-coordinator $out/local/solana-coordinator
          mv $out/local/*solana-authorizer $out/local/solana-authorizer
          chmod +x $out/bin/peregrine_solana_validator_entrypoint.sh
        '')
      ];

      config = {
        WorkingDir = "/tmp";
        Entrypoint = [ "/bin/peregrine_solana_validator_entrypoint.sh" ];
        ExposedPorts = {
          "8899/tcp" = { };
          "8900/tcp" = { };
        };
      };
    };

    docker-peregrine-gateway-node = pkgs.dockerTools.streamLayeredImage {
      name = "peregrine-gateway-node";
      tag = "latest";

      contents = [
        pkgs.cacert
        rustPackages."bin-peregrine-inference-node-gateway-node"
        (pkgs.runCommand "gateway-setup" { } ''
          mkdir -p $out/tmp
        '')
      ];

      config = {
        Entrypoint = [ "/bin/bin-peregrine-inference-node-gateway-node" ];
        ExposedPorts = {
          "8000/tcp" = { };
        };
      };
    };

  };
in
lib.optionalAttrs pkgs.stdenv.isLinux dockerPackages
