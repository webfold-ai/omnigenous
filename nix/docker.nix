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

  layeringPipeline = pkgs.writeText "reverse-popularity-layering.json" ''
    [
      ["popularity_contest"],
      ["reverse"],
      ["limit_layers", 99]
    ]
  '';

  mkSolanaTestClientImage =
    {
      imageName,
      solanaClientPackage,
      usePython ? false,
    }:
    pkgs.dockerTools.streamLayeredImage {
      name = imageName;
      tag = "latest";
      contents =
        with pkgs;
        [
          solana
          bashInteractive
          busybox
          cacert
          solanaClientPackage
          externalRustPackages.solana-toolbox-cli
          jq
          # Create proper system structure including /tmp
          (pkgs.runCommand "system-setup" { } ''
            mkdir -p $out/etc $out/tmp $out/var/tmp $out/run
            # Create basic passwd and group files
            cat > $out/etc/passwd << EOF
              root:x:0:0:root:/root:/bin/bash
              nobody:x:65534:65534:nobody:/nonexistent:/bin/false
              EOF
            cat > $out/etc/group << EOF
              root:x:0:
              nobody:x:65534:
              EOF
            # Set proper permissions for temp directories
            chmod 1777 $out/tmp
            chmod 1777 $out/var/tmp
            chmod 755 $out/run
          '')
          (pkgs.runCommand "entrypoint" { } ''
            mkdir -p $out/bin
            mkdir -p $out/architectures/decentralized/solana-authorizer/target/deploy
            cp ${../docker/test/client_test_entrypoint.sh} $out/bin/client_test_entrypoint.sh
            cp ${../docker/test/run_owner_entrypoint.sh} $out/bin/run_owner_entrypoint.sh
            chmod +x $out/bin/client_test_entrypoint.sh
            chmod +x $out/bin/run_owner_entrypoint.sh
          '')
        ]
        ++ lib.optionals usePython [
          coreutils
          stdenv.cc
          rdma-core
        ];

      config = {
        Env = [
          "NVIDIA_DRIVER_CAPABILITIES=compute,utility"
          "NVIDIA_VISIBLE_DEVICES=all"
          "LOGNAME=root"
          "TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor"
          "PYTHONUNBUFFERED=1"
          "PYTHON_ENABLED=${if usePython then "true" else "false"}"
        ];
        Entrypoint = [ "/bin/client_test_entrypoint.sh" ];
      };
    };

  dockerPackages = {
    docker-peregrine-solana-client = pkgs.dockerTools.streamLayeredImage {
      name = "peregrine-solana-client";
      tag = "latest";

      contents = with pkgs; [
        bashInteractive
        cacert
        coreutils
        stdenv.cc
        rdma-core
        rustPackages."peregrine-solana-client"
        rustPackages."peregrine-centralized-client"
        rustPackages."inference"
        rustPackages."train"
        rustPackages."bandwidth_test"
        rustPackages."peregrine-sidecar"
        python3Packages.huggingface-hub
        (pkgs.runCommand "entrypoint" { } ''
          mkdir -p $out/bin $out/etc $out/tmp $out/var/tmp $out/run
          cp ${../docker/train_entrypoint.sh} $out/bin/train_entrypoint.sh
          cp ${../docker/sidecar_entrypoint.sh} $out/bin/sidecar_entrypoint.sh
          chmod +x $out/bin/train_entrypoint.sh
          chmod +x $out/bin/sidecar_entrypoint.sh
        '')
      ];

      config = {
        Env = [
          "NVIDIA_DRIVER_CAPABILITIES=all"
          "LD_LIBRARY_PATH=/lib:/usr/lib"
          "LOGNAME=root"
          "TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor"
          "PYTHONUNBUFFERED=1"
        ];
        Entrypoint = [ "/bin/train_entrypoint.sh" ];
      };

      inherit layeringPipeline;
    };

    docker-peregrine-solana-test-client = mkSolanaTestClientImage {
      imageName = "peregrine-solana-test-client";
      solanaClientPackage = rustPackages."peregrine-solana-client";
      usePython = true;
    };

    docker-peregrine-solana-test-client-no-python = mkSolanaTestClientImage {
      imageName = "peregrine-solana-test-client";
      solanaClientPackage = rustPackages."peregrine-solana-client-nopython";
      usePython = false;
    };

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

    docker-peregrine-centralized-client = pkgs.dockerTools.streamLayeredImage {
      name = "peregrine-centralized-client";
      tag = "latest";

      # Copy the binary and the entrypoint script into the image

      contents = [
        pkgs.bashInteractive
        rustPackages."peregrine-centralized-client"
      ];

      config = {
        Env = [
          "NVIDIA_DRIVER_CAPABILITIES=compute,utility"
          "NVIDIA_VISIBLE_DEVICES=all"
          "LOGNAME=root"
          "TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor"
          "TRITON_=/usr/lib64"
          "PYTHONUNBUFFERED=1"
        ];
      };
    };
  };
in
lib.optionalAttrs pkgs.stdenv.isLinux dockerPackages
