# webtrainer's lean crates (webtrainer-harness plus its two path dependencies cost-estimate and compute-catalog) on the
# Tasmanian Cloud build layer (tas-nix-build), the way memoryfold does it. See docs/NIX.md.
#
# This is a SECOND flake: the repository root already has a flake.nix (the upstream Psyche one), which this does not touch.
#   nix build ./nix/harness#webtrain-harness       the CLI
#   nix build ./nix/harness#checks.x86_64-linux.harness-tests   (also harness-fmt)
#   nix flake check ./nix/harness
#   nix develop ./nix/harness
# Only git-tracked files are visible to Nix: `git add` new files first.
{
  description = "webtrain-harness (prices a training run before it starts) built with the tas-nix-build library";

  inputs = {
    # The build layer, pinned by revision (same pin as memoryfold's flake).
    tas-nix.url = "git+https://github.com/Tasmanian-Cloud/hosting-runtime?dir=nix&rev=b42be0f2381f77a09e6cc86bb42f6d398b2e7b7a&shallow=1";

    # hashtrinity, the one dependency of the harness, resolved from this input as a path (see `cargoConfig`).
    hashtrinity = { url = "git+https://github.com/Ptyktos/hashtrinity?rev=21ca871bf6b7b0d180746ea96d3cf28578c1756c&shallow=1"; flake = false; };
    # hashtrinity's manifest pulls `apeiron` from github.com/Ptyktos/apeiron, which no longer exists there: the source now
    # lives on the `apeiron` branch of Ptyktos/hashtrinity. Pinned by commit, patched into hashtrinity's manifest below.
    apeiron = { url = "git+https://github.com/Ptyktos/hashtrinity?rev=255ca3018a0f06300153d905cb19b37ea548bb56&shallow=1"; flake = false; };
    # compute-catalog's `tcofold` (git, same pin the manifest names).
    ai-gateway = { url = "git+https://github.com/Ptyktos/ai-gateway?rev=9c4c5cc13a72d11025198173f93279d21be8842f&shallow=1"; flake = false; };
  };

  outputs =
    { self, tas-nix, hashtrinity, apeiron, ai-gateway, ... }:
    let
      system = "x86_64-linux";
      pkgs = tas-nix.inputs.nixpkgs.legacyPackages.${system};
      lib = pkgs.lib;
      # `self` is the whole repository (the flake lives in nix/harness).
      repo = "${self}/../..";

      # hashtrinity with its `apeiron` dependency pointed at the pinned apeiron input.
      hashtrinityPatched = pkgs.runCommand "hashtrinity-apeiron-patched" { } ''
        cp -r ${hashtrinity} $out
        chmod -R u+w $out
        sed -i 's|^apeiron = .*$|apeiron = { path = "${apeiron}", version = "0.1.0" }|' $out/Cargo.toml
        grep -q '^apeiron = { path = "${apeiron}"' $out/Cargo.toml
      '';

      # One hashtrinity for the whole graph: a cargo `[patch]` in the tree's .cargo/config.toml (kept outside Cargo.toml and
      # pointing at a store path outside the tree, for the reasons in memoryfold's flake.nix).
      cargoConfig = pkgs.writeText "config.toml" ''
        [patch."https://github.com/Ptyktos/hashtrinity"]
        hashtrinity = { path = "${hashtrinityPatched}" }
        hashtrinity_derive = { path = "${hashtrinityPatched}/hashtrinity_derive" }
      '';

      # Crane runs `cargo metadata` on every git checkout; ai-gateway's root manifest is a large service with private git
      # dependencies. compute-catalog uses only the `tcofold` package (zero dependencies), so give Crane that directory alone.
      tcofoldVendorable = (pkgs.runCommand "tcofold-only" { } ''
        cp -r ${ai-gateway}/tcofold $out
      '') // { inherit (ai-gateway) rev; };

      # The three crates in one tree: the harness at the root, its siblings beside its sources. Their own empty `[workspace]`
      # tables are removed (path dependencies inside the root become workspace members) and the `../` paths made local.
      mkTree = pkgs.runCommand "webtrain-harness-tree" { } ''
        mkdir -p $out/.cargo
        cp -r ${repo}/webtrainer-harness/. $out/
        chmod -R u+w $out
        rm -rf $out/target $out/docs
        cp -r ${repo}/cost-estimate $out/cost-estimate
        cp -r ${repo}/compute-catalog $out/compute-catalog
        chmod -R u+w $out
        sed -i '/^\[workspace\]$/d' $out/cost-estimate/Cargo.toml $out/compute-catalog/Cargo.toml
        sed -i 's|path = "\.\./cost-estimate"|path = "cost-estimate"|; s|path = "\.\./compute-catalog"|path = "compute-catalog"|' $out/Cargo.toml
        grep -q 'path = "cost-estimate"' $out/Cargo.toml
        grep -q 'path = "compute-catalog"' $out/Cargo.toml
        cp ${cargoConfig} $out/.cargo/config.toml
      '';
      src = pkgs.runCommand "webtrain-harness-src" { } ''
        cp -r ${mkTree} $out
        chmod -R u+w $out
        cp ${./Cargo.lock} $out/Cargo.lock
      '';

      args = {
        name = "webtrain-harness";
        inherit src system;
        lockFile = ./Cargo.lock;
        toolchainFile = ./no-toolchain-file;
        rustChannel = "1.99.0";
        cleanSource = false;
        extraBuildInputs = _: [ (pkgs.linkFarm "hashtrinity-closure" [ { name = "hashtrinity"; path = hashtrinityPatched; } ]) ];
        # the sibling crates are path members; fmt all three (hashtrinity is outside the tree)
        fmtArgs = "--all";
        bins = { webtrain-harness = { }; };
        gitInputs = {
          "https://github.com/Ptyktos/ai-gateway" = tcofoldVendorable;
        };
      };
      p = tas-nix.lib.mkRustPipeline args;

      # quorum: std only, no dependencies; its lock is nix/harness/quorum.Cargo.lock (gen-lock.sh syncs it).
      quorumSrc = pkgs.runCommand "quorum-src" { } ''
        mkdir $out
        cp -r ${repo}/quorum/. $out/
        chmod -R u+w $out
        rm -rf $out/target $out/Cargo.lock
        cp ${./quorum.Cargo.lock} $out/Cargo.lock
      '';
      q = tas-nix.lib.mkRustPipeline {
        name = "quorum";
        inherit system;
        src = quorumSrc;
        lockFile = ./quorum.Cargo.lock;
        toolchainFile = ./no-toolchain-file;
        rustChannel = "1.99.0";
        cleanSource = false;
        bins = { };
      };
    in
    {
      packages.${system} = {
        webtrain-harness = p.bins.webtrain-harness;
        default = p.bins.webtrain-harness;
        # What nix/harness/gen-lock.sh locks.
        webtrain-harness-tree = mkTree;
      };
      checks.${system} = {
        harness-tests = p.checks.test;
        harness-fmt = p.checks.fmt;
        quorum-tests = q.checks.test;
      };
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          tas-nix.inputs.nixpkgs.legacyPackages.${system}.curl
          p.toolchain.build
          pkgs.git
        ] ++ lib.optional (pkgs ? lean4) pkgs.lean4;
      };
    };
}
