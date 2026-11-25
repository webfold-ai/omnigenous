{
  lib,
  self,
  inputs,
  ...
}:
{
  flake =
    let
      keys = import ./keys.nix;
      backend-port = "3000";

      peregrine-website-backend =
        secret-file:
        {
          config,
          pkgs,
          lib,
          ...
        }:
        {
          age.secrets.backendRpc = {
            file = secret-file;
            owner = "root";
            group = "root";
          };

          systemd.services.backend = {
            description = "peregrine website backend";
            wantedBy = [ "multi-user.target" ];
            wants = [ "network-online.target" ];
            after = [ "network-online.target" ];
            environment = {
              PORT = backend-port;
              # the RPC urls, alongside the contract addrs, are defined in the EnvironmentFile since they contain secrets.
            };
            serviceConfig = {
              Type = "simple";
              StateDirectory = "backend";
              DynamicUser = true;
              EnvironmentFile = config.age.secrets.backendRpc.path;
              Environment = "NODE_OPTIONS='--max-old-space-size=3000 --enable-source-maps'";
              # don't start until we have DNS!
              ExecStartPre = "/bin/sh -c 'until ${pkgs.bind.host}/bin/host example.com; do sleep 1; done'";
              ExecStart = lib.getExe pkgs.peregrine-website-backend;

              # restart if something breaks, e.g. OOM
              Restart = "on-failure";
              RestartSec = "5s";
            };
          };
        };

      persistentPeregrineWebsite =
        {
          configName,
          backendSecret,
          miningPoolRpc,
          coordinatorCluster,
          miningPoolCluster,
          hostnames ? [ ],
        }:
        lib.nixosSystem {
          system = "x86_64-linux";
          modules = [
            self.nixosModules.base-system
            self.nixosModules.debug-ssh
            (peregrine-website-backend backendSecret)
            (
              {
                lib,
                pkgs,
                ...
              }:
              let
                backendPath = "/api";
                peregrine-website-frontend = pkgs.callPackage ../website/frontend {
                  inherit
                    miningPoolRpc
                    backendPath
                    coordinatorCluster
                    miningPoolCluster
                    ;
                };
              in
              {
                garnix.server.persistence = {
                  enable = true;
                  name = configName;
                };
                services.caddy =
                  let
                    cfg = ''
                      handle {
                        root * ${peregrine-website-frontend}
                        ${serveStaticSpa}
                      }

                      handle_path ${backendPath}/* {
                        reverse_proxy :${backend-port}
                      }
                    '';
                  in
                  {
                    enable = true;
                    virtualHosts = {
                      "http://${configName}.*.peregrine.nousresearch.garnix.me".extraConfig = cfg;
                      "http://${configName}.*.peregrine.peregrinefoundation.garnix.me".extraConfig = cfg;
                    }
                    // (lib.genAttrs hostnames (_: {
                      extraConfig = cfg;
                    }));
                  };
              }
            )
          ];
        };

      mainnetFrontendRpc = "https://quentin-uzfsvh-fast-mainnet.helius-rpc.com";
      devnetFrontendRpc = "https://bree-dtgg3j-fast-devnet.helius-rpc.com";

      serveStaticSpa = ''
        # we want index.html to have no cache, since it's tiny
        # but all other files to be cached.
        # since there's multiple paths that serve index.html,
        # we only cache files that "exist", and skip caching
        # on files that don't (and index.html)

        @index_html path /index.html
        header @index_html Cache-Control "no-cache, no-store, must-revalidate"
        header @index_html Pragma "no-cache" 
        header @index_html Expires "0"


        @existing_non_index {
            file {path}
            not path /index.html
        }
        file_server @existing_non_index

        @spa_routes {
          not file {path}
        }

        header @spa_routes Cache-Control "no-cache, no-store, must-revalidate"
        header @spa_routes Pragma "no-cache" 
        header @spa_routes Expires "0"
        rewrite @spa_routes /index.html

        file_server
      '';
    in
    {
      nixosModules = {
        base-system = {
          imports = [
            inputs.garnix-lib.nixosModules.garnix
            inputs.agenix.nixosModules.default
          ];

          config = {
            # required minimal setup for garnix
            garnix.server.enable = true;

            # allow decrypting secrets
            age.identityPaths = [
              "/var/garnix/keys/repo-key"
            ];

            # assume we're doing webserver work
            networking.firewall.allowedTCPPorts = [
              80
              443
            ];

            # some swap for good luck
            swapDevices = [
              {
                device = "/var/lib/swapfile";
                size = 8 * 1024;
              }
            ];
            zramSwap.enable = true;

            # custom pkgs overlays
            nixpkgs = import ./nixpkgs.nix { inherit inputs; };

            system.stateVersion = "25.05";
          };
        };

        # lets devs SSH into these boxes. probably don't enable in production for safety.
        debug-ssh = {
          services.openssh = {
            enable = true;
            settings = {
              PasswordAuthentication = false;
              KbdInteractiveAuthentication = false;
            };
          };
          users.users."nous" = {
            isNormalUser = true;
            home = "/home/nous";
            description = "debug ssh user";
            extraGroups = [ "wheel" ];
            openssh.authorizedKeys.keys = keys.allKeys;
          };
          security.sudo.wheelNeedsPassword = false;
        };
      };

      # server for hosting the frontend/backend, for testing
      nixosConfigurations."peregrine-http-devnet" = persistentPeregrineWebsite {
        configName = "peregrine-http-devnet";
        hostnames = [ "devnet-preview.peregrine.network" ];
        backendSecret = ../secrets/devnet/backend-old.age;
        miningPoolRpc = devnetFrontendRpc;
        coordinatorCluster = "devnet";
        miningPoolCluster = "devnet";
      };
      nixosConfigurations."peregrine-http-mainnet" = persistentPeregrineWebsite {
        configName = "peregrine-http-mainnet";
        hostnames = [
          "mainnet-preview.peregrine.network"
          "peregrine.network"
        ];
        backendSecret = ../secrets/mainnet/backend-old.age;
        miningPoolRpc = mainnetFrontendRpc;
        coordinatorCluster = "devnet";
        miningPoolCluster = "mainnet";
      };

      # server for hosting the mainnet docs & frontend/backend.
      nixosConfigurations."peregrine-http" =
        let
          system = "x86_64-linux";
        in
        lib.nixosSystem {
          inherit system;
          modules = [
            self.nixosModules.base-system
            self.nixosModules.debug-ssh
            (peregrine-website-backend ../secrets/mainnet/backend-old.age)
            (
              {
                pkgs,
                ...
              }:
              let
                backendPath = "/api";
                peregrine-website-frontend = pkgs.callPackage ../website/frontend {
                  miningPoolRpc = mainnetFrontendRpc;
                  inherit backendPath;
                  coordinatorCluster = "devnet";
                  miningPoolCluster = "mainnet";
                };
              in
              {
                # don't lose our nice db every time we deploy!
                garnix.server.persistence = {
                  enable = true;
                  name = "peregrine-mainnet";
                };

                services.caddy = {
                  enable = true;
                  virtualHosts =
                    let
                      peregrine-website = ''
                        handle {
                          root * ${peregrine-website-frontend}
                          ${serveStaticSpa}
                        }

                        handle_path ${backendPath}/* {
                          reverse_proxy :${backend-port}
                        }
                      '';
                    in
                    {
                      "https://docs.peregrine.network".extraConfig = ''
                        root * ${self.packages.${system}.peregrine-book}
                        file_server
                      '';

                      "https://peregrine.network".extraConfig = peregrine-website;
                      "http://peregrine-http.main.peregrine.nousresearch.garnix.me".extraConfig = peregrine-website;
                      "http://peregrine-http.main.peregrine.peregrinefoundation.garnix.me".extraConfig = peregrine-website;
                    };
                };
              }
            )
          ];
        };

      # server for hosting docs, for test deploys
      nixosConfigurations."peregrine-http-docs" =
        let
          system = "x86_64-linux";
        in
        lib.nixosSystem {
          inherit system;
          modules = [
            self.nixosModules.base-system
            (
              { ... }:
              {
                services.caddy =
                  let
                    conf = ''
                      root * ${self.packages.${system}.peregrine-book}
                      file_server
                    '';
                  in
                  {
                    enable = true;
                    virtualHosts = {
                      "http://peregrine-http-docs.test-deploy-docs.peregrine.nousresearch.garnix.me".extraConfig = conf;
                      "http://peregrine-http-docs.test-deploy-docs.peregrine.peregrinefoundation.garnix.me".extraConfig = conf;
                      "http://docs-preview.peregrine.network".extraConfig = conf;
                    };
                  };
              }
            )
          ];
        };
    };

  perSystem =
    { pkgs, ... }:
    {
      checks =
        let
          configsToCheck = lib.filterAttrs (
            name: attrs: attrs.config.services.caddy.enable or false
          ) self.nixosConfigurations;

          # Helper function to create a check for a specific configuration
          validateCaddyfile =
            configName: attrs:
            let
              caddyConfig = attrs.config.services.caddy.configFile;
            in
            {
              name = "validate-${configName}-caddyfile";
              value =
                pkgs.runCommand "validate-${configName}-caddyfile"
                  {
                    nativeBuildInputs = with pkgs; [
                      bubblewrap
                      caddy
                    ];
                  }
                  ''
                    # the file must be named Caddyfile to have it validated.
                    cp ${caddyConfig} ./Caddyfile

                    # use bubblewrap to remap /var that caddy wants to write logs to
                    bwrap \
                      --ro-bind /nix /nix \
                      --dir /var \
                      --bind . /tmp/work \
                      --chdir /tmp/work \
                      caddy validate --config ./Caddyfile

                    # create an empty file to mark success
                    touch $out
                  '';
            };
        in
        # check caddyfiles in each nixos configuration
        lib.mapAttrs' validateCaddyfile configsToCheck;
    };
}
