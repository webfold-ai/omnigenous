{
  peregrineLib,
  python312,
  stdenvNoCC,
  config,
  lib,
}:
let
  inherit (peregrineLib)
    cargoArtifacts
    craneLib
    rustWorkspaceArgs
    ;

  # build the actual rust extension that the python peregrine code loads
  rustExtension = craneLib.buildPackage (
    rustWorkspaceArgs
    // {
      inherit cargoArtifacts;
      pname = "peregrine-python-extension";
      cargoExtraArgs =
        " --package peregrine-python-extension"
        + lib.optionalString (config.cudaSupport) " --features parallelism";
      doCheck = false;
    }
  );

  # expected lib file ext for the python extension
  ext = if stdenvNoCC.isDarwin then "dylib" else "so";

in
# a combination of the python files and rust ext for the peregrine python code
stdenvNoCC.mkDerivation {
  __structuredAttrs = true;

  name = "peregrine";
  version = "0.1.0";

  src = ./python/peregrine;

  installPhase = ''
    runHook preInstall

    # create python package dir
    mkdir -p $out/${python312.sitePackages}/peregrine

    # copy all python files
    cp -r * $out/${python312.sitePackages}/peregrine/

    # copy the extension binary file
    cp ${rustExtension}/lib/lib${builtins.replaceStrings [ "-" ] [ "_" ] rustExtension.pname}.${ext} \
       $out/${python312.sitePackages}/peregrine/_peregrine_ext.so

    runHook postInstall
  '';

  doCheck = false;
}
