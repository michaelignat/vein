{
  description = "Vein — fast, agent-native game engine in Blood";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs:
        let
          isLinux = pkgs.stdenv.hostPlatform.isLinux;
          bloodCc = pkgs.writeShellScriptBin "blood-cc" (
            if isLinux then
              ''exec "${pkgs.clang}/bin/clang" -fuse-ld=lld "$@"''
            else
              ''exec "${pkgs.clang}/bin/clang" "$@"''
          );
        in
        {
          default = pkgs.mkShell {
            packages =
              [
                pkgs.clang
                pkgs.shader-slang
                bloodCc
              ]
              ++ pkgs.lib.optionals isLinux [
                pkgs.lld
                pkgs.vulkan-headers
                pkgs.vulkan-loader
              ];

            shellHook = ''
              export PATH="$HOME/.blood/bin:$PATH"
              export BLOOD_CC="${bloodCc}/bin/blood-cc"
            '';
          };
        });
    };
}
