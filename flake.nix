{
  description = "RealSense Python examples with OpenCV GUI support";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    common.url = "github:JonasHinterdorfer/flake-templates?dir=common";
  };

  outputs = { self, nixpkgs, common }:
    let
      forAllSystems = common.lib.forAllSystems nixpkgs;
    in
    {
      devShells = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};

          opencvGtk = pkgs.python313Packages.opencv4.override {
            enableGtk3 = true;
          };

          pythonEnv = pkgs.python313.withPackages (ps: [
            ps.pip
            ps.setuptools
            ps.wheel
            ps.numpy
            opencvGtk
          ]);

          runtimeLibs = [
            pkgs.libusb1
            pkgs.librealsense
            pkgs.udev
            pkgs.zlib
            pkgs.glib
            pkgs.gtk3
            pkgs.libGL
            pkgs.xorg.libxcb
            pkgs.xorg.libX11
            pkgs.xorg.libXext
            pkgs.xorg.libXrender
            pkgs.stdenv.cc.cc
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [
              pythonEnv
              pkgs.pyright
              pkgs.ruff
              pkgs.black
              pkgs.libusb1
              pkgs.librealsense
              pkgs.udev
              pkgs.zlib
              pkgs.glib
              pkgs.gtk3
              pkgs.libGL
              pkgs.xorg.libxcb
              pkgs.xorg.libX11
              pkgs.xorg.libXext
              pkgs.xorg.libXrender
              pkgs.usbutils
              pkgs.pkg-config
              pkgs.jetbrains.pycharm
            ];

            shellHook = ''
              export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath runtimeLibs}:''${LD_LIBRARY_PATH:-}"

              if [ ! -d .venv ]; then
                echo "Creating Python virtual environment..."
                ${pythonEnv}/bin/python -m venv .venv --system-site-packages
              fi

              source .venv/bin/activate

              pip install --upgrade pip > /dev/null 2>&1

              echo "Python development environment loaded"
              echo "Python version: $(python --version)"
              echo "Virtual environment: .venv (activated, with system-site-packages)"
              echo ""
              echo "Important:"
              echo "  uninstall pip opencv wheel if present:"
              echo "    pip uninstall -y opencv-python opencv-python-headless"
              echo "  install only pyrealsense2 from pip if needed:"
              echo "    pip install --force-reinstall pyrealsense2"
              
              ${common.lib.interactiveDirenvPrompt}
            '';
          };
        });
    };
}
