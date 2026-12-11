#!/usr/bin/env bash
# Install thermolab on Linux or macOS (also inside a JupyterHub terminal):
#
#   curl -fsSL https://raw.githubusercontent.com/mvondomaros-lab/thermolab/main/install.sh | bash
#
# The script installs pixi if needed, downloads thermolab to ~/thermolab,
# creates its environment, registers a Jupyter kernel, runs a self-test and puts
# working copies of the notebooks into ~/thermolab/work. Run it again at any time
# to update: notebooks you have worked on are never overwritten (a new version
# appears next to yours as NAME.new.ipynb).
set -euo pipefail

TARGET="${THERMOLAB_HOME:-$HOME/thermolab}"
REPO="${THERMOLAB_REPO:-https://github.com/mvondomaros-lab/thermolab.git}"
BRANCH="${THERMOLAB_BRANCH:-main}"

export PATH="$HOME/.pixi/bin:$PATH"
export PIXI_NO_TELEMETRY=1  # no installation ping
if ! command -v pixi >/dev/null 2>&1; then
    echo ">>> Installing pixi"
    curl -fsSL https://pixi.sh/install.sh | bash
fi

if [ -d "$TARGET/.git" ]; then
    echo ">>> Updating $TARGET"
    # Notebooks edited in notebooks/ would block the update: move them to work/ first.
    git -C "$TARGET" diff --name-only -- notebooks | while read -r file; do
        mkdir -p "$TARGET/work"
        name="$(basename "$file" .ipynb)"
        kept="$TARGET/work/$name.ipynb"
        [ -e "$kept" ] && kept="$TARGET/work/$name.kept-$(date +%Y%m%d-%H%M%S).ipynb"
        mv "$TARGET/$file" "$kept"
        git -C "$TARGET" checkout -q -- "$file"
        echo "    your edited $file is now ${kept#"$TARGET"/}"
    done
    git -C "$TARGET" pull --ff-only
else
    echo ">>> Downloading thermolab to $TARGET"
    git clone --branch "$BRANCH" "$REPO" "$TARGET"
fi

cd "$TARGET"
echo ">>> Creating the environment (a few minutes the first time)"
pixi install
echo ">>> Registering the Jupyter kernel 'Python (thermolab)'"
pixi run install-kernel
# A fresh JupyterHub home may lack this directory; kernels cannot start without it.
mkdir -p "$HOME/.local/share/jupyter/runtime"
echo ">>> Self-test"
pixi run check
echo ">>> Working copies of the notebooks in work/"
pixi run work

cat <<MESSAGE

thermolab is ready in $TARGET

  JupyterHub:  open $TARGET/work/00_start.ipynb and choose the
               kernel "Python (thermolab)".
  Laptop:      open a new terminal (so that pixi is on your PATH), then
               cd $TARGET && pixi run lab
MESSAGE
