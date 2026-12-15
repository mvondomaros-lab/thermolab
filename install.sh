#!/usr/bin/env bash
# Install ThermoLab on Linux or macOS (also inside a JupyterHub terminal):
#
#   curl -fsSL https://raw.githubusercontent.com/mvondomaros-lab/thermolab/main/install.sh | bash
#
# The script installs pixi if needed, downloads ThermoLab to ~/thermolab,
# creates its environment, registers a Jupyter kernel, runs a self-test and puts
# working copies of the notebooks into ~/thermolab/work. Run it again at any time
# to update: notebooks you have worked on are never overwritten (a new version
# appears next to yours as NAME.new.ipynb).
#
# To start from scratch with the current version, add "-s -- --reset":
#
#   curl -fsSL https://raw.githubusercontent.com/mvondomaros-lab/thermolab/main/install.sh | bash -s -- --reset
#
# This moves your work/ folder aside (to work-backup-DATE, nothing is deleted),
# discards every other local change in ~/thermolab, empties the cache of
# calculations and the error budget, and installs the current version.
set -euo pipefail

RESET=0
for argument in "$@"; do
    case "$argument" in
        --reset) RESET=1 ;;
        *) echo "unknown option: $argument (the only option is --reset)" >&2; exit 2 ;;
    esac
done

TARGET="${THERMOLAB_HOME:-$HOME/thermolab}"
REPO="${THERMOLAB_REPO:-https://github.com/mvondomaros-lab/thermolab.git}"
BRANCH="${THERMOLAB_BRANCH:-main}"

export PATH="$HOME/.pixi/bin:$PATH"
export PIXI_NO_TELEMETRY=1  # no installation ping
if ! command -v pixi >/dev/null 2>&1; then
    echo ">>> Installing pixi"
    curl -fsSL https://pixi.sh/install.sh | bash
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
if [ -d "$TARGET/.git" ] && [ "$RESET" = 1 ]; then
    echo ">>> Resetting $TARGET"
    if [ -d "$TARGET/work" ]; then
        mv "$TARGET/work" "$TARGET/work-backup-$STAMP"
        echo "    your notebooks are now in work-backup-$STAMP"
    fi
    git -C "$TARGET" fetch origin "$BRANCH"
    git -C "$TARGET" checkout -q -f -B "$BRANCH" FETCH_HEAD
    CACHE="${THERMOLAB_CACHE:-$HOME/.cache/thermolab}"
    case "$CACHE" in
        */thermolab|*/thermolab/) rm -rf "$CACHE"; echo "    emptied the cache $CACHE" ;;
        *) echo "    cache $CACHE left untouched (unexpected name); delete it yourself if wanted" ;;
    esac
elif [ -d "$TARGET/.git" ]; then
    echo ">>> Updating $TARGET"
    # Notebooks changed in notebooks/ (or in solutions/, which older versions
    # shipped) would block the update: move edited ones to work/, restore
    # deleted ones, so that the pull meets a clean tree there.
    # (The list is read completely before the loop: git diff may hold the index lock.)
    changed="$(git -C "$TARGET" diff --name-only HEAD -- notebooks solutions)"
    while read -r file; do
        [ -n "$file" ] || continue
        if [ -e "$TARGET/$file" ]; then
            mkdir -p "$TARGET/work"
            name="$(basename "$file" .ipynb)"
            case "$file" in solutions/*) name="$name.solved" ;; esac
            kept="$TARGET/work/$name.ipynb"
            [ -e "$kept" ] && kept="$TARGET/work/$name.kept-$STAMP.ipynb"
            mv "$TARGET/$file" "$kept"
            echo "    your edited $file is now ${kept#"$TARGET"/}"
        fi
        git -C "$TARGET" checkout -q HEAD -- "$file"
    done <<< "$changed"
    git -C "$TARGET" pull --ff-only
else
    echo ">>> Downloading ThermoLab to $TARGET"
    git clone --branch "$BRANCH" "$REPO" "$TARGET"
fi

# solutions/ is no longer part of ThermoLab; remove what Jupyter left there.
rm -rf "$TARGET/solutions/.ipynb_checkpoints"
rmdir "$TARGET/solutions" 2>/dev/null || true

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

ThermoLab is ready in $TARGET

  Own computer: open a new terminal (so that pixi is on your PATH), then
                cd $TARGET && pixi run lab
  JupyterHub:   open $TARGET/work/00_start.ipynb in the file browser and
                choose the kernel "Python (thermolab)".
MESSAGE
