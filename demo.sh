#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -x "$HOME/.pixi/bin/pixi" ]; then PATH="$HOME/.pixi/bin:$PATH"; export PATH; fi
unset PYTHONPATH
export PYTHONNOUSERSITE=1
command -v pixi >/dev/null 2>&1 || { printf '%s\n' 'Install Pixi from https://pixi.sh and reopen the terminal.' >&2; exit 1; }
exec pixi run demo "$@"