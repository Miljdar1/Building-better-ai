#!/usr/bin/env bash
# Launch in a terminal: bash install.sh. GUI is optional; --cli is available.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
script="$PWD/install.sh"
# A file-manager launch usually has no terminal for sudo prompts. Open one
# explicitly when possible; do not run apt or the installer as root.
if (( $# == 0 )) && [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} && ! -t 0 && -z ${GUFO_TERMINAL_CHILD:-} ]]; then
  export GUFO_TERMINAL_CHILD=1
  if command -v x-terminal-emulator >/dev/null; then
    exec x-terminal-emulator -e /bin/bash "$script"
  elif command -v gnome-terminal >/dev/null; then
    exec gnome-terminal -- /bin/bash "$script"
  elif command -v konsole >/dev/null; then
    exec konsole -e /bin/bash "$script"
  elif command -v xterm >/dev/null; then
    exec xterm -e /bin/bash "$script"
  fi
  # GUI remains usable if all dependencies are already present.
fi
if [[ $(id -u) == 0 ]]; then
  echo "Run as a normal user, not root." >&2; exit 1
fi
if ! command -v python3 >/dev/null; then
  echo "Python 3 must be installed first. On supported Ubuntu: sudo apt install python3" >&2
  exit 1
fi
if (( $# == 0 )) && [[ -n ${DISPLAY:-}${WAYLAND_DISPLAY:-} ]]; then
  if ! python3 -c 'import tkinter' 2>/dev/null; then
    if ! grep -qx "ID=ubuntu" /etc/os-release || ! grep -qx 'VERSION_ID="26.04"' /etc/os-release; then
      echo "Optional GUI package installation is limited to Ubuntu 26.04." >&2; exit 1
    fi
    if [[ ! -t 0 ]]; then
      echo "Run bash install.sh in a terminal or install python3-tk first." >&2; exit 1
    fi
    read -r -p "Install the graphical interface (python3-tk) using apt? [y/N] " reply
    if [[ "$reply" == y || "$reply" == Y ]]; then
      sudo apt-get install -- python3-tk
    else
      exec python3 installer.py --cli
    fi
  fi
  exec python3 installer.py --gui
fi
exec python3 installer.py "$@"
