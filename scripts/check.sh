#!/usr/bin/env bash
# Build the Mojo binary and run every check. Run from anywhere.
#   MOJO=/path/to/mojo scripts/check.sh   to use a mojo that is not on PATH
set -euo pipefail
cd "$(dirname "$0")/.."
MOJO="${MOJO:-mojo}"
mkdir -p build
"$MOJO" build -I model model/main.mojo -o build/phobos-model
python3 -m unittest discover -s tests -v
