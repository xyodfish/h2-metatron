#!/usr/bin/env bash
# Extract directly into the final prefix. conda-unpack rewrites embedded paths.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
sha256sum --check --quiet portable/SHA256SUMS
if [[ -e .h2-env ]]; then
  echo "Environment directory already exists: $root/.h2-env" >&2
  exit 1
fi
mkdir .h2-env
tar -xzf portable/h2-linux-x86_64.tar.gz -C .h2-env
PYTHONNOUSERSITE=1 PYTHONPATH= .h2-env/bin/python .h2-env/bin/conda-unpack
scripts/h2-python -c 'import sys, mjlab, torch; print(sys.executable, mjlab.__file__, torch.__version__, torch.cuda.get_device_name())'
