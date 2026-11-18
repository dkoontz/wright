#!/usr/bin/env bash
# One-way dev sync of this checkout to the typhon vision deployment
# (~/inference/wright-vision/ds4.1/repo). A dev tool for the Gaudi serving host, not
# part of any serving or build path.
# The *.so exclude matters: resin/_resin.abi3.so is built per machine, and copying the mac one
# over the Linux one breaks the deploy's venv (invalid ELF header) until maturin rebuilds.
set -euo pipefail
rsync -a \
  --exclude '.git/' --exclude '.venv/' --exclude 'target/' \
  --exclude '__pycache__/' --exclude '*.so' --exclude '*.dylib' --exclude '*.pyd' \
  --exclude '.type-libs/' --exclude '.pytest_cache/' --exclude 'serve.log' --exclude 'serve.pid' \
  "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/" \
  dkoontz@typhon.lan:/home/dkoontz/inference/wright-vision/ds4.1/repo/
