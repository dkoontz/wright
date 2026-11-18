#!/usr/bin/env bash
# Build Wright on a Gaudi 2 host. Copy this script with the repo and run it
# in the checkout, on the host:
#
#   scripts/build_gaudi.sh            # serving build (the gaudi group)
#   scripts/build_gaudi.sh --dev      # plus test tools (the gaudi-dev group)
#
# The script needs uv, rustup, and the HabanaSynapse stack. See docs/install.md.
# It builds nothing on this machine if a tool is missing; it stops and says
# which one.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

group=gaudi
if [[ "${1:-}" == "--dev" ]]; then
  group=gaudi-dev
elif [[ -n "${1:-}" ]]; then
  echo "error: unknown argument '$1'; use --dev or nothing" >&2
  exit 2
fi

# Name the tools that a login shell finds but a plain 'ssh host cmd' shell
# often does not.
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "error: $1 is not on PATH; install it first (docs/install.md)" >&2
    exit 1
  }
}

need uv
need rustup # cargo comes from the toolchain that rust-toolchain.toml pins
rustup which cargo >/dev/null
if [[ ! -d /opt/habanalabs/engines_fw ]]; then
  echo "error: /opt/habanalabs/engines_fw is missing; install habanalabs-graph" >&2
  exit 1
fi
need tpc-clang # from habanalabs-tools; the build builds the TPC kernels

echo "==> uv sync --locked --no-default-groups --group $group"
uv sync --locked --no-default-groups --group "$group"

if [[ "$group" == "gaudi-dev" ]]; then
  # Refresh the native extension and the development type stubs.
  echo "==> scripts/rust_build_and_types.py"
  uv run python scripts/rust_build_and_types.py
fi

echo "==> checking the built extension"
uv run python - <<'EOF'
import resin._resin as native
print("ok: resin._resin from", native.__file__)
EOF
echo "==> done; the checkout is built with group '$group'"
