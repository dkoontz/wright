#!/usr/bin/env bash
# Purge every cache and residual a Wright test deploy can leave on the Gaudi
# host, so a boot provably compiles everything ("352 compiled, 0 from the
# cache") instead of replaying an artifact from an earlier tree. Renames,
# never deletes: each target moves to <path>.purged.<UTC-timestamp>.
#
#   scripts/purge-typhon-deploy.sh --list    # show the manifest, touch nothing
#   scripts/purge-typhon-deploy.sh           # purge (refuses while a server runs)
#   scripts/purge-typhon-deploy.sh --help
#
# The targets come from the code, not from a guess:
#   - the deployment's RESIN_GAUDI_CACHE (serve.sh exports $HERE/cache;
#     resin_models_gaudi/synapse/build.py::default_cache_root) — recipes/ and
#     gaudi2-*/native/ live under it, and it is also the Synapse-log fallback
#     (synapse/runtime.py::_log_directory).
#   - ~/.cache/resin/gaudi — the default cache root when RESIN_GAUDI_CACHE is
#     unset (build.py::default_cache_root); probes without the env var use it.
#   - ~/.cache/resin/ds41-recipes — the dev tool's recipe root
#     (models/gaudi/tools/ds41_dev.py). The server never reads it; purge it so
#     a later probe cannot.
#   - the deployment's logs/ (serve.sh sets HABANA_LOGS and --synapse-log-dir
#     into it; it grows every boot).
#   - a stale serve.pid.
# No persistent /tmp scratch exists: kernel/recipe builds use per-process
# tempfile.TemporaryDirectory, which removes itself.
#
# Set WRIGHT_PURGE_HOST="" to run against this machine (used by the tests).
set -euo pipefail

HOST=${WRIGHT_PURGE_HOST-dkoontz@typhon.lan}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "${1:-}" in
  --help|-h)
    sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
    exit 0 ;;
  --list) MODE=list ;;
  --purge|"") MODE=purge ;;
  *) echo "unknown argument '$1'; see --help" >&2; exit 2 ;;
esac

run() { # run a snippet on the target machine
  if [ -n "$HOST" ]; then ssh "$HOST" "$@"; else bash -c "$@"; fi
}

if ! run true 2>/dev/null; then
  echo "error: cannot reach ${HOST:-localhost}; the deploy host must be up" >&2; exit 1
fi

SNIPPET='
set -euo pipefail
MODE="'"$MODE"'"
TS=$(date -u +%Y%m%dT%H%M%SZ)
DEPLOY=${WRIGHT_DEPLOY:-$HOME/inference/wright-vision/ds4.1}

# --- guards (purge mode only) -------------------------------------------
if [ "$MODE" = purge ]; then
  if pgrep -f "bin/wri[g]ht" >/dev/null 2>&1; then
    echo "refusing: a wright server is running (pgrep bin/wri*ght)" >&2; exit 1
  fi
  if command -v hl-smi >/dev/null 2>&1; then
    procs=$(hl-smi -q 2>/dev/null | sed -n "/Process id/p" | wc -l)
    if [ "${procs:-0}" -gt 0 ]; then
      echo "refusing: hl-smi reports ${procs} process(es) holding cards" >&2
      hl-smi -q | sed -n "/Process id/p" >&2; exit 1
    fi
  fi
fi

# --- manifest ------------------------------------------------------------
entry() { # path, description
  local p=$1 what=$2
  if [ -e "$p" ]; then
    printf "%-58s %8s  %s  %s\n" "$p" "$(du -sh "$p" 2>/dev/null | cut -f1)" \
      "$(stat -c %y "$p" 2>/dev/null | cut -c1-19)" "$what"
    if [ "$MODE" = purge ]; then
      mv "$p" "$p.purged.$TS"
      echo "  -> moved to $p.purged.$TS"
      # recreate an empty cache root so serve.sh does not need to mkdir
      case "$(basename "$p")" in cache) mkdir -p "$p";; esac
    fi
  else
    printf "%-58s %8s  %s  %s\n" "$p" "-" "-" "$what (absent)"
  fi
}

echo "manifest (mode=$MODE host=$(hostname)):"
entry "$DEPLOY/cache"                 "deploy RESIN_GAUDI_CACHE (serve.sh): recipes + kernel libs"
entry "$DEPLOY/logs"                  "deploy Synapse logs (HABANA_LOGS, --synapse-log-dir)"
entry "$DEPLOY/serve.pid"             "deploy pid file"
entry "$HOME/.cache/resin/gaudi"      "default cache root (build.py default_cache_root)"
entry "$HOME/.cache/resin/ds41-recipes" "dev-tool recipe root (tools/ds41_dev.py)"
echo "/tmp: nothing persistent (per-process tempfile.TemporaryDirectory only)"
'
run "$SNIPPET"
