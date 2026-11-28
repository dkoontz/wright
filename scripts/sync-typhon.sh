#!/usr/bin/env bash
# Publish this checkout to the typhon vision deployment through git, so the deploy
# provably runs reviewed code. A dev tool for the Gaudi serving host; not part of any
# serving or build path.
#
#   scripts/sync-typhon.sh              # publish, rebuild, then prove the trees match
#   scripts/sync-typhon.sh --dry-run    # report every change; touch nothing
#   scripts/sync-typhon.sh --report     # show the deploy's drift; change nothing
#   scripts/sync-typhon.sh --keep-cache # reuse the recipe cache (not recommended)
#   scripts/sync-typhon.sh --keep-logs  # reuse the Synapse log directory too
#   scripts/sync-typhon.sh --branch NAME # publish NAME, not the current branch
#   scripts/sync-typhon.sh --deploy DIR  # publish to another deployment root
#   scripts/sync-typhon.sh --help
#
# Any branch works. The deploy root holds its own .venv, cache and serve.sh, and the
# script names only repo/ inside it, so publishing a branch with --branch reuses them.
# pyproject.toml, uv.lock and deploy/ are shared, so a branch that does not touch them
# boots in the deployment's existing .venv. WRIGHT_DEPLOY and --deploy name a different
# root: a branch that needs its own recipe cache, port or weights gets its own directory.
#
# Why git and not rsync. The deploy ends equal to one commit, file for file. A source
# file this commit deleted then cannot survive on the server and get built, and a hand
# edit made on the server cannot ride into a result. rsync promises neither, and its
# size-and-mtime test can skip a file whose bytes differ.
#
# Five steps, each one something the old rsync path skipped:
#   1  refuse while a Wright server runs on the target
#   2  publish: require the target commit to exist on the fork, and this tree to be clean
#   3  report the deploy's drift against that commit, by content, before touching it
#   4  move to the commit, then clear every cache the boot can read
#   5  rebuild, then prove by content that the deploy equals the commit
#
# Set WRIGHT_SYNC_HOST="" to run against this machine, and WRIGHT_DEPLOY to name another
# deployment root. WRIGHT_SYNC_REPO names the local repo to publish, and
# WRIGHT_SYNC_SKIP_BUILD=1 skips the rebuild. Those exist so
# tests/test_sync_typhon_script.py can drive the script with no typhon host and no card.
set -euo pipefail

HOST=${WRIGHT_SYNC_HOST-dkoontz@typhon.lan}
DEPLOY=${WRIGHT_DEPLOY-/home/dkoontz/inference/wright-vision/ds4.1}
FORK_URL=${WRIGHT_SYNC_FORK-https://github.com/dkoontz/wright.git}
HERE=${WRIGHT_SYNC_REPO-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
SKIP_BUILD=${WRIGHT_SYNC_SKIP_BUILD-}

DRY= KEEP_CACHE= KEEP_LOGS= REPORT_ONLY=
BRANCH=$(git -C "$HERE" rev-parse --abbrev-ref HEAD)
# `shift 2` would abort the script under `set -e` when `--branch` arrives last, so drop the
# two words one at a time. Take the arguments in a loop, so `--report --branch NAME` works
# in any order: a branch other than the one this checkout sits on is the common case here.
while [ "$#" -gt 0 ]; do
  case "$1" in
    --help|-h) awk 'NR>1 && /^#/{sub(/^# ?/, ""); print; next} NR>1{exit}' "$0"; exit 0 ;;
    --dry-run|-n) DRY=1; shift ;;
    --keep-cache) KEEP_CACHE=1; shift ;;
    --keep-logs) KEEP_LOGS=1; shift ;;
    --report) REPORT_ONLY=1; shift ;;
    --branch) BRANCH=${2:?--branch needs a name}; shift; shift ;;
    --deploy) DEPLOY=${2:?--deploy needs a path}; shift; shift ;;
    "") shift ;;
    *) echo "unknown argument '$1'; see --help" >&2; exit 2 ;;
  esac
done

run() { # run a snippet on the target machine
  # Give ssh one argument: the snippet. ssh joins its arguments with spaces and hands the
  # result to the login shell, so a snippet holding newlines or quotes arrives intact only
  # if it stays one word and quotes only the `sh`-compatible way: through bash quoting here.
  if [ -n "$HOST" ]; then ssh -o BatchMode=yes "$HOST" "$*"; else bash -c "$*"; fi
}

if ! run true 2>/dev/null; then
  echo "error: cannot reach ${HOST:-localhost}; the deploy host must be up" >&2; exit 1
fi

# --- 1. the guard ---------------------------------------------------------
# The check scripts/purge-typhon-deploy.sh makes, and for the reason PROGRESS recorded
# on 2026-11-19, when story 11 queued behind story 04's run: a live boot imports
# runner.py and the crates out of this tree, so a change would reach the cards mid-step.
if run 'pgrep -f "bin/wri[g]ht" >/dev/null 2>&1'; then
  echo "refusing: a wright server is running on ${HOST:-localhost} (pgrep bin/wri*ght)" >&2
  echo "stop it first (serve-stop.sh), then sync" >&2
  exit 1
fi

# --- 2. the commit to publish --------------------------------------------
# Git publishes commits, not a working tree, so an uncommitted edit here cannot reach
# typhon. That is a limit and a rail at once: every boot traces to one hash.
case "$BRANCH" in HEAD)
  echo "error: this checkout is detached; name the branch with --branch NAME" >&2; exit 2 ;;
esac
# Ask the fork directly rather than a remote-tracking ref, so the check does not depend on
# how remotes happen to be named here and cannot pass against a stale cached ref.
if ! git -C "$HERE" fetch -q "$FORK_URL" "$BRANCH" 2>/dev/null; then
  echo "error: cannot fetch $BRANCH from $FORK_URL" >&2; exit 1
fi
if [ -n "$REPORT_ONLY" ] || [ -n "$DRY" ]; then
  # Neither mode writes, so judge against what the deploy can actually fetch: the tip the
  # fork holds. Requiring a clean tree here would block the one question these ask.
  TARGET=$(git -C "$HERE" rev-parse FETCH_HEAD)
else
  # Name the local branch, and fall back to the fork tip when this checkout does not have
  # that ref. `--branch` earns its keep on a machine where the branch lives on another
  # worktree or on no local branch at all, where `rev-parse NAME` would abort the script.
  # With no local ref there is no local work to guard, so the fork tip is the whole truth;
  # with one, the ancestor check below still refuses unpushed commits.
  TARGET=$(git -C "$HERE" rev-parse "$BRANCH^{commit}" 2>/dev/null) \
    || TARGET=$(git -C "$HERE" rev-parse FETCH_HEAD)
  if ! git -C "$HERE" merge-base --is-ancestor "$TARGET" FETCH_HEAD 2>/dev/null; then
    echo "error: $BRANCH at $(git -C "$HERE" rev-parse --short "$TARGET") is not on $FORK_URL," >&2
    echo "  so typhon cannot fetch it. Commit your edits, then push them there." >&2
    echo "  git push $FORK_URL $BRANCH" >&2
    exit 1
  fi
  DIRTY=$(git -C "$HERE" status --porcelain | grep -v '^??' || true)
  if [ -n "$DIRTY" ]; then
    echo "error: $BRANCH has uncommitted changes, which git cannot publish:" >&2
    printf '%s\n' "$DIRTY" | sed 's/^/  /' >&2
    exit 1
  fi
fi

echo "publish: $BRANCH $(git -C "$HERE" rev-parse --short "$TARGET")" \
  "'$(git -C "$HERE" log -1 --format=%s "$TARGET")' -> ${HOST:-localhost}:$DEPLOY/repo"

# --- steps 3..5, on the target -------------------------------------------
SNIPPET='
set -uo pipefail
DRY="'"$DRY"'"; REPORT="'"$REPORT_ONLY"'"
KEEP_CACHE="'"$KEEP_CACHE"'"; KEEP_LOGS="'"$KEEP_LOGS"'"
SKIP_BUILD="'"$SKIP_BUILD"'"
BRANCH="'"$BRANCH"'"; TARGET="'"$TARGET"'"
DEPLOY="'"$DEPLOY"'"; REPO="'"$DEPLOY"'/repo"; FORK_URL="'"$FORK_URL"'"

cd "$REPO" || { echo "error: no deploy repo at $REPO" >&2; exit 1; }
command -v git >/dev/null || { echo "error: git is not on PATH" >&2; exit 1; }

# Make origin right rather than trusting it. It used to name the upstream repo, where a
# bare `git pull` would read someone else'"'"'s history.
git remote set-url origin "$FORK_URL"
git fetch -q origin "$BRANCH" || { echo "error: git fetch failed" >&2; exit 1; }
git rev-parse -q --verify "$TARGET^{commit}" >/dev/null \
  || { echo "error: $TARGET is not in this repo even after the fetch" >&2; exit 1; }

# --- 3. drift, by content ------------------------------------------------
# Proof that compares bytes, not timestamps. Building a throwaway index from the target
# commit leaves it with no recorded file sizes, so git cannot lean on cached stat data and
# must hash every file. Costs about 0.1 s for 1,406 files. Comparing against the index the
# deploy already holds would inherit whatever stat data that index last recorded.
IDX=$(mktemp "${TMPDIR:-/tmp}/sync-idx.XXXXXX")
STALE_LIST=$(mktemp "${TMPDIR:-/tmp}/sync-stale.XXXXXX")
trap "rm -f \"$IDX\" \"$STALE_LIST\"" EXIT
GIT_INDEX_FILE="$IDX" git read-tree "$TARGET"
diff_files() { GIT_INDEX_FILE="$IDX" git diff --name-only "$TARGET" --; }

echo "deploy drift vs $(git rev-parse --short "$TARGET"):"
N_DIFF=$(diff_files | grep -c . || true)
diff_files | head -12 | sed "s/^/  differs  /"
[ "${N_DIFF:-0}" -gt 12 ] && echo "  ... and $((N_DIFF - 12)) more"

# Files the target commit does not hold, which `reset --hard` will leave where it is. Ask
# the target-built index, not the deploy index. The deploy index can call a path untracked
# that the commit holds; naming those here would be noise, because `reset --hard` writes the
# committed bytes over them. `--exclude-standard` honours .gitignore, so .venv/,
# target/, artifacts/ and the built extension stay off the list and survive the sync.
# Keep the list in a file, not a variable: bash drops NUL bytes from $(...) output, which
# would glue every path into one entry.
GIT_INDEX_FILE="$IDX" git ls-files -z -o --exclude-standard > "$STALE_LIST"
N_STALE=$(tr -cd "\0" < "$STALE_LIST" | wc -c | tr -d " ")
if [ "${N_STALE:-0}" -gt 0 ]; then
  printf "  %s file(s) exist only on the server: " "$N_STALE"
  tr "\0" "\n" < "$STALE_LIST" | head -6 | paste -sd, -
  [ "${N_STALE}" -gt 6 ] && printf " ... and %s more\n" "$((N_STALE - 6))"
fi
[ "${N_DIFF:-0}" = 0 ] && [ "${N_STALE:-0}" = 0 ] && echo "  none: the server equals this commit"

if [ -n "$REPORT" ]; then exit 0; fi
if [ -n "$DRY" ]; then echo "(dry run: nothing was written)"; exit 0; fi

# --- 4. move to the commit -----------------------------------------------
# Order matters. Move the stale files aside FIRST, then reset. Use neither `checkout -B`
# nor `pull`, and do not reach for `stash push -u` to clear the way: all three stop at an
# untracked file the target commit tracks, and the rsync years left 592 such paths here.
# `reset --hard` writes the committed bytes over them and leaves ignored paths alone, which
# keeps .venv, target/ and resin/_resin.abi3.so alive.
TS=$(date -u +%Y%m%dT%H%M%SZ)
TRASH="$REPO.unsynced.$TS"
MOVED=0
if [ "${N_STALE:-0}" -gt 0 ]; then
  mkdir -p "$TRASH"
  while IFS= read -r -d "" p; do
    [ -n "$p" ] || continue
    case "$p" in */*) mkdir -p "$TRASH/$(dirname "$p")" ;; esac
    mv "$p" "$TRASH/$p" && MOVED=$((MOVED + 1))
  done < "$STALE_LIST"
fi
# Name the published branch before moving the tree. `reset --hard` moves the ref HEAD
# points at, and one deployment root can hold the checkout of more than one branch: pub-
# lishing one with `--branch` while HEAD still named another would silently rewrite that
# other branch ref here, and the next `--report` for that branch would then measure drift
# against the wrong tree. Point the published branch at the commit, make HEAD name it,
# and only then reset.
git update-ref "refs/heads/$BRANCH" "$TARGET" \
  || { echo "error: could not point $BRANCH at $TARGET" >&2; exit 1; }
git symbolic-ref HEAD "refs/heads/$BRANCH" \
  || { echo "error: could not check out $BRANCH" >&2; exit 1; }
git reset --hard -q "$TARGET" || { echo "error: git reset failed" >&2; exit 1; }
SUBJECT=$(git log -1 --format=%s)
echo "deploy now at $(git rev-parse --short HEAD) [$SUBJECT] on $BRANCH" \
  "- $MOVED stale file(s) set aside in $TRASH"

# --- 5. clear the caches the boot can read ------------------------------
# cache/ sits BESIDE repo/, so no git command can invalidate it: a boot replays a recipe
# built from a source file this commit has deleted. Clearing it costs about 3 s of
# recipe compiles (the reports: "352 compiled, 0 from the cache" in 2-4 s, kernels 20 s
# either way) against a 20 minute weight load. Targets match scripts/purge-typhon-deploy.sh.
if [ -z "$KEEP_CACHE" ]; then
  for c in "$DEPLOY/cache" "$HOME/.cache/resin/gaudi" "$HOME/.cache/resin/ds41-recipes"; do
    [ -e "$c" ] || continue
    mv "$c" "$c.purged.$TS"
    case "$(basename "$c")" in cache) mkdir -p "$c" ;; esac
    echo "cache: moved $c aside"
  done
else
  echo "cache: KEPT (--keep-cache); a recipe from older source can still replay"
fi
if [ -z "$KEEP_LOGS" ] && [ -d "$DEPLOY/logs" ]; then
  mv "$DEPLOY/logs" "$DEPLOY/logs.purged.$TS"
fi
mkdir -p "$DEPLOY/logs"
LEFT=$(ls -1d "$DEPLOY"/cache.purged.* 2>/dev/null | wc -l | tr -d " ")
[ "${LEFT:-0}" -gt 3 ] && echo "note: $LEFT cache.purged.* dirs are piling up beside the deploy"

# --- 6. rebuild, then prove ---------------------------------------------
if [ -n "$SKIP_BUILD" ]; then
  echo "build: SKIPPED by WRIGHT_SYNC_SKIP_BUILD -- the extension is NOT rebuilt"
else
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
LOG="$DEPLOY/logs/sync.$TS.log"
echo "build: uv sync --locked --group gaudi-dev"
if ! uv sync --locked --no-default-groups --group gaudi-dev > "$LOG" 2>&1; then
  echo "error: uv sync failed; last lines:" >&2; tail -15 "$LOG" >&2; exit 1
fi
# rust_build_and_types.py runs maturin and then scripts/normalize_stubs.py, which exits 1
# on one pyo3 stub form on this host. maturin installs the extension first, and a .pyi
# is only a type stub, so a warning fits here — the import below is the real check.
echo "build: the native extension"
if ! uv run python scripts/rust_build_and_types.py >> "$LOG" 2>&1; then
  echo "warning: the type-stub refresh failed (known on this host); see $LOG"
fi
if ! uv run python -c "import resin._resin" >> "$LOG" 2>&1; then
  echo "error: the built extension does not import; tail of $LOG:" >&2
  tail -15 "$LOG" >&2; exit 1
fi
# maturin rewrites the tracked resin/_resin.pyi on every build, and what it emits depends on
# the host Python. On typhon (3.15) it writes 73 `Incomplete` markers that
# scripts/normalize_stubs.py cannot map, so that script aborts and the raw stub stays. The
# committed stub went through the normalizer, so it is the better file, and nothing imports a
# .pyi at runtime. Restore it, so the tree equals the commit and `ty` reads the real types.
if ! git diff --quiet -- resin/_resin.pyi; then
  git checkout -- resin/_resin.pyi
  echo "restored the committed resin/_resin.pyi (maturin rewrote it; the extension is unaffected)"
fi
fi

# Proof, after the rebuild, so a build step that wrote into the tree shows up here rather
# than ride into the next boot. Read the index fresh: a diff run writes stat data back into
# the one it used (verified with `git ls-files --debug`), and this pass must not inherit it.
GIT_INDEX_FILE="$IDX" git read-tree "$TARGET"
BAD=$(diff_files | grep -c . || true)
if [ "${BAD:-1}" = 0 ]; then
  echo "verified: all $(git ls-tree -r --name-only "$TARGET" | wc -l | tr -d " ") files in"\
    "$(git rev-parse --short "$TARGET") equal the deploy"
else
  echo "error: $BAD file(s) still differ from the commit:" >&2
  diff_files | head -10 | sed "s/^/  /" >&2
  exit 1
fi
echo "next: cd $DEPLOY && ./serve.sh   (weights take about 20 min)"
'

if [ -n "$HOST" ]; then run "$SNIPPET"; else bash -c "$SNIPPET"; fi
