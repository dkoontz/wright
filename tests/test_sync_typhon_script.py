"""Hardware-free tests for scripts/sync-typhon.sh.

Runs the script in local mode (WRIGHT_SYNC_HOST="") against throwaway git repos in a
temp directory, so no typhon host and no Gaudi card is involved. The properties under
test are the ones the rsync path could not give:

  - the deploy ends equal to one commit, file for file, in both directions;
  - a hand edit made on the server is reported and then gone;
  - gitignored build state (.venv backups, target/, the built extension) survives;
  - a stale recipe cache is moved aside;
  - the check compares bytes, so a same-size, same-mtime tamper cannot hide;
  - the sync refuses while a bin/wright process runs;
  - `--branch NAME` publishes NAME into a checkout that sits on another branch, without
    rewriting that other branch's ref.
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sync-typhon.sh"

pytestmark = [
    pytest.mark.skipif(shutil.which("git") is None, reason="needs git"),
    pytest.mark.skipif(sys.platform == "win32", reason="a bash tool for the Gaudi host"),
]


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def a_wright_server_is_running() -> bool:
    """Whether this machine runs a `bin/wright` process. The sync refuses while one does,
    for the purge script's reason: a live boot imports this tree, so a change would reach
    the cards mid-step. A host that is serving cannot host the refusal test."""
    return subprocess.run(["pgrep", "-f", "bin/wri[g]ht"], capture_output=True).returncode == 0


def skip_if_serving() -> None:
    if a_wright_server_is_running():
        reason = "a wright server runs on this host; the sync refuses by design"
        pytest.skip(reason)  # ty: ignore[too-many-positional-arguments]


def deploy_pair(tmp_path: Path) -> dict:
    """A published commit and a deploy checkout that has drifted from it.

    The deploy side carries what a real typhon deploy has: gitignored venv backups, a
    cargo target/, the built extension, a recipe cache beside the repo, a purge directory
    from a past run, an edit made by hand on the server, and a file no commit holds.
    """
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", "--initial-branch=main", str(remote))

    src = tmp_path / "src"
    git(tmp_path, "clone", "-q", str(remote), str(src))
    git(src, "config", "user.email", "test@example.invalid")
    git(src, "config", "user.name", "test")

    (src / "sub").mkdir()
    (src / ".gitignore").write_text(".venv*/\ntarget/\nartifacts/\n*.abi3.so\ncache.purged.*/\n")
    (src / "kept.py").write_text("print('kept')\n")
    (src / "changed.py").write_text("print('the first version')\n")
    (src / "removed_later.py").write_text("print('a stale build input')\n")
    (src / "sub" / "added.py").write_text("print('added')\n")
    (src / "resin").mkdir()
    (src / "resin" / "native.rs").write_text("fn kept() {}\n")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "first")
    git(src, "push", "-q", "origin", "HEAD:refs/heads/main")

    deploy = tmp_path / "deploy" / "repo"
    git(tmp_path, "clone", "-q", str(remote), str(deploy))
    git(deploy, "config", "user.email", "test@example.invalid")
    git(deploy, "config", "user.name", "test")
    assert (deploy / "removed_later.py").is_file(), "the deploy must start on the first commit"

    # Publish the second commit only now, so the deploy sits one commit behind it.
    (src / "changed.py").write_text("print('the reviewed version')\n")
    (src / "resin" / "native.rs").write_text("fn kept() {}\nfn added() {}\n")
    (src / "new.py").write_text("print('new file')\n")
    (src / "sub" / "added.py").write_text("print('added')\n")
    (src / "removed_later.py").unlink()
    git(src, "add", "-A")
    git(src, "commit", "-qm", "second")
    git(src, "push", "-q", "origin", "HEAD:refs/heads/main")

    # The deploy's drift: a hand edit on a tracked file, a file no commit holds, and the
    # runtime state a real deploy cannot afford to lose.
    (deploy / "changed.py").write_text("print('an old version')\n")
    (deploy / "server_only.py").write_text("# edited on the box\n")
    for rel in (
        ".venv.pre313.nov28/lib",
        ".venv-dev/bin",
        "target/debug",
        "artifacts",
        "cache.purged.20261119T111422Z",
    ):
        (deploy / rel).mkdir(parents=True)
    (deploy / ".venv.pre313.nov28" / "lib" / "site.py").write_text("# the 3.12 backup\n")
    (deploy / ".venv-dev" / "bin" / "python").write_text("# a stray venv\n")
    (deploy / "target" / "debug" / "libresin.rmeta").write_text("build artifact\n")
    (deploy / "artifacts" / "bench.json").write_text("{}\n")
    (deploy / "resin").mkdir(exist_ok=True)
    (deploy / "resin" / "_resin.abi3.so").write_text("the linux extension\n")
    (deploy / "cache.purged.20261119T111422Z" / "old_recipe").write_text("purged payload\n")

    # A recipe cache lives BESIDE repo/, which is why git cannot invalidate it.
    (tmp_path / "deploy" / "cache" / "recipes").mkdir(parents=True)
    (tmp_path / "deploy" / "cache" / "recipes" / "r.json").write_text("{}\n")

    return {
        "WRIGHT_SYNC_HOST": "",
        "WRIGHT_SYNC_REPO": str(src),
        "WRIGHT_SYNC_FORK": str(remote),
        "WRIGHT_DEPLOY": str(tmp_path / "deploy"),
        "WRIGHT_SYNC_SKIP_BUILD": "1",
    }


def run(env_extra: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env={**os.environ, **env_extra},
        capture_output=True,
        text=True,
        timeout=180,
    )


def test_sync_makes_the_deploy_equal_the_commit(tmp_path):
    skip_if_serving()
    env = deploy_pair(tmp_path)
    result = run(env)
    assert result.returncode == 0, result.stdout + result.stderr
    deploy = Path(env["WRIGHT_DEPLOY"]) / "repo"

    # equal in both directions: nothing stale survives, nothing new is missing
    assert not (deploy / "removed_later.py").exists(), "a deleted source file survived"
    assert (deploy / "changed.py").read_text() == "print('the reviewed version')\n"
    assert (deploy / "sub" / "added.py").is_file()

    # the report names the drift it cleared, which is the proof an exit code is not
    assert "changed.py" in result.stdout, result.stdout
    assert "server_only.py" in result.stdout, result.stdout
    assert "verified:" in result.stdout, result.stdout

    # a second sync finds nothing left to do
    again = run(env)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "none: the server equals this commit" in again.stdout, again.stdout


def test_a_server_hand_edit_is_reported_then_gone(tmp_path):
    skip_if_serving()
    env = deploy_pair(tmp_path)
    report = run(env, "--report")
    assert report.returncode == 0, report.stdout + report.stderr
    assert "differs  changed.py" in report.stdout, report.stdout
    deploy = Path(env["WRIGHT_DEPLOY"]) / "repo"
    assert "an old version" in (deploy / "changed.py").read_text(), "--report wrote to the deploy"

    result = run(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "an old version" not in (deploy / "changed.py").read_text()
    trashes = list(Path(env["WRIGHT_DEPLOY"]).glob("repo.unsynced.*"))
    assert (trashes[0] / "server_only.py").is_file(), "the server-only file was lost, not set aside"


def test_sync_keeps_ignored_build_state(tmp_path):
    skip_if_serving()
    env = deploy_pair(tmp_path)
    result = run(env)
    assert result.returncode == 0, result.stdout + result.stderr
    deploy = Path(env["WRIGHT_DEPLOY"]) / "repo"
    for rel in (
        ".venv.pre313.nov28/lib/site.py",  # the only way back from the current venv
        ".venv-dev/bin/python",
        "target/debug/libresin.rmeta",  # 7 GB the rebuild would have to redo
        "artifacts/bench.json",
        "resin/_resin.abi3.so",  # the built extension, gitignored
        "cache.purged.20261119T111422Z/old_recipe",  # a past purge, kept by rename
    ):
        assert (deploy / rel).is_file(), f"the sync removed {rel}: {result.stdout}"


def test_a_stale_recipe_cache_is_moved_aside(tmp_path):
    skip_if_serving()
    env = deploy_pair(tmp_path)
    cache = Path(env["WRIGHT_DEPLOY"]) / "cache"
    result = run(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cache: moved" in result.stdout, result.stdout
    assert cache.is_dir(), "serve.sh needs the cache root to exist"
    assert not (cache / "recipes" / "r.json").exists(), "a recipe from older source survived"
    assert list(Path(env["WRIGHT_DEPLOY"]).glob("cache.purged.*/recipes/r.json"))

    kept = run({**env, "WRIGHT_SYNC_SKIP_BUILD": "1"}, "--keep-cache")
    assert kept.returncode == 0, kept.stdout + kept.stderr
    assert "--keep-cache" in kept.stdout


def test_a_same_size_edit_with_an_old_timestamp_is_caught(tmp_path):
    """The check must compare bytes, not timestamps. rsync's default is a size-and-mtime
    test, so an edit of the same length carrying an old timestamp looks unchanged -- the
    exact way the old sync path could leave a stale file in place. The script compares
    contents through an index it builds from the target commit, so no timestamp matters.
    """
    skip_if_serving()
    env = deploy_pair(tmp_path)
    assert run(env).returncode == 0
    deploy = Path(env["WRIGHT_DEPLOY"]) / "repo"
    target = git(deploy, "rev-parse", "origin/main").strip()

    original = (deploy / "changed.py").read_text()
    payload = original.replace("reviewed", "unreview")  # 8 for 8: same length, new bytes
    assert len(payload) == len(original) and payload != original
    (deploy / "changed.py").write_text(payload)
    stamp = int(git(deploy, "log", "-1", "--format=%ct", target).strip())
    os.utime(deploy / "changed.py", (stamp, stamp))

    result = run(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "differs  changed.py" in result.stdout, "the tamper was not caught"
    assert (deploy / "changed.py").read_text() == "print('the reviewed version')\n"


def test_dry_run_touches_nothing(tmp_path):
    skip_if_serving()
    env = deploy_pair(tmp_path)
    result = run(env, "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    deploy = Path(env["WRIGHT_DEPLOY"]) / "repo"
    assert (deploy / "removed_later.py").is_file(), "a dry run deleted a file"
    assert "an old version" in (deploy / "changed.py").read_text()
    assert (deploy / "server_only.py").is_file()
    assert not list(Path(env["WRIGHT_DEPLOY"]).glob("repo.unsynced.*"))
    assert (Path(env["WRIGHT_DEPLOY"]) / "cache" / "recipes" / "r.json").is_file(), \
        "a dry run cleared the cache"


def test_sync_refuses_while_a_server_runs(tmp_path):
    env = deploy_pair(tmp_path)
    fake = subprocess.Popen(["bash", "-c", "exec -a bin/wright sleep 120"])
    try:
        for _ in range(50):
            if a_wright_server_is_running():
                break
            time.sleep(0.1)
        else:
            reason = "pgrep -f did not match the fake bin/wright process"
            pytest.skip(reason)  # ty: ignore[too-many-positional-arguments]
        result = run(env)
        assert result.returncode != 0
        assert "refusing" in result.stderr
        deploy = Path(env["WRIGHT_DEPLOY"]) / "repo"
        assert (deploy / "removed_later.py").is_file(), "the sync ran anyway"
        assert "an old version" in (deploy / "changed.py").read_text()
    finally:
        fake.kill()
        fake.wait()


def test_unpushed_work_cannot_be_published(tmp_path):
    """Git publishes commits, not a working tree. That is the rail: a boot always traces
    to a hash a person reviewed, so an edit that was never committed cannot ride along."""
    skip_if_serving()
    env = deploy_pair(tmp_path)
    src = Path(env["WRIGHT_SYNC_REPO"])
    (src / "unreviewed.py").write_text("print('never pushed')\n")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "local only")

    result = run(env)
    assert result.returncode != 0
    assert "is not on" in result.stderr, result.stderr
    deploy = Path(env["WRIGHT_DEPLOY"]) / "repo"
    assert not (deploy / "unreviewed.py").exists()


def test_branch_publishes_into_a_checkout_on_another_branch(tmp_path):
    """One deployment root can hold the checkout of more than one branch, so `--branch`
    must publish the named branch and leave the other branch's ref alone. Two checks
    matter: the tree ends at the named branch's commit, and the ref of the branch that
    HEAD used to name still points where it did. If the script moved the tree with
    `reset --hard` while HEAD named the other branch, that ref would follow the commit
    and that branch's next `--report` would measure drift against the wrong tree.
    """
    skip_if_serving()
    env = deploy_pair(tmp_path)
    src, deploy = Path(env["WRIGHT_SYNC_REPO"]), Path(env["WRIGHT_DEPLOY"]) / "repo"

    # A second published branch, one commit ahead of main, with main left where it was.
    git(src, "checkout", "-q", "-b", "engram")
    (src / "engram_only.py").write_text("print('the other branch')\n")
    git(src, "add", "-A")
    git(src, "commit", "-qm", "on the engram branch")
    git(src, "push", "-q", "origin", "HEAD:refs/heads/engram")
    other_tip = git(deploy, "rev-parse", "refs/heads/main").strip()

    # The deploy sits on main, and the script runs from a checkout on main.
    assert git(deploy, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
    result = run(env, "--branch", "engram")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "publish: engram" in result.stdout, result.stdout

    assert (deploy / "engram_only.py").is_file(), "the named branch did not land"
    assert not (deploy / "removed_later.py").exists()
    assert git(deploy, "rev-parse", "HEAD").strip() == git(src, "rev-parse", "engram").strip()
    assert git(deploy, "rev-parse", "--abbrev-ref", "HEAD").strip() == "engram"
    assert git(deploy, "rev-parse", "refs/heads/main").strip() == other_tip, \
        "--branch rewrote the ref of the branch that HEAD used to name"

    # The other branch can still be published back, so the root works both ways.
    back = run(env, "--branch", "main")
    assert back.returncode == 0, back.stdout + back.stderr
    assert not (deploy / "engram_only.py").exists()


def test_branch_works_when_this_checkout_lacks_that_ref(tmp_path):
    """`--branch` names a branch that may live only on the fork -- the usual case when a
    worktree or another machine holds the work. The script must read it from the fork
    rather than abort on a missing local ref."""
    skip_if_serving()
    env = deploy_pair(tmp_path)
    src = Path(env["WRIGHT_SYNC_REPO"])
    git(src, "push", "-q", "origin", "HEAD:refs/heads/elsewhere")
    result = run(env, "--branch", "elsewhere")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "publish: elsewhere" in result.stdout, result.stdout


def test_an_unpushed_branch_is_refused_by_name(tmp_path):
    skip_if_serving()
    env = deploy_pair(tmp_path)
    result = run(env, "--branch", "no-such-branch")
    assert result.returncode != 0
    assert "cannot fetch" in result.stderr, result.stderr


def test_unknown_argument_is_a_usage_error(tmp_path):
    skip_if_serving()
    env = deploy_pair(tmp_path)
    result = run(env, "--frobnicate")
    assert result.returncode == 2
    assert "unknown argument" in result.stderr
