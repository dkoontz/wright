"""Hardware-free tests for scripts/purge-typhon-deploy.sh.

Runs the script against a temp HOME with WRIGHT_PURGE_HOST="" (local mode)
and checks the two safety properties: purge renames with the .purged.<ts>
suffix and never deletes, and purge refuses while a bin/wright process runs.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "purge-typhon-deploy.sh"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the script is a bash tool for the Gaudi host"
)


def deploy_tree(tmp_path: Path) -> dict:
    home = tmp_path / "home"
    deploy = home / "inference/wright-vision/ds4.1"
    (deploy / "cache").mkdir(parents=True)
    (deploy / "logs").mkdir()
    (deploy / "serve.pid").write_text("123\n")
    (home / ".cache/resin/gaudi").mkdir(parents=True)
    return {"HOME": str(home), "WRIGHT_DEPLOY": str(deploy)}


def run(env_extra: dict, *args: str) -> subprocess.CompletedProcess:
    import os

    env = {**os.environ, "WRIGHT_PURGE_HOST": "", **env_extra}
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_list_touches_nothing(tmp_path):
    env = deploy_tree(tmp_path)
    result = run(env, "--list")
    assert result.returncode == 0, result.stderr
    assert "manifest (mode=list" in result.stdout
    assert "->" not in result.stdout  # no moves reported
    assert not list(Path(env["WRIGHT_DEPLOY"]).parent.glob("*.purged.*"))
    assert (Path(env["WRIGHT_DEPLOY"]) / "cache").is_dir()  # still there


def a_wright_server_is_running() -> bool:
    """Whether this machine runs a `bin/wright` process. The purge script refuses to work while
    one does, and the refusal is right: it renames the recipe cache out from under a live server.
    `test_purge_refuses_while_server_up` proves that guard, so a host that is serving simply
    cannot host the happy-path test — this suite runs on the Gaudi dev host, where a server is
    often up."""
    probe = subprocess.run(["pgrep", "-f", "bin/wri[g]ht"], capture_output=True)
    return probe.returncode == 0


def test_purge_renames_and_recreates_cache(tmp_path):
    if a_wright_server_is_running():
        pytest.skip("a wright server runs on this host; purge refuses by design")  # ty: ignore[too-many-positional-arguments]
    env = deploy_tree(tmp_path)
    cache = Path(env["WRIGHT_DEPLOY"]) / "cache"
    (cache / "marker").write_text("keepme")
    result = run(env, "--purge")
    assert result.returncode == 0, result.stderr
    deploy = Path(env["WRIGHT_DEPLOY"])
    moved = list(deploy.glob("*.purged.*"))
    assert any(p.name.startswith("cache.purged.") for p in moved), moved
    assert any(p.name.startswith("serve.pid.purged.") for p in moved)
    stamp = re.search(r"cache\.purged\.(\S+)", result.stdout)
    assert stamp and re.fullmatch(r"\d{8}T\d{6}Z", stamp.group(1))
    # nothing deleted: the payload survives in the renamed dir
    assert (deploy / f"cache.purged.{stamp.group(1)}" / "marker").read_text() == "keepme"
    # and an empty cache/ exists again for serve.sh
    assert cache.is_dir() and not any(cache.iterdir())


def test_purge_refuses_while_server_up(tmp_path):
    env = deploy_tree(tmp_path)
    fake = subprocess.Popen(
        ["bash", "-c", "exec -a bin/wright sleep 120"]
    )
    try:
        for _ in range(50):
            probe = subprocess.run(
                ["pgrep", "-f", "bin/wri[g]ht"], capture_output=True
            )
            if probe.returncode == 0:
                break
            time.sleep(0.1)
        result = run(env, "--purge")
        assert result.returncode != 0
        assert "refusing" in result.stderr
        assert (Path(env["WRIGHT_DEPLOY"]) / "cache").is_dir()
        assert not list(Path(env["WRIGHT_DEPLOY"]).parent.glob("*.purged.*"))
    finally:
        fake.kill()
        fake.wait()
