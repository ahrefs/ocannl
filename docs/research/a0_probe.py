"""Make an isolated, short-lived checkout for either Stage1 observer."""

import os
from pathlib import Path
import subprocess


def checkout(rev, tree):
    root = Path(__file__).resolve().parents[2]
    # A hook can export absolute paths to the caller's index and worktree.
    local = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True)
    env = os.environ.copy()
    for key in [*local.splitlines(), "DUNE_BUILD_DIR"]:
        env.pop(key, None)
    sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", rev + "^{commit}"],
        cwd=root, text=True, env=env,
    ).strip()
    print("source", sha, flush=True)
    # The source is available for the entire probe, including when /tmp
    # is a separate mount where local hard links would fail.
    subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", root, tree],
                   env=env, check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", sha], cwd=tree, env=env, check=True)
    return sha, {**env, "OCANNL_BACKEND": "cc"}
