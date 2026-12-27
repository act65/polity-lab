"""Which code made a result: the commits of the lab and of polity, versions, the machine. Never raises, never names paths outside the repos.

On a dev VM there is no .git, but the sync leaves a note (.vm-run-source) that says the same."""
import importlib.util
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
POLITY = Path(importlib.util.find_spec("polity").origin).parent         # found without importing it, which would start jax


def _git(where, *args):
    try:
        r = subprocess.run(["git", *args], cwd=where, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def commit(where):
    """{branch, commit, uncommitted_files}, or None if nobody knows, as for an installed release."""
    top = _git(where, "rev-parse", "--show-toplevel")
    if top:
        return {"branch": _git(top, "rev-parse", "--abbrev-ref", "HEAD"), "commit": _git(top, "rev-parse", "--short", "HEAD"),
                "uncommitted_files": len((_git(top, "status", "--porcelain") or "").splitlines())}
    for d in (where, *where.parents):
        try:
            note = dict(re.findall(r"(branch|commit|uncommitted_files)=(\S+)", (d / ".vm-run-source").read_text()))
        except OSError:
            continue
        return note | {"uncommitted_files": int(note.get("uncommitted_files", -1))}
    return None


def run_provenance():
    jax = sys.modules.get("jax")
    return {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "lab": commit(LAB), "polity": commit(POLITY),
            "python": sys.version.split()[0], "jax": getattr(jax, "__version__", None), "host": platform.node().split(".")[0],
            "platform": os.environ.get("JAX_PLATFORMS", "(default)")}
