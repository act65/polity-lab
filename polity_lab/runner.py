"""Run ``measure(task, quick) -> dict`` for many tasks, one process each: results/<task>.json.

Import this before jax: it sets one thread per process, as the processes share the cores. Each result
is written when done, stamped with the code that made it, and a rerun skips those whose code is
unchanged (``--force`` doesn't)."""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

LAB = Path(__file__).parent
POLITY = Path(importlib.util.find_spec("polity").origin).parent         # found without importing it, which would start jax


def code_hash(script):
    """A result belongs to the code that made it: the lab's and polity's."""
    h = hashlib.sha256()
    for f in sorted([*POLITY.glob("*.py"), *LAB.glob("*.py"), Path(script)]):
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _job(measure, task, quick, stamp, out):
    from .provenance import run_provenance
    t0 = time.time()
    r = {"name": task, "code": stamp, "quick": quick, "result": measure(task, quick)}
    r |= {"seconds": round(time.time() - t0, 1), "provenance": run_provenance()}
    tmp = out / f".{task}.tmp"
    tmp.write_text(json.dumps(r, indent=1, default=float))
    tmp.replace(out / f"{task}.json")
    return task, r["seconds"]


def main(script, measure, tasks):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--names", default="", help="only these tasks, comma-separated")
    ap.add_argument("--first", type=int, help="only the first so many tasks")
    ap.add_argument("--quick", action="store_true", help="fewer and smaller electorates, into quick/")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out, stamp = Path(script).parent / ("quick" if a.quick else "results"), code_hash(script)
    out.mkdir(exist_ok=True)
    done = {f.stem for f in out.glob("*.json") if json.loads(f.read_text())["code"] == stamp} if not a.force else set()
    todo = [n for n in (a.names.split(",") if a.names else tasks[:a.first]) if n not in done]
    print(f"{len(todo)} to do, {len(done)} up to date", flush=True)
    failed = []
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {pool.submit(_job, measure, n, a.quick, stamp, out): n for n in todo}
        for f in as_completed(jobs):
            if f.exception():
                failed.append(jobs[f])
                print("FAILED", jobs[f], repr(f.exception())[:600], flush=True)
            else:
                print(*f.result(), flush=True)
    raise SystemExit(f"failed: {failed}" if failed else 0)
