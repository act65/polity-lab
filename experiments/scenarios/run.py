"""Every named mechanism on every worked example -> results/scenarios.json.

    python experiments/scenarios/run.py [--workers 8]
"""
import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).parent


def job(name):
    import jax

    from polity_lab.scenarios import run_all
    return name, run_all(name, jax.random.PRNGKey(0))


if __name__ == "__main__":
    from polity_lab.provenance import run_provenance
    from polity_lab.vote import MECHANISMS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        rows = dict(pool.map(job, MECHANISMS))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "scenarios.json").write_text(
        json.dumps({"provenance": run_provenance(), "rows": rows}, indent=1))
    print(len(rows), "mechanisms")
