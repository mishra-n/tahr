"""Run Cloudy over the points of a :class:`GridSpec`.

Cloudy is an external, single-threaded executable, so a grid is a bag of independent
subprocesses: a thread pool launches ``n_workers`` of them at a time (threads, not
``multiprocessing``, so this is safe after JAX has been imported), each with a wall-clock
timeout and ``CLOUDY_DATA_PATH`` set explicitly in its environment (so it does not depend
on the shell that launched the run). Every finished point appends one JSON line to
``status.jsonl`` and the run is resumable: points whose ``.col`` exists are skipped.

The 300-450 KB ``.out`` log of each model is reduced to a ``.outdigest`` by default
(``out_policy="digest"``: header with version / UVB note / composition / ``U(1.0----)``,
the stop-reason lines, warnings and the exit lines), which keeps a 75k-model grid under a
few GB. Failed or timed-out runs always keep their full ``.out``.

A site can list directories that must not receive bulky output (``[cloudy] protect`` in the
config file or ``$TAHR_CLOUDY_PROTECT``, see :mod:`tahr.config`): ``run_grid`` refuses an
output directory under one of them unless ``allow_protected=True``.

Command line::

    python -m tahr.cloudy.runner spec.yaml --out <grid root>/<name> --workers 48
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .parse import digest_out_text, parse_out_text
from .spec import GridSpec, render_input
from .store import cloudy_data_path, cloudy_executable, protected_root_of

__all__ = [
    "CloudyRunResult",
    "RunReport",
    "GridStatus",
    "verify_environment",
    "run_cloudy_once",
    "run_grid",
    "check_grid",
    "estimate_cost",
    "main",
]

OUT_POLICIES = ("digest", "gzip", "keep", "delete")


@dataclass
class CloudyRunResult:
    prefix: str
    status: str  # ok | failed | timeout | error
    exec_time_s: float
    wall_s: float
    n_zones: int | None = None
    stop_reason: str | None = None
    n_warnings: int = 0
    n_cautions: int = 0
    message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunReport:
    n_points: int = 0
    n_ok: int = 0
    n_skipped: int = 0
    n_failed: int = 0
    n_timeout: int = 0
    wall_s: float = 0.0
    failed: list[str] = field(default_factory=list)
    exec_time_quantiles: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        q = self.exec_time_quantiles
        qtxt = f", ExecTime p50/p90/max = {q.get('p50', float('nan')):.0f}/{q.get('p90', float('nan')):.0f}/{q.get('max', float('nan')):.0f} s" if q else ""
        return (f"{self.n_ok} ok, {self.n_skipped} skipped, {self.n_failed} failed, {self.n_timeout} timed out "
                f"of {self.n_points} points in {self.wall_s / 3600:.2f} h{qtxt}")


@dataclass
class GridStatus:
    n_points: int
    done: list[str]
    missing: list[str]
    failed: list[str]

    @property
    def complete(self) -> bool:
        return not self.missing and not self.failed

    def summary(self) -> str:
        return f"{len(self.done)}/{self.n_points} done, {len(self.missing)} missing, {len(self.failed)} failed"


def _env(data_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["CLOUDY_DATA_PATH"] = str(data_path)
    env.setdefault("OMP_NUM_THREADS", "1")
    return env


def verify_environment(cloudy_exe: str | Path | None = None, data_path: str | Path | None = None,
                       *, timeout_s: float = 120.0) -> dict:
    """Run a one-zone smoke model and confirm Cloudy exits OK; returns the paths and version."""
    exe = cloudy_executable(cloudy_exe)
    data = cloudy_data_path(data_path)
    text = "title tahr smoke test\nblackbody 40000\nionization parameter -2\nhden 2\nstop zone 1\n"
    import tempfile

    with tempfile.TemporaryDirectory(prefix="tahr_cloudy_smoke_") as tmp:
        res = run_cloudy_once(text, tmp, "smoke", cloudy_exe=exe, data_path=data, timeout_s=timeout_s, out_policy="keep")
        out_text = Path(tmp, "smoke.out").read_text(errors="replace") if Path(tmp, "smoke.out").is_file() else ""
    if res.status != "ok":
        raise RuntimeError(f"Cloudy smoke test failed ({res.status}: {res.message}); tail of output:\n{out_text[-2000:]}")
    summary = parse_out_text(out_text)
    return {"cloudy_exe": str(exe), "data_path": str(data), "version": summary.version, "exec_time_s": res.exec_time_s}


def run_cloudy_once(input_text: str, workdir: str | Path, prefix: str, *, cloudy_exe: str | Path,
                    data_path: str | Path, timeout_s: float = 3600.0, out_policy: str = "digest",
                    nice: int = 0) -> CloudyRunResult:
    """Run one Cloudy model from ``input_text`` inside ``workdir`` (outputs ``<prefix>.*``)."""
    if out_policy not in OUT_POLICIES:
        raise ValueError(f"out_policy must be one of {OUT_POLICIES}")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out_path = workdir / f"{prefix}.out"
    for stale in (workdir / f"{prefix}.outdigest", workdir / f"{prefix}.out.gz"):
        if stale.exists():
            stale.unlink()
    cmd = [str(cloudy_exe)]
    if nice:
        cmd = ["nice", "-n", str(int(nice))] + cmd
    t0 = time.perf_counter()
    status, message = "ok", ""
    try:
        with open(out_path, "w") as out_fh:
            subprocess.run(cmd, input=input_text, stdout=out_fh, stderr=subprocess.STDOUT, cwd=str(workdir),
                           env=_env(Path(data_path)), timeout=timeout_s, text=True, check=False)
    except subprocess.TimeoutExpired:
        status, message = "timeout", f"exceeded {timeout_s:.0f} s"
    except OSError as exc:
        status, message = "error", repr(exc)
    wall = time.perf_counter() - t0
    text = out_path.read_text(errors="replace") if out_path.is_file() else ""
    summary = parse_out_text(text) if text else None
    if status == "ok" and (summary is None or not summary.exited_ok):
        status, message = "failed", "Cloudy did not exit OK"
    res = CloudyRunResult(
        prefix=prefix, status=status,
        exec_time_s=float(summary.exec_time_s) if summary is not None else float("nan"),
        wall_s=wall,
        n_zones=summary.n_zones if summary is not None else None,
        stop_reason=summary.stop_reason if summary is not None else None,
        n_warnings=summary.n_warnings if summary is not None else 0,
        n_cautions=summary.n_cautions if summary is not None else 0,
        message=message,
    )
    if status == "ok" and text:
        _apply_out_policy(out_path, text, out_policy)
    return res


def _apply_out_policy(out_path: Path, text: str, policy: str) -> None:
    if policy == "keep":
        return
    if policy == "digest":
        out_path.with_suffix(".outdigest").write_text(digest_out_text(text))
        out_path.unlink()
    elif policy == "gzip":
        with open(out_path, "rb") as src, gzip.open(str(out_path) + ".gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        out_path.unlink()
    elif policy == "delete":
        out_path.unlink()


def _point_done(output_dir: Path, prefix: str) -> bool:
    return (output_dir / f"{prefix}.col").is_file() and (output_dir / f"{prefix}.col").stat().st_size > 0


def check_grid(spec: GridSpec, out_dir: str | Path) -> GridStatus:
    """Which points of ``spec`` have a ``.col`` under ``out_dir/output_files`` (or failed per status.jsonl)."""
    out_dir = Path(out_dir)
    output_dir = out_dir / "output_files"
    failed_set: set[str] = set()
    status_path = out_dir / "status.jsonl"
    if status_path.is_file():
        for line in status_path.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") in ("failed", "timeout", "error"):
                failed_set.add(rec["prefix"])
            elif rec.get("status") == "ok":
                failed_set.discard(rec["prefix"])
    done, missing, failed = [], [], []
    for point in spec.points():
        prefix = spec.prefix(point)
        if _point_done(output_dir, prefix):
            done.append(prefix)
        elif prefix in failed_set:
            failed.append(prefix)
        else:
            missing.append(prefix)
    return GridStatus(spec.n_points, done, missing, failed)


def estimate_cost(spec: GridSpec, *, seconds_per_model: float | None = None) -> dict:
    """Rough run-time budget. Without a measured ``seconds_per_model`` uses the ExecTime
    model measured on a typical HM12 photoionization grid: ~60 s per model up to N_H ~ 20,
    rising steeply above."""
    n = spec.n_points
    if seconds_per_model is None:
        if spec.stop == "total":
            nh = np.asarray(spec.axes.logNH)
            per = np.where(nh <= 20.0, 60.0, np.where(nh <= 21.0, 120.0, np.where(nh <= 22.0, 380.0, 700.0)))
            seconds_per_model = float(per.mean())
        else:
            seconds_per_model = 100.0 if spec.cloudy.stop_column_guard_log else 140.0
    core_h = n * seconds_per_model / 3600.0
    return {"n_points": n, "seconds_per_model": seconds_per_model, "core_hours": core_h,
            "wall_hours_at_32": core_h / 32.0, "wall_hours_at_60": core_h / 60.0}


def run_grid(
    spec: GridSpec,
    out_dir: str | Path,
    *,
    cloudy_exe: str | Path | None = None,
    data_path: str | Path | None = None,
    n_workers: int = 32,
    timeout_s: float = 3600.0,
    resume: bool = True,
    out_policy: str = "digest",
    nice: int = 10,
    allow_protected: bool = False,
    retry_failed: bool = True,
    progress: bool = True,
    max_points: int | None = None,
    verify: bool = True,
) -> RunReport:
    """Run every point of ``spec`` under ``out_dir`` (``input_files/``, ``output_files/``, ``status.jsonl``)."""
    if out_policy not in OUT_POLICIES:
        raise ValueError(f"out_policy must be one of {OUT_POLICIES}")
    out_dir = Path(out_dir)
    protected = None if allow_protected else protected_root_of(out_dir)
    if protected is not None:
        raise ValueError(
            f"{out_dir} is under {protected}, which this site's tahr configuration protects from grid output. "
            f"Choose another directory or pass allow_protected=True to override."
        )
    exe = cloudy_executable(cloudy_exe)
    data = cloudy_data_path(data_path)
    if verify:
        info = verify_environment(exe, data, timeout_s=min(timeout_s, 300.0))
        if progress:
            print(f"[run_grid {spec.name}] Cloudy {info['version']} at {info['cloudy_exe']} OK", flush=True)
    input_dir = out_dir / "input_files"
    output_dir = out_dir / "output_files"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    spec.to_yaml(out_dir / "spec.yaml")
    status_path = out_dir / "status.jsonl"
    lock = threading.Lock()

    status = check_grid(spec, out_dir) if resume else None
    todo: list[dict[str, float]] = []
    report = RunReport(n_points=spec.n_points)
    for point in spec.points():
        prefix = spec.prefix(point)
        if resume and status is not None and prefix in set(status.done):
            report.n_skipped += 1
            continue
        if resume and status is not None and prefix in set(status.failed) and not retry_failed:
            report.n_failed += 1
            report.failed.append(prefix)
            continue
        todo.append(point)
    if max_points is not None:
        todo = todo[: int(max_points)]
    if progress:
        cost = estimate_cost(spec)
        print(f"[run_grid {spec.name}] {len(todo)} points to run ({report.n_skipped} already done), "
              f"{n_workers} workers, ~{cost['seconds_per_model']:.0f} s/model -> "
              f"~{len(todo) * cost['seconds_per_model'] / 3600 / max(1, n_workers):.1f} h wall", flush=True)

    def _job(point: dict[str, float]) -> CloudyRunResult:
        prefix = spec.prefix(point)
        text = render_input(spec, point)
        in_path = input_dir / f"{prefix}.in"
        if not in_path.is_file() or in_path.read_text() != text:
            in_path.write_text(text)
        res = run_cloudy_once(text, output_dir, prefix, cloudy_exe=exe, data_path=data,
                              timeout_s=timeout_s, out_policy=out_policy, nice=nice)
        if res.status != "ok" and retry_failed and res.status != "timeout":
            res = run_cloudy_once(text, output_dir, prefix, cloudy_exe=exe, data_path=data,
                                  timeout_s=timeout_s, out_policy=out_policy, nice=nice)
        rec = res.to_dict()
        rec["time"] = _dt.datetime.now().isoformat(timespec="seconds")
        with lock:
            with open(status_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return res

    t0 = time.perf_counter()
    exec_times: list[float] = []
    n_done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(n_workers))) as pool:
        futures = [pool.submit(_job, p) for p in todo]
        for fut in as_completed(futures):
            res = fut.result()
            n_done += 1
            if res.status == "ok":
                report.n_ok += 1
                if np.isfinite(res.exec_time_s):
                    exec_times.append(res.exec_time_s)
            elif res.status == "timeout":
                report.n_timeout += 1
                report.failed.append(res.prefix)
            else:
                report.n_failed += 1
                report.failed.append(res.prefix)
            if progress and (n_done % max(1, len(todo) // 50) == 0 or n_done == len(todo)):
                elapsed = time.perf_counter() - t0
                rate = n_done / elapsed if elapsed > 0 else float("nan")
                remaining = (len(todo) - n_done) / rate / 3600 if rate > 0 else float("nan")
                print(f"[run_grid {spec.name}] {n_done}/{len(todo)} done, {report.n_failed + report.n_timeout} failed, "
                      f"{elapsed / 3600:.2f} h elapsed, ~{remaining:.2f} h left", flush=True)
    report.wall_s = time.perf_counter() - t0
    if exec_times:
        arr = np.asarray(exec_times)
        report.exec_time_quantiles = {"p50": float(np.median(arr)), "p90": float(np.percentile(arr, 90)), "max": float(arr.max())}
    (out_dir / "run_report.json").write_text(json.dumps(asdict(report), indent=2))
    if progress:
        print(f"[run_grid {spec.name}] DONE  {report.summary()}", flush=True)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Cloudy over a tahr grid spec (YAML).")
    ap.add_argument("spec", help="grid spec YAML")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=3600.0, help="seconds per model")
    ap.add_argument("--out-policy", choices=OUT_POLICIES, default="digest")
    ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--allow-protected", action="store_true",
                    help="write even under a directory the site configuration protects")
    ap.add_argument("--max-points", type=int, default=None, help="run only the first N pending points (pilots)")
    ap.add_argument("--cloudy-exe", default=None)
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--check", action="store_true", help="only report which points are done/missing")
    args = ap.parse_args(argv)
    spec = GridSpec.from_yaml(args.spec)
    if args.check:
        st = check_grid(spec, args.out)
        print(st.summary())
        return 0 if st.complete else 1
    report = run_grid(spec, args.out, cloudy_exe=args.cloudy_exe, data_path=args.data_path, n_workers=args.workers,
                      timeout_s=args.timeout, resume=not args.no_resume, out_policy=args.out_policy, nice=args.nice,
                      allow_protected=args.allow_protected, max_points=args.max_points)
    return 0 if not report.failed else 1


if __name__ == "__main__":
    sys.exit(main())
