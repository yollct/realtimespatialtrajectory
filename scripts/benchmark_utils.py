# Copied unchanged from /nfs/scratch/chit/spatial-trajectory-benchmark/pipeline/bin/benchmark_utils.py
# so the resources JSON has the same fields that pipeline's metrics.py reads.
"""Resource accounting shared by the run_*.py method wrappers.

Nextflow's trace already reports per-task runtime and peak RSS, but on small
datasets a task's time is dominated by conda activation, imports and h5ad IO
rather than by the method. These helpers time the inference itself, so the
numbers that end up in metrics_summary.csv describe the method and not the
job wrapper.

Measured per phase and for the run as a whole:
  wall_s        time.perf_counter
  cpu_s         time.process_time plus the RUSAGE_CHILDREN delta, so work done
                in a subprocess (CASCAT's trainer) is counted
  peak_rss_mb   sampled from /proc/self/statm, combined with the RUSAGE_CHILDREN
                high-water mark; the overall figure also folds in VmHWM
  peak_gpu_mb   nvidia-smi, restricted to our own process tree — reported only
                when a GPU is actually in use

Usage:

    from benchmark_utils import Benchmark

    with Benchmark("stlearn") as bm:
        with bm.phase("load"):
            adata = sc.read_h5ad(args.input)
        bm.set_dataset_size(adata)

        with bm.phase("fit"):
            ...inference...

        bm.attach(adata)              # -> adata.uns["benchmark"]
        adata.write_h5ad(args.output)
        bm.write_json(args.resources) # full picture, including the write
"""

import json
import os
import resource
import subprocess
import threading
import time
from contextlib import contextmanager

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE")
_MB = 1024.0 * 1024.0


# ── /proc readers ─────────────────────────────────────────────────────────────

def _self_rss():
    """Current resident set size of this process, in bytes."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * _PAGE_SIZE
    except (OSError, IndexError, ValueError):
        return 0


def _self_hwm():
    """Kernel-tracked peak RSS (VmHWM) of this process, in bytes.
    """
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        pass
    return 0


def _children_hwm():
    """Peak RSS of the largest reaped child, in bytes.

    CASCAT runs its trainer through subprocess.run, so its memory shows up
    here and nowhere in this process's own accounting.
    """
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024


def _children_cpu():
    """CPU time accumulated by reaped children, in seconds.

    The counterpart of _children_hwm for time: process_time() counts only this
    process, so a method that runs in a subprocess would otherwise report
    almost no CPU time.
    """
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def _process_tree(root_pid):
    """PIDs of root_pid and every descendant."""
    children = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as fh:
                # comm may contain spaces and parentheses; everything after the
                # final ") " is whitespace-separated, and ppid is the 2nd field.
                fields = fh.read().rsplit(") ", 1)[1].split()
            children.setdefault(int(fields[1]), []).append(int(entry))
        except (OSError, IndexError, ValueError):
            continue

    seen, stack = set(), [root_pid]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        stack.extend(children.get(pid, []))
    return seen


def _gpu_bytes(pids):
    """VRAM held by our process tree, in bytes. None if nvidia-smi is unusable.

    Querying per-process rather than per-device matters on a shared GPU: the
    device-level figure would include whatever else is running on the a40.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None

    total = 0.0
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid, used_mib = int(parts[0]), float(parts[1])
        except ValueError:
            continue
        if pid in pids:
            total += used_mib * _MB
    return total


# ── sampler ───────────────────────────────────────────────────────────────────

class _Sampler(threading.Thread):
    """Background poller for peak RSS and peak VRAM.
    """

    def __init__(self, interval=0.25, gpu_interval=2.0):
        super().__init__(daemon=True)
        self.interval = interval
        self.gpu_interval = gpu_interval

        self.rss_peak = _self_rss()
        self.gpu_peak = 0.0        # reset per phase
        self.gpu_peak_all = 0.0    # never reset
        self.gpu_available = False
        # nvidia-smi runs as a subprocess, so its CPU time lands in
        # RUSAGE_CHILDREN alongside the method's. Tracked here to be subtracted.
        self.probe_cpu = 0.0

        self._root = os.getpid()
        self._stop_event = threading.Event()
        self._next_gpu = 0.0

    def run(self):
        # One probe up front: if there is no GPU on this node, never fork again.
        probe_c0 = _children_cpu()
        gpu_enabled = _gpu_bytes({self._root}) is not None
        self.probe_cpu += _children_cpu() - probe_c0
        while not self._stop_event.is_set():
            self.rss_peak = max(self.rss_peak, _self_rss())

            now = time.monotonic()
            if gpu_enabled and now >= self._next_gpu:
                self._next_gpu = now + self.gpu_interval
                probe_c0 = _children_cpu()
                used = _gpu_bytes(_process_tree(self._root))
                self.probe_cpu += _children_cpu() - probe_c0
                if used is None:
                    gpu_enabled = False
                elif used > 0:
                    self.gpu_available = True
                    self.gpu_peak = max(self.gpu_peak, used)
                    self.gpu_peak_all = max(self.gpu_peak_all, used)

            self._stop_event.wait(self.interval)

    def reset_phase_peaks(self):
        self.rss_peak = _self_rss()
        self.gpu_peak = 0.0

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)


# ── public API ────────────────────────────────────────────────────────────────

class Benchmark:
    """Times a method run and records its memory high-water marks."""

    def __init__(self, method, interval=0.25, gpu_interval=2.0):
        self.method = method
        self.phases = {}
        self.meta = {}
        self._sampler = _Sampler(interval, gpu_interval)
        self._t0 = None
        self._c0 = None
        self._cc0 = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        self._c0 = time.process_time()
        self._cc0 = _children_cpu()
        self._sampler.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._sampler.stop()
        return False

    @contextmanager
    def phase(self, name):
        """Time one labelled section. 'fit' is the section metrics.py reports."""
        self._sampler.reset_phase_peaks()
        t0, c0 = time.perf_counter(), time.process_time()
        # Work done in a subprocess (CASCAT's trainer) is invisible both to
        # process_time() and to the sampler, which only reads /proc/self.
        # RUSAGE_CHILDREN covers it, once the child has been reaped.
        children_cpu_0, children_hwm_0 = _children_cpu(), _children_hwm()
        probe_cpu_0 = self._sampler.probe_cpu
        try:
            yield
        finally:
            # ru_maxrss is a running maximum over all children reaped so far,
            # so it belongs to this phase only if it grew while the phase ran.
            children_hwm = _children_hwm()
            phase_children_hwm = children_hwm if children_hwm > children_hwm_0 else 0
            entry = {
                "wall_s":      round(time.perf_counter() - t0, 3),
                "cpu_s":       round(time.process_time() - c0
                                     + _children_cpu() - children_cpu_0
                                     - (self._sampler.probe_cpu - probe_cpu_0), 3),
                "peak_rss_mb": round(max(self._sampler.rss_peak,
                                         phase_children_hwm) / _MB, 1),
            }
            if self._sampler.gpu_available:
                entry["peak_gpu_mb"] = round(self._sampler.gpu_peak / _MB, 1)
            self.phases[name] = entry
            print(f"[benchmark] {self.method}/{name}: "
                  + ", ".join(f"{k}={v}" for k, v in entry.items()))

    def set_dataset_size(self, adata):
        """Record the problem size the timings belong to."""
        self.meta["n_cells"] = float(adata.n_obs)
        self.meta["n_genes"] = float(adata.n_vars)

    def record(self, **fields):
        """Attach extra scalars (e.g. epochs, n_neighbors) to the summary."""
        self.meta.update(fields)

    def summary(self):
        overall_rss = max(_self_hwm(), _children_hwm(), self._sampler.rss_peak)
        out = {
            "method":      self.method,
            "wall_s":      round(time.perf_counter() - self._t0, 3),
            # subprocess CPU time included, as in phase()
            "cpu_s":       round(time.process_time() - self._c0
                                 + _children_cpu() - self._cc0
                                 - self._sampler.probe_cpu, 3),
            "peak_rss_mb": round(overall_rss / _MB, 1),
            "n_cpus":      float(len(os.sched_getaffinity(0))),
            "device":      "gpu" if self._sampler.gpu_available else "cpu",
        }
        if self._sampler.gpu_available:
            out["peak_gpu_mb"] = round(self._sampler.gpu_peak_all / _MB, 1)

        # Promote the inference phase: this is the cross-method comparison.
        fit = self.phases.get("fit")
        if fit:
            for key, value in fit.items():
                out[f"fit_{key}"] = value

        out.update(self.meta)
        out["phases"] = self.phases
        return out

    def attach(self, adata):
        """Store the summary in adata.uns so COLLECT carries it to METRICS.

        Call before writing the output file; the final write is therefore not
        included in the embedded wall_s (write_json, called afterwards, has it).
        """
        adata.uns["benchmark"] = self.summary()
        return adata

    def write_json(self, path):
        if not path:
            return
        with open(path, "w") as fh:
            json.dump(self.summary(), fh, indent=2, sort_keys=True)
        print(f"[benchmark] wrote {path}")
