"""provenance.py — the environment record every measurement must carry.

WHY THIS EXISTS. The contiguous-RTF measurement of 2026-08-25 was WITHDRAWN, and
the reason it could not be rescued is that it recorded no environment. Roughly 54%
of the effect it reported tracked an uncontrolled `transformers` version, and
because the run wrote no version, no host and no GPU string, that could not be
proven or disproven after the fact — only guessed at. The measurement was not
wrong so much as *unfalsifiable*, which is worse.

The same hole is still open elsewhere: `train/decode_p400_box.py`, the instrument
this project mandates for final decodes, records nothing at all, and
`artifacts/bench_tc_fixed/` — which backs every published RTF in section 4 of
docs/BENCHMARKS.md — has no host, no GPU and no library versions anywhere.

RULES THIS MODULE FOLLOWS
  - It never raises. A measurement must not die because a probe failed; but a
    failed probe is recorded as an explicit {"error": ...} rather than omitted,
    because a silently missing field reads as "not applicable" instead of
    "unknown".
  - It imports nothing heavy at module scope. It is importable in the encoder env,
    the decoder env and the lmdeploy env alike, none of which share pins.
  - Output key order is stable so two records diff cleanly.
  - It is cheap (single-digit ms plus one optional nvidia-smi call), so there is
    no excuse to skip it.

USAGE
    from ops.provenance import provenance, write_header
    write_header(fh, extra={"bl": 4, "steps": 4})   # FIRST line of the output file

Write the header BEFORE the timed loop starts, so that an aborted run still
leaves a falsifiable record of what it was.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

_TIMEOUT = 10


def _safe(fn):
    """Run a probe; never raise. Record the failure instead of dropping the key."""
    try:
        return fn()
    except Exception as e:                                      # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=_TIMEOUT)
    if out.returncode != 0:
        raise RuntimeError(f"rc={out.returncode} {out.stderr.strip()[:200]}")
    return out.stdout.strip()


def _versions():
    """Version of every library that has ever moved a number in this project.

    transformers is first because it is the one that sank the withdrawn run.
    """
    got = {}
    for mod in ("torch", "transformers", "peft", "numpy", "lmdeploy",
                "jiwer", "whisper_normalizer", "qwen_asr", "safetensors"):
        try:
            got[mod] = __import__(mod).__version__
        except ImportError:
            got[mod] = None                                     # genuinely absent
        except Exception as e:                                  # noqa: BLE001
            got[mod] = f"error: {type(e).__name__}"
    got["python"] = sys.version.split()[0]
    return got


def _gpu():
    """GPU identity AND clock state. Clock state matters: a ~5% timing effect is
    the same size as boost-clock drift, so a run that does not record its clocks
    cannot separate the two."""
    info = {}
    try:
        import torch
        info["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["name"] = torch.cuda.get_device_name(0)
            info["capability"] = list(torch.cuda.get_device_capability(0))
            info["device_count"] = torch.cuda.device_count()
            info["cuda_runtime"] = torch.version.cuda
            # TF32 moves BOTH speed and numerics and its default has changed
            # across torch releases — an implicit value is a hidden variable.
            info["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
            info["tf32_cudnn"] = torch.backends.cudnn.allow_tf32
            info["cublas_workspace"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    except Exception as e:                                      # noqa: BLE001
        info["torch_probe_error"] = f"{type(e).__name__}: {e}"
    q = ("uuid,name,driver_version,memory.total,persistence_mode,"
         "clocks.sm,clocks.max.sm,temperature.gpu,power.draw,"
         "clocks_throttle_reasons.active")
    try:
        row = _run(["nvidia-smi", f"--query-gpu={q}",
                    "--format=csv,noheader"]).splitlines()[0]
        info["smi"] = dict(zip(q.split(","), [v.strip() for v in row.split(",")]))
    except Exception as e:                                      # noqa: BLE001
        info["smi"] = {"error": f"{type(e).__name__}: {e}"}
    return info


def _exclusive():
    """Other compute processes on the GPU. A co-tenant is a full explanation for a
    few-percent timing difference, so its ABSENCE has to be recorded, not assumed."""
    try:
        out = _run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader"])
        pids = [l.split(",")[0].strip() for l in out.splitlines() if l.strip()]
        return {"compute_pids": pids, "self_pid": str(os.getpid()),
                "exclusive": pids in ([], [str(os.getpid())])}
    except Exception as e:                                      # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _git():
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sha = _run(["git", "-C", root, "rev-parse", "HEAD"])
        dirty = _run(["git", "-C", root, "status", "--porcelain"])
        return {"commit": sha, "dirty": bool(dirty),
                "dirty_files": dirty.splitlines()[:20] if dirty else []}
    except Exception as e:                                      # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _pip_freeze_hash():
    """A hash, not the full list: enough to prove two runs shared an environment,
    small enough to sit in every output file."""
    try:
        out = _run([sys.executable, "-m", "pip", "freeze"])
        return {"sha256": hashlib.sha256(out.encode()).hexdigest(),
                "n_packages": len(out.splitlines())}
    except Exception as e:                                      # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def sha256_file(path, _chunk=1 << 22):
    """SHA-256 of a checkpoint. Returns an error string rather than raising, so a
    provenance header never takes down the run it is describing."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(_chunk), b""):
                h.update(b)
        return h.hexdigest()
    except Exception as e:                                      # noqa: BLE001
        return f"error: {type(e).__name__}: {e}"


def provenance(extra=None, ckpts=None):
    """The full record. `ckpts` maps a role name -> path; each is SHA-256'd."""
    rec = {
        "__provenance__": 1,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": _safe(platform.node),
        "platform": _safe(platform.platform),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "clock_source": "time.perf_counter",
        "versions": _safe(_versions),
        "gpu": _safe(_gpu),
        "gpu_exclusive": _safe(_exclusive),
        "git": _safe(_git),
        "pip_freeze": _safe(_pip_freeze_hash),
    }
    if ckpts:
        rec["checkpoints"] = {k: {"path": v, "sha256": sha256_file(v)}
                              for k, v in sorted(ckpts.items())}
    if extra:
        rec["run"] = extra
    return rec


def write_header(fh, extra=None, ckpts=None, flush=True):
    """Emit the provenance record as the first line of a jsonl output file.

    Call this BEFORE the timed loop. Readers should skip any line carrying
    `__provenance__`, the same way existing consumers skip `__opts__`.
    """
    fh.write(json.dumps(provenance(extra=extra, ckpts=ckpts),
                        sort_keys=True) + "\n")
    if flush:
        fh.flush()


if __name__ == "__main__":
    print(json.dumps(provenance(extra={"self_test": True}),
                     indent=2, sort_keys=True))
