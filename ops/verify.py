#!/usr/bin/env python3
"""verify.py — the single command that must pass BEFORE and AFTER every change.

WHY THIS EXISTS. Repeatedly this session a change was made, asserted correct, and only later
found broken: two NameErrors in my own guards (`_nonfinite`/`nonfinite` used at three sites and
initialised nowhere, which would crash only on the first NaN -- exactly when the guard is
needed); an instruction to watch `gain_drift_x` that was never logged per epoch; a receptive-field
probe that returned zero gradients because the readout was degenerate. Every one was catchable in
seconds. The fix is not "remember to check" -- it is one command, run before AND after, wired
into a git hook so it cannot be skipped.

  python3 ops/verify.py            # full: syntax + both suites + invariants
  python3 ops/verify.py --quick    # syntax + invariants only (no suites)

Exit 0 = safe. Non-zero = do not commit, do not launch.
"""
import argparse
import ast
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES = ["modal_apps/stage_ctc.py", "modal_apps/stair_ab.py", "modal_apps/full_decode.py",
           "modal_apps/bench_batching.py", "ops/preflight.py", "ops/status.py",
           "ops/provision_account.py", "ops/account.py", "ops/autopause.py", "train/allblock.py",
           "train/train_lora.py", "train/lora_loss.py"]
SUITES = [os.path.join(REPO, "tests", "test_fixes.py"),
          os.path.join(REPO, "tests", "test_stage0.py"),
          os.path.join(REPO, "tests", "test_decode_gate.py"),
          os.path.join(REPO, "tests", "test_init_adapter.py"),
          os.path.join(REPO, "tests", "test_sft_port.py"),
          os.path.join(REPO, "tests", "test_lora_port.py"),
          os.path.join(REPO, "tests", "test_decode_options.py"),
          os.path.join(REPO, "tests", "test_allblock_equality.py"),
          os.path.join(REPO, "tests", "test_sft_batched.py"),
          os.path.join(REPO, "tests", "test_boundary_ar.py"),
          os.path.join(REPO, "tests", "test_dconv.py"),
          os.path.join(REPO, "tests", "test_stats_neutral.py"),
          os.path.join(REPO, "tests", "test_convproper.py"),
          os.path.join(REPO, "train", "test_batched_equality.py")]

fails = []
passes = 0


def check(name, cond, detail=""):
    global passes
    if cond:
        passes += 1
        print(f"  [PASS] {name}")
    else:
        fails.append(name)
        print(f"  [FAIL] {name}  {detail}")


def unbound_names(path, fnname):
    """Catch the NameError class of bug: a name used but never assigned in the function.

    This is the check that would have caught `_nonfinite` and `nonfinite` -- both used at three
    sites, initialised nowhere, and only reachable on the first NaN gradient.
    """
    src = open(path).read()
    tree = ast.parse(src)
    fns = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fnname]
    if not fns:
        return [f"<function {fnname} not found>"]
    fn = fns[0]
    bound = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(n.name)
            bound |= {a.arg for a in n.args.args + n.args.kwonlyargs}
        elif isinstance(n, ast.ClassDef):
            # a class defined INSIDE a function binds its name too. Without this the
            # analyser reports a false positive for the common shim idiom
            #   if not hasattr(mod, "X"):
            #       class X(TypedDict): ...
            #       mod.X = X
            # (found 2026-08-26 on ops/bench_contig2.py's LossKwargs shim). Module-level
            # ClassDef was already handled below; nested was not.
            bound.add(n.name)
        elif isinstance(n, (ast.Lambda,)):
            bound |= {a.arg for a in n.args.args + n.args.kwonlyargs}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                bound.add((al.asname or al.name).split(".")[0])
        elif isinstance(n, ast.comprehension):
            for t in ast.walk(n.target):
                if isinstance(t, ast.Name):
                    bound.add(t.id)
    # module-level names are legitimately visible
    for n in tree.body:
        if isinstance(n, ast.Assign):
            for t in n.targets:
                for nm in ast.walk(t):
                    if isinstance(nm, ast.Name):
                        bound.add(nm.id)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            bound.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                bound.add((al.asname or al.name).split(".")[0])
    import builtins
    bad = set()
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if n.id not in bound and not hasattr(builtins, n.id):
                bad.add(n.id)
        # AugAssign REQUIRES a prior binding -- this is the _nonfinite case exactly
        if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
            tgt = n.target.id
            plain = [x.lineno for x in ast.walk(fn) if isinstance(x, ast.Assign)
                     for t in x.targets for nm in ast.walk(t)
                     if isinstance(nm, ast.Name) and nm.id == tgt]
            if not plain and tgt not in {a.arg for a in fn.args.args + fn.args.kwonlyargs}:
                bad.add(f"{tgt} (AugAssign with no prior assignment)")
    return sorted(bad)


def code_only(path):
    """Source with comments and docstrings removed, so a textual check cannot match prose."""
    tree = ast.parse(open(path).read())
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (n.body and isinstance(n.body[0], ast.Expr)
                    and isinstance(n.body[0].value, ast.Constant)
                    and isinstance(n.body[0].value.value, str)):
                n.body = n.body[1:] or [ast.Pass()]
    return ast.unparse(ast.fix_missing_locations(tree))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print("=" * 74)
    print("VERIFY — run this BEFORE and AFTER every change")
    print("=" * 74)

    # 1. everything compiles
    for m in MODULES:
        p = os.path.join(REPO, m)
        if not os.path.exists(p):
            check(f"compile {m}", False, "file missing")
            continue
        r = subprocess.run([sys.executable, "-m", "py_compile", p], capture_output=True, text=True)
        check(f"compile {m}", r.returncode == 0, r.stderr.strip()[:200])

    # 2. no unbound names in the long training functions (the NameError class)
    for path, fn in (("modal_apps/stage_ctc.py", "ground"),
                     ("modal_apps/stair_ab.py", "stair_train_eval")):
        bad = unbound_names(os.path.join(REPO, path), fn)
        check(f"no unbound names in {fn}()", not bad, f"{bad}")

    # 3. invariants that cost us models before
    # STRIP COMMENTS AND DOCSTRINGS FIRST. A textual invariant that reads prose is not an
    # invariant. This exact trap fired twice: the project's test suite once passed because it
    # matched an explanatory comment, and this file's own "AdamW never constructed bare" check
    # FAILED on correct code because stair_ab's comment quotes the old bare call verbatim
    # ("This was `AdamW(lora_params, lr=lr_lora)` with no weight_decay"). Match code only.
    sc = code_only(os.path.join(REPO, "modal_apps/stage_ctc.py"))
    sa = code_only(os.path.join(REPO, "modal_apps/stair_ab.py"))
    fd = code_only(os.path.join(REPO, "modal_apps/full_decode.py"))
    # Patterns are written against the AST-NORMALISED source (ast.unparse), which rewrites
    # double quotes to single and 1e-2 to 0.01. Verified empirically against the real output --
    # writing them against the raw file silently fails on correct code.
    inv = [
        ("init_from validates adapter_stride", "_src_stride" in sc),
        ("non-finite grad guard (stage_ctc)", "torch.isfinite(_gn)" in sc),
        ("non-finite grad guard (stair_ab)", "math.isfinite(gnorm)" in sa),
        ("torch RNG checkpointed both stages", "torch_rng" in sc and "torch_rng" in sa),
        ("skipped survives resume", "'skipped': skipped" in sc),
        ("nonfinite survives resume (stage_ctc)", "'nonfinite': _nonfinite" in sc),
        ("nonfinite persisted (stair_ab)", "'nonfinite': nonfinite" in sa),
        ("AdamW gets explicit groups, not bare (stage_ctc)",
         "AdamW(groups)" in sc and "'weight_decay': weight_decay" in sc),
        ("AdamW not bare (stair_ab)", "AdamW(lora_params, lr=lr_lora)" not in sa),
        ("weight_decay in param groups (stage_ctc)", "'weight_decay': weight_decay" in sc),
        ("weight_decay in param groups (stair_ab)", "'weight_decay': weight_decay" in sa),
        ("weight_decay is a kwarg on both", "weight_decay=0.01" in sc and "weight_decay=0.01" in sa),
        ("BL literals unified via BL_STAIR", "% BL_STAIR" in sc and "BL = BL_STAIR" in sc),
        ("gain logged per epoch", "'gain': float(adapter.gain.detach())" in sc),
        ("SDAR_GPU selector wired", "_GPU = os.environ.get" in sc and "_GPU = os.environ.get" in sa),
        # THE KILL-GATE TRAP, as a regression guard. On abort, training writes the SAME
        # ctc_result_<tag>.json ({"tag","killed":True,...}). Any consumer that checks only for
        # the FILE reports a killed run as a completed one. It bit both status.py and the
        # conductor's gates. conductor100h.py documents the hazard; that did not stop me
        # reproducing it, which is why it is now a check rather than a comment.
        ("status.py guards against a KILLED result",
         "killed" in code_only(os.path.join(REPO, "ops/status.py"))),
        # Modal rejects any timeout over 86400s (24h) AT LAUNCH. I set stair_ab to 36h to give
        # headroom against an A10G-era estimate and the launch failed outright. Caught here so
        # it cannot recur -- the answer to a >24h stage is retries + per-epoch resume, both of
        # which exist, not a bigger timeout, because a bigger timeout does not exist.
        ("no Modal timeout exceeds the 86400s cap",
         not [m for f in ("modal_apps/stage_ctc.py", "modal_apps/stair_ab.py",
                          "modal_apps/full_decode.py", "modal_apps/bench_batching.py")
              for m in re.findall(r"timeout=(\d+)\*3600", open(os.path.join(REPO, f)).read())
              if int(m) * 3600 > 86400]),
        ("CHAMPION_TESTCLEAN_NORM == 5.43",
         bool(re.search(r"CHAMPION_TESTCLEAN_NORM = 5\.43\b", fd))),
    ]
    for n, c in inv:
        check(n, c)

    # 4. DEEP CHECKS — verify claims against DATA, not against memory or prose.
    # The failure mode these target: a number quoted in a docstring or plan that was true once,
    # or was misread, and has since drifted from the artifact it came from. Four such errors
    # occurred this session (dev-clean "~89k words" was 54,402; plateau sd was conflated with
    # sampling sd; a "pre-registered 10% bar" was never pre-registered; the bar was quoted as
    # 5.425 when the artifact says 5.43). None would ever raise.
    import json
    import glob as _glob

    art = os.path.join(REPO, "artifacts", "probes")

    # 4a. the six stride-study plateau means quoted in p1_ground MUST equal the artifacts
    raw_sc = open(os.path.join(REPO, "modal_apps/stage_ctc.py")).read()
    quoted = re.findall(r"0\.1[0-9]{4}", raw_sc[raw_sc.find("def p1_ground"):
                                                raw_sc.find("def p1b_graft")])
    means = []
    for f in sorted(_glob.glob(os.path.join(art, "ctc_result_fr_s*_seed*.json"))):
        try:
            means.append(round(json.load(open(f))["plateau"]["mean"], 5))
        except Exception:
            pass
    if means:
        missing = [f"{m:.5f}" for m in means if f"{m:.5f}" not in quoted]
        check("p1 docstring plateau means match the artifacts", not missing,
              f"quoted numbers do not include {missing} -- doc has drifted from data")
    else:
        check("stride-study artifacts present in repo", False,
              "artifacts/probes/ctc_result_fr_s*_seed*.json missing -- the 12.5 Hz decision "
              "would be unfalsifiable from this repo")

    # 4b. the champion bar in code MUST equal the artifact it claims to come from
    cand = os.path.join(art, "blank_cand14_testclean_b2_result.json")
    if os.path.exists(cand):
        d = json.load(open(cand))
        m = re.search(r"CHAMPION_TESTCLEAN_NORM = ([\d.]+)", fd)
        check("CHAMPION_TESTCLEAN_NORM equals the cand14 artifact",
              bool(m) and abs(float(m.group(1)) - d["norm_corpus_wer"]) < 1e-9,
              f"code says {m.group(1) if m else '?'}, artifact says {d['norm_corpus_wer']}")
        check("cand14 artifact decoded the FULL test set",
              d.get("n_decoded") == d.get("n_available") == 2620,
              f"n_decoded={d.get('n_decoded')} n_available={d.get('n_available')}")
    else:
        check("cand14 artifact present", False, "the reported bar has no artifact behind it")

    # 4c. every /data/ path an entrypoint CONSUMES must be produced by some stage
    #     (a typo here fails only after the upstream stage has already been paid for)
    raw_sa = open(os.path.join(REPO, "modal_apps/stair_ab.py")).read()
    raw_fd = open(os.path.join(REPO, "modal_apps/full_decode.py")).read()
    consumed = set()
    for src in (raw_sc, raw_sa, raw_fd):
        for m in re.finditer(r'(?:init_from|adapter_ckpt|lora_ckpt|adapter)\s*=\s*f?"(/data/[^"]+)"', src):
            consumed.add(m.group(1))
    produced_pat = [r"/data/ctc_\{tag\}", r"/data/\{tag\}", r"/data/ctc_p1_g30h_s1",
                    r"/data/ctc_p1b_graft", r"/data/ctc_p2_sft30h", r"/data/p3_lora30h",
                    r"/data/ctc_sft30h", r"/data/lora30h", r"/data/ctc_g30h", r"/data/ctc_tab"]
    orphan = [c for c in consumed
              if not any(re.match(p.replace("\\{", "{").replace("\\}", "}").replace("{tag}", ".*"),
                                  c) for p in produced_pat)]
    check("no consumed /data path is an orphan", not orphan, f"{sorted(orphan)}")

    # 4b. PROVENANCE (added 2026-08-26). The withdrawn contiguous-RTF measurement
    # could not be rescued because no artifact recorded a host, a GPU or a library
    # version -- ~54% of its effect tracked an uncontrolled transformers version
    # that nothing had written down. Every published RTF in docs/BENCHMARKS.md came
    # out of decode_p400_box.py, which recorded nothing. These checks stop that
    # regressing; they are static (no GPU needed) so they run everywhere.
    _prov = os.path.join(REPO, "ops", "provenance.py")
    check("ops/provenance.py exists", os.path.exists(_prov))
    if os.path.exists(_prov):
        _ps = open(_prov).read()
        # it must never raise: a measurement must not die because a probe failed,
        # and a failed probe must be RECORDED rather than silently dropped.
        check("provenance probes cannot raise", "def _safe(" in _ps and "except Exception" in _ps)
        for _k in ("transformers", "torch", "get_device_name", "clocks.sm",
                   "compute-apps", "rev-parse", "sha256"):
            check(f"provenance records {_k}", _k in _ps)
    _dec = open(os.path.join(REPO, "train", "decode_p400_box.py")).read()
    check("decode_p400_box writes a provenance sidecar",
          "_provenance.jsonl" in _dec and "ops.provenance" in _dec)
    # the sidecar must NOT be folded into _opts_hdr: that header is compared
    # byte-for-byte on resume, so a timestamp inside it would break every resume.
    _hdr = _dec.split("_opts_hdr = ")[1].split("\n\n")[0] if "_opts_hdr = " in _dec else ""
    check("provenance kept OUT of the resume-compared opts header",
          "provenance" not in _hdr.lower())

    # 5. the test suites
    if not a.quick:
        for s in SUITES:
            if not os.path.exists(s):
                check(f"suite {os.path.basename(s)}", False, "missing")
                continue
            r = subprocess.run([sys.executable, s], capture_output=True, text=True, cwd=REPO)
            tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
            check(f"suite {os.path.basename(s)}", r.returncode == 0 and "0 failed" in tail[0],
                  tail[0][:120])

    print("=" * 74)
    if fails:
        print(f"FAILED — {len(fails)}: {fails}")
        print("Do NOT commit and do NOT launch until these are green.")
        sys.exit(1)
    print(f"ALL {passes} CHECKS PASSED — safe to commit and launch.")
    sys.exit(0)


if __name__ == "__main__":
    main()
