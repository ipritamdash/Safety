#!/usr/bin/env python3
"""preflight.py — the deep review that MUST pass before any stage spends money.

WHY. Every expensive mistake in this project was an unverified assumption that looked fine:
a stale checkpoint silently resumed under a new config; a warm-start that loaded a stride-2
adapter into a 12.5 Hz run; a missing secret that killed six jobs at hydration; a comparator
constant two generations out of date. Each was catchable for free, and none raised an error.

This runs every one of those checks and REFUSES to print GO unless all pass.

Usage:
  python3 ops/preflight.py p1 --profile ipritamdash
  python3 ops/preflight.py p2 --profile ipritamdash --init /data/ctc_p1_g30h_s1_ep40.pt
  python3 ops/preflight.py p3 --profile ipritamdash
  python3 ops/preflight.py p4 --profile ipritamdash --cands 6,10,14,18,22,25

Exit code 0 = GO, 1 = NO-GO. Intended to be run by a human or a conductor before each stage.
"""
import argparse
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOLUME = "qwen-sdar-data"
DATA_FILES = ([f"feats100h_shard{i}.pt" for i in range(4)]
              + ["dev_clean_feats.pt", "dev_split_100h.json"])

# stage -> (tag it will WRITE, list of artifacts it REQUIRES)
STAGES = {
    "p1":  {"tag": "p1_g30h_s1", "needs": []},
    "p1b": {"tag": "p1b_graft",  "needs": ["ctc_p1_g30h_s1_ep40.pt"]},
    "p2probe": {"tag": "p2probe", "needs": ["ctc_p1_g30h_s1_ep40.pt"]},
    "p2":  {"tag": "p2_sft30h",  "needs": ["ctc_p1_g30h_s1_ep40.pt"]},
    "p3":  {"tag": "p3_lora30h", "needs": []},   # adapter path is passed explicitly; checked below
    "p4":  {"tag": "p4_",        "needs": []},
}

ok_count = 0
fail = []


def check(name, cond, detail=""):
    global ok_count
    if cond:
        ok_count += 1
        print(f"  [PASS] {name}")
    else:
        fail.append(name)
        print(f"  [FAIL] {name}  {detail}")
    return cond


def modal(profile, args, timeout=300):
    env = dict(os.environ, MODAL_PROFILE=profile)
    try:
        p = subprocess.run(["modal"] + args, env=env, capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "TIMEOUT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--profile", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--cands", default="")
    ap.add_argument("--kind", default="conv",
                    help="adapter kind, used to tag-qualify the p4 candidate existence check")
    ap.add_argument("--gpu", default=os.environ.get("SDAR_GPU", "A100"))
    ap.add_argument("--cold", action="store_true",
                    help="p2 cold-start arm: launch tag carries the _cold suffix")
    ap.add_argument("--resume", action="store_true",
                    help="this is a DELIBERATE resume (e.g. after an account failover), so the "
                         "tag's checkpoint MUST be present rather than absent")
    a = ap.parse_args()
    st = STAGES[a.stage]

    print("=" * 74)
    print(f"PREFLIGHT  stage={a.stage}  profile={a.profile}  SDAR_GPU={a.gpu}")
    print("=" * 74)

    # ---- 1. account authenticates -------------------------------------------------
    rc, out = modal(a.profile, ["profile", "current"])
    check("account authenticates", rc == 0 and a.profile in out, out.strip()[:100])

    # ---- 2. data present ----------------------------------------------------------
    rc, listing = modal(a.profile, ["volume", "ls", VOLUME])
    missing = [f for f in DATA_FILES if f not in listing]
    check("all 6 data files on the volume", not missing, f"missing: {missing}")

    # ---- 3. wandb secret ----------------------------------------------------------
    # NOT cosmetic: Modal raises NotFoundError at hydration, so every job dies at launch.
    rc, secs = modal(a.profile, ["secret", "list"])
    check("wandb secret exists (else jobs die at hydration)", "wandb" in secs)

    # ---- 4. NO STALE CHECKPOINTS for the tag this stage will write -----------------
    # A resume checkpoint from an aborted run silently continues under the NEW config, and
    # _MUST_MATCH does not include `epochs`, so the cosine schedule stretches and the LR jumps.
    # EXACT-TAG matching (fixed 08-05). The old substring test flagged every file merely
    # CONTAINING the stage tag, so the champion's own retained artifacts (p2_sft30h_conv_ep*,
    # deliberately kept forever as the comparator curve) blocked any sibling-tag launch such
    # as the cold arm (p2_sft30h_conv_cold). The hazard this check exists for is a file the
    # LAUNCH TAG itself would resume from or overwrite -- so build that exact tag (stage tag
    # + kind suffix + _cold when applicable, mirroring the entrypoints' own tag construction)
    # and match only its resume/epoch/candidate/best variants.
    _launch_tag = st["tag"] + (f"_{a.kind}" if a.stage in ("p2", "p3") else "") +         ("_cold" if a.cold else "")
    _stale_re = re.compile(
        rf"^(ctc_)?{re.escape(_launch_tag)}(_(cand|ep)\d+|_best)?\.pt$")
    stale = [ln.strip() for ln in listing.splitlines()
             if _stale_re.match(ln.strip())]
    if a.resume:
        # A DELIBERATE resume inverts this check. After an account failover the resume
        # checkpoint (/data/ctc_<tag>.pt) MUST be on the new account, or relaunching silently
        # starts from scratch and re-spends the whole stage. Without this flag the gate below
        # would BLOCK a legitimate transfer -- the tool refusing the operation it exists for.
        # The resume checkpoint may carry the ADAPTER-KIND SUFFIX: p3 writes
        # `p3_lora30h_conv.pt`, not `p3_lora30h.pt`. A bare endswith on the tag therefore matched
        # nothing and returned NO-GO -- blocking the very failover this flag exists to permit,
        # after the transfer had already succeeded. Match an optional `ctc_` prefix and an
        # optional `_<kind>` suffix, but NOT the _cand<N>/_ep<N>/_best variants, which are
        # per-epoch artifacts rather than the resume state.
        _re = re.compile(rf"^(ctc_)?{re.escape(st['tag'])}(_{re.escape(a.kind)})?\.pt$")
        resume_ckpt = [x for x in stale if _re.match(x)]
        check(f"resume checkpoint for '{st['tag']}' IS present (--resume)", bool(resume_ckpt),
              "no resume checkpoint -- relaunching would restart from zero and re-spend")
        print(f"  [INFO] resuming from: {resume_ckpt[:2]}")
        print(f"  [WARN] `epochs` is NOT in _MUST_MATCH. If you changed it since the original")
        print(f"         launch, the cosine schedule stretches and the LR jumps back up.")
    else:
        check(f"no stale checkpoints for tag '{st['tag']}'", not stale,
              f"found {stale[:6]} -- DELETE these, use a fresh tag, or pass --resume "
              f"if this is a deliberate failover")

    # ---- 5. upstream artifacts this stage depends on -------------------------------
    needs = list(st["needs"])
    for extra in (a.init, a.adapter):
        if extra:
            needs.append(os.path.basename(extra))
    absent = [n for n in needs if n not in listing]
    check("upstream artifacts present", not absent, f"absent: {absent}")

    # ---- 6. p4: the candidate files actually exist ---------------------------------
    if a.stage == "p4" and a.cands:
        # TAG-QUALIFIED. The old test was the bare substring `_cand{N}.pt`, which matches the
        # CHAMPION's leftovers -- MODAL_PROFILE_B holds lora30h_blank_cand8/9/10/14.pt and ZERO
        # p3_lora30h_conv_cand*.pt, so `--cands 8,10,14` there returned PASS on files from a
        # different run, at a different adapter stride. A GO on the wrong checkpoints is worse
        # than a NO-GO.
        miss = [c for c in a.cands.split(",")
                if f"p3_lora30h_{a.kind}_cand{c.strip()}.pt" not in listing]
        check("all requested p4 candidates exist", not miss, f"missing epochs: {miss}")

    # ---- 7. nothing already running on this account --------------------------------
    rc, conts = modal(a.profile, ["container", "list"])
    n_run = len(re.findall(r"\bta-\w+", conts))
    check("no containers already running", n_run == 0, f"{n_run} running")

    # ---- 8. code invariants -- the ones that cost us models before -----------------
    sc = open(os.path.join(REPO, "modal_apps", "stage_ctc.py")).read()
    sa = open(os.path.join(REPO, "modal_apps", "stair_ab.py")).read()
    check("GPU selector is wired (SDAR_GPU switchable)", "_GPU = os.environ.get" in sc)
    check("init_from validates adapter_stride", "_src_stride" in sc)
    check("non-finite grad guard present", "torch.isfinite(_gn)" in sc)
    check("torch RNG checkpointed", "torch_rng" in sc and "torch_rng" in sa)
    check("skipped/nonfinite survive a resume", '"skipped": skipped, "nonfinite"' in sc)
    for fn, must in (("p2_probe", ["patience=0", "discrete_mask=True", "block_norm=True",
                                   "eos_pad=True", "epochs=2"]),
                     ("p1_ground", ["patience=0", "keep_all=True"]),
                     ("p1b_graft", ["patience=0", "keep_all=True"]),
                     ("p2_sft", ["patience=0", "keep_all=True", "discrete_mask=True",
                                 "block_norm=True", "eos_pad=True"])):
        m = re.search(rf"def {fn}.*?spawn\((.*?)\)\n", sc, re.S)
        body = " ".join(m.group(1).split()) if m else ""
        bad = [t for t in must if t not in body]
        check(f"{fn}: {', '.join(must)}", not bad, f"missing {bad}")
    m = re.search(r"def p3_lora.*?spawn\((.*?)\)\n", sa, re.S)
    body = " ".join(m.group(1).split()) if m else ""
    bad = [t for t in ("patience=0", "keep_all=True", "block_norm=True") if t not in body]
    check("p3_lora: patience=0, keep_all=True, block_norm=True", not bad, f"missing {bad}")

    # ---- 9. the reported comparator is current -------------------------------------
    fd = open(os.path.join(REPO, "modal_apps", "full_decode.py")).read()
    m = re.search(r"^CHAMPION_TESTCLEAN_NORM = ([\d.]+)", fd, re.M)
    check("CHAMPION_TESTCLEAN_NORM == 5.43 (the real bar)",
          bool(m) and abs(float(m.group(1)) - 5.43) < 1e-9,
          f"is {m.group(1) if m else '?'} -- a stale bar mislabels the ONE reported number")

    # ---- 10. BUDGET GATE -- a HARD check, not an FYI ---------------------------------
    # Running out of credit mid-stage is not a soft failure: the job dies, and on a fresh
    # account the upstream checkpoints are not there, so resuming means moving them first.
    # Better to refuse to start than to strand a half-finished stage.
    # p4 was budgeted at $4.0 -- roughly ONE decode, for a stage that is 5-8 of them. The gate
    # exists to stop a stage stranding half-finished, so it must cover the whole stage. Cost per
    # decode is also NOT the $2.12 quoted in full_decode.py: that was measured on the champion's
    # STRIDE-2 adapter. p3's adapter is stride 1 (verified in ctc_p2_sft30h_conv_ep21.pt), so the
    # decode prefix is 2x longer -- corroborated by p3's measured 54.6 min/epoch against the
    # champion's ~30 on identical data and identical 1068 steps/epoch. ~$3.9 per decode.
    COST = {"p1": 7.0, "p1b": 14.0, "p2probe": 1.0, "p2": 16.0, "p3": 57.0, "p4": 24.0}
    need = COST[a.stage]
    # RESUME COSTS ONLY THE EPOCHS THAT REMAIN. These figures price a stage from scratch, so on a
    # failover the gate demanded the FULL amount and returned NO-GO for an account that could
    # comfortably finish the run -- the exact operation --resume exists to authorise. Epochs
    # already completed are counted from the retained per-epoch checkpoints on the volume, which
    # costs nothing extra (the listing is already fetched) and needs no 200 MiB download.
    # p4 IS PRICED PER CANDIDATE. COST["p4"] budgets a full ~6-decode screen; running a subset
    # (e.g. one candidate, in parallel with training) costs proportionally less. Gating a
    # 1-decode job on the 6-decode figure returns NO-GO for a job the account can easily afford,
    # which pushes the operator toward bypassing the gate -- the opposite of what it is for.
    PER_DECODE = 4.0
    if a.stage == "p4" and a.cands:
        _n = len([c for c in a.cands.split(",") if c.strip()])
        need = PER_DECODE * _n
        print(f"  [INFO] p4 with {_n} candidate(s) -> needs ~${need:.2f}, not the "
              f"${COST['p4']:.2f} full-screen figure")
    TOTAL_EPOCHS = {"p1": 40, "p1b": 40, "p2": 40, "p3": 25}
    if a.resume and a.stage in TOTAL_EPOCHS:
        _done = [int(m) for m in re.findall(rf"{st['tag']}_{a.kind}_cand(\d+)\.pt", listing)]
        _done += [int(m) for m in re.findall(rf"ctc_{st['tag']}_{a.kind}_ep(\d+)\.pt", listing)]
        if _done:
            _n, _tot = max(_done), TOTAL_EPOCHS[a.stage]
            _left = max(0, _tot - _n)
            need = COST[a.stage] * _left / _tot
            print(f"  [INFO] RESUME: {_n}/{_tot} epochs already done -> {_left} remain, "
                  f"so this stage now needs ~${need:.2f}, not ${COST[a.stage]:.2f}")
        else:
            print(f"  [WARN] --resume but no per-epoch checkpoints found for tag "
                  f"'{st['tag']}_{a.kind}'; gating on the FULL stage cost to stay safe.")
    # TOTAL spend, not just today. `--for today` alone resets at the day rollover, which made
    # headroom jump (MODAL_PROFILE_B $9.98 -> $30) and would have authorised a stage the account
    # cannot pay for. `--start` covers completed intervals and EXCLUDES the current partial day.
    spent, got = 0.0, False
    for _args in (["billing", "report", "--start", "2026-07-01"],
                  ["billing", "report", "--for", "today"]):
        _rc, _b = modal(a.profile, _args, timeout=600)
        if _rc == 0:
            got = True
            spent += sum(float(x) for x in re.findall(r"\b\d+\.\d{6,}\b", _b))
    if not got:
        spent = -1.0
    ALLOT = 30.0        # declared, not discovered -- Modal reports spend, not remaining credit
    head = (ALLOT - spent) if spent >= 0 else None
    check(f"headroom >= ${need:.0f} for stage {a.stage}",
          head is not None and head >= need,
          f"headroom ${head:.2f} on {a.profile}" if head is not None else "spend unavailable")
    if head is not None:
        print(f"  [INFO] {a.profile}: spent ${spent:.2f}, headroom ${head:.2f}, "
              f"stage needs ~${need:.2f}")
        if head < need:
            print(f"  [HINT] python3 ops/account.py --pick {need:.0f}   # find an account")
            print(f"  [HINT] python3 ops/account.py --failover {a.stage} "
                  f"--from {a.profile} --to <acct>   # move upstream checkpoints first")

    print("=" * 74)
    if fail:
        print(f"NO-GO — {len(fail)} check(s) failed: {fail}")
        print("Fix every one before spending. None of these raise an error at runtime.")
        sys.exit(1)
    print(f"GO — {ok_count}/{ok_count} checks passed.")
    sys.exit(0)


if __name__ == "__main__":
    main()
