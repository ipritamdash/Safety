#!/usr/bin/env python3
"""compare_arms.py — gate the contiguous-vs-composed arms, THEN score them.

This is the only place an RTF or a ratio may be produced. ops/bench_contig2.py
deliberately prints neither, because the measurement this replaces printed its RTF
on the line BEFORE its gate verdict, and the number escaped into a README while
the gate was failing on 134 of 2620 clips.

ORDER OF OPERATIONS IS THE WHOLE POINT
  1. environment identity   -- all arms must be ONE session on ONE box
  2. coverage               -- every arm, every clip, joined BY UID (never by text)
  3. same work              -- forward count per clip must match exactly
  4. same output            -- token/hypothesis per clip must match exactly
  5. the NULL               -- replicates of the SAME arm against each other
  6. only then              -- the ratio
Any failure in 1-4 exits non-zero before step 6 runs. Step 5 can veto step 6.

WHY THE NULL COMES BEFORE THE ANSWER. artifacts/bench_tc_2026-08-24/tcC_b4s4_times.jsonl
contains 48 clips decoded TWICE by identical code in one session (an append-mode
bug). Measured: aggregate ratio 0.9672, 40/48 faster on the second pass, paired
CLIP bootstrap 95% CI [0.939, 0.988] -- excluding 1.0 on a TRUE NULL. Clips inside
a run share clock, thermal and allocator state, so the resampling cluster is the
RUN, not the clip. This script therefore estimates run-level spread from repeated
executions of the same arm and refuses to report an effect it cannot separate from
that spread.

WHY THE RATIO AND NOT THE DELTA. Both arms run under one `transformers` version.
If the library contributes a multiplicative factor k to decode time, both arms
carry it and A/C is invariant. A - C = (k*d_A + f_A) - (k*d_C + f_C) still scales
with k, so an absolute per-clip overhead is NOT transferable to the published
table (which was produced under a different version). The withdrawn result failed
exactly here: it fitted `1.051 x composed + 25 ms/clip` and then applied a flat
9.3% across rows, which is wrong by 2-4x on the fast rows because of the fixed term.
"""
import argparse
import glob
import json
import os
import statistics
import sys

FAIL = []


def gate(name, cond, detail=""):
    print(("  [PASS] " if cond else "  [FAIL] ") + name + ("" if cond else f"  {detail}"))
    if not cond:
        FAIL.append(name)


def load_rows(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return {r["uid"]: r for r in rows if "uid" in r}


def rtf(rows, key):
    """Sum-before-divide over non-warmup clips, matching docs/BENCHMARKS.md section 2."""
    t = [r for r in rows.values() if not r["warmup"]]
    return sum(r[key] for r in t) / sum(r["audio_s"] for r in t), len(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory holding *_times.jsonl")
    ap.add_argument("--max-null-mult", type=float, default=3.0,
                    help="effect must exceed this many run-level SDs; pre-registered, "
                         "do not tune after seeing the data")
    a = ap.parse_args()

    def reps(arm):
        out = {}
        for p in sorted(glob.glob(os.path.join(a.dir, f"{arm}_rep*_times.jsonl"))):
            n = int(os.path.basename(p).split("_rep")[1].split("_")[0])
            out[n] = load_rows(p)
        return out

    contig, cenc, cdec = reps("contig"), reps("composed-enc"), reps("composed-dec")
    print(f"replicates found: contig={sorted(contig)} composed-enc={sorted(cenc)} "
          f"composed-dec={sorted(cdec)}\n")

    print("1. ENVIRONMENT IDENTITY (one session, one box — else the version does not cancel)")
    provs = {}
    for p in sorted(glob.glob(os.path.join(a.dir, "*_provenance.json"))):
        provs[os.path.basename(p)] = json.load(open(p))
    gate("provenance present for every arm/replicate",
         len(provs) >= len(contig) + len(cenc) + len(cdec),
         f"{len(provs)} files for {len(contig)+len(cenc)+len(cdec)} runs")
    if provs:
        hosts = {v.get("host") for v in provs.values()}
        gpus = {(v.get("gpu") or {}).get("name") for v in provs.values()}
        tvs = {(v.get("versions") or {}).get("transformers") for v in provs.values()}
        pvs = {(v.get("pip_freeze") or {}).get("sha256") for v in provs.values()}
        gate("all arms on ONE host", len(hosts) == 1, f"{hosts}")
        gate("all arms on ONE gpu model", len(gpus) == 1, f"{gpus}")
        gate("all arms on ONE transformers version", len(tvs) == 1, f"{tvs}")
        gate("all arms on ONE pip environment", len(pvs) == 1, f"{pvs}")
        thr = [(k, (v.get("gpu") or {}).get("smi", {}).get("clocks_throttle_reasons.active"))
               for k, v in provs.items()]
        bad = [t for t in thr if t[1] and t[1] not in ("0x0000000000000000", None)]
        gate("no GPU throttling flagged at run start", not bad, f"{bad[:3]}")

    print("\n2. COVERAGE (joined by uid — the withdrawn gate joined by TEXT and matched nothing)")
    if not (contig and cenc and cdec):
        gate("all three arms present", False, "missing an arm")
    else:
        uid_sets = [set(v) for v in list(contig.values()) + list(cenc.values()) + list(cdec.values())]
        gate("every arm covers an identical uid set",
             all(s == uid_sets[0] for s in uid_sets),
             f"sizes {sorted({len(s) for s in uid_sets})}")
        gate("uid set is the full test-clean split", len(uid_sets[0]) == 2620,
             f"{len(uid_sets[0])} clips")
        warm = [frozenset(u for u, r in v.items() if r["warmup"])
                for v in list(contig.values()) + list(cenc.values()) + list(cdec.values())]
        gate("warmup set identical across arms", len(set(warm)) == 1,
             f"{len(set(warm))} distinct warmup sets")

    print("\n3. SAME WORK — forward count per clip (transcript equality neither implies "
          "this nor is implied by it)")
    if contig and cdec:
        c0, d0 = contig[min(contig)], cdec[min(cdec)]
        diff = [u for u in c0 if u in d0 and c0[u].get("forwards") != d0[u].get("forwards")]
        gate("forward count identical, contig vs composed-dec", not diff,
             f"{len(diff)} clips differ, e.g. " +
             ", ".join(f"{u}:{c0[u].get('forwards')}vs{d0[u].get('forwards')}" for u in diff[:3]))

    print("\n4. SAME OUTPUT — hypothesis per clip")
    if contig and cdec:
        c0, d0 = contig[min(contig)], cdec[min(cdec)]
        hd = [u for u in c0 if u in d0 and c0[u].get("hyp") != d0[u].get("hyp")]
        gate("hypothesis identical, contig vs composed-dec", not hd,
             f"{len(hd)}/{len(c0)} clips differ, e.g. {hd[:3]}")
        nd = [u for u in c0 if u in d0 and c0[u].get("n_tokens") != d0[u].get("n_tokens")]
        gate("token count identical", not nd, f"{len(nd)} clips differ")

    # ---- 4b. WER SANITY BAND -------------------------------------------------
    # Steps 3-4 compare this run against ITSELF, so a decoder that silently
    # regressed under the newer transformers would pass every one of them. This is
    # the only check that looks outward. It is a BAND, not a byte-equality gate:
    # the published 4.579 was decoded from the STORED feature file, and fresh
    # extraction is known to flip 134/2620 transcripts and move WER to 4.558. So
    # ~4.55-4.58 is expected and anything far outside means something is wrong.
    print("\n4b. WER SANITY BAND vs the published b4 row (4.579 stored / 4.558 fresh)")
    try:
        import jiwer
        from whisper_normalizer.english import EnglishTextNormalizer
        nrm = EnglishTextNormalizer()
        c0 = contig[min(contig)]
        if all("ref" in r for r in c0.values()):
            edits = words = 0
            for r in c0.values():
                ref_n, hyp_n = nrm(r["ref"]), nrm(r.get("hyp", ""))
                if not ref_n.strip():
                    continue
                o_ = jiwer.process_words([ref_n], [hyp_n])
                edits += o_.substitutions + o_.deletions + o_.insertions
                words += len(ref_n.split())
            wer = 100.0 * edits / max(words, 1)
            print(f"    contig WER = {wer:.3f}  ({edits} errors / {words} ref words)")
            gate("WER within 0.25 of the published 4.579", abs(wer - 4.579) <= 0.25,
                 f"{wer:.3f} — a decoder regression under this environment would "
                 f"show up here and NOWHERE else in this script")
        else:
            print("    rows carry no 'ref' — cannot check (re-run with the current driver)")
    except ImportError as e:
        print(f"    scoring libs unavailable ({e}) — WER band NOT checked")

    if FAIL:
        print(f"\nGATE FAILED: {FAIL}")
        print("NO RTF AND NO RATIO WILL BE PRINTED. Fix the cause; do not soften the gate.")
        return 1

    # ---- 5. the null, BEFORE the answer -------------------------------------
    print("\n5. THE NULL — replicates of the SAME arm, which must agree before any "
          "cross-arm claim is credible")
    contig_rtfs = {k: rtf(v, "outer_s")[0] for k, v in contig.items()}
    for k, v in sorted(contig_rtfs.items()):
        print(f"    contig rep{k}: RTF {v:.5f}")
    if len(contig_rtfs) < 2:
        print("    !! fewer than 2 contig replicates — the null CANNOT be estimated.")
        print("    Refusing to report an effect. Run at least 2 (3 preferred).")
        return 1
    vals = list(contig_rtfs.values())
    # Review 2026-08-27: sd over 3 contig reps alone has 2 df -- by chance it can
    # land at half the true spread and a noise effect prints RESOLVED. Two fixes:
    # (a) POOL relative variance across contig AND composed replicate sets;
    # (b) FLOOR the band at the externally measured instrument null (3.3%/run,
    #     from 48 clips decoded twice by identical code -- see the docstring).
    EXTERNAL_NULL_SD = 0.033
    def _relvar(xs):
        if len(xs) < 2: return None, 0
        m = statistics.mean(xs)
        return statistics.variance(xs) / (m * m), len(xs) - 1
    comp_vals_early = []
    for k in sorted(set(cenc) & set(cdec)):
        comp_vals_early.append(rtf(cenc[k], "enc_s")[0] + rtf(cdec[k], "dec_s")[0])
    num = den = 0.0
    for xs in (vals, comp_vals_early):
        v, df = _relvar(xs)
        if v is not None:
            num += v * df; den += df
    sd_rel = max((num / den) ** 0.5 if den else float("inf"), EXTERNAL_NULL_SD)
    pair = [abs(x / y - 1) for i, x in enumerate(vals) for y in vals[i + 1:]]
    print(f"    pooled run-level SD (floored at external null {EXTERNAL_NULL_SD:.1%}): "
          f"{sd_rel:.4%}   worst contig pairwise gap: {max(pair):.4%}")

    # ---- 6. the answer -------------------------------------------------------
    print("\n6. RESULT")
    comp_rtfs = {}
    for k in sorted(set(cenc) & set(cdec)):
        e, ne = rtf(cenc[k], "enc_s")
        d, nd_ = rtf(cdec[k], "dec_s")
        comp_rtfs[k] = e + d
        print(f"    composed rep{k}: enc {e:.5f} + dec {d:.5f} = {e+d:.5f}  (n={ne})")
    if not comp_rtfs:
        print("    no paired composed replicate")
        return 1
    mc, mp = statistics.mean(vals), statistics.mean(list(comp_rtfs.values()))
    # Paired per-rep ratios: rep-2's reversed arm order exists so that pairing
    # cancels session drift; an unpaired mean-of-means throws that away.
    paired = [contig_rtfs[k] / comp_rtfs[k] for k in sorted(set(contig_rtfs) & set(comp_rtfs))]
    if paired:
        for k in sorted(set(contig_rtfs) & set(comp_rtfs)):
            print(f"    rep{k}: contig/composed = {contig_rtfs[k]/comp_rtfs[k]:.4f}")
        ratio = statistics.mean(paired)
    else:
        ratio = mc / mp
    band = a.max_null_mult * sd_rel
    print(f"\n    contiguous  mean RTF : {mc:.5f}")
    print(f"    composed    mean RTF : {mp:.5f}")
    print(f"    RATIO contiguous/composed = {ratio:.4f}  ({(ratio-1)*100:+.2f}%)")
    print(f"    resolvability band (+-{a.max_null_mult:g} run-SD) = +-{band:.2%}")
    if abs(ratio - 1) <= band:
        print("\n    VERDICT: NOT RESOLVABLE. The contiguous/composed difference is within "
              "this instrument's own run-to-run spread. Report that honestly; do NOT "
              "quote the ratio as an effect.")
    else:
        print("\n    VERDICT: RESOLVED. Report the RATIO. Do NOT apply the absolute delta "
              "as a correction to docs/BENCHMARKS.md section 4, whose rows were produced "
              "in a different environment.")

    # The nested decomposition is EXACT by construction -- outer_s is literally
    # (t_enc-t0)+(t1-t_enc) -- so comparing them measures floating-point rounding and
    # nothing else. An earlier version of this script printed that tautology and called
    # it "the instrumentation cost of the inner synchronize". It is not. The inner sync
    # drains the pipeline at the encoder/decoder boundary and inflates outer_s relative
    # to a TRUE contiguous run, and the only way to measure that is to run the arm
    # WITHOUT it (bench_contig2.py --no-inner-sync).
    nosync = reps("contig-nosync")
    if nosync:
        ns = statistics.mean([rtf(v, "outer_s")[0] for v in nosync.values()])
        print(f"\n    contig (nested timers) : {mc:.5f}")
        print(f"    contig (no inner sync) : {ns:.5f}")
        print(f"    instrumentation cost of the boundary sync = "
              f"{(mc/ns-1)*100:+.2f}%  -- a one-directional bias on the numerator "
              f"of the ratio above, now measured rather than assumed.")
    else:
        print("\n    NOTE: no contig-nosync arm found. The encoder/decoder boundary "
              "synchronize inflates outer_s by an UNQUANTIFIED amount, biasing the "
              "ratio upward. Run `--arm contig --no-inner-sync` to bound it before "
              "publishing this ratio.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
