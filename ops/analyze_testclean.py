#!/usr/bin/env python3
"""analyze_testclean.py — quantified error anatomy of a test-clean decode.

Produces a single JSON with every number the write-up needs. Runs on the box (the SDAR
tokenizer is needed for piece counts and is cached there).

Every classifier below assigns each error to EXACTLY ONE class, checked in priority order,
so the class counts sum to the error total. Where a rule is heuristic it is named as such
and its rule is stated in the output, so the write-up can quote the rule, not just the count.

Usage:
  python3 analyze_testclean.py --pairs <pairs.jsonl> --out <analysis.json> [--label w4s4]
"""
import argparse
import collections
import json
import re
import sys

WORD = re.compile(r"[a-z']+")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer
    from transformers import AutoTokenizer
    sys.path.insert(0, "/home/p400box/code")
    from qwen_sdar.sdar import SDAR_REPO, SDAR_REVISION
    tok = AutoTokenizer.from_pretrained(SDAR_REPO, revision=SDAR_REVISION,
                                        trust_remote_code=True)
    nrm = EnglishTextNormalizer()

    raw = [json.loads(l) for l in open(a.pairs)]
    if raw and "__opts__" in raw[0]:
        raw = raw[1:]
    pairs = [(nrm(p["ref"]), nrm(p["hyp"])) for p in raw]
    pairs = [(r, h) for r, h in pairs if r.strip()]
    refs = [r for r, _ in pairs]
    hyps = [h for _, h in pairs]

    out = jiwer.process_words(refs, hyps)
    n_words = sum(len(r.split()) for r in refs)
    S, D, I = out.substitutions, out.deletions, out.insertions
    total_err = S + D + I
    res = {"label": a.label, "n_clips": len(pairs), "n_ref_words": n_words,
           "wer": round(100.0 * total_err / n_words, 3),
           "S": S, "D": D, "I": I,
           "share": {"S": round(100.0 * S / total_err, 1),
                     "D": round(100.0 * D / total_err, 1),
                     "I": round(100.0 * I / total_err, 1)}}

    # ---- per-clip errors: concentration + perfect clips ------------------------------
    per_clip = []
    for r, h in pairs:
        o = jiwer.process_words([r], [h])
        per_clip.append(o.substitutions + o.deletions + o.insertions)
    res["perfect_clips"] = sum(1 for e in per_clip if e == 0)
    res["perfect_clips_pct"] = round(100.0 * res["perfect_clips"] / len(pairs), 1)
    srt = sorted(per_clip, reverse=True)
    res["worst20_share_pct"] = round(100.0 * sum(srt[:20]) / total_err, 1)
    res["worst100_share_pct"] = round(100.0 * sum(srt[:100]) / total_err, 1)
    res["max_clip_errors"] = srt[0]

    # ---- alignment-level error extraction --------------------------------------------
    subs, dels, ins = [], [], []          # (ref_word, hyp_word) / ref_word / hyp_word
    pos_bucket = collections.Counter()    # errors by sentence fifth
    pos_total = collections.Counter()
    for r, h in pairs:
        rw, hw = r.split(), h.split()
        o = jiwer.process_words([r], [h])
        L = max(1, len(rw))
        for i in range(len(rw)):
            pos_total[min(4, int(5 * i / L))] += 1
        for ch in o.alignments[0]:
            if ch.type == "substitute":
                for k in range(ch.ref_end_idx - ch.ref_start_idx):
                    subs.append((rw[ch.ref_start_idx + k], hw[ch.hyp_start_idx + k]))
                    pos_bucket[min(4, int(5 * (ch.ref_start_idx + k) / L))] += 1
            elif ch.type == "delete":
                for k in range(ch.ref_start_idx, ch.ref_end_idx):
                    dels.append(rw[k])
                    pos_bucket[min(4, int(5 * k / L))] += 1
            elif ch.type == "insert":
                for k in range(ch.hyp_start_idx, ch.hyp_end_idx):
                    ins.append(hw[k])
    res["position_fifths_error_rate_pct"] = [
        round(100.0 * pos_bucket[i] / max(1, pos_total[i]), 2) for i in range(5)]

    # ---- piece counts (SDAR vocabulary) ----------------------------------------------
    cache = {}
    def npieces(w):
        if w not in cache:
            cache[w] = len(tok(" " + w, add_special_tokens=False).input_ids)
        return cache[w]

    ref_counts = collections.Counter(w for r in refs for w in r.split())
    wrong = collections.Counter()
    for rwd, _ in subs:
        wrong[rwd] += 1
    for rwd in dels:
        wrong[rwd] += 1

    by_pieces = collections.defaultdict(lambda: [0, 0])   # pieces -> [total, wrong]
    for w, c in ref_counts.items():
        p = min(4, npieces(w))
        by_pieces[p][0] += c
        by_pieces[p][1] += wrong.get(w, 0)
    res["fail_rate_by_pieces"] = {
        str(p): {"words": v[0], "wrong": v[1],
                 "fail_rate_pct": round(100.0 * v[1] / max(1, v[0]), 2)}
        for p, v in sorted(by_pieces.items())}
    multi_tot = sum(v[0] for p, v in by_pieces.items() if p >= 2)
    multi_wrong = sum(v[1] for p, v in by_pieces.items() if p >= 2)
    res["multipiece"] = {
        "share_of_words_pct": round(100.0 * multi_tot / n_words, 1),
        "share_of_sub_del_errors_pct": round(100.0 * multi_wrong / max(1, S + D), 1),
        "fail_ratio_vs_single": round(
            (multi_wrong / max(1, multi_tot)) /
            max(1e-9, by_pieces[1][1] / max(1, by_pieces[1][0])), 1)}

    # ---- frequency control: pieces vs frequency ---------------------------------------
    freq_bands = [("once", lambda c: c == 1), ("2-10", lambda c: 2 <= c <= 10),
                  (">10", lambda c: c > 10)]
    ctrl = {}
    for name, pred in freq_bands:
        cell = {"1piece": [0, 0], "multi": [0, 0]}
        for w, c in ref_counts.items():
            if not pred(c):
                continue
            k = "1piece" if npieces(w) == 1 else "multi"
            cell[k][0] += c
            cell[k][1] += wrong.get(w, 0)
        ctrl[name] = {k: {"words": v[0], "wrong": v[1],
                          "fail_rate_pct": round(100.0 * v[1] / max(1, v[0]), 2)}
                      for k, v in cell.items()}
        ctrl[name]["ratio"] = round(
            (cell["multi"][1] / max(1, cell["multi"][0])) /
            max(1e-9, cell["1piece"][1] / max(1, cell["1piece"][0])), 1)
    res["frequency_control"] = ctrl

    # ---- substitution taxonomy (one class per error, priority order) ------------------
    def lev(x, y):
        if x == y:
            return 0
        prev = list(range(len(y) + 1))
        for i, cx in enumerate(x, 1):
            cur = [i]
            for j, cy in enumerate(y, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cx != cy)))
            prev = cur
        return prev[-1]

    FUNC = set("a an the and or but of to in on at by for with from is are was were be been "
               "am it its this that these those he she they we you i his her their our my "
               "as not no so if then than there here what which who whom when where how "
               "do does did have has had will would can could shall should may might must "
               "into over under about after before up down out off again very".split())

    def stem_same(x, y):
        for suf in ("s", "es", "ed", "ing", "ly", "d"):
            if x == y + suf or y == x + suf:
                return True
        if x.rstrip("s") == y.rstrip("s") and x != y:
            return True
        return False

    tax = collections.Counter()
    examples = collections.defaultdict(list)
    for rwd, hwd in subs:
        d = lev(rwd, hwd)
        close = d <= max(2, len(rwd) // 3)
        rare = ref_counts.get(rwd, 0) <= 2 and npieces(rwd) >= 2
        if stem_same(rwd, hwd):
            cls = "grammar_ending_flip"
        elif rwd in FUNC and hwd in FUNC:
            cls = "function_word_confusion"
        elif hwd and rwd.startswith(hwd) and len(hwd) < len(rwd):
            cls = "piece_dropping"
        elif hwd and rwd.endswith(hwd) and len(hwd) < len(rwd):
            cls = "piece_dropping"
        elif len(hwd) > len(rwd) and (hwd.startswith(rwd) or hwd.endswith(rwd)):
            cls = "piece_duplication"
        elif rare and close:
            cls = "rare_word_misspelled_close"
        elif rare:
            cls = "rare_word_wrong_not_close"
        elif close:
            cls = "misassembled_known_word"
        else:
            cls = "wrong_word_entirely"
        tax[cls] += 1
        if len(examples[cls]) < 8:
            examples[cls].append(f"{rwd} -> {hwd}")
    res["substitution_taxonomy"] = {
        k: {"count": v, "share_of_all_errors_pct": round(100.0 * v / total_err, 1),
            "examples": examples[k]}
        for k, v in tax.most_common()}
    res["taxonomy_rules"] = {
        "priority_order": ["grammar_ending_flip", "function_word_confusion",
                           "piece_dropping", "piece_duplication",
                           "rare_word_misspelled_close", "rare_word_wrong_not_close",
                           "misassembled_known_word", "wrong_word_entirely"],
        "close": "edit distance <= max(2, len(ref)//3)",
        "rare": "appears <=2x in test-clean AND needs >=2 SDAR pieces",
        "grammar_ending_flip": "same stem, differing only by s/es/ed/ing/ly/d",
        "piece_dropping": "hypothesis is a strict prefix or suffix of the reference",
        "piece_duplication": "hypothesis strictly contains the reference as prefix/suffix"}

    # ---- deletions / insertions -------------------------------------------------------
    del_c = collections.Counter(dels)
    ins_c = collections.Counter(ins)
    res["deletions"] = {
        "total": len(dels),
        "function_words": sum(c for w, c in del_c.items() if w in FUNC),
        "content_words": sum(c for w, c in del_c.items() if w not in FUNC),
        "single_piece_pct": round(100.0 * sum(c for w, c in del_c.items()
                                              if npieces(w) == 1) / max(1, len(dels)), 1),
        "top": del_c.most_common(12)}
    res["insertions"] = {
        "total": len(ins),
        "function_words": sum(c for w, c in ins_c.items() if w in FUNC),
        "other": sum(c for w, c in ins_c.items() if w not in FUNC),
        "top": ins_c.most_common(12)}

    # ---- never-seen-in-training words (R-WER) -----------------------------------------
    try:
        wl = json.load(open("/home/ckpts/rwer_wordlist_v2.json"))
        # that list is dev-clean-derived; recompute the training vocab directly instead
        import torch
        tv = set()
        for sh in range(4):
            for it in torch.load(f"/home/data/feats100h_shard{sh}.pt",
                                 weights_only=False, map_location="cpu"):
                tv.update(WORD.findall(nrm(it["text"])))
        unseen = {w: c for w, c in ref_counts.items() if w not in tv}
        uw = sum(wrong.get(w, 0) for w in unseen)
        res["never_seen_in_100h_training"] = {
            "types": len(unseen), "tokens": sum(unseen.values()),
            "wrong": uw,
            "fail_rate_pct": round(100.0 * uw / max(1, sum(unseen.values())), 1),
            "share_of_sub_del_errors_pct": round(100.0 * uw / max(1, S + D), 1),
            "top_offenders": sorted(((w, wrong.get(w, 0)) for w in unseen
                                     if wrong.get(w, 0) > 0),
                                    key=lambda x: -x[1])[:15]}
    except Exception as e:
        res["never_seen_in_100h_training"] = {"error": str(e)}

    # ---- top confusion pairs ----------------------------------------------------------
    res["top_substitution_pairs"] = collections.Counter(
        f"{r} -> {h}" for r, h in subs).most_common(15)

    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items()
                      if k in ("label", "wer", "S", "D", "I", "perfect_clips_pct",
                               "multipiece")}, indent=1))


if __name__ == "__main__":
    main()
