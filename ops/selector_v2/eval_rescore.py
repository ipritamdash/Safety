import json, os, pickle, math
import numpy as np
from whisper_normalizer.english import EnglishTextNormalizer

D = os.path.dirname(os.path.abspath(__file__))
NRM = EnglishTextNormalizer()
per = pickle.load(open(f"{D}/per.pkl", "rb"))
lm = {}
for line in open(f"{D}/lmscores_gpt2.jsonl"):
    r = json.loads(line); lm[r["text"]] = (r["sum"], r["ntok"])

# build per-clip arrays
clips = []
for p in per:
    ac = np.array([h["ac"] for h in p["hyps"]], dtype=np.float64)
    e = np.array([h["e"] for h in p["hyps"]], dtype=np.float64)
    s = np.array([lm[h["text"]][0] for h in p["hyps"]], dtype=np.float64)
    nt = np.array([lm[h["text"]][1] for h in p["hyps"]], dtype=np.float64)
    nw = np.array([len(NRM(h["text"]).split()) for h in p["hyps"]], dtype=np.float64)
    clips.append(dict(ac=ac, e=e, lms=s, mean=s/np.maximum(nt,1), nw=nw, N=p["N"]))

N = sum(c["N"] for c in clips)
E0 = sum(c["e"][0] for c in clips)
print(f"clips {len(clips)} refwords {N} baseline errors {E0} WER {100*E0/N:.3f}")

def pick_errors(idxs, lam, beta, key="lms"):
    """returns array of chosen error counts for clips[idxs]"""
    out = np.empty(len(idxs))
    for j, i in enumerate(idxs):
        c = clips[i]
        sc = c["ac"] + lam*c[key] + beta*c["nw"]
        out[j] = c["e"][int(np.argmax(sc))]
    return out

ALL = np.arange(len(clips))
Nall = np.array([c["N"] for c in clips], dtype=np.float64)

LAMS = [0.0,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.5,2.0,4.0]
BETAS = [0.0]
print("\n=== in-sample grid, LM = SUM logprob, beta=0 ===")
insample = {}
for lam in LAMS:
    e = pick_errors(ALL, lam, 0.0)
    insample[lam] = e.sum()
    print(f"  lam={lam:<5} WER {100*e.sum()/N:.3f}  errors {int(e.sum())}  delta {100*(e.sum()-E0)/N:+.3f}")

print("\n=== in-sample grid, LM = MEAN logprob (per token), beta=0 ===")
for lam in [0,1,2,4,8,16,32,64]:
    e = pick_errors(ALL, lam, 0.0, key="mean")
    print(f"  lam={lam:<5} WER {100*e.sum()/N:.3f}  delta {100*(e.sum()-E0)/N:+.3f}")

print("\n=== 2-D grid lam x beta (SUM) ===")
BETAS2 = [-1.0,-0.5,-0.25,0.0,0.25,0.5,1.0,2.0]
best = None
for lam in LAMS:
    row = []
    for b in BETAS2:
        e = pick_errors(ALL, lam, b).sum()
        row.append(100*e/N)
        if best is None or e < best[0]: best = (e, lam, b)
    print(f"  lam={lam:<5} " + " ".join(f"{v:.3f}" for v in row))
print(" betas:", BETAS2)
print(f"  BEST in-sample: lam={best[1]} beta={best[2]} WER {100*best[0]/N:.3f} delta {100*(best[0]-E0)/N:+.3f}")

# ---------------- 5-fold CV, honest ----------------
def cv(lams, betas, seed=0, K=5, key="lms"):
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(clips))
    folds = np.array_split(order, K)
    tot_e = 0.0; picks = []
    for k in range(K):
        test = folds[k]
        train = np.concatenate([folds[j] for j in range(K) if j != k])
        bestv = None
        for lam in lams:
            for b in betas:
                e = pick_errors(train, lam, b, key).sum()
                nn = Nall[train].sum()
                if bestv is None or e/nn < bestv[0]:
                    bestv = (e/nn, lam, b)
        picks.append((bestv[1], bestv[2]))
        tot_e += pick_errors(test, bestv[1], bestv[2], key).sum()
    return tot_e, picks

for seed in range(5):
    te, picks = cv(LAMS, [0.0], seed)
    print(f"CV(seed={seed}) heldout WER {100*te/N:.3f} delta {100*(te-E0)/N:+.3f}  lambdas {[p[0] for p in picks]}")
for seed in range(3):
    te, picks = cv(LAMS, BETAS2, seed)
    print(f"CV2d(seed={seed}) heldout WER {100*te/N:.3f} delta {100*(te-E0)/N:+.3f}  picks {picks}")

# ---------------- bootstrap on the FIXED lam=0.5 beta=0 ----------------
def bootstrap(lam, beta, key="lms", B=10000, seed=1):
    e_new = pick_errors(ALL, lam, beta, key)
    e_old = np.array([c["e"][0] for c in clips])
    n = Nall
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(clips), size=(B, len(clips)))
    dn = (e_new - e_old)
    num = dn[idx].sum(1)
    den = n[idx].sum(1)
    d = 100*num/den
    point = 100*dn.sum()/n.sum()
    return point, d

for lam, beta in [(0.5, 0.0), (best[1], best[2])]:
    point, d = bootstrap(lam, beta)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"\nBOOTSTRAP lam={lam} beta={beta}: delta {point:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    print(f"  P(delta >= 0) = {(d>=0).mean():.4f}   P(delta > -0.15) = {(d>-0.15).mean():.4f}")
    print(f"  clips changed: {int((pick_errors(ALL,lam,beta) != np.array([c['e'][0] for c in clips])).sum())}")
    ch = pick_errors(ALL,lam,beta) - np.array([c['e'][0] for c in clips])
    print(f"  clips improved {int((ch<0).sum())}, clips worsened {int((ch>0).sum())}, net errors {int(ch.sum())}")
