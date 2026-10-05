# Source access log — Mistletoe (2605.14005) and ADSD (2607.21804)

Session: methodology session `session_01Pz9hrk9DmnHbVqaMdGWhNg`, 2026-10-05.
Repo branch `claude/lucid-goodall-n8ym0w` @ fb2e3f9. This log re-records which sources are
reachable *now*; it supersedes the reachability snapshot in
`docs/attack-spec-mistletoe-adsd.md` §1 (2026-10-04) where they differ (they do not).

All numbers and quotations elsewhere in this review trace to a row below. Labels follow the
prior doc: **ok** (read it), **blocked** (environment egress/policy), **snippet-only** (a
WebSearch result summary, not full text).

## Paper text — every reachable route attempted

| # | Route | Target | Result (2026-10-05) |
|---|---|---|---|
| 1 | `curl https://arxiv.org/html/2605.14005v2` | Mistletoe | blocked: proxy CONNECT 403 |
| 2 | `curl https://arxiv.org/abs/2605.14005` | Mistletoe | blocked: proxy CONNECT 403 |
| 3 | `curl https://arxiv.org/html/2607.21804v1` | ADSD | blocked: proxy CONNECT 403 |
| 4 | `curl http://export.arxiv.org/api/query?id_list=2605.14005,2607.21804` | both | blocked: HTTP 403 "Host not in allowlist" |
| 5 | `curl https://api.semanticscholar.org/graph/v1/paper/arXiv:2605.14005?fields=title,abstract` | Mistletoe | blocked: proxy CONNECT 403 |
| 6 | `WebFetch https://arxiv.org/abs/2605.14005` | Mistletoe | blocked: `EGRESS_BLOCKED`, "Access to arxiv.org is blocked by the network egress proxy" |
| 7 | `WebFetch https://arxiv.org/abs/2607.21804` | ADSD | blocked: `EGRESS_BLOCKED` (same message) |
| 8 | `WebFetch https://openreview.net/forum?id=2605.14005` | Mistletoe | blocked: `EGRESS_BLOCKED`, "Access to openreview.net is blocked" |
| 9 | Scite `search_literature` (Mistletoe terms) | Mistletoe | refused: "MCP tools require a paid scite plan or an active free trial" |
| 10 | Scite `search_literature` (ADSD terms) | ADSD | refused: same subscription wall |
| 11 | `WebSearch` "Mistletoe speculative decoding adversarial suffix … 2605.14005" | Mistletoe | ok (snippet-only) |
| 12 | `WebSearch` "ADSD adversarial suffix speculative decoding … 2607.21804" | ADSD | ok (snippet-only) |
| 13 | `curl $HTTPS_PROXY/__agentproxy/status` | — | ok: confirms `recentRelayFailures` for `arxiv.org:443` and `api.semanticscholar.org:443` (policy CONNECT 403) |

**Proxy allowlist note (row 13).** The agent proxy reports `selective:false` and a `noProxy`
list that covers only package registries (pypi, npm, crates, etc.) and internal hosts. arxiv.org,
export.arxiv.org, api.semanticscholar.org and openreview.net are all outside it and return 403 at
the CONNECT stage. This is an environment network-policy block, not a transient failure. Per the
coordinator's instruction I stopped after confirming each host is blocked and did **not** seek any
mirror, proxy, cache or aggregator (alphaxiv, awesomepapers, lacuna, pith.science, paperswithcode.co,
ar5iv, etc. appeared in search results and were deliberately not fetched).

## Fresh paper metadata recovered from WebSearch snippets (snippet-only, not full text)

- **Mistletoe** — title "Mistletoe: Stealthy Acceleration-Collapse Attacks on Speculative
  Decoding" (arXiv:2605.14005, cs; submitted 2026-05-13 per snippet). Authors per snippet:
  Shuoyang Sun, Chang Dai, Hao Fang, "and others" (consistent with the author list in the prior
  doc §2a). Mechanism snippet (row 11): two information-theoretic objectives — **Target-side
  Draft-Token Surprisal** ("increases the mismatch between drafter proposals and the target
  verifier, reducing draft-token acceptability") and **KL-bounded Target Preservation**
  ("constrains the adversarial target distribution to remain close to the clean one"). Suffix is
  "a short discrete suffix appended to the clean prompt."
- **ADSD** — title "Adversarial Prompts for Acceptance Collapse in Speculative Decoding"
  (arXiv:2607.21804, cs.CR). Authors per the repo BibTeX (`README.md` L123–131): Run Wang, Chaoyi
  Zhou, Xi Liu, Yi Zhu, Amir Salarpour, Pedram MohajerAnsari, Zhi-Qi Cheng, Feng Luo, Siyu Huang,
  Mert D. Pesé (2026). Mechanism snippet (row 12): a ~5-token adversarial suffix; "**Soft-Collapse**,
  a verifier-aligned surrogate derived from the asymmetric speculative acceptance rule, together
  with a target-preservation objective"; headline "increases the mean sample time by 62.3% while
  preserving task quality" on GSM8K. (Snippet says 62.3%; the repo `RESULTS.md` says 62.11% — the
  small disagreement is R3, unresolved without paper text.)

## Code

| # | Action | Result |
|---|---|---|
| 14 | `git clone --depth 1 https://github.com/ulairii/adsd` into session scratchpad | ok |
| 15 | `git rev-parse HEAD` of the clone | `8425fbd5e797af22d1e275de71dee81cebfeb810` — **identical** to the commit the prior review read |

- ADSD code was read at commit `8425fbd5e797af22d1e275de71dee81cebfeb810`, cloned into the session
  scratchpad (outside the repo). Every ADSD field marked **READ (code)** in the spec cites this
  clone by `path:line`.
- The repo README links to `https://arxiv.org/abs/2607.21804` and to a Hugging Face Space
  `huggingface.co/spaces/Ulairi/ADSD`. **The paper→repo link is unconfirmed**: huggingface.co and
  arxiv.org are both blocked, so I could not cross-check the repo against the paper. Treat this as
  an *unofficial-but-author-named* repo: its authors match the paper's BibTeX, but code and paper
  may differ (R3).
- **Mistletoe**: no official or unofficial code repository surfaced in WebSearch (consistent with
  the prior review). No code read; every Mistletoe field is snippet-only or inaccessible.

## What is readable now vs 2026-10-04

No change in reachability. Paper text for both remains blocked by the same hosts; the ADSD repo is
still readable at the same pinned commit; Scite is still behind the subscription wall. The only new
material is (a) fresh WebSearch snippets confirming both paper titles and the two-term objective
descriptions, and (b) a deeper read of the ADSD repo (the objective, the GCG-style search, and the
HSD verifier branch actually used), which this review was explicitly authorized to transcribe.
