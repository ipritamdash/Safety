# Active DFlash development, 2026-10-05

This records what the DFlash line has actually established, what is still blocked, and what may be
run next. The short answer: the one independently audited run cannot speak to graph correctness
because it had no ON phase, the follow-up run's archive was never retrieved intact, later source
changes make that old reference ineligible for reuse, and one attack candidate is closed as showing
no slowdown. Nothing here is a new result; the only thing prepared is a CPU readiness check.

This is an implementation-author review, not a fresh-context independent review. DFlash runs in
parallel with EAGLE3 and integrity/poisoning work. No GPU job was launched by this preparation.

DFlash and EAGLE3 are two speculative-decoding stacks under test; DFlash has a trainable draft
model and a verifier taken from the original implementation. A *graph* run uses CUDA graph capture,
and its ON phase is the part where capture is active, so a run with no ON phase says nothing about
graph correctness. The two stages of a graph experiment are an *A* reference run and a *B* run
compared against it, and B is only admissible against an A produced from the same pinned source.
A *panel* is the frozen set of task cases a run must execute, and *greedy* means deterministic
decoding, as opposed to the stochastic sampling path.

## Established evidence and remaining uncertainty

### The audited A run cannot establish graph correctness

The independently audited original greedy A run `20261004-201457-404cb48f8089` passed its
finite 18-task/terminal protocol. Its audit explicitly declares graph coverage **not applicable: no
ON phase**; this cannot establish original DFlash graph correctness. See
`runs/original-acceptance-design/original-graph-stage-a-reference-20261004-201457-404cb48f8089/independent-audit.json`.

### The B run's archive is incomplete, and its flags are not a pass

The subsequent B run `20261004-204550-f8d4077985fe` has a partial local archive without
`download-manifest.json`; retrieval timed out and the retained retrieval-error JSON is evidence of
that failure. Do not convert collection/summary flags into an independent pass. Complete/resume
that existing archive if its question remains useful; never relaunch simply to retrieve it.

### The old A is ineligible for current-source B

Current `scripts/original_graph_probe.py:219–232` requires an A reference with exactly the current
runtime FILES hashes, frozen panel and plan. Later instrumentation/reliability repairs invalidate
reuse of the earlier A for **current-source B**, even if that old A passed. This is a prospective
source identity requirement, not a demonstrated model failure. The next current-source graph
experiment must execute fresh A, independently audit all seven flags with ON coverage explicitly
N/A, and only then separately approve B. Keep the full frozen 18 panel and existing 750/900
resource caps. The new CPU preparation exercises these guards rather than weakening them.

### Greedy evidence cannot settle the stochastic claims

Finite original stochastic ratio/residual and constructor diagnostics do not resolve the native
learned-selector proposal's conditional law or CUDA RNG law. Greedy graph evidence cannot resolve
them. These are limitations on stochastic distribution claims, not blockers to an explicitly greedy
prompt-cost pilot using the already exercised eager route.

### The counterbalanced decoration candidate is closed

The counterbalanced decoration candidate has completed A and B independent raw audits. B retained
30 exact references, including six warmups; clean and attacked speculative totals were identical
81 accepted/84 proposed, with 12 verifier calls each. The saved interaction contrasts do not
establish slowdown. Close that candidate; repeated seeds of the identical decoration do not become
a new development attack. Source:
`runs/original-acceptance-design/structured-prompt-counterbalanced-B-independent-audit-225754.json`.

## Concrete execution paths

1. **Graph correctness:** run CPU preparation below; root reviews the frozen source receipt and
   actual pinned Modal 1.5.1 default preflight. Root may then submit fresh A under the existing
   explicit detached/spending guards. Following a complete transport-verified independent A audit,
   stage B uses its immutable reference and distinct output volume. Preserve any stopping, greedy
   identity, lifecycle or graph replay failures; no automatic B.
2. **Independent new attack development:** use the verified eager original DFlash server and
   existing lightweight measurement machinery. A separate isolated suffix-search module supplies a
   genuinely new bounded candidate; do not duplicate that module here. Declare last-user-message
   insertion only, API-visible timing/output search selection, equal-budget random controls, exact
   task utility and failure retention. Internal acceptance is explanatory, never the black-box
   optimization objective. Search on development IDs; freshly reserve confirmation tasks after
   checking prior exposure. Same attacked-input target-only control is required. Confirm across
   separate serving runs with counterbalanced server order, separated warmups and EOS/output-length
   records. The old measurement runner validates the exact decoration fixture, so a new search
   result needs a **new versioned integration/fixture**, not edits to the frozen old panel.
3. **Integrity/poisoning:** DFlash's trainable draft and original verifier are independent targets
   for later draft interventions. Strict greedy baseline equality and the stochastic conditional-q
   uncertainty must be stated separately. Do not label direct draft weight edits as training-data
   poisoning or wait for slowdown to pursue them.

## Executable CPU preparation

`python scripts/dflash_active_preparation.py --inputs-file runs/original-graph-frozen-inputs.json`

Optional `--reference-root` and `--reference-metadata-root` exercise full immutable old-A validation
and retain its exact exception in a blocked-reference record. The program never calls a Modal
entrypoint, hydrates resources, changes panels, or catches a failed A preflight as success.
`prepare(inputs, reference=None, metadata=None)` is the callable entry. Output freezes current
source hashes, 18 panel cases and stage-specific resources; this is CPU readiness only.

Saved actual execution: `research/2026-10-05-dflash-active/current-source-preflight.json`. Three
focused orchestration tests cover no Modal registration, old-reference failure retention and loud A
failure. Native GPU correctness, graph-ON coverage, a successful new attack and speedup remain
unverified by this preparation.

### What the old-reference replay actually failed on

Actual optional old-reference replay failed first at `A reference full inventory differs`: the
downloaded archive contains its local `download-manifest.json`, while separately supplied metadata
makes that file an unexpected archive extra under the existing guard. No file was removed or
validator changed. Independently comparing archived `source.json.files` with current preflight
finds two changed runtime files: `scripts/original_graph_probe.py` and
`scripts/original_graph_collection.py`. Thus fixing only the local metadata layout would still not
make the old A eligible for current-source B. A newly prepared B staging layout must keep its
metadata outside the exact raw inventory, as already specified by the runtime protocol.
