# Architecture

> **Scope of this document.** It describes the earlier `specdec-study` harness
> — the `study.py` / `SpecDecEngine` / vLLM-adapter layer for paired
> clean-vs-attacked timing runs. That layer is kept on `main` but is not where
> the current work happens. For the current attack and measurement studies,
> start with [README.md](README.md) and [STRUCTURE.md](STRUCTURE.md); for the
> serving stack they use, see [docs/inference.md](docs/inference.md). The rest
> of this page documents the harness layer and is accurate for it.

The code separates experiment declarations, request execution and interpretation. The CPU core imports neither torch nor vLLM. SGLang runs as an external process; its client uses Python's HTTP library. The optional vLLM adapter imports its serving dependency only when constructed.

```mermaid
flowchart LR
    A["Pinned YAML + dataset manifest"] --> B["Validate inputs and matching factors"]
    B --> C["Offline preflight or explicit execution"]
    C --> D["Check server-reported configuration"]
    D --> E["Randomized paired requests"]
    E --> F["Raw output + service status + task score"]
    F --> G["Flushed JSONL records"]
    G --> H["Check completion and missing outcomes"]
    H --> I["Direct paired interaction and uncertainty"]
    C --> S["Offline simulation"]
    S --> F
```

## Interfaces

`GenerationRequest` carries complete text-chat messages and sampling settings. `GenerationResult` carries output, service status and optional observations. A missing count is `None`. Empty output token IDs mean unavailable for the nonstreaming HTTP path; they must not be used to infer zero generated tokens.

`SpecDecEngine.generate_requests()` returns one result per request with its request ID. The study runner currently makes one request at a time. vLLM's compatibility batch method also executes serially to preserve honest per-request timing; it is not a throughput benchmark.

The SGLang adapter does not start or reconfigure a server. Its identity audit checks server-reported model/revision, precision, speculative algorithm, draft and strict-threshold settings. A successful audit matches declarations; it does not establish kernel correctness, verify weight bytes or prevent a later server update. Deployments must remain fixed during an experiment.

`Prompt` preserves full history, task identity, reference, scorer, split and cluster. The manifest loader checks file hashes and required provenance. It does not independently verify release dates or licenses. Each fixed-history dialogue turn is a separate request tied to a dialogue cluster. Generated-history experiments require another orchestrator.

`score_response()` scores supported exact tasks. A malformed model answer is a known task failure. Missing or broken references are invalid scores with unknown success. Human annotations have separate parsing status, raw-response hashes and rubric identity. This code does not call an LLM judge or silently infer safety from refusals.

## Pairing and records

`study.py` validates matching declared target, backend and decoding settings. It randomizes condition order within each task/replicate. All four cells share a task-derived sampling seed; this pairing does not imply identical random token streams across different algorithms.

Configuration hashes identify each condition. The comparison hash excludes the draft and speculation method but includes the declared target, precision and sampling policy. The study hash also includes prompt/reference content, suffix, repetitions, order seed and condition configuration hashes. Remote runtime facts still need their own evidence.

The runner writes a plan before inference, one request record after each response, and a completion marker at the end. Expected HTTP failures become explicit service statuses. Unexpected exceptions produce a `runner_error` entry and propagate. Partial output is preserved but cannot count as a completed task. Scorer failures remain distinct from model failures.

The logger rejects NaN and unserializable values and flushes each line. This preserves completed writes across ordinary process failures; it is not a transactional database or a power-loss durability guarantee. Existing run directories are never overwritten.

## Analysis

The primary contrast is `(speculative attacked - target attacked) - (speculative clean - target clean)`, computed within paired units. A cluster bootstrap resamples complete clusters. Its validity depends on the declared sampling design; the implementation is not a substitute for independent serving runs or training replications.

The reader checks study lifecycle counts. The comparison rejects duplicate cells, mismatched settings, unknown outcomes and synthetic records unless their respective explicit inspection options apply. A complete-case result states its exclusions. A degenerate bootstrap does not certify equivalence. Wilson intervals are supplied for independent binomial observations, not arbitrary clustered attack trials.

## Extension boundaries

Add telemetry through explicit measured fields with a source and scope. Do not infer draft work from output length or divide a batch duration into request latencies. Streaming needs separate internal, committed and delivered-output events. Shared-service work needs offered-arrival and admission records, queue measurements and tenant identity. Those components are not implemented here.

Relaxed verifiers require their own probability-correct implementation and tests. Selecting a verifier name in YAML never enables one. Contamination utilities audit an already prepared corpus; they do not generate poisoned data or train a draft. The CPU sampling reference checks a single enumerable rejection step, not a production tree kernel.
