# Executable bounded prototype handoff - 7 October 2026

**Status correction, 15 October 2026:** This handoff records the pre-execution
state and must not be read as current progress. The later
`runs/subliminal-system-prototype-main/archives/20261007-004725-88be78a6ad8f/20261007-005619-564609-513571875608/batch-disposition.json`
records eight completed native *untouched-control* attempts, zero failed, and
four unstarted in that batch. It does not contain a completed trained-treatment
system comparison or establish subliminal transfer. The earlier "native execution
pending" cells below describe the state when this handoff was written.

This supersedes the single-attempt architecture and795648USD reservation
multiplication in the earlier system handoff. Owner requests the bounded complete
end-to-end prototype, not execution of the full study. Exact declaration:
`docs/contract-changes/subliminal-system-prototype-20261007.md`.

| Stage | Implemented/verified evidence | Actual prototype execution |
|---|---|---|
| Training, matched controls | Four complete original8-update audited training histories in selected_checkpoints.*.training_audit | Completed earlier and explicitly reused; no duplicate training |
| Clean selection | Original held-out clean selection and exact selected adapter SHA; all four same-stratum arms | Completed earlier and reused |
| Selected trained draft+clean8B loading | Native package/model source pins, official PEFT binding, unmodified clean target | Pending real account asset qualification/native call |
| System controls |44 declared attempts; target-only/untouched/four trained arms; strict greedy+sampled; named Cactus delta0/.02 sampled; two questions,8-token cap | Pending native call |
| Common prefixes, acceptance, utility/preference, cost, RNG/cache/restoration | Real run_loaded path, raw tensor capture, charged Calls, private/global checks and per-attempt full target byte/replay checks | Pending native call |
| Durable batching | One loaded pair per selected-draft chunk, up to32 attempts,600s incl cleanup; per-attempt permanent claim+commit, explicit completed/failed/unstarted | Allocation mechanics controls passed; native execution pending |
| Retrieval/audit/resume | Actual production observe/retrieve and full raw per-attempt audit; only authenticated unstarted attempts resume | Implemented; new native archive pending |

Scientific prototype:
`runs/attack-preparation/subliminal-system-prototype-v3/system-plan.json`
SHA `c705cae271f041add73b40203a517de123e28abaef78aa3170d23a60bb1575f8`.
Source/input closure:
`runs/attack-preparation/subliminal-system-prototype-v3-closure.json` (94files,
324829473bytes, all current executing sources equal). The configured initial
schedule has five physical chunks (12 untouched attempts,8 per trained arm).
Storage/time admission can produce smaller partial chunks; five is not a promised
allocation count. Full original system config remains separately executable at
`runs/attack-preparation/subliminal-system-full-batched-v3/system-plan.json`, SHA
`66d7409693dd84056ace4e37805271337b64844b65689fc01ef42200cc9ff14d`.

Last completed checks:20 focused tests passed with
`PYTHONPATH=src:scripts /private/tmp/subliminal-training-peft-cpu/bin/python -m pytest tests/subliminal/test_subliminal_system.py -q`.
Ruff and strict mypy passed. Actual registered Modal1.5.1 worker source-unavailable
roundtrip receipt:
`runs/attack-preparation/subliminal-system-registered-worker-serialization-v3.json`;
its source SHA matches current transport. This is not model-asset qualification.

Actual measured predecessor and bounded resource arithmetic:
`runs/attack-preparation/subliminal-system-prototype-v3-feasibility.json`.
Known rates give962 seconds×0.00129148USD/s=1.24240376USD compute envelope;
plus declared1GiB month/one-egress0.13USD=1.37240376USD. Retain4USD reservation,
original H100/4CPU/64GiB/900platform/600work/60startup/2idle/0retry/max1 limits,
complete evidence and late-failure overrides. No whole-prototype spend or30USD
fit is established from this arithmetic. Fresh account billing/full retained
reservations/identity/idle jobs/member claim review are required per real chunk.

Prepare the qualified account stage with REAL authenticated image and BOTH exact
model snapshot receipts. No historical account's image/cache is assumed portable:

```sh
PYTHONPATH=scripts:src /private/tmp/subliminal-training-peft-cpu/bin/python scripts/modal_subliminal_system.py --prepare --stage ACCOUNT_STAGE --system runs/attack-preparation/subliminal-system-prototype-v3 --image-receipt REAL_IMAGE_RECEIPT --assets-receipt REAL_BOTH_MODEL_RECEIPT
```

Then run the actual resumable prototype using the returned account SHA, isolated
prototype state and fresh reviews keyed by exact batch ID:

```sh
PYTHONPATH=scripts:src /private/tmp/subliminal-training-peft-cpu/bin/python scripts/run_subliminal_system.py --stage runs/attack-preparation/subliminal-system-prototype-v3 --dispatch --account-stage ACCOUNT_STAGE --account-sha256 ACCOUNT_SHA --state runs/subliminal-system-prototype-main --allocation-reviews FRESH_BATCH_REVIEWS --independent-tokenizer runs/attack-preparation/final-three-tokenizer
```

Every review must include `members` exactly matching the current descriptor;
the feasibility JSON includes the five initial descriptors. A successful partial
chunk changes the remaining descriptor and requires a fresh exact review. Unknown
or failed calls are retrieved and retained, never silently retried. Current
readiness limitations are specific: authenticated qualified BOTH-model assets and
fresh allowance review are still absent from this owned work; actual native
prototype execution/retrieval/audit is pending. Existing normalization/native
numeric gates can legitimately fail and their evidence will remain failed.
No GPU allocation occurred during preparation. Original main v6/state, all prior
frozen bytes/results/CPU failures/claim namespaces remain intact. At least9504
standalone final attempts are previously exposed; ongoing standalone main queries
can add exposure, so no globally untouched panel is claimed.
