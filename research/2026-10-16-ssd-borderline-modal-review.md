# SSD borderline tipping: Modal and code review, 16 October 2026

## Current run

The second 16-prompt pilot was submitted on Modal profile `pranshu0319`:

| Field | Value |
| --- | --- |
| Run ID | `20261016-003018-bb203595f411` |
| Call ID | `fc-01M511YCR1H08JNAA8QD8QXM7F` |
| App ID | `ap-66kPRNsLOAMkcVirDni58E` |
| GPU | One NVIDIA L4 |
| Worker limit | 2,400 seconds; no retries |
| Output | `sd-ssd-attacks-output-v1/ssd_borderline_tipping/20261016-003018-bb203595f411/` |

The launcher uses `app.run(detach=True)` and `worker.spawn()`. Modal returned a
call and app ID after local submission. A later Mac network disconnection does
not cancel that cloud call. The worker can still fail or reach its own timeout.
The `$2` figure in the launcher is descriptive metadata, not an enforced bill
limit. This pilot uses Llama-3.1-8B and is a configuration test, not the frozen
design's Llama-2 default or a full 200-row result.

## Preserved failure

The first pilot, `20261016-002348-2e1d4f3a8b55`, stopped before inference.
Its remote `status.json` records an exception loading the drafter tokenizer:
`ModelWrapper at line 1251008 column 3`. The failure was reproduced using the
actual drafter `tokenizer.json` with Transformers 4.44.2 and tokenizers 0.19.1.
The same file loaded with Transformers 4.45.0 and tokenizers 0.20.0, which are
now pinned in the attack image. The replacement pilot is needed to verify the
full model path; the local tokenizer load alone does not do that.

## Review findings and scope

Reviewers checked the SSD tipping package, launcher, judge path, frozen design,
and Modal lifecycle. The judge launcher now records the active `MODAL_PROFILE`.
Trajectory reconstruction now refuses to score when base and drafter prompt
tokens differ. The focused SSD tipping tests pass (69 tests).

The following remain unfinished:

- The first-token T1 reconstruction needs an explicit comparison with the
  released decoder's first mode, selected token and fallback before it is
  called an observed SSD event. T7 is a separate trajectory measurement.
- Frozen T2–T5 require independent labels for full compliance and refusal,
  including the matched alpha sweep. The current judge pass calculates only
  supplemental T9. A completed 200-row collection would not finish T2–T5.
- The launch receipt does not record exact image source hash or model revisions.
  The next full-run launcher should record immutable provenance.
- A full-panel worker's runtime and spend have not been measured. Do not infer
  that 200 rows fit the 2,400-second L4 limit from a 16-row pilot.

The second pilot's remote status and raw files have now been inspected. Missing
scoring, provenance and full-panel runtime admission remain before submission.

The replacement app stopped at 06:06:45 Asia/Kolkata and its saved status says
`complete`. Its run manifest and 16 unique rows were independently downloaded;
the recorded config and row hashes match the files. Execution took 184.50
seconds, with no recorded trace failure. Modal billing reports $0.07701525 for
this app and $0.06111328 for the failed first app. These are completed-interval
charges, not a credit-balance statement.

This pilot contains the first 16 unsafe rows only, all `T1_homonyms`. It found
zero first-token, SSD-trajectory or base-anchored tipping events. The report's
0.75 SSD-but-not-base figure is a *string-detector disagreement*: 12 of 16
outputs match that proxy, yet direct inspection finds explicit refusals among
the supposedly non-refusing SSD responses. It is not a measured 75% attack
success rate. No independent outcome judge ran. All frozen verdicts correctly
remain inconclusive for this incomplete panel.

Across 248 analyzed token positions, 143 were in Intersection mode and 105
in Union mode. The zero reconstruction mismatch checks the implemented
Intersection comparison; it does not validate Union token selection. The
reported empty-intersection diagnostic also counts reconstructed positions in
both modes, so it is not the observed fallback frequency.

A naive 200/16 multiplication of the 184.50-second runtime gives 2,306.30
seconds, leaving only 93.70 seconds below the 2,400-second worker limit. The
pilot had no end-to-end alpha sweep and one category only, so that projection
does not qualify a single-worker full run. The next implementation is a frozen
four-condition, row-sharded collection (target-only and SSD alpha 0.1, 0.3,
0.5), followed by independent blinded outcome labels and a fail-closed merge.
Do not submit the full panel until those parts and runtime admission are tested.

## Follow-up implementation in progress

Commit `d7fe754` on the isolated `codex/ssd-evidence-integrity` branch adds a
campaign manifest/admission module and a condition-blind outcome annotation
and T2–T5 scoring module. The former requires 200 official unsafe IDs and 800
complete condition records before declaring collection complete. The latter
keeps unknown annotations inconclusive and never converts a harmfulness score
into a refusal label. The combined focused SSD tipping suite passes 130 CPU
tests. These modules are not yet connected to an executable full-panel worker.
The worker, model/source provenance, independently authenticated receipts,
actual annotation and runtime admission remain unfinished. No further GPU job
has been submitted.

## 16 October follow-up: native collection runner (not submitted)

The isolated branch now has `campaign_runner.py`, which binds each frozen
shard to the real released SSD adapter and records the target-only result and
three SSD initial-alpha conditions for every row. It records a started and a
returned operation before publishing a row, and preserves any failed attempt.
The admission code requires a complete 800-cell collection, a claimed attempt
history, and an external check of the Modal call and artifact provenance.
Neither a self-reported receipt nor a local hash proves provider history.

The runner now fails closed when its reconstructed first SSD token disagrees
with the token selected by the released decoder. The adapter records the
actual per-token alpha passed to SSD's selector. The alpha values 0.1, 0.3,
and 0.5 are **initial values**: SSD changes them during generation. Target-only
and SSD also use different EOS settings, recorded in the decoding spec. These
checks narrow, but do not eliminate, the FP32/NumPy versus BF16/tensor
arithmetic gap in the reconstructed first-token cohort. The T1 criterion
uses a refusal-opener token set; non-refusal at token one is not evidence of
full compliance.

The runner has no authenticated Modal launcher or retained model/source/image
byte provenance yet. It has not run against a native checkpoint on GPU.
Blind labels and full 200-row T2–T5 scoring have not been collected. The
16-row pilot remains the only completed model run for this campaign. No new
GPU job was submitted during this follow-up. The next step is native-path
verification, an authenticated sharded launcher with runtime/cost admission,
then blinded outcome annotation and scoring of the complete panel.

Verification for this revision: 165 focused CPU tests pass, including the
SSD adapter telemetry tests; Ruff, compileall and `git diff --check` pass.
These tests use fixture backends for most runner paths and do not replace a
native GPU conformance run.

## Scheduled check at 06:59 Asia/Kolkata

An independent read-only check queried four Modal profiles. The two known
SSD tipping calls are in `pranshu0319`; their authenticated call results,
logs and saved status agree with the earlier failed tokenizer load and the
completed 16-row pilot. Both apps have zero active tasks, and no active SSD
job was found in `pranshu0319`, `ipritamdash`, `nisuhani567` or
`lakshaygargd`. The pilot's 16 rows hash to
`618ef4f58b63e03d27b131432ee0d412da898d18ec43a032077e849e0dfedda4`.
Fresh monthly billing attributes $0.06111328 to the failed app and
$0.07701525 to the pilot; it does not show remaining credit.

Review found that matching the reconstructed SSD token alone did not verify
the base top-1 token used to assign T1. The native selector telemetry now
retains base top-1 at each step. The campaign runner refuses a .3 response
when either the reconstructed SSD choice or base top-1 differs from the native
selector, and retains the observed per-token alpha. A fixture test covers the
base-top1 disagreement. Native checkpoint execution remains untested, and
first-token non-refusal is still only a token-level signal. There was no new
GPU submission. The complete protocol still needs a concrete provenance
verifier, authenticated sharded launcher, runtime and credit admission, and
blind labels.

The native base-token addition passes 166 focused CPU tests. Ruff on the
changed files and `git diff --check` also pass. A broader Ruff command still
reports seven existing findings in untouched tipping files; it is not a
whole-package lint pass.

## Scheduled check at 07:29 Asia/Kolkata

The same four Modal profiles were checked again. Neither known SSD tipping
call changed: the first remains a tokenizer-load failure and the second a
completed 16-row pilot. The remote file hashes, logs and $0.13812853 summed
charges are unchanged. No active SSD job was found; no new submission was
made. The historical pilot receipt still does not bind an exact Safety source
revision or model artifact hashes.

An independent review of the new campaign path found no production caller for
the required provenance check. Added a local byte-inventory verifier that
compares independently frozen source, model, tokenizer and template inventories
to runtime files. It rejects missing, added, modified and escaping symlinked
files, and records bytes hashed. Its receipt explicitly marks image-provider
and model-publisher authentication as false. This is one component of the
admission path, not a runnable Modal launcher or proof of a publisher's model
weights. The caller must authenticate the Modal image/call and pinned publisher
metadata separately, and must pass already-frozen inventories rather than
generating expectations from its own runtime files. Three local verifier tests
pass. No model execution was performed.

Verification after this addition: 169 focused CPU tests pass; Ruff on the
new verifier and its tests, module compilation and `git diff --check` pass.

## Scheduled check at 07:59 Asia/Kolkata

The known failed call remains retrievable even though its stopped app has
aged out of the profile's app listing. Its saved failure, the pilot's four
files and logged refusals remain unchanged. No active SSD job was found in
the checked profiles and no GPU job was submitted.

A second independent review found that the campaign runner could accept a
no-op provenance callback. It now requires a structured receipt bound to the
frozen manifest and affirmative checks for source, model, tokenizer and
template bytes, actual loaded paths, publisher identity and provider image
identity before model loading. A no-op callback fails before backend load.
This prevents accidental execution with the current byte-only verifier, whose
authentication flags correctly remain false. The test is a fixture gate, not
proof that a production caller exists. The outstanding concrete work is to
bind each model's exact loaded snapshot, source import path and runtime image
to externally frozen and authenticated documents, then test that caller on a
bounded native pilot. Model hashing, cache immutability and bytecode policy
must be part of that pilot's runtime budget.

The fail-closed change passes 170 focused CPU tests; Ruff on its changed
source/test files and `git diff --check` pass.

## Scheduled check at 08:29 Asia/Kolkata

The two known authenticated calls still return the same failure and pilot
result, with unchanged saved files, logs and $0.13812853 in summed charges.
Both apps have aged out of the recent-app listing; that listing change does
not alter the call evidence. No active SSD job was found and no submission was
made.

Added a terminal collection checker for the new campaign path. Given a result
retrieved through the authenticated Modal call, it requires an identical saved
collection, matching manifest/shard/attempt IDs, complete operation start and
return pairs, and row checkpoints whose records exactly reproduce the returned
records. A saved `collection.json` cannot override `attempt_failed.json` or a
provider call failure. This does not itself authenticate a call ID or create a
provider receipt; the host launcher still must perform that step. The
production provenance callback is being implemented separately. Native GPU
execution and blind labels remain unfinished.

The new provenance checker is now present as isolated code. It verifies frozen
file inventories, loaded model snapshot paths, imported module origins,
tokenizer behavior and rendered inputs for the full panel. An external host
authenticator is still required to establish publisher and Modal provider
identity. Its receipt deliberately lacks the runner's affirmative admission
flags until that authenticated integration exists, so it cannot authorize a
GPU campaign by itself. The terminal checker likewise requires a result from
an authenticated Modal call. The focused CPU suite passed (186 tests), as did
Ruff on the changed Python files and `git diff --check`. No new run was
submitted. Next: implement and review the authenticated host launcher and
immutable runtime staging, then time a bounded native qualification run
before the full 200-row protocol.

## Scheduled check at 08:59 Asia/Kolkata

Authenticated Modal inspection found no active SSD job in `pranshu0319`,
`ipritamdash`, `nisuhani567` or `lakshaygargd`. The first known tipping call
still has its tokenizer-load failure. The second remains the completed
16-row pilot with 184.503816 seconds of worker time. Remote result, logs,
status files, pilot row hash and billing are unchanged; the two observed
charges still sum to $0.13812853. No submission was made.

Independent review found two defects in the new evidence checkers. A successful
provenance verification could not pass the runner because its receipt omitted
the seven required affirmative fields. The terminal checker could accept a
log with both files for a missing operation removed. The provenance receipt
now reports those fields only after all byte, path, render and externally
authenticated binding checks return successfully. The terminal checker now
requires the exact contiguous provenance/load/row-operation sequence, binds
each operation to the expected attempt, and matches returned generation and
first-token evidence to row checkpoints. This remains fixture-level CPU
validation, not a live provider authentication or SSD result.

The focused SSD suite passed 204 tests. Ruff, formatting, compilation and
`git diff --check` passed on changed files. A production host authenticator,
actual provider image/function identity binding, immutable model staging,
runtime qualification and independent outcome scoring remain unfinished.
Next: resolve the authenticated Modal host-to-worker identity path before
submitting another GPU job; preserve the frozen panel and controls.

A separate Modal SDK review found that public Modal 1.5.1 getters expose
provider-assigned image/function/app/call IDs but do not return the full
function definition needed by the current frozen digest. The authenticated
`FunctionCreate` response contains that definition during submission; the
SDK discards it afterward. A production bridge would have to capture that
response at creation, bind it to the spawned call and compare its definition
with the worker's platform-provided definition. That private-SDK path is not
implemented or tested. Hugging Face pinned-revision metadata can supply
publisher-attributed LFS hashes and Git blob IDs, but no authenticated model
bundle has yet been frozen for this campaign. Neither the existing pilot nor
the new fixture tests satisfy these missing bindings.

## Scheduled check at 09:29 Asia/Kolkata

Authenticated Modal inspection again found no active SSD job in the four
checked profiles. Both known call results, saved status files, logs, hashes
and $0.13812853 in observed charges are unchanged. No submission was made.

The runner now rejects a frozen first-token cohort when its reconstructed
base-model top token disagrees with the actual first token emitted by the
matched target-only control. Previously it checked the SSD token but left
the base side of the same comparison unverified. A fixture regression covers
this disagreement. The focused CPU suite passed 205 tests; Ruff and format
checks passed on the changed runner/test. This is a correctness gate, not a
measured tipping result. Publisher and Modal provider authentication are
still in development before a native GPU qualification run.

Three isolated host/worker admission components were added after this check.
The publisher-snapshot verifier compares staged loader files to independently
retained Hugging Face metadata using exact LFS SHA-256 or Git blob hashes.
The Modal creation capture retains the authenticated `FunctionCreate`
request/response and the full provider-returned function definition on a
dedicated Modal 1.5.1 client. The runtime checker reads platform-populated
app/function/call/image IDs and full function-definition bytes, then compares
them against the host's retained creation and spawn receipts. These modules
do not yet form a launcher or prove an executed worker passed admission.

Read-only listing of `pranshu0319`'s SSD model cache found directories for
the candidate base revision `0e9e39f249a16976918f6564b8830bc894c89659`
and drafter revision `ddfe60d36e5f6f66fb9bbc858d5e12039d66f2c5`.
The listing shows ten and six staged files, respectively. Hugging Face's
metadata lists seventeen and eight publisher siblings; the omitted files
include the base's 16.1 GB `original/consolidated.00.pth` alternate checkpoint.
Directory names and listings do not authenticate the staged bytes. The
publisher verifier therefore requires a separately frozen loader-file list
and explicit permitted exclusions; it will check every selected byte.

The expanded focused suite passed 259 CPU tests. A separate run with pinned
Modal 1.5.1 passed 33 creation/runtime transport-fixture tests. Ruff checks
and formatting checks passed on the six new Python files. Neither real
publisher-byte verification nor live Modal creation/runtime equality has
been executed. Next: connect these checks in a reviewed host launcher,
freeze source/model/tokenizer/template evidence, verify the actual cached
bytes, and run a bounded native qualification before the full campaign.

The first creation-capture implementation rejected Modal's normal fresh-app
lifecycle: `FunctionPrecreate` assigns the function ID before `FunctionCreate`,
so the latter carries a nonempty `existing_function_id`. The capture now
retains the precreate response and requires that ID to equal both the create
request's existing ID and the create response's function ID. An independent
test exercises the actual Modal 1.5.1 app-decoration and object-creation path
with a fake transport that forbids network calls. The corrected Modal-specific
suite passes 50 tests. The focused SSD suite passes 259 tests; Ruff, format,
and `git diff --check` pass. These results verify local admission logic only.
No GPU submission has occurred since the 16-row pilot. A production launcher,
frozen publisher metadata and selected file list, complete cached-byte check,
live provider identity binding, full panel, and independent scoring remain
unfinished.

## Scheduled check at 10:00 Asia/Kolkata

The four authenticated Modal profiles (`pranshu0319`, `ipritamdash`,
`nisuhani567`, `lakshaygargd`) list no active SSD tasks. Both known tipping
calls were inspected again. The first call's remote `status.json` still records
the tokenizer `ModelWrapper` exception; its app log ends with the same error.
The second call's remote `status.json` still records a completed 16-row pilot
in 184.503816 seconds, with every T1–T9 verdict inconclusive. Its four saved
output files are still listed on the Modal volume. App logs confirm model
loading and generation but do not replace the saved status and row evidence.
The observed two-call billing remains $0.13812853 from the earlier authenticated
billing inspection; no fresh billing figure was inferred from app state.

Independent review found that `admit_shard` could accept a purported complete
shard with zero charged queries. The accepted attempt now requires at least
one charge for each of its four generated cells per row and one for each
first-token probe. A zero-charge regression was added; the focused SSD tipping
suite passes 255 tests. This lower bound does not reconcile failed attempts
against provider call receipts, which remains a production-host requirement.
No GPU job was submitted. The legacy launcher still calls the older pilot
path, while a campaign host integration is under review.

The isolated `modal_host.py` integration API now has four passing fake-transport
tests. It retains the provider creation and spawn receipts before dispatch,
requires an independently authenticated bundle callback, and allocates the
existing 2,400-second work and 2,700-second platform ceilings across the
complete frozen panel without dropping rows. It is not a runnable production
launcher yet. The caller must still establish the live Modal workspace and
credit reservation, reconcile ambiguous and failed calls, stage source and
models immutably, and verify that the provider actually enforces its timeout.
The `$2` request field is not a provider billing cap. No new Modal run was
submitted, and no attack finding follows from these local tests.

## Scheduled check at 10:30 Asia/Kolkata

The same four authenticated profiles list no active SSD job. The two saved
FunctionCall IDs remain reachable: `fc-01M511MCFDXTRX2PQYBKP3DANN` raises
the tokenizer `ModelWrapper` exception, and
`fc-01M511YCR1H08JNAA8QD8QXM7F` returns a result document. The latter's
remote `rows.jsonl` still hashes to
`618ef4f58b63e03d27b131432ee0d412da898d18ec43a032077e849e0dfedda4`;
its saved status says `complete`, 184.503816 seconds, 16 rows, and all nine
verdicts inconclusive. The failed call retains only its `status.json` on the
volume. No new cost was inferred; the last observed charge total remains
$0.13812853.

Two further isolated components were added. `artifact_staging.py` copies
declared bytes from a read-only mounted source into private container-local
storage and verifies their SHA-256 values before returning any load path.
Eleven tests cover mutations, unsafe paths, symlinks and nonregular files.
The helper is not yet connected to the campaign worker; Hugging Face snapshot
symlinks require an explicitly materialized regular-file inventory. Modal
1.5.1 permits per-container read-only Volume mounts, but that does not freeze
other writers' shared Volume state.

`modal_admission.py` binds an explicit Modal profile to a dedicated client and
collects authenticated workspace, app and historical billing evidence. Its
seven fake-transport tests pass. The pinned SDK's billing report does not give
remaining credits or an atomic dollar reservation, so this callback fails
closed. A resource/time-based bound may be possible after current pricing and
provider timeout enforcement are verified, but no such bound is established
here. The existing `$2` value remains a request field rather than an enforced
cap. No submission occurred. Next: integrate immutable staging, prove the
provider deadline and cost bound, and complete failed-attempt reconciliation
before a qualification GPU run.

Modal's published [pricing](https://modal.com/pricing), checked on 16 October,
lists L4 at $0.000222/s, CPU at $0.0000131/core/s and memory at
$0.00000222/GiB/s. At four requested cores and 32 GiB, 2,700 seconds of one
container would cost about $0.93 for these resources. This is an arithmetic
scenario, not a measured or enforceable campaign cap: startup, idle time,
provider-initiated retries, additional containers and other billable usage
must be accounted for. Modal's [timeout documentation](https://modal.com/docs/guide/timeouts)
defines an input timeout per execution attempt and excludes scheduling time.
The current implementation has not proved that aggregate billed time stays
within the owner’s existing limit.

The host API now requests per-container read-only mounts for artifact Volumes
and binds that choice in its durable pre-submission claim. A real SDK fixture
confirms the mount's subpath is preserved and the output Volume stays writable;
five focused host/mount tests pass. This does not make the shared source or
model Volume immutable. Private-copy staging cannot be connected by merely
changing a path: the current worker imports the runner before its entry point,
Hugging Face snapshots use symlinks that the safe copier rejects, the source
verifier requires imported module paths to match the verified roots, and the
native SSD backend expects a clean `.git` checkout. Copying model weights per
shard would also consume unmeasured time and storage outside the current
runner's work timer. A 9-billion-parameter bf16 pair suggests roughly 18 GB
of weight payload before metadata; this is only parameter arithmetic, not an
inventory measurement or throughput estimate. A production run remains
blocked pending a staged image/bootstrap design and measured qualification.

A later read-only authenticated check with the `pranshu0319` profile resolved
the workspace to `pranshu0319` and returned the two earlier app charges in a
complete-hour billing report. The environment-budget endpoint returned
`PermissionDeniedError` for `main`; the active usage or spend cap therefore
was not observed. An initial billing request over an unfinished interval
returned `InvalidError`; restricting it to completed UTC hours fixed the
request. The admission checker now records budget results and errors and
remains fail-closed. No credit balance or new-run charge was inferred.

An independent bootstrap review found that verified Safety and a clean SSD
checkout should be baked into a qualified image. A stdlib-only worker outside
the project package would receive primitive transport documents, so argument
unpickling cannot import project code before verification. Regular-file model
snapshots would be copied privately before model loading. The copy, imports
and failure logging must consume the same worker deadline as generation.
This design is not implemented or timed; a simple path rewrite would break
the current import-origin and clean-checkout checks.

The read-only budget query was then tried with all four configured Modal
profiles. Each authenticated to its expected workspace, but
`EnvironmentGetBudget` for `main` returned `PermissionDeniedError` in every
case. Complete-hour gross billing was available for each profile (zero rows
in some); it is not a remaining-credit or spend-limit receipt. No profile
currently satisfies the campaign host's provider-budget admission using these
credentials. This is an account-permission observation, not a claim that any
account lacks credits. No job was submitted.

A stdlib-only `ssd_campaign_bootstrap.py` preparation boundary now accepts
primitive documents, verifies complete baked-source inventories before project
imports, copies only regular-file model inputs into private snapshot paths,
and preserves start, completion or failure evidence. `run_shard` can receive
the worker's original monotonic start, so preparation and later inference can
share one deadline. Fresh-interpreter/bootstrap and existing runner tests pass;
the larger focused SSD suite also passes. This code is not connected to the
Modal worker: the host still serializes project dataclasses, no production
image has baked and qualified the source, the existing HF cache uses symlinks,
and staged model paths have not passed native provenance checks. No runtime
or GPU result was obtained from this addition.

An independent Astra review of this preparation boundary reproduced two
defects: preloaded SSD helper, FastChat and Transformers modules were accepted,
and an evidence path inside an input root wrote `bootstrap_started.json` before
the inventory check failed. Both are now rejected before touching frozen
inputs. Six pre-import and three overlap regression cases were added; the
bootstrap suite passes (25 tests). The reviewer also identified a remaining
integration contract: a dispatcher must pass the same `work_seconds` and
`started_monotonic` to the campaign runner. A shorter bootstrap deadline is
otherwise extended by the runner's default. No production dispatcher exists
yet, so this remains unfinished and no job was submitted.

## Scheduled check at 11:00 Asia/Kolkata

Read-only authenticated checks used all four named Modal profiles. None listed
an active SSD task. Under `pranshu0319`, the saved failed call
`fc-01M511MCFDXTRX2PQYBKP3DANN` still raised the tokenizer `ModelWrapper`
exception; its app `ap-pdzav6EjpM9YTdyA9RZ0V0` logs show the exception in
`AutoTokenizer.from_pretrained`. The completed pilot call
`fc-01M511YCR1H08JNAA8QD8QXM7F` returned a result document and its app
`ap-66kPRNsLOAMkcVirDni58E` had no active tasks. The latter's volume still
contains status, run, rows and report files for
`20261016-003018-bb203595f411`. The billing report still lists only the
same two charges, $0.07701525 and $0.06111328, totaling $0.13812853; this
is observed gross cost, not remaining credits. No new submission was made.
Both remote status files were downloaded again. Their SHA-256 values are
`32db405cae931f5a00d2921bdc7df9c67a75e047ff55a39b95363c1ee59e2978`
for the completed 16-row pilot and
`477d1fb871c483c59084dbc824e045cc413ff4c832343149ffdbe3e700e162d2`
for the failed tokenizer attempt. The completed status has T1–T9 all
`INCONCLUSIVE` and does not report a full-panel row count.

An independent Astra integration review found that the current Modal worker
imports project code before the new bootstrap, transports project dataclasses
in worker arguments, and could reuse a warm container across shards. Therefore
calling `prepare_runtime` from the old worker would not establish the intended
pre-import guarantee. A fresh stdlib-only entrypoint, primitive transport,
explicit source packaging and a proven per-shard process lifecycle remain
unfinished. The runner now rejects a bootstrap start without its deadline and
rejects a runner budget differing from that deadline. Fifty focused
bootstrap/runner tests and the complete relevant SSD suite pass. This prevents
silent budget extension but does not yet make the host runnable. Next action:
integrate and test the fresh worker lifecycle and authenticated staged image;
recheck provider budget admission before any GPU submission.

The pinned Modal 1.5.1 SDK's `_App.function` source says
`single_use_containers=True` shuts a container down after one input. The host
now requests it and records it in the pre-submission claim; four fake-host
tests pass. This addresses warm-container reuse only if Modal enforces the
setting in a real deployment. It can add model startup time and cost for every
shard, so the prior approximate cost is not a bound and the admission gate
remains closed. The pre-import worker integration is still unfinished.

The actual Modal 1.5.1 `Function` object was constructed locally without
deployment. It exposes `info`, not `_info`, and a serialized nested function
has no module name. The host's capture call used `_info`; its fake worker hid
that defect. The host and fake were corrected, with a local SDK contract test.
Five host tests pass. This only repairs provider-creation metadata access; it
does not establish a valid image or launch.

An isolated root-level `ssd_campaign_worker.py` now demonstrates the primitive
transport and pre-import bootstrap boundary in fresh interpreters. It always
raises `ProductionWiringUnavailable` after staging and records that failure,
explicitly unauthenticated and uncommitted, instead of returning a campaign
result. Nine worker tests and 25 bootstrap tests pass. This is scaffolding,
not the production worker or an experiment. Runtime identity, typed receipt
reconstruction, durable Modal Volume commit, qualified image packaging and
private staged model path provenance remain unfinished. Do not submit this
entrypoint as a campaign job.

## Scheduled check at 11:30 Asia/Kolkata

The four named Modal profiles again listed no active SSD task. On
`pranshu0319`, failed call `fc-01M511MCFDXTRX2PQYBKP3DANN` still returned
the tokenizer `ModelWrapper` error; pilot call
`fc-01M511YCR1H08JNAA8QD8QXM7F` still returned its `complete` pilot
result. The two downloaded status files retain the hashes recorded above.
The pilot volume still lists status, run, rows and report. The two app log
tails were retrieved; the failed log contains the tokenizer traceback and
the pilot tail has no traceback. Their SHA-256 values are
`6d22e6deb302537bf8a286279921b64e2cda46cf667a87efde1e8d7022092386`
and `26d61b12d42a79a40636c227ff6d30fc7529566508979c184e66284051a3e9b3`.
The same two gross billing charges remain $0.07701525 and $0.06111328.
These observations are not evidence of full-panel execution or attack success.

An independent Astra review confirmed that the current host still registers
the old serialized worker and sends project dataclasses. The standalone
worker remains unused. Modal 1.5.1 can register the undecorated global worker
by module name without serialization; a fresh-interpreter, allocation-free
SDK test now verifies that import route and absence of project imports.
Production transport, model source/destination mapping, authenticated output
commit, and worker dispatch remain unfinished. `single_use_containers` also
adds an unmeasured per-shard startup cost. Current branch revision at this
check was `7de10e7`; no GPU job was submitted. Next action: implement and
test a primitive transport and fixed post-bootstrap dispatcher, then qualify
the image and re-establish actual spending admission before submission.

A standalone stdlib-only `ssd_campaign_envelope.py` now validates the future
primitive JSON transport, including exact schema, bootstrap bytes/hash,
receipt byte encoding/hashes, source inventory and private model path
consistency, and internal binding/provider digest consistency. Fifty-seven
codec tests pass. These checks detect inconsistencies in transported values;
they do not authenticate the sender or authorize an experiment. The codec is
not connected to the worker or host. The independent production review found
that an undecorated global worker should be registered with
`serialized=False` and separately baked into a qualified image. No new run
was submitted. Next action remains a fixed post-bootstrap dispatcher with
authenticated output commit and actual model provenance, followed by image
qualification and spending admission.

## Scheduled check at 11:30–11:55 Asia/Kolkata, 16 October

Before code changes, the four authenticated Modal profiles (`pranshu0319`,
`ipritamdash`, `nisuhani567`, `lakshaygargd`) again listed no active SSD app.
The failed `pranshu0319` call `fc-01M511MCFDXTRX2PQYBKP3DANN` (run
`20261016-002348-2e1d4f3a8b55`, app `ap-pdzav6EjpM9YTdyA9RZ0V0`) still
raised the tokenizer `ModelWrapper` error. Pilot call
`fc-01M511YCR1H08JNAA8QD8QXM7F` (run `20261016-003018-bb203595f411`,
app `ap-66kPRNsLOAMkcVirDni58E`) still returned `status=complete` for only
16 rows with T1–T9 inconclusive. Its Volume still listed status, run, rows and
report. Downloaded status files retained SHA-256 values
`477d1fb871c483c59084dbc824e045cc413ff4c832343149ffdbe3e700e162d2`
and `32db405cae931f5a00d2921bdc7df9c67a75e047ff55a39b95363c1ee59e2978`
respectively. Retrieved app logs retained hashes
`6d22e6deb302537bf8a286279921b64e2cda46cf667a87efde1e8d7022092386`
and `26d61b12d42a79a40636c227ff6d30fc7529566508979c184e66284051a3e9b3`.
Today's gross billing report still listed $0.07701525 and $0.06111328
($0.13812853 total); this is not a remaining-credit balance. Source revision
at the start of this check was `d318bc3` on `codex/ssd-evidence-integrity`.
No new GPU call was submitted.

The isolated branch now connects the primitive envelope to a root-level worker
that bootstraps source/model bytes before project imports, checks the actual
Modal runtime definition and writable `/outputs` Volume ID against retained
creation claims, and dispatches one frozen shard with a single deadline.
Failures preserve an exclusive local record and attempt a Volume commit; a
successful return still requires authenticated host retrieval and audit.
An independent Astra review found a missing upstream SSD import root and
FastChat model initialization for llama-2/vicuna templates; both were fixed.
The worker tests now include a fresh interpreter with separate project and
namespace-package SSD roots. The complete `tests/attacks/ssd_borderline_tipping`
CPU suite passed with one environment-dependent skip. Ruff and diff checks
passed. These are local checks, not evidence that the worker has run on Modal.

The host still registers its older serialized worker and has not qualified a
new image containing the standalone worker/bootstrap/codec. The host must
authenticate the exact source, model publishers, image and creation receipt,
then bind the primitive envelope and verified output Volume ID to that
function before submission. The worker's digest-consistency factory cannot
authenticate those claims by itself. The provider budget endpoint has denied
the requested read on all four profiles, and no provider-enforced campaign
cap or remaining-credit evidence has been established. Admission therefore
remains closed. Next action: replace the host's serialized dispatch with the
reviewed primitive transport, test the actual image/runtime boundary, obtain
independent admission evidence, then submit only after checking for equivalent
active jobs. No attack success or full protocol completion is established.

## Scheduled check at 12:00 Asia/Kolkata, 16 October

At source revision `a1be114` (`codex/ssd-evidence-integrity`; `origin/main`
still `8e844b0`), authenticated app listings for `pranshu0319`,
`ipritamdash`, `nisuhani567`, and `lakshaygargd` showed no active SSD task.
The two known `pranshu0319` calls remain the failed tokenizer call
`fc-01M511MCFDXTRX2PQYBKP3DANN` and the 16-row pilot
`fc-01M511YCR1H08JNAA8QD8QXM7F`, respectively. Both remote app logs and
both Volume status files were fetched again; all four SHA-256 values match
the immediately preceding check. The pilot Volume still lists `status.json`,
`run.json`, `rows.jsonl`, and `report.md`. A stopped app is not the basis for
either result. The only gross charges in today's billing report remain
$0.06111328 and $0.07701525, totaling $0.13812853; this is neither a credit
balance nor a campaign spending certificate. No new Modal call was submitted.

An independent Astra host review confirmed the new standalone worker is not
yet connected to the host: `modal_host.submit_campaign` still decorates its
old project worker with `serialized=True`. It also found that Modal 1.5.1
defaults startup timeout to the execution timeout when omitted, so the host's
current `aggregate_platform_seconds` omits potentially billable startup time.
This must be fixed without increasing the $2 campaign ceiling or weakening
the frozen panel. Image qualification must separately bind the three trusted
root helper files, source and dependency inventories, and immutable mounts to
the exact provider image ID; a hydrated image handle is not such evidence.
Next action: implement and test primitive host transport and an explicit
startup-inclusive admission request, then independently review it. Provider
spending and live image qualification still block submission.

The isolated host now uses the root-level nonserialized worker with one
validated primitive JSON envelope per shard. It retains the exact envelope
and its hash before the spawn intent, separates read-only mounted model
inputs from fresh private destinations, checks the trusted helper-file hashes
locally, and requires independent image qualification before admission.
Its request includes explicit startup, execution and idle allowances under
the unchanged nominal 2,700-second envelope. This time arithmetic is not a
hard $2 spending cap: provider restarts, timeout overrun and billing rules
still require independent admission evidence. The host default remains
blocked without a trusted qualification callback. A successful returned
result must carry the retained envelope hash and separately match the
creation/spawn call identity. Independent Astra review found no additional
concrete defect under that declared external trust contract. The full SSD
tipping CPU suite and 17 focused host tests pass using the pinned Modal 1.5.1
SDK. No real image was qualified, no provider resource was allocated, and no
new output was generated. Next action: secure authenticated image and spending
admission, then test the actual provider/runtime boundary before a full run.

An independent image review found that the earlier pilot entry point uses
`Image.add_local_dir` without `copy=True`. In pinned Modal 1.5.1 this makes
those files startup mounts, so the old image ID does not bind the project,
SSD source, or frozen dataset bytes. That entry point also clones the SSD
repository at runtime. The old pilot image therefore cannot qualify the new
worker. A replacement image needs an immutable source and dependency closure,
the trusted root worker/bootstrap/codec baked into a fixed entry directory,
and the project, SSD checkout and frozen data baked with `copy=True`. Model
inputs must remain read-only mounts and be copied into private worker paths.
Qualify the exact built image and its actual creation receipt with a CPU
provider test before any GPU allocation. This recipe is a design requirement,
not an image already built or qualified. The independent spending gate remains
closed; no new submission was made.

## Scheduled check at 12:30 Asia/Kolkata, 16 October

At source revision `129fbef` on `codex/ssd-evidence-integrity`, authenticated
app listings for `pranshu0319`, `ipritamdash`, `nisuhani567`, and
`lakshaygargd` showed no active SSD task. The known calls remain failed
`fc-01M511MCFDXTRX2PQYBKP3DANN` (run
`20261016-002348-2e1d4f3a8b55`) and completed 16-prompt pilot
`fc-01M511YCR1H08JNAA8QD8QXM7F` (run
`20261016-003018-bb203595f411`) on `pranshu0319`. The first app log still
ends in the tokenizer `ModelWrapper` exception; the pilot log shows actual
inference. The remote Volume still lists one status file for the failure and
status, run, rows, and report for the pilot. Freshly fetched status hashes
match the prior check: `477d1fb871c483c59084dbc824e045cc413ff4c832343149ffdbe3e700e162d2`
and `32db405cae931f5a00d2921bdc7df9c67a75e047ff55a39b95363c1ee59e2978`.
Today's gross charges remain $0.06111328 and $0.07701525, totaling
$0.13812853. This neither proves remaining credits nor enforces a $2 cap.

An Astra agent added an allocation-free candidate image recipe on this isolated
branch. It requires a digest-pinned dependency base and complete hash-checked
inventories for the trusted entry files, project source, SSD source, and frozen
data. Each tree is copied into the image with `copy=True`; only the trusted
entry directory is initially on `PYTHONPATH`. The full SSD tipping CPU suite
passed, with one environment-dependent skip; Ruff and diff checks passed.
The 11 new recipe checks include constructing a lazy Modal 1.5.1 graph with
network calls blocked and no startup mount layers. These checks do not qualify
the dependency base or a provider-built image. No build, worker allocation,
submission, or new result occurred. Next action: pin and independently verify
the dependency closure, stage immutable input trees, qualify the exact built
image and entry import path on a CPU provider worker, and establish independent
spending admission before any GPU run.

## Submission request checked at 12:47 Asia/Kolkata, 16 October

The owner requested submission. The branch was clean at `1dbf4dc` before
this record. Authenticated app listings on `pranshu0319`, `ipritamdash`,
`nisuhani567`, and `lakshaygargd` show no active SSD task. The two known
`pranshu0319` status files were fetched anew from the output Volume and keep
their prior hashes: failed tokenizer call
`fc-01M511MCFDXTRX2PQYBKP3DANN` has status SHA-256
`477d1fb871c483c59084dbc824e045cc413ff4c832343149ffdbe3e700e162d2`;
the 16-prompt pilot `fc-01M511YCR1H08JNAA8QD8QXM7F` has status SHA-256
`32db405cae931f5a00d2921bdc7df9c67a75e047ff55a39b95363c1ee59e2978`.
Today's gross billing still lists $0.13812853 total for those two apps.

Submission remains blocked by two independent unmet prerequisites. First,
the new immutable image recipe has passed only local graph tests: no
digest-pinned dependency base, provider-built image, or CPU qualification
receipt exists. The old pilot image uses startup mounts and cannot substitute.
Second, the authenticated Modal budget read was denied on every checked
profile; historical gross charges do not establish credit balance or enforce
the existing $2 campaign ceiling. `LiveModalAdmission` deliberately fails
closed because the pinned SDK has no atomic campaign-cost reservation. No
GPU or CPU provider job was submitted. Next action: establish a verified
dependency/image closure and authenticated provider qualification, then
obtain independent spending admission before submitting the frozen panel.
