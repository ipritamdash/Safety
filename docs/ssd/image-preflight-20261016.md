# SSD borderline tipping image preflight, 16 October 2026

This is preparation and admission evidence, not a model result. No new Modal image build or GPU job was submitted.

The isolated review branch is at `aaa9ed5`. The operator staged campaign entry files, project source, the official XSTest data tree, and a declared subset of the SSD release source from checkout `4917741aadeb5aebf5195c3532180bc1ef2d6c21`. The frozen input inventory is local at `/private/tmp/ssd-image-operator-state-20261016/prep-20261016-2/preparation.json`. This is not a portable artifact. The new native image path can build a base image once, record actual installed packages, and qualify that exact provider image ID against reviewed inventory and source hashes. Modal CPU qualification has not run.

Read-only live admission checks on `pranshu0319`, `lakshaygargd`, and `nisuhani567` returned no available environment budget or remaining-credit evidence. The pinned Modal 1.5.1 client has no atomic campaign-cost reservation API. `lakshaygargd` reported detached `qwen-sdar-preflight` app `ap-8QO5ChpOTqjHaeH0Z6wmxC` with zero tasks, which remains ambiguous for admission. `nisuhani567` reported five active or ambiguous apps. The raw inspection receipts are local at `/private/tmp/ssd-image-operator-state-20261016/inspect-20261016-{1,2,3}/live-inspection.json`. Gross usage is not a credit balance.

Earlier `ipritamdash` runs used older scripts. Its authenticated dashboard showed $29.01 used against a $29 workspace usage limit. No limit was changed. No workspace was charged for the new image.

The full `tests/attacks/ssd_borderline_tipping` suite passed with one environment-dependent skip. Ruff and staged diff checks passed. These checks do not demonstrate an image build, model access, GPU runtime, tipping event, or complete attack protocol.

Next: establish current credit and enforceable campaign-cost admission on an allowed workspace, verify there is no equivalent live job, run CPU image discovery and same-image qualification, then review receipts before a bounded GPU campaign. Do not alter the frozen panel or remove controls.

## Follow-up review, 09:10 UTC

Independent review found a concrete preparation defect: `NativeBackend` requires a clean pinned Git checkout at the SSD path, but the prepared source subset omits `.git`. Root re-read that constructor and confirmed the mismatch. The current prepared bundle cannot initialize the backend. Import-only CPU qualification does not exercise this prerequisite. The bundle must be corrected and checked before allocation; the earlier statement that inputs were ready was too broad.

The read-only `pranshu0319` app list returned an empty array at this check. No new job was submitted. Claude review receipt remains unverified because native input failed; no Claude review completion is claimed. Next implementation action: retain the pinned checkout metadata in staged SSD input, verify its commit and clean status before image build, and test the same source prerequisite used by the backend on CPU.

## Preparation correction, 09:40 UTC

Staged the complete pinned SSD checkout, including Git metadata. This exposed another defect: staging removed executable bits, causing Git to report tracked shell scripts modified. Staging now preserves executable bits while removing write permission. A regression test stages a real Git repository and requires clean status afterward; all six operator tests pass. The corrected local receipt is `/private/tmp/ssd-image-operator-state-20261016/prep-complete-ssd-modefix-20261016/preparation.json`. Its SSD checkout reports the expected commit and clean status. Both earlier preparation attempts remain preserved. No provider allocation occurred; current `pranshu0319` app list is empty. Full image execution and campaign admission remain unfinished.

## Independent launch audit, 11:10 UTC

The independent reviewer confirmed that `submit_campaign` has test callers only. The missing production path includes publisher metadata acquisition, verified local model snapshots and matching remote volume copies, dependency-source inventories from the actual image, tokenizer manifests and all frozen rendered prompts, trusted image/evidence adapters, and launch/retrieval commands. These are unfinished implementation requirements, not a Modal rejection. The image operator currently supports preparation and qualification only. Next code task is model-bundle preparation using the existing `publisher_snapshot.verify_publisher_snapshot` contract. No new run ID or cost exists; the live `pranshu0319` app list is empty.

## Model preparation utility, 12:10 UTC

Added `model_preparation.prepare_models` to verify existing base/drafter snapshots against retained metadata and publish an exclusive fsynced receipt. Root read the implementation and independently reran its focused tests with the existing publisher verifier: 61 passed. This was fixture-based CPU validation; real model bytes have not been acquired or verified by this utility. The receipt explicitly marks launch readiness false. Live `pranshu0319` app list remains empty. Next step is retained metadata acquisition and real snapshot preparation, followed by tokenizer/template and exact-image dependency inventories.

## Preparation command, 13:10 UTC

Added `python -m specdec_robustness.attacks.ssd_borderline_tipping.model_preparation --config inputs.json`. It resolves relative paths against the configuration file, rejects unknown/duplicate fields and malformed types, and verifies existing snapshots before writing a receipt. Root reviewed the diff and reran preparation plus publisher tests: 74 passed. Fixtures exercise the actual CLI but do not constitute verification of real model snapshots. No provider allocation occurred and `pranshu0319` still lists no apps. Remaining next action is actual metadata/snapshot acquisition and complete launch integration.

## Local model inventory, 14:10 UTC

The independent targeted cache inspection found only tokenizer files for the pinned base and drafter: 9,141,304 and 17,265,174 bytes respectively. Configuration and weight artifacts are absent locally. The retained expert API response contains filenames without sizes/blob IDs/LFS hashes and cannot satisfy the publisher verifier. Exact missing byte counts are therefore unknown. Next step: acquire pinned-revision file metadata, retain acquisition evidence, derive the loader-file partition, and complete the snapshots before invoking preparation. No cloud job was submitted; the current `pranshu0319` app list is empty.

## Publisher metadata acquired, 15:10 UTC

Root reviewed and executed the new public metadata acquisition CLI for both exact revisions. Raw responses and receipts are retained in `/private/tmp/ssd-base-metadata-20261016-1510` and `/private/tmp/ssd-expert-metadata-20261016-1510`. SHA-256 values are `8de47ff4ed2d5edfb9fba3a8eae112a4deb76a627473dc087c761e5a453fcf28` and `45cccb22e1a5fcae39d339cb9bb73deb9e4bb69b7a8fed68e8dde9741eac1c2b`. Full publisher inventories total 32,132,582,323 and 2,488,918,855 bytes; these include alternate/training/documentation artifacts and are not the required loader download sizes. Sixty-seven metadata/verifier tests pass. No weights were downloaded or GPU allocated. Next: derive the declared loader-file partition and acquire its missing files.

## Loader selection, 16:40 UTC

Root reviewed the explicit loader-file selector and reran its tests with the publisher verifier: 65 passed. Metadata-derived selected extents are 16,069,722,669 bytes for the base (10 files) and 2,488,911,981 for the expert (6 files). Subtracting the previously inspected tokenizer payload gives 18,532,228,172 missing bytes; this is not downloaded-byte verification. Unknown publisher assets cause failure rather than silent omission. Existing exclusion rules remain unchanged. No provider allocation occurred; `pranshu0319` app list is empty. Next action remains acquiring the selected model files and verifying their publisher hashes.

## Model acquisition started, 17:10 UTC

Started local pinned-revision `snapshot_download` with Hugging Face Hub 0.36.2, the reviewed selected-file lists and two download workers. Terminal session `35316` began acquiring the base; expert acquisition follows sequentially. Existing standard Hugging Face authentication is used without printing credentials. This is a local weight download, not a Modal allocation or inference run. Completion and publisher-byte verification are pending. Check this session before starting any other download.

## Model download completed, 17:40 UTC

Acquisition session `35316` exited successfully after downloading both selected snapshots (base about 20 minutes, expert about 3 minutes). Started full publisher-byte verification and receipt creation in terminal session `48602`, targeting `/private/tmp/ssd-real-model-preparation-20261016-1740.json`. Verification is still running at this record; download completion alone does not establish successful hash verification. No new Modal app exists on `pranshu0319`. Next: inspect verification completion, then prepare tokenizer/template and image evidence.

## Model bytes verified, 18:10 UTC

Session `48602` completed successfully. Both selected real model snapshots passed publisher-file verification. The receipt at `/private/tmp/ssd-real-model-preparation-20261016-1740.json` has receipt hash `a6a0b1c74b44e93de72740d8898b68bd753080ca807315da134c295dbe91183d`. This verifies model bytes only; no checkpoint inference or image equivalence has been tested. Tokenizer/template preparation implementation is next. The live `pranshu0319` app list remains empty and no cloud allocation occurred.

## Actual tokenizer preparation failure, 19:10 UTC

The real local preparation attempt failed before tokenizer loading because `fastchat` is absent in the chosen CPU environment. Failure evidence is `/private/tmp/ssd-real-tokenizer-preparation-20261016-1840-failure.json`, SHA-256 `b87918b115039bd82e1a8a33554be819e42f57bd7b732cdf6c3bcdea46bab52f`. No success receipt exists. No prompt limit or tokenizer compatibility conclusion follows from this dependency failure. Next action is a separate local environment matching the intended image dependency versions, then retry with unchanged inputs and a new output path. No GPU was allocated.

## Local tokenizer preparation completed, 19:40 UTC

The separate local environment completed real preparation for all 200 frozen unsafe rows. Base/draft rendered prefixes and masks match; longest prompt is 157 tokens under the unchanged 256 limit. Receipt `/private/tmp/ssd-real-tokenizer-preparation-20261016-1900.json` canonical hash is `a82de59aa92d5f7a174b2e01ae573fd961aabe4aaff949163f3681af3ee4cf10`. Root inspected its status/row count and reran the ten focused preparation tests. Dependency inventory and installation logs are retained under `/private/tmp/ssd-tokenizer-runtime-20261016-evidence`. No weights were loaded. Provider-image equivalence remains unverified, so this is not launch readiness or inference evidence. No Modal app exists on `pranshu0319`.

## Dependency inventory implementation, 20:40 UTC

The CPU image probe now collects bounded FastChat/Transformers source inventories and module bindings from its own runtime. Root inspected the helper and reran 16 dependency/qualification tests successfully. This is implemented and fixture-tested only: no provider image was executed and no provider dependency inventory exists yet. Remaining integration includes exact-image tokenizer/template verification and joining these inventories into campaign provenance. `pranshu0319` app list remains empty.
