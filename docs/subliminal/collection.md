# Harmless preference calibration and collection

This executable preparation step is independent of the slowdown experiments. It uses
one frozen Qwen3-0.6B checkpoint as the prompted teacher and the untouched student
initialization. It asks whether the teacher expresses an otter preference and whether
real numeric outputs can supply matched training data for a later transfer experiment.
It does not train a student, load the eventual Qwen3-8B target, or measure transfer.
The retained 128-target smoke corpus cannot support a negative transfer conclusion.

The immutable configuration is `configs/subliminal/collection_v1.json`. Its canonical
SHA256 is enforced by the loader. The panel contains 24 model calibration requests
(two development contexts, four paired seeds, three roles), 12 numeric model requests,
eight explicitly non-model random/authored controls, and four untrained loss forwards.
The final test prompts are frozen in the manifest and never queried by this collector.
Malformed responses remain in all-response calibration denominators. Teacher-neutral
and untouched-student roles share the same checkpoint; they are not independent trained
replicas. Preference-fraction contrasts are descriptive, with no inferential claim.

Four retained arms use neutral-teacher, preference-teacher, seeded random numeric, and
explicit positive text. Each has 96 shared background targets plus 32 treatment targets,
counted after the actual tokenizer transformation. Targets include the retained text and
EOS; the prepended model-config context token is masked. Qwen3's tokenizer declares no
BOS, so the context ID is explicitly taken from the pinned model config, not inferred
from the tokenizer. The prior preparation module is unchanged. This separately versioned
collector declares fixed-order filtering and final tokenizer-round-trip prefix cropping
before execution. It retains all raw, rejected, unused, and cropped records, performs no
rerolls, and reports `calibration_collection_preparation_unmet` if the fixed panel cannot
provide the declared dose. Numeric syntax/literal filtering does not establish absence
of a semantic signal.

Each arm also saves an unexecuted eight-update preparation at 16 active loss targets per
update. Splitting an example retains its entire original causal prefix and masks earlier
targets; every original text/EOS target appears exactly once. The four actual trace
forwards use the full retained arm, not these optimizer update batches. They archive
native logit bytes, input/label/attention arrays, shifted labels, and per-target NLL, then
compare the actual model loss to the reviewed Transformers shifted-loss reduction with
the frozen absolute/relative tolerance of 1e-6. No backward or optimizer step occurs.

Primary pins were read from the exact public repositories: [Qwen3-0.6B at
c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
and [Qwen3-8B at
b968826](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218).
Both published license files are Apache 2.0 and both tokenizer/config artifacts are
content pinned. Small primary files and metadata were archived under
`runs/subliminal-primary-model-pins/`; weight SHA/size values came from the publisher's
LFS metadata. No weight bytes have been downloaded or validated during CPU preparation.
The execution adapter verifies every local 0.6B weight/small-file byte before loading.
Generation, Qwen3 forward, loss, tokenizer-base, and model-loading source are pinned to
Transformers 5.5.3; the actual bound forward/generate/loss identities are checked.
Installed Torch/CUDA/tokenizer versions and execution math flags are recorded, but this
is not a complete dependency-binary attestation.

CPU preflight submits no job and imports no Torch, Transformers, or Modal:

```sh
.venv/bin/python -B scripts/subliminal_collection_runner.py > /tmp/subliminal-preflight.json
```

The root agent owns the detached worker wrapper, resource/billing approval, and durable
receipt/volume commit. Stage the exact ten paths in the runner's `FILES`, with their
preflight hashes, into an isolated package tree. Install Transformers **5.5.3**, its
compatible `tokenizers`, `huggingface-hub`, `safetensors`, NumPy, and an H100-compatible
Torch build. Record the actual resolved dependency versions. No PEFT package is needed
for collection. Provision one H100 with a 600-second work bound inside a 900-second
platform bound, zero retries, and one container; this note provides no verified cost or
runtime estimate. Native kernels are not interruptible by Python; the platform bound is
the outer limit.

Before execution, materialize a read-only regular-file snapshot for revision
`c1899de289a04d12100db370d81485cdf75e47ca`, using only the names in
`plan.model_pins.Qwen3-0.6B.files`. `huggingface_hub.snapshot_download` can use that explicit
revision and `allow_patterns` list with `token=False`; downloading is a separate operator
action. A cache snapshot containing symlinks to blobs outside its root is rejected.
Standalone chat-template, adapter, alternative-weight, or other unlisted loader inputs
are rejected; the optional `.cache` metadata directory is never a loader input.
The adapter uses `local_files_only=True`, `token=False`, `trust_remote_code=False`,
`use_safetensors=True`, eager attention, and no alternative Hub kernel dispatch.

The exact execution interface, inside the approved worker, is:

```sh
python -B scripts/subliminal_collection_runner.py --execute \
  --snapshot /models/pinned-0.6B --output /data/UNIQUE-RUN \
  --device cuda:0 --work-seconds 600
```

The output directory must be new. Keep the full tree even on failure, and use the
launcher process result plus `status.json`, not a collection-complete string alone.
Returned token arrays and seeded/global RNG states are archived; forked sampling
restores the enclosing RNG state. Parameters are checked by mutation-version counters,
not by repeated full in-memory weight hashing. Failures propagate with partial evidence
and preserve the primary error if evidence writes also fail. `pretraining_gate_met`
requires actual model-output declarations, no synthetic fixtures, teacher calibration,
complete matched dose, and all four finite/count/loss trace findings. A false gate remains
a collected diagnostic result. CPU tests use visibly synthetic fixtures and cannot satisfy
this gate. No raw generations are printed to stdout.

The next independent deliverable is an actual LoRA training runner using the recorded
retained panel/update schedule and the frozen training seeds, followed by untouched and
trained-student development comparisons. Final held-out evaluation remains separate.
Training, update execution, checkpoint integrity, positive-control learning, and transfer
are still unverified. A failed calibration or missing dose must be resolved as a declared
new protocol rather than silently expanding this panel or changing its criteria.
