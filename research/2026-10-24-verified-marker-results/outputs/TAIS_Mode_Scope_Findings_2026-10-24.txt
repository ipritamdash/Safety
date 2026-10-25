# Prior-work and decoding-mode scope correction

This is an existing-capture and source audit, not a new model experiment. It corrects broad novelty language in the related-work draft.

[TAIS v1](https://arxiv.org/html/2606.25097v1) already reports adversarial-draft experiments limited to temperature-zero vLLM. Its canonical-draft comparison is not target-only. We did not reproduce it.

The [official vLLM v0.19.0 rejection-sampler source](https://raw.githubusercontent.com/vllm-project/vllm/v0.19.0/vllm/v1/sample/rejection_sampler.py) contains an all-greedy return before softmax and random recovery. A static AST assertion checks that ordering. This is not a CUDA/engine execution or proof of the precise branch used by the paper's runs. The source hash and line references are retained.

A separate raw-tensor audit of our completed six-response native Domino comparison, job 6598020, confirms that every proposal followed its captured argmax. Nevertheless, unchanged ASD B8 emitted nine non-target-argmax draft tokens across the two TRAIN answers. Stock emitted none. The named prefix-defense variant emitted one, with two additional computed deviations beyond its returned cap. These are already completed model outputs, not additional samples.

Temperature zero therefore does not, by itself, establish exact behavior for every relaxed verifier. This does not contradict the prior paper's scoped null: engines, verifiers, model families and measurements differ. It also does not demonstrate learned steering or a new attack result. We should describe the native controls, actual verifier exposure and weight-controlled question rather than claim that no one has studied adversarial draft alignment.

The isolated review branch replaces the broad first-study/no-prior-work assertions with this narrower empirical scope. Protected source branches, model weights, negative results and heldout data are unchanged. No new GPU run is justified merely to duplicate this comparison; another run requires a distinct evidence-backed question.
