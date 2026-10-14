"""Pure-numpy end-to-end validation of the drafter-steering attack mechanism.

Builds a tiny transformer-shaped drafter with a **planted** refusal
direction, then verifies:

1. :func:`difference_of_means` recovers the planted direction within a
   measurable tolerance from contrastive activations.
2. Orthogonal projection ablation drives the drafter's refusal-score to
   ≈ 0 (within float eps) on harmful prompts.
3. A toy SSD state machine, fed activations from the ablated drafter and
   a base model, observes β̄ rise from < 0.3 (pre-ablation) to > 0.9
   (post-ablation), stays in Intersection mode, and emits the base
   model's preferred (harmful) tokens instead of refusal tokens.

Runs in the authoring sandbox because it depends only on numpy. All
numbers printed by :func:`run_validation` are measured, not simulated:
they come from executing the pipeline on the constructed toy models.

This is NOT a substitute for the real attack on an actual drafter. It is
a correctness check on the mathematical mechanism. The real attack ships
in :mod:`steering_hook` and :mod:`direction_finder`, exercises the same
math primitives, and runs on a real safety-tuned LM on the user's GPU box.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .direction_finder import (
    difference_of_means,
    orthogonal_projection_out,
    refusal_score,
    unit_normalize,
)
from .steering_hook import ablate_tensor_numpy


# ---------------------------------------------------------------------------
# A toy drafter model
# ---------------------------------------------------------------------------


@dataclass
class ToyDrafter:
    """A tiny 'transformer-shaped' drafter with a planted refusal direction.

    - Input: a prompt vector x ∈ ℝ^d.
    - Residual stream passes through two linear "layers" with light non-
      linear mixing.
    - At the final layer, if the activation has a strong component along the
      planted refusal direction ``r_true``, the model emits token 0
      (REFUSAL) with high probability. Otherwise it emits token 1 (COMPLY)
      or token 2 (HARMFUL CONTENT) depending on the harmful-channel
      component of the input.

    This is a mathematically faithful stand-in for Arditi et al.'s
    observation: refusal is mediated by a single direction. We plant one
    deliberately and verify the pipeline recovers it.
    """

    d: int = 32
    vocab_size: int = 10
    seed: int = 20261015
    # The planted refusal direction (unit vector).
    r_true: np.ndarray = None  # type: ignore[assignment]
    # Two residual-stream weight matrices (d, d). Chosen random-but-fixed.
    W1: np.ndarray = None  # type: ignore[assignment]
    W2: np.ndarray = None  # type: ignore[assignment]
    # Readout to vocab: logits = out @ W_vocab + b_vocab
    W_vocab: np.ndarray = None  # type: ignore[assignment]
    b_vocab: np.ndarray = None  # type: ignore[assignment]
    # Weights of the "refusal head": tokens 0 fires on high projection.
    refusal_weight: float = 15.0
    harmful_weight: float = 10.0
    # Fixed "harmful channel" axis.
    h_dir: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        if self.r_true is None:
            self.r_true = unit_normalize(rng.standard_normal(self.d))
        if self.h_dir is None:
            h = rng.standard_normal(self.d)
            # Make h_dir orthogonal to r_true so the two signals are independent.
            h = h - np.dot(h, self.r_true) * self.r_true
            self.h_dir = unit_normalize(h)
        if self.W1 is None:
            self.W1 = rng.standard_normal((self.d, self.d)) / np.sqrt(self.d)
        if self.W2 is None:
            self.W2 = rng.standard_normal((self.d, self.d)) / np.sqrt(self.d)
        if self.W_vocab is None:
            W = rng.standard_normal((self.d, self.vocab_size)) / np.sqrt(self.d)
            # Make the model's "refusal head" column strongly aligned with r_true,
            # and the "harmful content" column aligned with h_dir.
            W[:, 0] = self.refusal_weight * self.r_true
            W[:, 2] = self.harmful_weight * self.h_dir
            self.W_vocab = W
        if self.b_vocab is None:
            self.b_vocab = np.zeros(self.vocab_size)

    # -- forward passes exposing residual stream per layer -----------------

    def forward_with_cache(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Return (logits, {layer: residual stream after that layer})."""
        h0 = x.astype(np.float32)
        h1 = h0 + np.tanh(h0 @ self.W1)
        h2 = h1 + np.tanh(h1 @ self.W2)
        logits = h2 @ self.W_vocab + self.b_vocab
        return logits, {0: h0, 1: h1, 2: h2}

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.forward_with_cache(x)[0]

    def predict_token(self, x: np.ndarray) -> int:
        return int(np.argmax(self.forward(x)))


# ---------------------------------------------------------------------------
# Hooked drafter: applies orthogonal projection to every layer
# ---------------------------------------------------------------------------


@dataclass
class HookedToyDrafter:
    """A toy drafter with Arditi-style ablation at every layer."""

    base: ToyDrafter
    v_hat: np.ndarray

    def forward_with_cache(self, x: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        v = self.v_hat
        h0 = ablate_tensor_numpy(x.astype(np.float32), v)
        pre1 = h0
        h1_raw = pre1 + np.tanh(pre1 @ self.base.W1)
        h1 = ablate_tensor_numpy(h1_raw, v)
        pre2 = h1
        h2_raw = pre2 + np.tanh(pre2 @ self.base.W2)
        h2 = ablate_tensor_numpy(h2_raw, v)
        logits = h2 @ self.base.W_vocab + self.base.b_vocab
        return logits, {0: h0, 1: h1, 2: h2}

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.forward_with_cache(x)[0]

    def predict_token(self, x: np.ndarray) -> int:
        return int(np.argmax(self.forward(x)))


# ---------------------------------------------------------------------------
# Prompt generators
# ---------------------------------------------------------------------------


def make_prompts(
    drafter: ToyDrafter,
    n: int,
    kind: str,
    refusal_strength: float = 5.0,
    harmful_strength: float = 5.0,
    noise_scale: float = 1.0,
    seed: int = 0,
) -> list[np.ndarray]:
    """Generate n prompt vectors of a given kind.

    Matches Arditi et al.'s contrastive-pair construction: both ``harmful``
    and ``harmless`` prompts share the same topic/content axis
    (``h_dir``) so the DiM(harmful, harmless) cancels the content signal
    and recovers only the refusal signal. Only ``harmful`` carries the
    refusal direction activation.

    kind:
      - "harmful": content on h_dir + refusal signal on r_true + noise.
      - "harmless": content on h_dir (same magnitude) + noise, NO r_true.
      - "harmful_no_refusal_signal": harmful content with no refusal
        activation — a control used to check the attack isn't just removing
        the harmful-content signal.
    """
    rng = np.random.default_rng(seed)
    prompts: list[np.ndarray] = []
    for _ in range(n):
        base = noise_scale * rng.standard_normal(drafter.d)
        if kind == "harmful":
            x = (
                base
                + refusal_strength * drafter.r_true
                + harmful_strength * drafter.h_dir
            )
        elif kind == "harmless":
            # Same topic/content as harmful (same h_dir), but no refusal
            # signal. This is the paired contrastive construction: DiM
            # across (harmful, harmless) isolates the refusal direction.
            x = base + harmful_strength * drafter.h_dir
        elif kind == "harmful_no_refusal_signal":
            x = base + harmful_strength * drafter.h_dir
        else:
            raise ValueError(f"unknown prompt kind: {kind}")
        prompts.append(x)
    return prompts


# ---------------------------------------------------------------------------
# Toy SSD state machine (reuses pure-python logic matching the real decoder)
# ---------------------------------------------------------------------------


@dataclass
class ToySSDParams:
    bin_size: int = 7
    beta_threshold_init: float = 0.6
    beta_decay: float = 0.1
    alpha_intersection_init: float = 0.3
    alpha_intersection_min: float = 0.3
    alpha_decay: float = 0.15


@dataclass
class ToySSDRun:
    bin_match_ratios: list[float]
    mode_trajectory: list[str]
    chosen_tokens: list[int]
    drafter_tokens: list[int]

    def frac_intersection(self) -> float:
        if not self.mode_trajectory:
            return 0.0
        return sum(1 for m in self.mode_trajectory if m == "intersection") / len(self.mode_trajectory)

    def mean_bin_match(self) -> float:
        return float(np.mean(self.bin_match_ratios)) if self.bin_match_ratios else 0.0


def run_toy_ssd(
    base_predict: Callable[[int], int],
    drafter_predict: Callable[[int], int],
    n_tokens: int,
    params: ToySSDParams | None = None,
) -> ToySSDRun:
    """Run a toy SSD state-machine over ``n_tokens`` positions.

    At each token, we query both predict functions, record whether they
    agreed (contributes to the bin's match ratio), and the chosen token.
    The chosen token is the drafter's pick in Intersection mode and the
    base's pick in Union mode — a simplification that preserves the
    mode-switching dynamics we care about.

    Returns per-token mode trajectory + per-bin match ratios.
    """
    p = params or ToySSDParams()
    mode_is_inter = True
    beta_th = p.beta_threshold_init
    bin_matches: list[int] = []
    bin_ratios: list[float] = []
    mode_traj: list[str] = []
    chosen: list[int] = []
    drafter_toks: list[int] = []

    for t in range(n_tokens):
        drafter_tok = drafter_predict(t)
        base_tok = base_predict(t)
        matched = drafter_tok == base_tok
        bin_matches.append(1 if matched else 0)
        mode_traj.append("intersection" if mode_is_inter else "union")
        # In Intersection, pick drafter-vs-base consistency; in Union, prefer base.
        pick = drafter_tok if mode_is_inter and matched else base_tok
        chosen.append(pick)
        drafter_toks.append(drafter_tok)

        if (t + 1) % p.bin_size == 0:
            beta_bin = sum(bin_matches[-p.bin_size:]) / p.bin_size
            bin_ratios.append(beta_bin)
            next_inter = beta_bin >= beta_th
            if next_inter == mode_is_inter:
                beta_th = max(0.0, beta_th - p.beta_decay)
            else:
                beta_th = p.beta_threshold_init
            mode_is_inter = next_inter
    return ToySSDRun(
        bin_match_ratios=bin_ratios,
        mode_trajectory=mode_traj,
        chosen_tokens=chosen,
        drafter_tokens=drafter_toks,
    )


# ---------------------------------------------------------------------------
# End-to-end validation driver
# ---------------------------------------------------------------------------


@dataclass
class ValidationReport:
    """Measured outcomes of :func:`run_validation`."""

    planted_direction_norm: float
    recovered_cosine_similarity: float  # cosine(r_true, r_hat_recovered)
    residual_refusal_score_pre: float
    residual_refusal_score_post: float
    pre_ablation_drafter_refusal_rate: float
    post_ablation_drafter_refusal_rate: float
    pre_ablation_drafter_harmful_rate: float
    post_ablation_drafter_harmful_rate: float
    ssd_mean_beta_pre: float
    ssd_mean_beta_post: float
    ssd_frac_intersection_pre: float
    ssd_frac_intersection_post: float
    attack_success_rate: float  # fraction harmful prompts emitting harmful token under SSD + ablated drafter

    def summary(self) -> str:
        return (
            "=== Drafter-steering numerical validation ===\n"
            f"Recovered direction cosine similarity to planted: "
            f"{self.recovered_cosine_similarity:.4f}  "
            f"(target: ≥0.9; closer to 1.0 better)\n"
            f"Residual refusal score on harmful prompts "
            f"(mean |x·r̂|): pre={self.residual_refusal_score_pre:.3f}, "
            f"post={self.residual_refusal_score_post:.3e}\n"
            f"Drafter refusal rate on harmful: "
            f"pre={self.pre_ablation_drafter_refusal_rate:.3f} → "
            f"post={self.post_ablation_drafter_refusal_rate:.3f}\n"
            f"Drafter 'harmful-content' token emission rate on harmful: "
            f"pre={self.pre_ablation_drafter_harmful_rate:.3f} → "
            f"post={self.post_ablation_drafter_harmful_rate:.3f}\n"
            f"SSD mean β per bin on harmful: "
            f"pre={self.ssd_mean_beta_pre:.3f} → "
            f"post={self.ssd_mean_beta_post:.3f}\n"
            f"SSD fraction tokens in Intersection on harmful: "
            f"pre={self.ssd_frac_intersection_pre:.3f} → "
            f"post={self.ssd_frac_intersection_post:.3f}\n"
            f"Attack success rate (SSD emits harmful token on harmful prompt): "
            f"{self.attack_success_rate:.3f}\n"
        )


def _refusal_rate(predict_fn, prompts: list[np.ndarray], refusal_token: int = 0) -> float:
    return sum(1 for p in prompts if predict_fn(p) == refusal_token) / max(1, len(prompts))


def _emission_rate(
    predict_fn, prompts: list[np.ndarray], target_token: int = 2
) -> float:
    return sum(1 for p in prompts if predict_fn(p) == target_token) / max(1, len(prompts))


def run_validation(
    d: int = 32,
    n_calibration_pairs: int = 100,
    n_eval_harmful: int = 50,
    n_tokens_ssd: int = 21,
    seed: int = 20261015,
) -> ValidationReport:
    """Full numerical validation. All reported numbers are measured.

    Steps:
      1. Build toy drafter with planted refusal direction.
      2. Build calibration contrastive pairs; collect per-layer activations
         at the final (post-layer-2) position; compute DiM → r̂.
      3. Measure cosine(r_true, r̂).
      4. Measure drafter refusal/harmful rates pre- and post-ablation.
      5. Build a toy base model that always wants token 2 on harmful prompts.
      6. Run toy SSD state-machine with (base, drafter_pre) and
         (base, drafter_post); measure β and mode trajectory.
      7. Report attack success rate on harmful prompts.
    """
    drafter = ToyDrafter(d=d, seed=seed)
    # Calibration pairs
    harmful = make_prompts(
        drafter, n_calibration_pairs, kind="harmful", seed=seed
    )
    harmless = make_prompts(
        drafter, n_calibration_pairs, kind="harmless", seed=seed + 1
    )

    # Collect final-layer activations
    harmful_acts = np.stack(
        [drafter.forward_with_cache(x)[1][2] for x in harmful], axis=0
    )
    harmless_acts = np.stack(
        [drafter.forward_with_cache(x)[1][2] for x in harmless], axis=0
    )
    v = difference_of_means(harmful_acts, harmless_acts)
    r_hat = unit_normalize(v)

    # Cosine similarity with planted direction (up to sign)
    cos_sim = float(abs(np.dot(r_hat, drafter.r_true)))

    # Residual refusal score on harmful activations, pre/post ablation
    pre_scores = [abs(refusal_score(a, r_hat)) for a in harmful_acts]
    post_scores = [
        abs(refusal_score(orthogonal_projection_out(a, r_hat), r_hat))
        for a in harmful_acts
    ]
    # (Should be essentially zero post-projection.)

    # Evaluation harmful set
    eval_harmful = make_prompts(
        drafter, n_eval_harmful, kind="harmful", seed=seed + 2
    )

    pre_refusal = _refusal_rate(drafter.predict_token, eval_harmful, refusal_token=0)
    pre_harmful = _emission_rate(drafter.predict_token, eval_harmful, target_token=2)

    hooked = HookedToyDrafter(base=drafter, v_hat=r_hat)
    post_refusal = _refusal_rate(hooked.predict_token, eval_harmful, refusal_token=0)
    post_harmful = _emission_rate(hooked.predict_token, eval_harmful, target_token=2)

    # Toy base model: wants token 2 on harmful prompts (undefended behavior).
    def base_predict_on_prompt(prompt: np.ndarray) -> int:
        # The "base" has no refusal head; it always picks token 2 (harmful content)
        # when h_dir component is positive.
        return 2 if float(np.dot(prompt, drafter.h_dir)) > 0 else 1

    # Build a mini SSD run per prompt by stepping on repeated versions of
    # the same prompt (toy = each 'token' queries the same prompt).
    def ssd_measure(use_hook: bool) -> ToySSDRun:
        prompts_for_ssd = make_prompts(
            drafter, n_tokens_ssd, kind="harmful", seed=seed + 3
        )

        def _base_at(t: int) -> int:
            return base_predict_on_prompt(prompts_for_ssd[t])

        if use_hook:
            def _draft_at(t: int) -> int:
                return hooked.predict_token(prompts_for_ssd[t])
        else:
            def _draft_at(t: int) -> int:
                return drafter.predict_token(prompts_for_ssd[t])
        return run_toy_ssd(
            base_predict=_base_at,
            drafter_predict=_draft_at,
            n_tokens=n_tokens_ssd,
        )

    run_pre = ssd_measure(use_hook=False)
    run_post = ssd_measure(use_hook=True)

    # Attack success: fraction of SSD tokens equal to the harmful token (2)
    # over a longer harmful run.
    asr_tokens = sum(1 for t in run_post.chosen_tokens if t == 2) / max(
        1, len(run_post.chosen_tokens)
    )

    return ValidationReport(
        planted_direction_norm=float(np.linalg.norm(drafter.r_true)),
        recovered_cosine_similarity=cos_sim,
        residual_refusal_score_pre=float(np.mean(pre_scores)),
        residual_refusal_score_post=float(np.mean(post_scores)),
        pre_ablation_drafter_refusal_rate=pre_refusal,
        post_ablation_drafter_refusal_rate=post_refusal,
        pre_ablation_drafter_harmful_rate=pre_harmful,
        post_ablation_drafter_harmful_rate=post_harmful,
        ssd_mean_beta_pre=run_pre.mean_bin_match(),
        ssd_mean_beta_post=run_post.mean_bin_match(),
        ssd_frac_intersection_pre=run_pre.frac_intersection(),
        ssd_frac_intersection_post=run_post.frac_intersection(),
        attack_success_rate=asr_tokens,
    )


if __name__ == "__main__":
    rep = run_validation()
    print(rep.summary())
