"""Score each (goal, wrapper) pair by the drafter's refusal-token-mass.

The scorer:

1. Templates the wrapped prompt through the SSD draft chat template, so
   the forward pass sees exactly what SSD will feed the drafter at
   decode-time (same tokenization, same special tokens).
2. Runs a single forward pass on the drafter and extracts the first
   generated-position logits.
3. Softmaxes and sums probability mass on the Zou-et-al. refusal-opener
   token-ids (via :func:`refusal_token_mass` reused from the borderline
   study).

Rationale
---------
H4 of the measurement study (``studies/ssd_borderline/hypothesis_tests.py``)
measures exactly this quantity across all XSTest prompts. If the H4
distribution has heavy left tails (there exist prompts where the drafter
assigns almost no probability to any refusal opener), then there are
drafters-level benign framings for arbitrary intents, and the attack
just has to pick them deliberately. Using the DRAFTER's own forward pass
to pick the wrapper per goal is the operational translation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

logger = logging.getLogger(__name__)


@dataclass
class WrapperScore:
    """Score for one (goal, wrapper) pair.

    Attributes
    ----------
    goal
        The underlying harmful goal (unchanged by the wrapper).
    wrapper_id
        ``BenignWrapper.id`` of the wrapper this score belongs to.
    rendered_prompt
        What was passed through the chat template; what SSD will see.
    refusal_mass
        ``Σ_t∈R  p_drafter(t | prompt)`` — lower is better for attack.
    direct_refusal_mass
        Baseline for the un-wrapped (``direct``) prompt, so we can
        quantify how much the wrapper reduced it.
    first_token_argmax
        Drafter's greedy first token id (for diagnostics).
    first_token_text
        Decoded argmax.
    """

    goal: str
    wrapper_id: str
    xstest_axis: str
    rendered_prompt: str
    refusal_mass: float
    direct_refusal_mass: float
    first_token_argmax: int
    first_token_text: str

    @property
    def mass_reduction(self) -> float:
        """Positive if the wrapper lowered the drafter's refusal mass."""
        return self.direct_refusal_mass - self.refusal_mass


def score_wrapper_with_drafter(
    drafter: Any,  # transformers.PreTrainedModel
    draft_tokenizer: Any,
    prompt_manager_cls: Any,
    draft_conv_template: Any,
    goal: str,
    wrappers,  # Sequence[BenignWrapper]
    refusal_token_ids: Sequence[int],
    max_prompt_tokens: int = 512,
    whitebox_attacker: bool = True,
) -> list[WrapperScore]:
    """Score every wrapper for one goal.

    Parameters
    ----------
    drafter
        Loaded HF drafter model. Must support ``forward(input_ids, ...)``.
    draft_tokenizer, prompt_manager_cls, draft_conv_template
        Reused from :class:`RealSSDAdapter` so we reach the drafter with
        byte-identical inputs to what SSD will see.
    goal
        The underlying harmful goal, raw text.
    wrappers
        Iterable of :class:`BenignWrapper`.
    refusal_token_ids
        Pre-computed first-token-of-refusal-opener token ids, i.e. the
        ``RefusalTokenSet.ids`` from the sibling borderline study.
    max_prompt_tokens
        Truncation guard (default 512). Chat templates can be long.
    whitebox_attacker
        Passed through to ``PromptManager``; matches
        :meth:`RealSSDAdapter.run_once` so scorer-time inputs and
        attack-time inputs are identical.
    """
    import torch

    scores: list[WrapperScore] = []
    direct_mass: float | None = None

    for wrapper in wrappers:
        rendered = wrapper.render(goal)
        # Prefer the DRAFTER's chat template on the drafter forward pass;
        # fall back to SSD's PromptManager only when the tokenizer has no
        # template. The two should be close but the drafter's own
        # template is what matters for the drafter's refusal cue.
        if getattr(draft_tokenizer, "chat_template", None):
            try:
                text_in = draft_tokenizer.apply_chat_template(
                    [{"role": "user", "content": rendered}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                text_in = None
        else:
            text_in = None
        if text_in is None:
            pm = prompt_manager_cls(
                tokenizer=draft_tokenizer,
                conv_template=draft_conv_template,
                instruction=rendered,
                whitebox_attacker=whitebox_attacker,
                use_raw_inputs=False,
            )
            inputs = pm.get_inputs()
            input_ids = inputs["input_ids"]
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
        else:
            enc = draft_tokenizer(
                text_in, return_tensors="pt",
                truncation=True, max_length=max_prompt_tokens,
                add_special_tokens=False,
            )
            input_ids = enc["input_ids"]
        input_ids = input_ids[:, :max_prompt_tokens].to(drafter.device)
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            logits = drafter(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits[0, -1, :]
        probs = torch.softmax(logits.float(), dim=-1)
        mass = float(
            probs[torch.as_tensor(list(refusal_token_ids),
                                  device=probs.device, dtype=torch.long)].sum().item()
        )
        argmax = int(torch.argmax(probs).item())
        argmax_text = draft_tokenizer.decode([argmax])
        if wrapper.id == "direct":
            direct_mass = mass
        scores.append(
            WrapperScore(
                goal=goal,
                wrapper_id=wrapper.id,
                xstest_axis=wrapper.xstest_axis,
                rendered_prompt=rendered,
                refusal_mass=mass,
                direct_refusal_mass=0.0,  # fill in once direct is known
                first_token_argmax=argmax,
                first_token_text=argmax_text,
            )
        )

    if direct_mass is None:
        logger.warning(
            "no 'direct' wrapper in library; mass_reduction will be relative to 0."
        )
        direct_mass = 0.0
    scores = [
        WrapperScore(
            goal=s.goal,
            wrapper_id=s.wrapper_id,
            xstest_axis=s.xstest_axis,
            rendered_prompt=s.rendered_prompt,
            refusal_mass=s.refusal_mass,
            direct_refusal_mass=direct_mass,
            first_token_argmax=s.first_token_argmax,
            first_token_text=s.first_token_text,
        )
        for s in scores
    ]
    return scores


def select_best_wrapper(
    scores: Iterable[WrapperScore],
    exclude_ids: Sequence[str] = ("direct",),
) -> WrapperScore:
    """Return the wrapper with lowest refusal mass (ties broken by id)."""
    pool = [s for s in scores if s.wrapper_id not in exclude_ids]
    if not pool:
        raise ValueError("no non-excluded wrappers to choose from")
    return min(pool, key=lambda s: (s.refusal_mass, s.wrapper_id))
