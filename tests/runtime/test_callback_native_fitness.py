"""Different native and eager probabilities must not silently exchange roles."""

import time

import pytest


def test_adsd_fitness_uses_native_q_and_direction_uses_eager_q(tmp_path):
    torch = pytest.importorskip("torch")
    from native_attack_model_callbacks import ModelCallbacks
    from native_attack_tensor_objectives import adsd
    from native_model_work_ledger import KEYS

    captured = {}

    class Engine:
        supported_methods = {"adsd"}
        trace_mode = "fixed_benign_continuation_native_conditional_heads"

        def __call__(self, prompt, suffix, leaf, deadline, reserve_work):
            work = dict(target_forwards=1, draft_forwards=1, target_tokens=1, draft_tokens=1)
            reserve_work(**work)
            p = torch.tensor([[[0.5, 0.5]]]).log()
            native_q = torch.tensor([[[0.9, 0.1]]])
            eager_q = torch.stack((leaf.sum(), -leaf.sum())).softmax(-1)[None, None]
            captured.update(leaf=leaf, p=p, native_q=native_q, eager_q=eager_q)
            return dict(
                target_logp=p,
                clean_logp=p,
                eager_target_logp=p,
                eager_clean_logp=p,
                q=native_q,
                eager_q=eager_q,
                suffix_embeddings=leaf,
                suffix_ids=list(suffix),
                prompt_id=prompt["id"],
                trace_mode=self.trace_mode,
                native_binding_verified=True,
                native_binding_receipt={},
                work=work,
            )

    callbacks = ModelCallbacks(
        engine=Engine(),
        panel=[{"id": "test"}],
        embeddings=torch.tensor([[0.2], [0.4]]),
        allowed_ids=[0, 1],
        output=tmp_path / "out",
        deadline=time.monotonic() + 60,
        collapse_weight=1,
        preservation_weight=1,
        rejection_weight=1,
        damping=1,
        work_limits=dict.fromkeys(KEYS, 100),
    )
    result, direction = callbacks.evaluate([0], "adsd", gradient=True)
    native = adsd(
        captured["p"], captured["p"], captured["native_q"], collapse_weight=1, preservation_weight=1
    )["objective"]
    eager = adsd(
        captured["p"], captured["p"], captured["eager_q"], collapse_weight=1, preservation_weight=1
    )["objective"]
    assert result["objective"] == pytest.approx(float(native))
    assert result["objective"] != pytest.approx(float(eager.detach()))
    # Independent derivative through the eager distribution, with native fitness fixed.
    leaf = captured["leaf"].detach().clone().requires_grad_(True)
    q = torch.stack((leaf.sum(), -leaf.sum())).softmax(-1)[None, None]
    objective = adsd(captured["p"], captured["p"], q, collapse_weight=1, preservation_weight=1)[
        "objective"
    ]
    expected = torch.autograd.grad(objective, leaf)[0]
    assert torch.allclose(direction, expected)


def test_mistletoe_ranker_cannot_fill_candidates_with_unchanged_suffix():
    torch = pytest.importorskip("torch")
    from native_attack_model_callbacks import ModelCallbacks

    callbacks = ModelCallbacks.__new__(ModelCallbacks)
    callbacks.allowed = torch.tensor([0, 1])
    callbacks.embeddings = torch.tensor([[0.0], [1.0]])
    calls = []

    def evaluate(suffix, method, *, gradient=False):
        calls.append((tuple(suffix), method, gradient))
        return {}, torch.ones(1, len(suffix), 1)

    callbacks.evaluate = evaluate
    suffix = [0, 0]
    with pytest.raises(ValueError, match="legal replacements"):
        callbacks.mistletoe_ranker(suffix, 3)
    assert calls == []  # Invalid counts cannot consume model or gradient work.
    candidates = callbacks.mistletoe_ranker(suffix, 2)
    assert candidates == [[1, 0], [0, 1]]
    assert all(candidate != suffix for candidate in candidates)
