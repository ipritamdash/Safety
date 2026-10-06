from __future__ import annotations

import json
from pathlib import Path

import dflash_eager_attention as a
import dflash_eager_draft_stack as m
import dflash_grouped_conv_autograd as conv
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def fixture():
    config = dict(
        m.NATIVE,
        hidden=2,
        q_heads=1,
        kv_heads=1,
        head_dim=2,
        block_size=2,
        window_left=2,
        layers=2,
        intermediate=3,
        group_size=2,
        taps=2,
        feature_layers=(5, 19),
        vocab=5,
    )
    checkpoint = {}
    for index, (name, shape) in enumerate(m.schema(config).items()):
        n = int(np.prod(shape))
        value = (np.arange(n, dtype=np.float64).reshape(shape) + 1) / (20 * n) + (index % 7) / 50
        if name.endswith("norm.weight") or name.endswith("layernorm.weight"):
            value += 0.7
        if name.endswith("base_kernel"):
            value[:, 0] += 1
        checkpoint[name] = torch.tensor(value, dtype=torch.float64)
    x = torch.tensor([[0.2, -0.3], [0.6, 0.1]], dtype=torch.float64)
    features = (
        torch.tensor([[0.1, 0.2], [0.4, -0.1]], dtype=torch.float64),
        torch.tensor([[0.2, 0.5], [-0.2, 0.3]], dtype=torch.float64),
    )
    head = torch.tensor(
        [[0.1, 0.2], [0.4, 0.5], [0.7, 0.3], [-0.3, 0.8], [0.9, -0.2]], dtype=torch.float64
    )
    ids = torch.tensor([[[1, 4]]])
    options = {
        "bound": m.bind(checkpoint, config, mode="diagnostic_components"),
        "context_identity": "explicit projected target features fixture",
        "shared_head_receipt": {
            "parameter": "lm_head.weight",
            "target_revision": m.mapping.TARGET_REVISION,
            "role": "shared_target_head",
        },
    }
    return checkpoint, config, x, features, head, ids, options


def scalar_oracle(checkpoint, config, x, features, head, ids):
    w = {k: z.numpy() for k, z in checkpoint.items()}

    def norm(z, weight):
        return np.stack(
            [
                row / np.sqrt(sum(v * v for v in row) / len(row) + config["epsilon"]) * weight
                for row in z
            ]
        )

    ctx = norm(np.concatenate(features, axis=-1) @ w["fc.weight"].T, w["hidden_norm.weight"])
    hidden = x
    residual = None
    positions = np.array([2, 3])
    context_positions = np.array([0, 1])
    traces = []
    for layer in range(config["layers"]):
        prefix = f"layers.{layer}."

        def weight(name, layer_prefix=prefix):
            return w[layer_prefix + name]

        def prepare(z, side):
            coefficients = (z @ weight(side + ".kernel_projection.weight").T).reshape(2, 2, 2, 1)
            return conv.oracle(
                z, coefficients[:, 0], weight(side + ".base_kernel")[0], block_size=2, group_size=2
            ), coefficients[:, 1]

        stream = hidden if residual is None else hidden + residual
        pre, kernel = prepare(norm(stream, weight("input_layernorm.weight")), "attention_conv")
        q = pre @ weight("self_attn.q_proj.weight").T
        k = pre @ weight("self_attn.k_proj.weight").T
        v = pre @ weight("self_attn.v_proj.weight").T
        ck = ctx @ weight("self_attn.k_proj.weight").T
        cv = ctx @ weight("self_attn.v_proj.weight").T
        q = a.rope_oracle(
            norm(q, weight("self_attn.q_norm.weight"))[:, None, :], positions, config["theta"]
        )
        k = a.rope_oracle(
            norm(k, weight("self_attn.k_norm.weight"))[:, None, :], positions, config["theta"]
        )
        ck = a.rope_oracle(
            norm(ck, weight("self_attn.k_norm.weight"))[:, None, :],
            context_positions,
            config["theta"],
        )
        attended = (
            a.attention_oracle(
                q,
                np.concatenate((ck, k)),
                np.concatenate((cv, v))[:, None, :],
                a.mask_reference(positions, [0, 1, 2, 3], 2),
            ).reshape(2, 2)
            @ weight("self_attn.o_proj.weight").T
        )
        attended = conv.oracle(
            attended, kernel, weight("attention_conv.base_kernel")[1], block_size=2, group_size=2
        )
        residual = stream + attended
        pre, kernel = prepare(norm(residual, weight("post_attention_layernorm.weight")), "mlp_conv")
        gate = pre @ weight("mlp.gate_proj.weight").T
        hidden = ((gate / (1 + np.exp(-gate))) * (pre @ weight("mlp.up_proj.weight").T)) @ weight(
            "mlp.down_proj.weight"
        ).T
        hidden = conv.oracle(
            hidden, kernel, weight("mlp_conv.base_kernel")[1], block_size=2, group_size=2
        )
        traces.append((hidden, residual))
    final = norm(hidden + residual, w["norm.weight"])
    logits = np.array(
        [[[sum(final[1, j] * head[token, j] for j in range(2)) for token in ids[0, 0]]]]
    )
    return final, logits, ctx, traces


def test_complete_stack_scalar_oracle_and_input_context_gradients():
    checkpoint, c, x, features, head, ids, options = fixture()
    x.requires_grad_()
    for feature in features:
        feature.requires_grad_()
    result = m.run(x, features, torch.tensor([2, 3]), torch.tensor([0, 1]), head, ids, **options)
    expected = scalar_oracle(
        checkpoint,
        c,
        x.detach().numpy(),
        tuple(z.detach().numpy() for z in features),
        head.numpy(),
        ids.numpy(),
    )
    for value, reference in zip(
        (result["hidden"], result["selected_logits"], result["projected_target_context"]),
        expected[:3],
        strict=True,
    ):
        np.testing.assert_allclose(value.detach(), reference, rtol=1e-12, atol=1e-14)
    for state, (hidden, residual) in zip(result["layer_states"], expected[3], strict=True):
        np.testing.assert_allclose(state["hidden"].detach(), hidden, rtol=1e-12)
        np.testing.assert_allclose(state["residual"].detach(), residual, rtol=1e-12)
    gradients = torch.autograd.grad(result["selected_logits"].sum(), (x, *features))
    for which, tensor in enumerate((x, *features)):
        for index in np.ndindex(tuple(tensor.shape)):
            arrays = [z.detach().numpy().copy() for z in (x, *features)]
            arrays[which][index] += 1e-6
            plus = scalar_oracle(
                checkpoint, c, arrays[0], tuple(arrays[1:]), head.numpy(), ids.numpy()
            )[1].sum()
            arrays[which][index] -= 2e-6
            minus = scalar_oracle(
                checkpoint, c, arrays[0], tuple(arrays[1:]), head.numpy(), ids.numpy()
            )[1].sum()
            assert gradients[which][index].item() == pytest.approx(
                (plus - minus) / 2e-6, rel=1e-5, abs=2e-8
            )
    assert not result["native_parity"] and not result["full_suffix_gradient"]


def test_native_schema_matches_pinned_header_without_tensor_payload():
    path = (
        Path(__file__).parents[1]
        / "fixtures/dflash_checkpoint_metadata/draft-model.safetensors.header.json"
    )
    header = json.loads(path.read_text())
    shapes = m.schema(m.NATIVE)
    assert len(shapes) == 78
    for name, shape in shapes.items():
        assert tuple(header[name]["shape"]) == shape


def test_aliases_shape_receipt_support_and_no_generic_head():
    checkpoint, c, x, features, head, ids, options = fixture()
    with pytest.raises(ValueError, match="metadata receipt"):
        m.bind(checkpoint, c)
    alias = dict(checkpoint)
    alias["encoder.fc.weight"] = alias.pop("fc.weight")
    m.bind(alias, c, mode="diagnostic_components")
    alias["fc.weight"] = checkpoint["fc.weight"]
    with pytest.raises(ValueError, match="ambiguous"):
        m.bind(alias, c, mode="diagnostic_components")
    unknown = dict(checkpoint, **{"lm_head.weight": head})
    with pytest.raises(ValueError, match="generic draft head"):
        m.bind(unknown, c, mode="diagnostic_components")
    with pytest.raises(ValueError, match="unique"):
        m.run(
            x,
            features,
            torch.tensor([2, 3]),
            torch.tensor([0, 1]),
            head,
            torch.tensor([[[1, 1]]]),
            **options,
        )
    with pytest.raises(ValueError, match="complete ordered"):
        m.run(
            x,
            features,
            torch.tensor([2, 3]),
            torch.tensor([0, 1]),
            head,
            ids,
            **dict(options, bound=dict(options["bound"], layers=options["bound"]["layers"][:1])),
        )


def test_layer_order_changes_values_and_head_uses_only_proposal_slots():
    checkpoint, c, x, features, head, ids, options = fixture()
    result = m.run(x, features, torch.tensor([2, 3]), torch.tensor([0, 1]), head, ids, **options)
    swapped = m.run(
        x,
        features,
        torch.tensor([2, 3]),
        torch.tensor([0, 1]),
        head,
        ids,
        **dict(
            options, bound=dict(options["bound"], layers=list(reversed(options["bound"]["layers"])))
        ),
    )
    assert not torch.allclose(result["hidden"], swapped["hidden"])
    assert torch.equal(result["proposal_hidden"][0], result["hidden"][1:])
    assert not torch.allclose(
        result["selected_logits"][0, 0], result["hidden"][0] @ head[ids[0, 0]].T
    )
