"""Execute isolated pinned native capture helpers; no serving/model execution."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

FIXTURE = Path(__file__).parents[1] / "fixtures/dflash_capture_source"


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("dflash_capture_alignment")


def test_actual_qwen_mapper_preserves_ids_and_inherited_setter_adds_offset(m):
    r = m.receipt(FIXTURE)
    assert r["layer_offset"] == 1
    assert r["mapper_output_layer_ids"] == [5, 19, 33, 47, 61]
    assert r["native_capture_layer_ids"] == [6, 20, 34, 48, 62]
    assert r["preceding_completed_layer_ids"] == [5, 19, 33, 47, 61]
    assert not r["actual_native_tensor_parity"]
    fn = m.source_callable(
        FIXTURE,
        "srt__model_executor__model_runner_components__spec_aux_hidden_state.py",
        "_map_muse_target_layer_ids",
        {
            "_MUSE_LAYER_OUTPUT_DRAFT_ARCHITECTURES": frozenset(
                {"DFlash2DraftModel", "MuseGlimmerAssistantModel"}
            )
        },
    )
    assert fn(
        target_hf_config=SimpleNamespace(model_type="muse_glimmer"),
        draft_hf_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
        layer_ids=[5, 19],
    ) == [6, 20]


def test_actual_setup_forwards_ids_and_actual_model_setter_marks_exact_layers(m):
    model = SimpleNamespace(layers=[SimpleNamespace() for _ in range(64)])
    setter = m.source_callable(
        FIXTURE, "qwen3_5.py", "set_dflash_layers_to_capture", {}, owner="Qwen3_5ForCausalLM"
    )
    model.set_dflash_layers_to_capture = lambda ids: setter(model, ids)
    setup = m.source_callable(
        FIXTURE,
        "srt__model_executor__model_runner_components__attention_backend_setup.py",
        "configure_aux_hidden_state_capture",
        {},
    )
    setup(
        model=model,
        eagle_use_aux_hidden_state=False,
        eagle_aux_hidden_state_layer_ids=None,
        dflash_use_aux_hidden_state=True,
        dflash_target_layer_ids=[5, 19, 33, 47, 61],
        is_dspark=False,
    )
    assert [
        i for i, layer in enumerate(model.layers) if getattr(layer, "_is_layer_to_capture", False)
    ] == [5, 19, 33, 47, 61]


def test_actual_attention_capture_takes_residual_not_normalized_tensor_and_clones(m):
    torch = pytest.importorskip("torch")
    cls = m.source_callable(
        FIXTURE, "srt__layers__aux_hidden_states.py", "AuxHiddenStateList", {"torch": torch}
    )
    captured = cls()
    raw = torch.tensor([[3.0, 4.0]])
    normalized = torch.tensor([[0.6, 0.8]])
    stream = SimpleNamespace(residual=raw, pending=None)
    self = SimpleNamespace(
        _prepare_input=lambda *args, **kwargs: (normalized, stream),
        entry=lambda batch: SimpleNamespace(input_move=None, capture_preserves_residual=None),
    )
    fn = m.source_callable(
        FIXTURE,
        "srt__layers__layer_boundary__stage.py",
        "_prepare_attention",
        {"gather_attention_tp": object()},
        owner="StageBoundary",
    )
    output, newstream = fn(self, raw, stream, object(), captured_last_layer_outputs=captured)
    assert output is normalized and newstream is stream
    assert torch.equal(captured[0], raw) and not torch.equal(captured[0], normalized)
    raw.fill_(0)
    assert captured[0].tolist() == [[3.0, 4.0]]


def test_corrupt_source_rejected_before_ast_execution(m, tmp_path):
    for name in m.PINS:
        (tmp_path / name).write_bytes((FIXTURE / (name + ".txt")).read_bytes())
    name = next(iter(m.PINS))
    (tmp_path / name).write_bytes(b'raise RuntimeError("unguarded")')
    with pytest.raises(ValueError, match="pinned capture source"):
        m.receipt(tmp_path)
