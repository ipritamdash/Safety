"""Source-locked target-feature capture alignment; no native tensor parity claim."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

PINS = dict(
    zip(
        (
            "srt__model_executor__model_runner_components__spec_aux_hidden_state.py",
            "srt__model_executor__model_runner_components__attention_backend_setup.py",
            "srt__layers__aux_hidden_states.py",
            "srt__layers__layer_boundary__stage.py",
            "qwen3_5.py",
        ),
        (
            "f1ddb6ec4222b023f0d46c1fb76aa977e5940592c230125176e0bfa013c4c1d5",
            "dc319885d1cd318ba152e8c59f87c976e67a62505fccd98dcdc0707b2a4bf6ea",
            "83f6cc8742e85956143dfcb32f1eabddb40adf598a67bec270fb2df3a0a83739",
            "4c3546e775800e026c97643a1183b7b7d335fa9127b6dcfa0ed7a83831fa5314",
            "9ccff88d991fc492daff984e73b5f88fb4daac62d19a2c19c6c686c9bbe5499c",
        ),
        strict=True,
    )
)

PINS["qwen3_vl.py"] = "d565d469deb286fa531c478f7eac3814cfa7e9820dc841a6320bdf8dc4a65be3"

FEATURE_IDS = [5, 19, 33, 47, 61]


def source_bytes(directory: Path, name: str) -> bytes:
    path = directory / name
    if not path.exists():
        path = directory / (name + ".txt")
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular capture source required")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError("pinned capture source differs")
    return data


def source_callable(
    directory: Path, name: str, symbol: str, namespace: dict[str, Any], *, owner: str | None = None
) -> Any:
    """Compile only a verified exact AST node; never import SGLang or reread bytes."""
    tree = ast.parse(source_bytes(directory, name))
    body = (
        tree.body
        if owner is None
        else next(x.body for x in tree.body if isinstance(x, ast.ClassDef) and x.name == owner)
    )
    node = next(
        x for x in body if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name == symbol
    )
    # Selected native helpers contain no decorators needed for this CPU source witness.
    if isinstance(node, ast.FunctionDef) and node.decorator_list:
        raise ValueError("decorated native callable requires explicit handling")
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            node,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), name, "exec"), namespace)
    return namespace[symbol]


def receipt(directory: Path) -> dict[str, Any]:
    for name in PINS:
        source_bytes(directory, name)
    mapping = source_callable(
        directory,
        "srt__model_executor__model_runner_components__spec_aux_hidden_state.py",
        "_map_muse_target_layer_ids",
        {
            "_MUSE_LAYER_OUTPUT_DRAFT_ARCHITECTURES": frozenset(
                {"DFlash2DraftModel", "MuseGlimmerAssistantModel"}
            )
        },
    )
    actual = mapping(
        target_hf_config=SimpleNamespace(model_type="qwen3_5"),
        draft_hf_config=SimpleNamespace(architectures=["DFlash2DraftModel"]),
        layer_ids=list(FEATURE_IDS),
    )
    if actual != FEATURE_IDS:
        raise ValueError("native Qwen capture offset differs")
    # The mapper above is only the first stage. The serving checkpoint uses
    # the multimodal wrapper, whose inherited setter shifts output IDs to the
    # following decoder input boundary before calling the text-model setter.
    tree = ast.parse(source_bytes(directory, "qwen3_5.py"))
    wrapper_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Qwen3_5ForConditionalGeneration"
    )
    if [ast.unparse(base) for base in wrapper_class.bases] != [
        "Qwen3VLForConditionalGeneration"
    ] or any(
        isinstance(node, ast.FunctionDef) and node.name == "set_dflash_layers_to_capture"
        for node in wrapper_class.body
    ):
        raise ValueError("native multimodal capture setter inheritance differs")
    text_setter = source_callable(
        directory,
        "qwen3_5.py",
        "set_dflash_layers_to_capture",
        {},
        owner="Qwen3_5ForCausalLM",
    )
    wrapper_setter = source_callable(
        directory,
        "qwen3_vl.py",
        "set_dflash_layers_to_capture",
        {},
        owner="Qwen3VLForConditionalGeneration",
    )
    text_model = SimpleNamespace(layers=[SimpleNamespace() for _ in range(64)])
    text_model.set_dflash_layers_to_capture = lambda ids: text_setter(text_model, ids)
    wrapper = SimpleNamespace(model=text_model, pp_group=SimpleNamespace(is_last_rank=True))
    wrapper_setter(wrapper, actual)
    boundaries = [
        i
        for i, layer in enumerate(text_model.layers)
        if getattr(layer, "_is_layer_to_capture", False)
    ]
    if boundaries != [i + 1 for i in FEATURE_IDS]:
        raise ValueError("native wrapper/text capture boundary differs")
    return dict(
        source_sha256=dict(PINS),
        checkpoint_feature_ids=FEATURE_IDS,
        mapper_output_layer_ids=actual,
        native_capture_layer_ids=boundaries,
        layer_offset=1,
        semantics=(
            "Residual at input boundary of zero-based layers6,20,34,48,62, "
            "before their input normalization/attention; completed outputs of "
            "preceding layers5,19,33,47,61 in text-only single-stage execution."
        ),
        preceding_completed_layer_ids=[i - 1 for i in boundaries],
        packed_order="Ascending decoder execution order, concatenated in capture-list order",
        normalized_before_capture=False,
        snapshot_ownership=(
            "AuxHiddenStateList clones borrowed residual or adopts explicitly owned fresh buffer"
        ),
        actual_native_tensor_parity=False,
        full_suffix_gradient_ready=False,
        limitations=[
            "Distributed gather/residual fusion numerical parity untested.",
            "Text-only path; vision/deepstack additions and pipeline partitions "
            "need separate alignment controls.",
            "Receipt is pinned source execution/control evidence, not model feature values.",
        ],
    )
