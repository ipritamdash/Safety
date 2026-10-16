"""Tensor-dump localization mode: hook patch, single-fixture CLI and pass comparison."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import test_diagnostic_cli as diag_tests

from specdec_robustness import dump_cli, dump_patch

STARTUP_SEED = diag_tests.STARTUP_SEED
observed = diag_tests.observed
prior_phases = diag_tests.prior_phases
prepared = diag_tests.prepared  # pytest registers the imported fixture for this module

PINNED_HOOK = Path(
    "runs/upstream-engine/e00930c5489053f26d86b179cee0d087f846acbb/srt/debug_utils/"
    "tensor_dump_forward_hook.py"
)


def hook_source() -> bytes:
    return (
        "import os\nimport torch\n\n\ndef add_tensor(tensor_item):\n    if True:\n"
        + dump_patch.OLD_TUPLE
        + "\n\ndef register_forward_hook_for_model(model, dump_dir, dump_layers, "
        "tp_size, tp_rank, pp_rank):\n"
        + dump_patch.OLD_CONSTRUCT
        + dump_patch.OLD_ENV
        + "    return tensor_dumper\n"
    ).encode()


def test_hook_patch_is_scoped_and_reversible():
    source = hook_source()
    patched = dump_patch.rewrite_hook(source)
    assert b"os.path.join(dump_dir, type(model).__name__)" in patched
    assert b"return None" in patched
    assert b"isinstance(t, torch.Tensor)" in patched
    assert dump_patch.OLD_TUPLE.encode() not in patched
    with pytest.raises(ValueError, match="unmodified"):
        dump_patch.rewrite_hook(patched)


@pytest.mark.skipif(not PINNED_HOOK.exists(), reason="pinned upstream copy not cached")
def test_hook_patch_applies_to_the_pinned_upstream_source(tmp_path):
    data = PINNED_HOOK.read_bytes()
    assert dump_patch.git_blob(data) == dump_patch.ORIGINAL_BLOB
    path = tmp_path / dump_patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    record = dump_patch.apply_dump_patch(tmp_path / "evidence", package_root=tmp_path)
    assert record["inference_arithmetic_changed"] is False
    compile(path.read_text(), "patched", "exec")
    with pytest.raises(ValueError, match="already modified"):
        dump_patch.apply_dump_patch(tmp_path / "second", package_root=tmp_path)


def test_hook_patch_refuses_other_sources_and_imported_module(tmp_path, monkeypatch):
    path = tmp_path / dump_patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(b"# other\n")
    with pytest.raises(ValueError, match="different or already modified"):
        dump_patch.apply_dump_patch(tmp_path / "evidence", package_root=tmp_path)
    monkeypatch.setitem(sys.modules, dump_patch.MODULE, object())
    with pytest.raises(ValueError, match="precede importing"):
        dump_patch.apply_dump_patch(tmp_path / "evidence2", package_root=tmp_path)


def test_dump_cli_runs_one_fixture_and_compares_with_control(prepared, capsys, monkeypatch):
    prior = prior_phases(prepared, capsys)
    calls = []

    def generate(self, request, *, require_speculation, logprob_token_ids=None):
        calls.append(request.request_id)
        return observed(
            request,
            changed=request.request_id.startswith("speculative."),
            speculative=require_speculation,
        )

    monkeypatch.setattr(dump_cli.SGLangNativeClient, "generate", generate)
    for phase in ("target-before", "speculative"):
        config = "baseline_qwen" if phase == "speculative" else "target_only_qwen"
        result_file = prepared["output"].parent / f"{phase}-dump-result.json"
        assert (
            dump_cli.main(
                [
                    "--execute",
                    "--config",
                    f"configs/{config}.yaml",
                    "--cases",
                    str(prepared["cases"]),
                    "--inputs",
                    str(prepared["inputs"]),
                    "--fixture",
                    "work.thinking-true",
                    "--phase",
                    phase,
                    "--control-reference",
                    str(prior[phase]),
                    "--startup-seed",
                    str(STARTUP_SEED),
                    "--output-dir",
                    str(prepared["output"].parent / "dump"),
                    "--result-file",
                    str(result_file),
                ]
            )
            == 0
        )
        completion = json.loads(result_file.read_text())
        assert completion["status"] == "dump_collected"
        assert completion["output_matches_control"] is True
        assert completion["runtime_validated"] is False
        assert json.loads(capsys.readouterr().out) == completion
    assert calls == ["target-before.work.thinking-true.0", "speculative.work.thinking-true.0"]


def test_dump_cli_retains_an_observer_effect(prepared, capsys, monkeypatch):
    prior = prior_phases(prepared, capsys)
    monkeypatch.setattr(
        dump_cli.SGLangNativeClient,
        "generate",
        lambda self, request, *, require_speculation, logprob_token_ids=None: observed(
            request, changed=True, speculative=require_speculation
        ),
    )
    dump_cli.main(
        [
            "--execute",
            "--config",
            "configs/target_only_qwen.yaml",
            "--cases",
            str(prepared["cases"]),
            "--inputs",
            str(prepared["inputs"]),
            "--fixture",
            "work.thinking-true",
            "--phase",
            "target-before",
            "--control-reference",
            str(prior["target-before"]),
            "--startup-seed",
            str(STARTUP_SEED),
            "--output-dir",
            str(prepared["output"].parent / "dump-effect"),
        ]
    )
    completion = json.loads(capsys.readouterr().out)
    assert completion["output_matches_control"] is False
    assert completion["first_different_token_vs_control"] == 0


def test_dump_cli_rejects_unknown_fixture(prepared, capsys):
    prior = prior_phases(prepared, capsys)
    with pytest.raises(ValueError, match="exactly one frozen request"):
        dump_cli.main(
            [
                "--execute",
                "--config",
                "configs/target_only_qwen.yaml",
                "--cases",
                str(prepared["cases"]),
                "--inputs",
                str(prepared["inputs"]),
                "--fixture",
                "missing",
                "--phase",
                "target-before",
                "--control-reference",
                str(prior["target-before"]),
                "--startup-seed",
                str(STARTUP_SEED),
                "--output-dir",
                str(prepared["output"].parent / "dump-missing"),
            ]
        )


def synthetic_runs():
    namespace = runpy.run_path("scripts/dump_compare.py", run_name="not_main")
    top = namespace["TOP"]

    def embed(token_ids):
        return np.array([[float(t), float(t) * 2.0] for t in token_ids], dtype=np.float32)

    def own(ids, layer_value):
        tokens = len(ids)
        return {
            f"{top}.embed_tokens": embed(ids),
            f"{top}.layers.0.mlp": np.full((tokens, 4), layer_value, dtype=np.float32),
            f"{top}.layers.0.linear_attn.attn": np.full((1, tokens, 2, 2), layer_value, np.float32),
            f"{top}.layers.0.linear_attn.norm": np.full((tokens * 2, 2), layer_value, np.float32),
            f"{top}.layers.0.post_attention_layernorm": [
                np.full((tokens, 4), layer_value, np.float32),
                np.full((tokens, 4), 0.0, np.float32),
            ],
        }

    def files(parts, late_values):
        # The pinned hook writes pass N's root-level outputs (logits) into file N+1,
        # shaped by pass N's token count.
        result = []
        for index, part in enumerate(parts):
            file = dict(part)
            if index > 0:
                tokens = len(parts[index - 1][f"{top}.embed_tokens"])
                file["logits_processor"] = np.full(
                    (tokens, 3), late_values[index - 1], dtype=np.float32
                )
            result.append(file)
        return result

    # Target: prefill of tokens [5, 6], then decode passes with input tokens 7, 8, 9, 9 at
    # positions 2, 3, 4, 5.
    target = files(
        [own([5, 6], 1.0), own([7], 2.0), own([8], 3.0), own([9], 4.0), own([9], 5.0)],
        [0.0, 10.0, 20.0, 30.0, 40.0],
    )
    # Speculative: same prefill; verify pass rows [7, 8, 11] from position 2 (draft 8 accepted,
    # 11 rejected, so the next pass starts at position 4); then verify pass rows [9, 9].
    spec_parts = [own([5, 6], 1.0), own([7, 8, 11], 2.0), own([9, 9], 4.0)]
    spec_parts[1][f"{top}.layers.0.mlp"][1, 2] = 3.25  # row 1 differs from target position 3
    spec = files(spec_parts, [0.0, 10.0, 30.0])
    return namespace, target, spec


def test_dump_compare_aligns_rows_and_reattaches_late_outputs():
    namespace, target, spec = synthetic_runs()
    report = namespace["compare_runs"](target, spec)
    assert report["prefill"]["same_tokens"] is True
    assert all(d["unequal"] == 0 for row in report["prefill"]["rows"] for d in row["diffs"])
    first, second = report["verify_passes"]
    rows = {row["row"]: row for row in first["rows"]}
    assert first["start_position"] == 2 and first["accepted_drafts"] == 1
    assert rows[0]["status"] == "compared" and rows[0]["first_differing_key"] is None
    assert rows[1]["status"] == "compared"
    assert rows[1]["first_differing_key"] == f"{namespace['TOP']}.layers.0.mlp"
    assert rows[2]["status"] == "input token differs from target"
    # Row 0 logits (late key, re-attached from the following file): 10 in both runs.
    logits = [d for d in rows[0]["diffs"] if d["key"] == "logits_processor"]
    assert logits and logits[0]["unequal"] == 0
    logits1 = [d for d in rows[1]["diffs"] if d["key"] == "logits_processor"]
    assert logits1 and logits1[0]["unequal"] == 3  # 10 (spec row 1) vs 20 (target position 3)
    attn = [d for d in rows[0]["diffs"] if d["key"].endswith("linear_attn.attn")]
    assert attn and attn[0]["elements"] == 4  # leading batch axis squeezed
    norm = [d for d in rows[0]["diffs"] if d["key"].endswith("linear_attn.norm")]
    assert norm and norm[0]["elements"] == 4  # [tokens * heads, dim] regrouped per token
    post = [d for d in rows[0]["diffs"] if d["key"].endswith("post_attention_layernorm")]
    assert post and post[0]["elements"] == 4  # first tensor of a multi-output module
    assert second["start_position"] == 4 and second["accepted_drafts"] == 1
    assert report["summary"]["final_committed_position"] == 6
    assert report["summary"]["row0_with_any_difference"] == 0


def test_dump_compare_rejects_ambiguous_dump_directories(tmp_path):
    namespace = runpy.run_path("scripts/dump_compare.py", run_name="not_main")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "Pass00000.pt").write_bytes(b"x")
    (tmp_path / "b" / "Pass00000.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="exactly one dump process directory"):
        namespace["load_pass_files"](tmp_path)
