"""Guarded stopping candidate: pinned CPU methods, real tokenizer and storage.

The frozen diagnostic/oracle are imported without modifying either. Additional
partition/context tests are authored here; no full engine or state-release claim.
"""

import ast
import copy
import hashlib
import importlib
import importlib.util
import json
import logging
import re
import sys
from array import array
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import pytest

from specdec_robustness import stop_patch as patch
from specdec_robustness.stop_reference import earliest_stop

PINNED = Path("runs/stop-semantics/pinned-qwen-v2")


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location(
        "stop_patch_probe", Path("scripts/stop_semantics_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def source():
    path = PINNED / "schedule_batch.py"
    if not path.exists():
        pytest.skip("pinned stopping source archive is required")
    data = path.read_bytes()
    assert patch.git_blob(data) == patch.ORIGINAL_BLOB
    return data


def isolated_req(data, probe):
    """Compile unchanged original helper nodes plus the candidate methods."""
    tree = ast.parse(data)
    req = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Req")
    methods = [
        n
        for n in req.body
        if isinstance(n, ast.FunctionDef) and n.name in probe.METHODS | {patch.STOCK_NAME}
    ]
    reasons = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in probe.REASONS]
    isolated = ast.ClassDef(name="Req", bases=[], keywords=[], body=methods, decorator_list=[])
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *reasons, isolated], type_ignores=[])
    )
    namespace = {
        "array": array,
        "re": re,
        "logger": logging.getLogger(__name__),
        "HTTPStatus": HTTPStatus,
    }
    exec(compile(module, "isolated-stop-patch-test", "exec"), namespace)
    return namespace["Req"]


@pytest.fixture(scope="module")
def classes(source, probe):
    return isolated_req(source, probe), isolated_req(patch.rewrite_stop(source), probe)


@pytest.fixture(scope="module")
def tokenizer(probe):
    if not (PINNED / "summary.json").exists():
        pytest.skip("pinned tokenizer evidence is required")
    report = json.loads((PINNED / "summary.json").read_text())
    for name, expected in probe.ASSET_HASHES.items():
        assert hashlib.sha256((PINNED / "tokenizer" / name).read_bytes()).hexdigest() == expected
    runtime = report["tokenizer_runtime"]
    extension = Path(runtime["backend_path"])
    if not extension.exists():
        pytest.skip("recorded local tokenizer backend is unavailable on this host")
    assert hashlib.sha256(extension.read_bytes()).hexdigest() == runtime["backend_sha256"]
    assert (
        hashlib.sha256((PINNED / "tokenizer" / extension.name).read_bytes()).hexdigest()
        == (runtime["backend_sha256"])
    )
    if "tokenizers" not in sys.modules:
        module = probe.load_tokenizers(extension.parent)
    else:
        module = importlib.import_module("tokenizers")
    assert module.__version__ == "0.22.2"
    loaded = Path(importlib.import_module("tokenizers.tokenizers").__file__)
    assert hashlib.sha256(loaded.read_bytes()).hexdigest() == runtime["backend_sha256"]
    backend = module.Tokenizer.from_file(str(PINNED / "tokenizer/tokenizer.json"))
    return probe.PinnedTokenizer(backend)


def make_req(cls, tokenizer, case, *, leading=()):
    req = cls()
    req.rid = case["name"]
    req.output_ids = array("q", leading)
    req.finished_reason = req.finished_len = req.to_finish = None
    req.decoded_text = tokenizer.decode(leading)
    req.vocab_size = 248320
    req.grammar = None
    req.eos_token_ids = {248044, 248046}
    req.tokenizer = tokenizer
    req.sampling_params = SimpleNamespace(
        ignore_eos=False,
        stop_token_ids=set(case.get("stop_tokens", [])),
        stop_strs=case["stops"],
        stop_regex_strs=case.get("regex", []),
        stop_str_max_len=max(
            [len(tokenizer.encode(t, add_special_tokens=False)) for t in case["stops"]] + [0]
        ),
        stop_regex_max_len=max([len(t) for t in case.get("regex", [])] + [0]),
        max_new_tokens=case.get("cap", 32) + len(leading),
    )
    return req


def verdict(req):
    return {
        "reason": req.finished_reason.to_json() if req.finished_reason else None,
        "finished_len": req.finished_len,
        "output_ids_through_stop": list(req.output_ids_through_stop),
    }


def reference(tokenizer, case, leading):
    tokens = list(leading) + case["tokens"]
    prefixes = [tokenizer.decode(tokens[:i]) for i in range(1, len(tokens) + 1)]
    return earliest_stop(
        tokens,
        prefixes,
        stop_strings=case["stops"],
        stop_regexes=case.get("regex", []),
        stop_token_ids=case.get("stop_tokens", []),
        eos_token_ids=[248044, 248046],
        max_new_tokens=case.get("cap", 32) + len(leading),
        vocab_size=248320,
    )


def test_rewrite_preserves_every_other_node_and_stock_method(source):
    candidate = patch.rewrite_stop(source)
    assert patch.git_blob(candidate) == patch.CANDIDATE_BLOB
    before, after = ast.parse(source), ast.parse(candidate)
    before_req = next(n for n in before.body if isinstance(n, ast.ClassDef) and n.name == "Req")
    after_req = next(n for n in after.body if isinstance(n, ast.ClassDef) and n.name == "Req")
    original = next(
        n
        for n in before_req.body
        if isinstance(n, ast.FunctionDef) and n.name == "update_finish_state"
    )
    preserved = copy.deepcopy(
        next(
            n
            for n in after_req.body
            if isinstance(n, ast.FunctionDef) and n.name == patch.STOCK_NAME
        )
    )
    preserved.name = original.name
    assert ast.dump(original) == ast.dump(preserved)
    before_req.body.remove(original)
    after_req.body = [
        n
        for n in after_req.body
        if not isinstance(n, ast.FunctionDef)
        or n.name not in {"update_finish_state", patch.STOCK_NAME}
    ]
    assert ast.dump(before) == ast.dump(after)
    with pytest.raises(ValueError, match="already modified"):
        patch.rewrite_stop(candidate)


def test_declared_candidate_hash_is_enforced(source, monkeypatch):
    monkeypatch.setattr(patch, "CANDIDATE_BLOB", "0" * 40)
    with pytest.raises(ValueError, match="declared hash"):
        patch.rewrite_stop(source)


def test_real_tokenizer_all_ten_cases_and_unchanged_stock_failure_gate(classes, tokenizer, probe):
    stock, candidate = classes
    original = [probe.evaluate_case(stock, tokenizer, c) for c in probe.CASES]
    patched = [probe.evaluate_case(candidate, tokenizer, c) for c in probe.CASES]
    assert len(original) == len(patched) == 10
    assert sum(not r["block_matches_oracle"] for r in original) == 5
    assert all(r["sequential_matches_oracle"] for r in original)
    assert all(r["sequential_matches_oracle"] and r["block_matches_oracle"] for r in patched)
    assert [r["sequential"] for r in original] == [r["sequential"] for r in patched]
    for row in patched:
        assert row["accepted_block"]["stored_output_ids"] == row["case"]["tokens"]
    assert sum(bool(c.get("control")) for c in probe.CASES) == 5


def ordered_partitions(tokens):
    """Every placement of a boundary between tokens, in a fixed bitmask order."""
    for mask in range(1 << (len(tokens) - 1)):
        chunks, start = [], 0
        for i in range(1, len(tokens)):
            if mask & (1 << (i - 1)):
                chunks.append(tokens[start:i])
                start = i
        yield [*chunks, tokens[start:]]


@pytest.mark.parametrize("leading_count", [0, 9])
def test_all_ordered_partitions_with_previous_prefix_and_truncated_tails(
    classes,
    tokenizer,
    probe,
    leading_count,
):
    stock, candidate = classes
    leading = [32] * leading_count
    checked = 0
    for case in probe.CASES:
        expected = reference(tokenizer, case, leading)
        sequential = make_req(stock, tokenizer, case, leading=leading)
        for token in case["tokens"]:
            sequential.output_ids.append(token)
            sequential.update_finish_state(1)
            if sequential.finished():
                break
            sequential.decoded_text = tokenizer.decode(sequential.output_ids)
        assert verdict(sequential) == expected
        for chunks in ordered_partitions(case["tokens"]):
            req = make_req(candidate, tokenizer, case, leading=leading)
            original_array = req.output_ids
            accepted = list(leading)
            for chunk in chunks:
                req.output_ids.extend(chunk)
                accepted.extend(chunk)
                req.update_finish_state(len(chunk))
                assert req.output_ids is original_array
                assert req.output_ids.typecode == "q" and list(req.output_ids) == accepted
                if req.finished():
                    break
                req.decoded_text = tokenizer.decode(req.output_ids)
            assert verdict(req) == expected
            checked += 1
    assert checked == 110


def test_partial_previous_prefix_uses_encoded_window_and_stock_tail_calls(classes, tokenizer):
    _, candidate = classes
    case = {"name": "cross-block-EARLY", "tokens": [8662, 33], "stops": ["EARLY"]}
    leading = [32] * 9 + [19910]
    req = make_req(candidate, tokenizer, case, leading=leading)
    assert req.sampling_params.stop_str_max_len == 2
    req.output_ids.extend(case["tokens"])
    original_array = req.output_ids
    calls = []
    original_tail = req.tail_str

    def tail(new_accepted_len=1):
        calls.append(
            (new_accepted_len, req._stop_match_tail_len(new_accepted_len), list(req.output_ids))
        )
        return original_tail(new_accepted_len)

    req.tail_str = tail
    req.update_finish_state(2)
    assert req.output_ids is original_array and list(req.output_ids) == leading + case["tokens"]
    assert calls == [(1, 3, leading + [8662])]
    assert verdict(req) == reference(tokenizer, case, leading)


@pytest.mark.parametrize("new_len", [-1, 0, 1])
@pytest.mark.parametrize("decoded_text", ["", "STOP"])
def test_singleton_zero_and_existing_decoded_text_are_exact_stock_semantics(
    classes,
    tokenizer,
    new_len,
    decoded_text,
):
    case = {"name": "singleton", "tokens": [32, 33], "stops": ["STOP"]}
    before, after = [make_req(cls, tokenizer, case) for cls in classes]
    for req in (before, after):
        req.output_ids.extend(case["tokens"])
        req.decoded_text = decoded_text
        original_array = req.output_ids
        req.update_finish_state(new_len)
        assert req.output_ids is original_array
    assert verdict(before) == verdict(after)
    assert before.to_finish is after.to_finish is None


def test_already_finished_call_is_unchanged_even_with_unsupported_state(classes, tokenizer):
    case = {"name": "finished", "tokens": [32, 33], "stops": []}
    before, after = [make_req(cls, tokenizer, case) for cls in classes]
    reason = SimpleNamespace(to_json=lambda: {"type": "stop", "matched": 32})
    abort = object()
    for req in (before, after):
        req.output_ids.extend(case["tokens"])
        req.finished_reason, req.finished_len = reason, 1
        req.to_finish, req.grammar = abort, object()
        original_array = req.output_ids
        req.update_finish_state(2)
        assert req.output_ids is original_array and req.finished_reason is reason
        assert req.to_finish is abort and list(req.output_ids) == case["tokens"]
    assert verdict(before) == verdict(after)


@pytest.mark.parametrize(
    "state,error",
    [
        ({"grammar": object()}, "grammar/abort"),
        ({"to_finish": object()}, "grammar/abort"),
        ({"finished_len": 1}, "unfinished position"),
        ({"decoded_text": "STOP"}, "prior decoded stop"),
        ({"output_ids": [32, 33]}, "array"),
        ({"output_ids": array("i", [32, 33])}, "array"),
        ({"output_ids": array("q", [-1, 33])}, "invalid token"),
        ({"output_ids": array("q", [32, 248320])}, "invalid token"),
        ({"vocab_size": None}, "invalid token"),
    ],
)
def test_unsupported_block_state_fails_before_mutation(classes, tokenizer, state, error):
    case = {"name": "unsupported", "tokens": [32, 33], "stops": ["STOP"]}
    req = make_req(classes[1], tokenizer, case)
    req.output_ids.extend(case["tokens"])
    req.__dict__.update(state)
    before = req.__dict__.copy()
    ids = list(req.output_ids)
    with pytest.raises(RuntimeError, match=error):
        req.update_finish_state(2)
    assert req.__dict__ == before and list(req.output_ids) == ids


@pytest.mark.parametrize(
    "budget,new_len,leading",
    [
        (0, 2, []),
        (1, 2, [32]),
        (32, 4, []),
        (32, 2.5, []),
    ],
)
def test_unsupported_budget_or_accepted_length_is_atomic(
    classes,
    tokenizer,
    budget,
    new_len,
    leading,
):
    case = {"name": "bounds", "tokens": [32, 33], "stops": []}
    req = make_req(classes[1], tokenizer, case, leading=leading)
    req.output_ids.extend(case["tokens"])
    req.sampling_params.max_new_tokens = budget
    original_array = req.output_ids
    with pytest.raises(RuntimeError, match="budget|accepted length"):
        req.update_finish_state(new_len)
    assert req.output_ids is original_array and list(req.output_ids) == leading + case["tokens"]
    assert req.finished_reason is req.finished_len is None


def test_no_stop_block_keeps_complete_storage_and_unfinished_state(classes, tokenizer):
    case = {"name": "unfinished", "tokens": [32, 33, 55], "stops": []}
    req = make_req(classes[1], tokenizer, case, leading=[32] * 9)
    original_array = req.output_ids
    req.output_ids.extend(case["tokens"])
    req.update_finish_state(3)
    assert req.output_ids is original_array and list(req.output_ids) == [32] * 9 + case["tokens"]
    assert req.finished_reason is req.finished_len is None


@pytest.mark.parametrize("kind", ["abort", "grammar"])
def test_singleton_external_abort_and_grammar_keep_stock_semantics(classes, tokenizer, kind):
    case = {"name": "singleton-state", "tokens": [32], "stops": []}
    reason = SimpleNamespace(to_json=lambda: {"type": "abort", "message": "external"})
    reqs = [make_req(cls, tokenizer, case) for cls in classes]
    for req in reqs:
        req.output_ids.extend(case["tokens"])
        if kind == "abort":
            req.to_finish = reason
        else:
            req.grammar = SimpleNamespace(is_terminated=lambda: True)
        original_array = req.output_ids
        req.update_finish_state(1)
        assert req.output_ids is original_array
    assert verdict(reqs[0]) == verdict(reqs[1]) and reqs[0].to_finish is reqs[1].to_finish


def test_unlocated_regex_abort_is_not_relabelled_or_given_a_guessed_position(classes, tokenizer):
    case = {"name": "invalid-regex", "tokens": [32, 33], "stops": [], "regex": ["["]}
    req = make_req(classes[1], tokenizer, case)
    req.output_ids.extend(case["tokens"])
    original_array = req.output_ids
    with pytest.raises(RuntimeError, match="unlocated finish"):
        req.update_finish_state(2)
    assert req.output_ids is original_array and list(req.output_ids) == case["tokens"]
    assert req.finished_reason is req.finished_len is None


def test_unexpected_singleton_failure_restores_full_storage_and_finish_state(classes, tokenizer):
    case = {"name": "unexpected", "tokens": [32, 33], "stops": []}
    req = make_req(classes[1], tokenizer, case)
    req.output_ids.extend(case["tokens"])
    original_array = req.output_ids

    def failing(_):
        req.finished_reason, req.finished_len = object(), 1
        raise LookupError("backend failure remains loud")

    req._check_token_based_finish = failing
    with pytest.raises(LookupError, match="backend failure"):
        req.update_finish_state(2)
    assert req.output_ids is original_array and list(req.output_ids) == case["tokens"]
    assert req.finished_reason is req.finished_len is req.to_finish is None


def test_apply_archives_before_write_and_declares_unvalidated_state_paths(source, tmp_path):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "evidence"
    result = patch.apply_accepted_block_stopping(evidence, package_root=tmp_path)
    assert (evidence / "original.py").read_bytes() == source
    assert (evidence / "candidate.py").read_bytes() == path.read_bytes()
    assert json.loads((evidence / "patch.json").read_text()) == result
    assert result["singleton_method_preserved"] is True
    assert result["stored_output_array_identity_preserved"] is True
    assert result["full_model_validated"] is False
    assert result["scheduler_release_reuse_tested"] is False
    assert result["actual_request_lifecycle_validated"] is False
    assert result["verifier_state_frontier_validated"] is False
    assert result["global_rng_parity_validated"] is False
    assert result["streaming_logprob_hidden_state_mamba_validated"] is False
    with pytest.raises(ValueError, match="already modified"):
        patch.apply_accepted_block_stopping(tmp_path / "second", package_root=tmp_path)
    assert not (tmp_path / "second").exists()


def test_refuses_different_source_and_imported_module_before_writing(tmp_path, monkeypatch):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(b"# unrelated source\n")
    with pytest.raises(ValueError, match="different or already modified"):
        patch.apply_accepted_block_stopping(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == b"# unrelated source\n" and not (tmp_path / "evidence").exists()
    monkeypatch.setitem(sys.modules, patch.MODULE, object())
    with pytest.raises(ValueError, match="precede importing"):
        patch.apply_accepted_block_stopping(tmp_path / "evidence", package_root=tmp_path)


def test_existing_evidence_is_not_overwritten(source, tmp_path):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    with pytest.raises(FileExistsError):
        patch.apply_accepted_block_stopping(evidence, package_root=tmp_path)
    assert path.read_bytes() == source


@pytest.mark.parametrize("race", ["import", "source"])
def test_archive_races_refuse_installation(source, tmp_path, monkeypatch, race):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    write_text = Path.write_text

    def raced_write(self, data, *args, **kwargs):
        result = write_text(self, data, *args, **kwargs)
        if self.name == "patch.json":
            if race == "import":
                monkeypatch.setitem(sys.modules, patch.MODULE, object())
            else:
                path.write_bytes(b"# concurrent source mutation\n")
        return result

    monkeypatch.setattr(Path, "write_text", raced_write)
    with pytest.raises(ValueError, match="imported while archiving|changed while archiving"):
        patch.apply_accepted_block_stopping(tmp_path / "evidence", package_root=tmp_path)
    assert (tmp_path / "evidence/original.py").read_bytes() == source
    assert path.read_bytes() == (source if race == "import" else b"# concurrent source mutation\n")
