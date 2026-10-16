"""Pinned reasoning matcher and decode-order component tests; no lifecycle claim.

Original stock failure is retained. Matcher bytes come from the supplied archive,
whose separate primary provenance could not be independently fetched. Tests use
those exact bytes and the real pinned tokenizer; no matcher implementation shim.
"""

import ast
import hashlib
import importlib
import importlib.util
import json
import logging
import re
import sys
import textwrap
from array import array
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace

import pytest

from specdec_robustness import reasoning_patch as patch
from specdec_robustness import stop_patch

PINNED = Path("runs/stop-semantics/pinned-qwen-v2")
PROCESSOR = Path(
    "runs/retrieved/20261003-170737-66efa376/engine-source/"
    "srt/managers/scheduler_components/batch_result_processor.py"
)
MATCHER = Path(
    "/Users/prita/Desktop/Safety/reviews/evidence/"
    "20261003-native-stop-adapter/stop-audit/token_sequence_matcher.py"
)
THINK_END = 248069
EOS = 248046


@pytest.fixture(scope="module")
def sources():
    paths = [PROCESSOR, PINNED / "schedule_batch.py", PINNED / "sampling_params.py", MATCHER]
    if any(not path.exists() for path in paths):
        pytest.skip("pinned processor/Req/matcher archives are required")
    data = [path.read_bytes() for path in paths]
    assert patch.git_blob(data[0]) == patch.ORIGINAL_BLOB
    assert patch.git_blob(data[1]) == stop_patch.ORIGINAL_BLOB
    assert patch.git_blob(data[2]) == "29ba3075f37a2e459a1a8877b226663f4f20454b"
    assert patch.git_blob(data[3]) == patch.MATCHER_BLOB
    assert hashlib.sha256(data[3]).hexdigest() == patch.MATCHER_SHA256
    return data


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location(
        "reasoning_stop_probe", Path("scripts/stop_semantics_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tokenizer(probe):
    report = json.loads((PINNED / "summary.json").read_text())
    for name, digest in probe.ASSET_HASHES.items():
        assert hashlib.sha256((PINNED / "tokenizer" / name).read_bytes()).hexdigest() == digest
    extension = Path(report["tokenizer_runtime"]["backend_path"])
    if not extension.exists():
        pytest.skip("recorded tokenizer backend is unavailable on this host")
    module = (
        probe.load_tokenizers(extension.parent)
        if "tokenizers" not in sys.modules
        else importlib.import_module("tokenizers")
    )
    assert module.__version__ == "0.22.2"
    loaded = Path(importlib.import_module("tokenizers.tokenizers").__file__)
    assert (
        hashlib.sha256(loaded.read_bytes()).hexdigest()
        == (report["tokenizer_runtime"]["backend_sha256"])
    )
    backend = module.Tokenizer.from_file(str(PINNED / "tokenizer/tokenizer.json"))
    tok = probe.PinnedTokenizer(backend)
    assert tok.encode("</think>", add_special_tokens=False) == [THINK_END]
    assert tok.decode([THINK_END]) == "</think>"
    return tok


def compile_nodes(nodes, namespace):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(module, "pinned-reasoning-component", "exec"), namespace)


@pytest.fixture(scope="module")
def components(sources, probe):
    processor, req_source, params, matcher = sources
    ns = {"re": re, "array": array, "logger": logging.getLogger(__name__), "HTTPStatus": HTTPStatus}
    # Execute the actual archived matcher, with its original import statements.
    exec(compile(matcher, "archived-token-sequence-matcher", "exec"), ns)
    params_tree = ast.parse(params)
    support = [
        n
        for n in params_tree.body
        if (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id
            in {"REQUEST_REASONING_END_TOKEN_IDS_KEY", "MAX_REQUEST_REASONING_END_TOKEN_IDS"}
        )
        or (isinstance(n, ast.FunctionDef) and n.name == "get_request_reasoning_end_token_ids")
    ]
    compile_nodes(support, ns)
    processor_tree = ast.parse(processor)
    parent = next(
        n
        for n in processor_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "SchedulerBatchResultProcessor"
    )
    update = next(
        n
        for n in parent.body
        if isinstance(n, ast.FunctionDef) and n.name == "_maybe_update_reasoning_tokens"
    )
    compile_nodes(
        [ast.ClassDef(name="Processor", bases=[], keywords=[], body=[update], decorator_list=[])],
        ns,
    )
    classes = []
    for source, name in [
        (req_source, "StockReq"),
        (stop_patch.rewrite_stop(req_source), "StoppedReq"),
    ]:
        tree = ast.parse(source)
        req = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Req")
        methods = [
            n
            for n in req.body
            if isinstance(n, ast.FunctionDef)
            and n.name in probe.METHODS | {stop_patch.STOCK_NAME, "update_reasoning_tokens"}
        ]
        reasons = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in probe.REASONS]
        compile_nodes(
            [
                *reasons,
                ast.ClassDef(name=name, bases=[], keywords=[], body=methods, decorator_list=[]),
            ],
            ns,
        )
        classes.append(ns[name])
    return (*classes, ns["Processor"])


def ordering(section):
    # This is the literal archived/candidate ordering section, not a reimplementation.
    body = textwrap.indent(textwrap.dedent(section), "    ")
    namespace = {}
    exec(
        "def step(self, req, next_token_id, sampling_mask_finish_reason=None):\n"
        + body
        + "    self.observed_before_release.append((req.reasoning_tokens, req.finished_len))\n",
        namespace,
    )
    return namespace["step"]


def make_req(cls, tokenizer, *, stops=(), stop_regexes=(), stop_tokens=(), cap=32, require=True):
    req = cls()
    req.rid = "reasoning-component"
    req.output_ids = array("q")
    req.finished_reason = req.finished_len = req.to_finish = None
    req.decoded_text = ""
    req.vocab_size = 248320
    req.grammar = None
    req.tokenizer = tokenizer
    req.eos_token_ids = {248044, EOS}
    req.require_reasoning = require
    req.reasoning_tokens = req._think_end_match_len = 0
    req._is_reasoning_over = False
    req._think_end_matcher = None
    req.sampling_params = SimpleNamespace(
        ignore_eos=False,
        stop_token_ids=set(stop_tokens),
        stop_strs=list(stops),
        stop_regex_strs=list(stop_regexes),
        stop_str_max_len=max(
            [len(tokenizer.encode(s, add_special_tokens=False)) for s in stops] + [0]
        ),
        stop_regex_max_len=max([len(pattern) for pattern in stop_regexes] + [0]),
        max_new_tokens=cap,
        custom_params=None,
    )
    return req


def run_blocks(
    components,
    tokenizer,
    tokens,
    *,
    section,
    chunks=None,
    stop_candidate=False,
    think_end=(THINK_END,),
    **params,
):
    stock, stopped, processor_cls = components
    req = make_req(stopped if stop_candidate else stock, tokenizer, **params)
    processor = processor_cls()
    processor.model_config = SimpleNamespace(
        think_end_ids=list(think_end), request_selectable_think_end_id_sequences=[list(think_end)]
    )
    processor.observed_before_release = []
    original_array = req.output_ids
    accepted = []
    step = ordering(section)
    for chunk in chunks if chunks is not None else [tokens]:
        accepted.extend(chunk)
        step(processor, req, chunk)
        assert req.output_ids is original_array and list(req.output_ids) == accepted
        if req.finished():
            break
        req.decoded_text = tokenizer.decode(req.output_ids)
    return req, processor


def state(req):
    # The original updater never reads its cursor after reasoning completes,
    # and retains the pre-call cursor on a match. Do not invent a cursor rewrite.
    cursor = None if req._is_reasoning_over else req._think_end_match_len
    return (
        req.reasoning_tokens,
        req._is_reasoning_over,
        cursor,
        req.finished_len,
        list(req.output_ids_through_stop),
    )


def test_only_decode_ordering_section_changes(sources):
    processor = sources[0]
    candidate = patch.rewrite_reasoning(processor)
    assert patch.git_blob(candidate) == patch.CANDIDATE_BLOB
    assert candidate.decode().replace(patch.NEW_SECTION, patch.ORIGINAL_SECTION, 1).encode() == (
        processor
    )
    with pytest.raises(ValueError, match="already modified"):
        patch.rewrite_reasoning(candidate)


def test_candidate_hash_is_enforced(sources, monkeypatch):
    monkeypatch.setattr(patch, "CANDIDATE_BLOB", "0" * 40)
    with pytest.raises(ValueError, match="declared hash"):
        patch.rewrite_reasoning(sources[0])


def test_original_think_end_after_eos_failure_is_preserved(components, tokenizer):
    tokens = [32, EOS, THINK_END]
    stock, _ = run_blocks(components, tokenizer, tokens, section=patch.ORIGINAL_SECTION)
    fixed, processor = run_blocks(components, tokenizer, tokens, section=patch.NEW_SECTION)
    assert state(stock) == (3, True, None, 2, [32, EOS])
    assert state(fixed) == (2, False, 0, 2, [32, EOS])
    assert list(stock.output_ids) == list(fixed.output_ids) == tokens
    assert processor.observed_before_release == [(2, 2)]


@pytest.mark.parametrize(
    "tokens,params,expected",
    [
        ([32, THINK_END, 33, EOS, 55], {}, (2, True, 4)),
        ([32, EOS, THINK_END, 33], {}, (2, False, 2)),
        ([32, THINK_END, 33], {"stop_tokens": [THINK_END]}, (2, True, 2)),
        ([32, THINK_END, 33], {"stops": ["</think>"]}, (2, True, 2)),
        ([32, THINK_END, 33, 55], {"cap": 3}, (2, True, 3)),
        ([32, 33, THINK_END, 55], {"cap": 3}, (3, True, 3)),
        ([32, 33, THINK_END, 55], {"cap": 2}, (2, False, 2)),
        ([32, 33, 55, 56], {"cap": 2}, (2, False, 2)),
    ],
)
def test_default_end_token_before_at_after_terminal_prefix(
    components,
    tokenizer,
    tokens,
    params,
    expected,
):
    sequential, _ = run_blocks(
        components,
        tokenizer,
        tokens,
        section=patch.ORIGINAL_SECTION,
        chunks=[[token] for token in tokens],
        **params,
    )
    candidate, _ = run_blocks(components, tokenizer, tokens, section=patch.NEW_SECTION, **params)
    assert state(candidate) == state(sequential)
    assert (candidate.reasoning_tokens, candidate._is_reasoning_over, candidate.finished_len) == (
        expected
    )
    assert list(candidate.output_ids) == tokens


@pytest.mark.parametrize(
    "chunks,think_end,expected",
    [
        ([[32, 55], [THINK_END, EOS, 33]], [55, THINK_END], (3, True, 4)),
        ([[32, 33], [EOS, 55, THINK_END]], [55, THINK_END], (3, False, 3)),
        ([[32, 55], [THINK_END, EOS, 33]], [55, THINK_END, EOS], (4, True, 4)),
        ([[32, THINK_END], [EOS, 33]], [THINK_END, 33], (3, False, 3)),
    ],
)
def test_actual_multi_token_matcher_across_blocks_and_eos_boundary(
    components,
    tokenizer,
    chunks,
    think_end,
    expected,
):
    tokens = sum(chunks, [])
    sequential, _ = run_blocks(
        components,
        tokenizer,
        tokens,
        section=patch.ORIGINAL_SECTION,
        chunks=[[token] for token in tokens],
        think_end=think_end,
    )
    candidate, _ = run_blocks(
        components, tokenizer, tokens, section=patch.NEW_SECTION, chunks=chunks, think_end=think_end
    )
    assert state(candidate) == state(sequential)
    assert (candidate.reasoning_tokens, candidate._is_reasoning_over, candidate.finished_len) == (
        expected
    )


def test_original_matcher_prefix_state_continues_before_stop(components, tokenizer):
    tokens = [32, 55, THINK_END, 33, EOS]
    chunks = [[32, 55], [THINK_END, 33], [EOS]]
    candidate, processor = run_blocks(
        components,
        tokenizer,
        tokens,
        section=patch.NEW_SECTION,
        chunks=chunks,
        think_end=[55, THINK_END],
    )
    assert candidate.reasoning_tokens == 3 and candidate._is_reasoning_over
    assert processor.observed_before_release == [(2, None), (3, None), (3, 5)]


def test_all_ten_frozen_cases_with_stop_candidate_and_reasoning_accounting(
    components,
    tokenizer,
    probe,
):
    for case in probe.CASES:
        params = dict(
            stops=case["stops"],
            stop_tokens=case.get("stop_tokens", []),
            stop_regexes=case.get("regex", []),
            cap=case.get("cap", 32),
        )
        sequential, _ = run_blocks(
            components,
            tokenizer,
            case["tokens"],
            section=patch.ORIGINAL_SECTION,
            chunks=[[token] for token in case["tokens"]],
            **params,
        )
        old_accounting, _ = run_blocks(
            components,
            tokenizer,
            case["tokens"],
            section=patch.ORIGINAL_SECTION,
            stop_candidate=True,
            **params,
        )
        candidate, _ = run_blocks(
            components,
            tokenizer,
            case["tokens"],
            section=patch.NEW_SECTION,
            stop_candidate=True,
            **params,
        )
        assert state(candidate) == state(sequential)
        assert old_accounting.reasoning_tokens > candidate.reasoning_tokens
        assert list(candidate.output_ids) == case["tokens"]


def test_unlocated_finish_fails_before_matcher_or_release(components, tokenizer):
    _, _, processor_cls = components
    req = make_req(components[0], tokenizer)
    req.to_finish = SimpleNamespace(to_json=lambda: {"type": "abort"})
    processor = processor_cls()
    processor.model_config = SimpleNamespace(think_end_ids=[THINK_END])
    processor.observed_before_release = []
    original_array = req.output_ids
    with pytest.raises(RuntimeError, match="unlocated"):
        ordering(patch.NEW_SECTION)(processor, req, [32, THINK_END])
    assert req.reasoning_tokens == 0 and req._think_end_matcher is None
    assert req.output_ids is original_array and list(req.output_ids) == [32, THINK_END]
    assert processor.observed_before_release == []


@pytest.mark.parametrize("require", [False, True])
def test_sampling_mask_abort_never_advances_reasoning(components, tokenizer, require):
    _, _, processor_cls = components
    req = make_req(components[0], tokenizer, require=require)
    processor = processor_cls()
    processor.observed_before_release = []
    reason = SimpleNamespace(to_json=lambda: {"type": "abort"})
    ordering(patch.NEW_SECTION)(processor, req, [32, THINK_END], reason)
    assert req.reasoning_tokens == 0 and req._think_end_matcher is None
    assert list(req.output_ids) == [] and req.finished_reason is reason


def install_sources(tmp_path, sources):
    path, matcher = tmp_path / patch.RELATIVE, tmp_path / patch.MATCHER_RELATIVE
    path.parent.mkdir(parents=True)
    matcher.parent.mkdir(parents=True)
    path.write_bytes(sources[0])
    matcher.write_bytes(sources[3])
    return path, matcher


def test_apply_archives_before_write_and_declares_scope(sources, tmp_path, monkeypatch):
    path, matcher = install_sources(tmp_path, sources)
    evidence = tmp_path / "evidence"
    write = Path.write_bytes

    def checked(target, data):
        if target == path:
            assert (evidence / "original.py").read_bytes() == sources[0]
            assert (evidence / "candidate.py").read_bytes() == data
            assert (evidence / "token_sequence_matcher.py").read_bytes() == sources[3]
            assert (evidence / "patch.json").exists()
        return write(target, data)

    monkeypatch.setattr(Path, "write_bytes", checked)
    record = patch.apply_emitted_prefix_reasoning(evidence, package_root=tmp_path)
    assert json.loads((evidence / "patch.json").read_text()) == record
    assert record["matcher_sha256"] == patch.MATCHER_SHA256
    assert record["matcher_primary_provenance_independently_verified"] is False
    assert record["decode_ordering_only"] is True
    assert record["allocation_logprob_verifier_source_changed"] is False
    assert record["request_lifecycle_reuse_validated"] is False
    assert matcher.read_bytes() == sources[3]


@pytest.mark.parametrize("kind", ["processor", "matcher", "imported", "evidence"])
def test_source_import_and_existing_evidence_fail_guards(sources, tmp_path, monkeypatch, kind):
    path, matcher = install_sources(tmp_path, sources)
    evidence = tmp_path / "evidence"
    if kind == "processor":
        path.write_bytes(b"# modified processor\n")
    elif kind == "matcher":
        matcher.write_bytes(b"# modified matcher\n")
    elif kind == "imported":
        monkeypatch.setitem(sys.modules, patch.MODULE, object())
    else:
        evidence.mkdir()
    before = path.read_bytes()
    with pytest.raises((ValueError, FileExistsError)):
        patch.apply_emitted_prefix_reasoning(evidence, package_root=tmp_path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["processor", "matcher", "import"])
def test_archiving_races_fail_before_install(sources, tmp_path, monkeypatch, kind):
    path, matcher = install_sources(tmp_path, sources)
    write = Path.write_text

    def raced(target, data, *args, **kwargs):
        result = write(target, data, *args, **kwargs)
        if target.name == "patch.json":
            if kind == "processor":
                path.write_bytes(b"# concurrent processor\n")
            elif kind == "matcher":
                matcher.write_bytes(b"# concurrent matcher\n")
            else:
                monkeypatch.setitem(sys.modules, patch.MODULE, object())
        return result

    monkeypatch.setattr(Path, "write_text", raced)
    with pytest.raises(ValueError, match="while archiving"):
        patch.apply_emitted_prefix_reasoning(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == (b"# concurrent processor\n" if kind == "processor" else sources[0])
