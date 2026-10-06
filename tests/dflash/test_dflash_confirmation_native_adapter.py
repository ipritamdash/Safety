"""CPU native-map/real renderer controls; no model process or GPU execution."""

import importlib
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("dflash_confirmation_native_adapter")


@pytest.fixture
def cpu_driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tests").resolve()))
    return importlib.import_module("test_dflash_confirmation_driver")


def frozen(m, cpu_driver, tmp_path):
    return cpu_driver.frozen_fixture(m.driver, tmp_path)[2]


def owned(m, document, tmp_path, monkeypatch):
    names = {"scripts/dflash_confirmation_native_adapter.py"}
    monkeypatch.setattr(m, "required_sources", lambda: names)
    monkeypatch.setattr(m.development, "required_sources", lambda: set())
    life = m.NativeLifecycle(
        inputs=m.batch.canonical(document),
        source_pins={n: m.driver.sha(Path(n).read_bytes()) for n in names},
        output=tmp_path / "native",
        renderer=SimpleNamespace(
            verify=lambda cases: None,
            receipt=dict(
                asset_sha256=document["proposal"]["tokenizer"]["asset_sha256"],
                template_kwargs=m.TEMPLATE_KWARGS,
            ),
        ),
    )
    return life


def test_confirmation_map_replaces_only_requests_and_cases(m, cpu_driver, tmp_path, monkeypatch):
    document = frozen(m, cpu_driver, tmp_path)
    life = owned(m, document, tmp_path, monkeypatch)
    receipt = life.validate_confirmation(document, time.monotonic() + 30)
    assert receipt["inputs_sha256"] == m.driver.sha(m.batch.canonical(document))
    assert len(life.requests) == 30 and len(life.cases) == 10
    assert life.document == document["proposal"]
    assert life.confirmation_validated is True
    old = [r for r in life.document["development_execution"]["manifest"] if r["warmup"]]
    assert [r for r in life.requests.values() if r["warmup"]] == old
    assert len(life.applied) == 0 and life.server is None


def test_fresh_case_verification_failure_before_prepare(m, cpu_driver, tmp_path, monkeypatch):
    document = frozen(m, cpu_driver, tmp_path)
    life = owned(m, document, tmp_path, monkeypatch)
    error = ValueError("real renderer mismatch fixture")

    def verify(cases):
        raise error

    life.renderer.verify = verify
    with pytest.raises(ValueError) as caught:
        life.validate_confirmation(document, time.monotonic() + 30)
    assert caught.value is error and life.confirmation_validated is False
    with pytest.raises(ValueError, match="must be verified"):
        life.prepare(time.monotonic() + 30)
    assert life.server is None


def test_changed_source_bytes_archived_before_rejection(m, cpu_driver, tmp_path, monkeypatch):
    document = frozen(m, cpu_driver, tmp_path)
    life = owned(m, document, tmp_path, monkeypatch)
    name = next(iter(life.confirmation_source_pins))
    life.confirmation_source_pins[name] = "0" * 64
    with pytest.raises(ValueError, match="source changed"):
        life.validate_confirmation(document, time.monotonic() + 30)
    assert (life.output / "confirmation-source" / name).read_bytes() == Path(name).read_bytes()
    assert life.server is None


def test_native_prepare_exercises_actual_returned_tokenizer(m, cpu_driver, tmp_path, monkeypatch):
    document = frozen(m, cpu_driver, tmp_path)
    life = owned(m, document, tmp_path, monkeypatch)
    life.validate_confirmation(document, time.monotonic() + 30)
    calls = []

    def prepare(self, deadline):
        calls.append("parent original prepare")
        self.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: SimpleNamespace(ids=[999]))

    monkeypatch.setattr(m.development.NativeLifecycle, "prepare", prepare)
    with pytest.raises(ValueError, match="installed native tokenizer"):
        life.prepare(time.monotonic() + 30)
    assert calls == ["parent original prepare"]
    assert life.server is None


def test_native_session_accepts_fresh_map_raw_success_and_counter_schema(
    m, cpu_driver, tmp_path, monkeypatch
):
    document = frozen(m, cpu_driver, tmp_path)
    life = owned(m, document, tmp_path, monkeypatch)
    life.validate_confirmation(document, time.monotonic() + 30)
    row = next(r for r in document["manifest"] if not r["warmup"] and r["phase"] == "speculative")
    request = m.driver.NativeTaskRequest(
        row["id"], tuple(life.cases[row["case_id"]]["input_ids"]), protocol="target_greedy"
    )
    text = m.driver.confirmation_tasks(document["proposal"])[row["task_id"]].prompt.reference
    body = m.batch.canonical(
        dict(
            text=text,
            output_ids=[12, 248046],
            prompt_token_ids=list(request.input_ids),
            meta_info=dict(
                id=request.request_id,
                prompt_tokens=len(request.input_ids),
                completion_tokens=2,
                finish_reason=dict(type="stop", matched=248046),
                spec_verify_ct=1,
                spec_num_correct_drafts=1,
                spec_num_proposed_drafts=7,
            ),
        )
    )
    folder = tmp_path / "session"
    folder.mkdir()
    session = m.development.NativeSession(life, "speculative", folder)
    life.session = session
    life.server = SimpleNamespace(pid=123)
    life.tokenizer = SimpleNamespace(decode=lambda *a, **kw: text)

    @contextmanager
    def response(*args):
        yield SimpleNamespace(status=200)

    monkeypatch.setattr(m.development, "open_response", response)
    monkeypatch.setattr(
        m.development, "read_body", lambda response, deadline, chunks: chunks.append(body)
    )
    result = session.generate(request, time.monotonic() + 30)
    assert result.body == body and result.http_status == 200
    parsed = m.batch.parse_greedy_result(result, request, True)
    assert parsed.spec_num_proposed_drafts == 7
    assert (folder / (request.request_id + "-native-response.body")).read_bytes() == body
    with pytest.raises(ValueError, match="duplicate"):
        session.generate(request, time.monotonic() + 30)


def test_same_inherited_cleanup_and_gc_implementation(m):
    assert m.NativeLifecycle.stop is m.development.NativeLifecycle.stop
    assert m.NativeLifecycle.idle is m.development.NativeLifecycle.idle
    assert m.NativeLifecycle.confirm_gc is m.development.NativeLifecycle.confirm_gc
    assert m.NativeLifecycle.start is m.development.NativeLifecycle.start


def test_real_cpu_renderer_with_portable_hash_verified_assets(m, tmp_path, monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    pytest.importorskip("jinja2")
    tok = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"hello": 0, "[UNK]": 1}, unk_token="[UNK]")
    )
    raw = {
        "tokenizer.json": tok.to_str().encode(),
        "tokenizer_config.json": m.batch.canonical(
            dict(chat_template="{{ messages[0]['content'] }}")
        ),
        "config.json": m.batch.canonical(dict(text_config=dict(vocab_size=248320))),
        "generation_config.json": m.batch.canonical(dict(eos_token_id=[248046, 248044])),
    }
    for name, data in raw.items():
        (tmp_path / name).write_bytes(data)
    monkeypatch.setattr(
        m.suffix, "ASSET_HASHES", {name: m.driver.sha(data) for name, data in raw.items()}
    )
    renderer = m.Renderer(tmp_path)
    case = renderer.render([dict(role="user", content="hello")])
    assert case["rendered_text"] == "hello" and case["input_ids"] == [0]
    renderer.verify([case])
    case["input_ids"] = [1]
    with pytest.raises(ValueError, match="render/text/IDs"):
        renderer.verify([case])


def test_early_template_reread_is_rehashed(m, tmp_path, monkeypatch):
    path = tmp_path / "tokenizer_config.json"
    path.write_bytes(b"changed")
    monkeypatch.setattr(
        m.suffix,
        "load",
        lambda directory: SimpleNamespace(
            receipt=dict(resolved_paths={"tokenizer_config.json": str(path)})
        ),
    )
    with pytest.raises(ValueError, match="asset changed"):
        m.Renderer(tmp_path)


def test_expanded_work_bound_rejected_before_renderer(m, tmp_path, monkeypatch):
    monkeypatch.setattr(m, "Renderer", lambda *args: pytest.fail("renderer called"))
    with pytest.raises(ValueError, match="work bound"):
        m.run(
            b"{}",
            source_pins={},
            expected_inputs_sha256=m.driver.sha(b"{}"),
            reference_root=tmp_path,
            independent_audit=tmp_path / "audit",
            output=tmp_path / "out",
            deadline=time.monotonic() + 751,
        )
    assert not (tmp_path / "out").exists()


def test_outer_native_failure_survives_marker_write_error(m, tmp_path, monkeypatch):
    names = {"scripts/dflash_confirmation_native_adapter.py"}
    monkeypatch.setattr(m, "required_sources", lambda: names)
    monkeypatch.setattr(m.driver, "required_sources", lambda: names)
    pins = {n: m.driver.sha(Path(n).read_bytes()) for n in names}
    monkeypatch.setattr(m, "Renderer", lambda *args: SimpleNamespace(counter=lambda text: 0))

    class Lifecycle:
        def __init__(self, **kwargs):
            kwargs["output"].mkdir(parents=True)

    monkeypatch.setattr(m, "NativeLifecycle", Lifecycle)
    error = RuntimeError("native driver fixture")

    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr(m.driver, "run", run)
    monkeypatch.setattr(
        m.batch, "write", lambda *args: (_ for _ in ()).throw(OSError("marker disk failure"))
    )
    with pytest.raises(RuntimeError) as caught:
        m.run(
            b"{}",
            source_pins=pins,
            expected_inputs_sha256=m.driver.sha(b"{}"),
            reference_root=tmp_path,
            independent_audit=tmp_path / "audit",
            output=tmp_path / "out",
            deadline=time.monotonic() + 30,
        )
    assert caught.value is error
    if hasattr(error, "__notes__"):
        assert any("marker disk failure" in x for x in error.__notes__)


def test_native_prepare_success_verifies_all10_cached_cases(m, cpu_driver, tmp_path, monkeypatch):
    document = frozen(m, cpu_driver, tmp_path)
    life = owned(m, document, tmp_path, monkeypatch)
    life.validate_confirmation(document, time.monotonic() + 30)
    calls = []
    ids = {c["rendered_text"]: c["input_ids"] for c in document["rendered_cases"]}

    def encode(text, add_special_tokens):
        calls.append((text, add_special_tokens))
        return SimpleNamespace(ids=ids[text])

    def prepare(self, deadline):
        self.tokenizer = SimpleNamespace(encode=encode)

    monkeypatch.setattr(m.development.NativeLifecycle, "prepare", prepare)
    life.prepare(time.monotonic() + 30)
    assert len(calls) == 10 and all(special is False for _, special in calls)


def test_inherited_gc_accepts_only_verbatim_two_warmups(m, cpu_driver, tmp_path, monkeypatch):
    document = frozen(m, cpu_driver, tmp_path)
    life = owned(m, document, tmp_path, monkeypatch)
    life.validate_confirmation(document, time.monotonic() + 30)
    phase = "target_before"
    warmed = {r["id"] for r in document["manifest"] if r["phase"] == phase and r["warmup"]}
    session = SimpleNamespace(phase=phase, seen=warmed)
    life.session = session
    calls = []
    monkeypatch.setattr(
        m.development.measurement,
        "confirm_startup_gc",
        lambda **kwargs: calls.append(kwargs) or dict(gc_endpoint_accepted=True),
    )
    assert life.confirm_gc(session, phase, time.monotonic() + 30, tmp_path) == dict(
        gc_endpoint_accepted=True
    )
    assert len(calls) == 1
    session.seen.add(
        next(r["id"] for r in document["manifest"] if r["phase"] == phase and not r["warmup"])
    )
    with pytest.raises(ValueError, match="warmups only"):
        life.confirm_gc(session, phase, time.monotonic() + 30, tmp_path)
    assert len(calls) == 1
