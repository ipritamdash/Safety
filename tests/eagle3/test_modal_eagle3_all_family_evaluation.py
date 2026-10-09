"""CPU allocation and immutable-stage guards; no native result claims."""

import hashlib
import json
import time
from decimal import Decimal

import modal_eagle3_all_family_evaluation as pilot
import modal_eagle3_original_evaluation as original
import pytest


@pytest.fixture(autouse=True, params=[pilot, original], ids=["arithmetic", "original"])
def transport_variant(request, monkeypatch):
    monkeypatch.setattr(__import__(__name__, fromlist=["pilot"]), "pilot", request.param)


def allocation():
    rates = dict(
        gpu_per_second=".001097",
        cpu_per_core_second=".0000131",
        memory_per_GiB_second=".00000222",
        volume_per_GiB_month=".09",
        egress_per_GiB=".04",
    )
    seconds = pilot.RESOURCES["platform_seconds"] + pilot.RESOURCES["startup_seconds"] + 2
    envelope = Decimal(seconds) * (
        Decimal(".001097") + 4 * Decimal(".0000131") + 64 * Decimal(".00000222")
    ) + Decimal(".13")
    values = dict(
        identity=dict(profile=pilot.PROFILE, authenticated_workspace=pilot.PROFILE),
        model_cache=dict(
            object_id="vo-Test123",
            profile=pilot.PROFILE,
            workspace=pilot.PROFILE,
            volume_name="test-models",
        ),
        claims=dict(claim=pilot.CLAIM, local_occupied=False, remote_occupied=False),
        billing=[],
        jobs=[],
        rates=rates,
        calculation=dict(
            reserved_total_before_usd="1", retained_reserves_usd="1", maximum_usd=str(envelope)
        ),
    )
    evidence = {k: json.dumps(v).encode() for k, v in values.items()}
    review = dict(
        profile=pilot.PROFILE,
        workspace=pilot.PROFILE,
        cache_id="vo-Test123",
        checked_unix=time.time(),
        manifest_sha256="a" * 64,
        allowance_usd=29,
        reserved_total_before_usd=1,
        maximum_usd=pilot.MAXIMUM_USD,
        evidence={k: hashlib.sha256(v).hexdigest() for k, v in evidence.items()},
    )
    binding = dict(
        object_id="vo-Test123",
        volume_name="test-models",
        receipt_sha256=hashlib.sha256(evidence["model_cache"]).hexdigest(),
    )
    return review, evidence, binding


def test_admission_binds_actual_usage_and_resources():
    review, evidence, binding = allocation()
    pilot.admit(review, "a" * 64, evidence, binding)


@pytest.mark.parametrize("kind", ["billing", "maximum", "claim", "jobs", "age", "rate", "reserve"])
def test_admission_rejects_understated_or_occupied_allowance(kind):
    review, evidence, binding = allocation()
    if kind == "age":
        review["checked_unix"] -= 601
    else:
        key = {
            "maximum": "calculation",
            "claim": "claims",
            "rate": "rates",
            "reserve": "calculation",
        }.get(kind, kind)
        value = json.loads(evidence[key])
        if kind == "billing":
            value.append(dict(cost="26"))
        elif kind == "maximum":
            value["maximum_usd"] = "-1"
        elif kind == "reserve":
            value["retained_reserves_usd"] = "-1"
        elif kind == "claim":
            value["remote_occupied"] = True
        elif kind == "jobs":
            value = [dict(tasks="1")]
        elif kind == "rate":
            value["gpu_per_second"] = ".1"
        evidence[key] = json.dumps(value).encode()
        review["evidence"][key] = hashlib.sha256(evidence[key]).hexdigest()
    with pytest.raises(ValueError):
        pilot.admit(review, "a" * 64, evidence, binding)


def test_bootstrap_passes_original_clock_to_frozen_worker(tmp_path, monkeypatch):
    path = tmp_path / "bundle/source/scripts" / pilot.MODULE_NAME
    path.parent.mkdir(parents=True)
    path.write_text('def run_worker(a,b,c,d,*,started):\n    return {"started":started,"run":b}\n')
    monkeypatch.setattr(pilot, "REMOTE", tmp_path)
    before = time.monotonic()
    result = pilot.worker("digest", "run", {}, {})
    assert before <= result["started"] <= time.monotonic()
    assert result["run"] == "run"
    import inspect

    assert "started" in inspect.signature(pilot.run_worker).parameters


def make_stage(tmp_path, monkeypatch):
    import eagle3_evaluation_inputs

    models = {
        role: dict(
            path="/models/" + role,
            files={"weights": dict(bytes=1, sha256=hashlib.sha256(b"x").hexdigest())},
        )
        for role in ("target", "draft")
    }
    adapter = {role + "_files": model["files"] for role, model in models.items()}
    construction = {m: dict(adapter=adapter) for m in ("mistletoe", "adsd")}
    monkeypatch.setattr(
        eagle3_evaluation_inputs,
        "load_all_family_parent",
        lambda _: dict(
            config=dict(
                construction=construction, configuration_adapted=dict(construction=construction)
            )
        ),
    )
    receipt = dict(
        schema="eagle3-account-model-cache-v1",
        profile=pilot.PROFILE,
        workspace=pilot.PROFILE,
        volume_name="new-models",
        object_id="vo-New123",
        models=models,
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "model-cache-receipt.json").write_bytes(pilot.transport.canonical(receipt))
    binding = {k: receipt[k] for k in ("profile", "workspace", "volume_name", "object_id")}
    binding["receipt_sha256"] = pilot.sha(bundle / "model-cache-receipt.json")
    protocol = dict(
        cache_binding=binding,
        resources={k: pilot.RESOURCES[k] for k in ("work_seconds", "platform_seconds")},
        parent_manifest=dict(
            archive_root=str(pilot.REMOTE / "bundle/parent"),
            audit_path=str(pilot.REMOTE / "bundle/parent/audit.json"),
        ),
    )
    (bundle / "protocol.json").write_bytes(pilot.transport.canonical(protocol))
    manifest = dict(
        schema=pilot.STAGE_SCHEMA,
        cache_binding=binding,
        protocol_sha256=pilot.sha(bundle / "protocol.json"),
        files=pilot.transport.inventory(tmp_path, time.monotonic() + 10),
    )
    (tmp_path / "manifest.json").write_bytes(pilot.transport.canonical(manifest))
    return manifest, protocol


def test_new_account_binding_and_complete_stage(tmp_path, monkeypatch):
    make_stage(tmp_path, monkeypatch)
    digest = pilot.sha(tmp_path / "manifest.json")
    pilot.verify(tmp_path, digest)
    (tmp_path / "extra").write_text("unfrozen")
    with pytest.raises(ValueError, match="inventory"):
        pilot.verify(tmp_path, digest)


@pytest.mark.parametrize("kind", ["account", "receipt", "models", "parent_path"])
def test_cache_binding_rejects_mismatched_provenance(tmp_path, monkeypatch, kind):
    manifest, protocol = make_stage(tmp_path, monkeypatch)
    if kind == "account":
        manifest["cache_binding"]["workspace"] = "suh110104"
    elif kind == "parent_path":
        protocol["parent_manifest"]["archive_root"] = "/elsewhere"
    else:
        path = tmp_path / "bundle/model-cache-receipt.json"
        receipt = json.loads(path.read_bytes())
        receipt["models"]["target"]["files"]["weights"]["sha256"] = "0" * 64
        path.write_bytes(pilot.transport.canonical(receipt))
        if kind == "models":
            manifest["cache_binding"]["receipt_sha256"] = pilot.sha(path)
    with pytest.raises(ValueError):
        pilot.validate_cache_binding(tmp_path, manifest, protocol)


def test_no_old_cache_constants_or_unbounded_allocation():
    import inspect

    source = inspect.getsource(pilot)
    assert "transport.CACHE" not in source
    assert pilot.RESOURCES["platform_seconds"] == (9300 if pilot is original else 6000)
    assert pilot.RESOURCES["startup_seconds"] == 120
    assert (13 if pilot is original else 10) == pilot.MAXIMUM_USD


def test_remote_model_hashes_and_membership_checked(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    (root / "weights").write_bytes(b"x")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    receipt = dict(
        models=dict(
            target=dict(
                path=str(root), files=pilot.transport.inventory(root, time.monotonic() + 10)
            )
        )
    )
    (bundle / "model-cache-receipt.json").write_bytes(pilot.transport.canonical(receipt))
    pilot.verify_model_files(tmp_path, {}, time.monotonic() + 10, mount=tmp_path)
    (root / "unexpected").write_bytes(b"y")
    with pytest.raises(ValueError, match="membership"):
        pilot.verify_model_files(tmp_path, {}, time.monotonic() + 10, mount=tmp_path)


@pytest.mark.parametrize("failure_record_write_error", [False, True])
def test_submit_failure_consumes_permanent_local_claim(
    tmp_path, monkeypatch, failure_record_write_error
):
    from pathlib import Path
    from types import SimpleNamespace

    review, evidence, binding = allocation()
    monkeypatch.setenv("MODAL_PROFILE", pilot.PROFILE)
    from eagle3_evaluation_transport import EvaluationTransport

    monkeypatch.setattr(EvaluationTransport, "verify", lambda *_: dict(cache_binding=binding))
    monkeypatch.setattr(EvaluationTransport, "admit", lambda *_: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    calls = []

    def unavailable(*args, **kwargs):
        calls.append((args, kwargs))
        raise RuntimeError("preserved cache lookup failure")

    sdk = SimpleNamespace(__version__="1.5.1", Volume=SimpleNamespace(from_name=unavailable))
    monkeypatch.setattr(pilot.importlib, "import_module", lambda _: sdk)
    if failure_record_write_error:
        write = pilot.transport.exclusive

        def fail_record(path, *args, **kwargs):
            if path.name == "submission-failure.json":
                raise OSError("secondary evidence write failed")
            return write(path, *args, **kwargs)

        monkeypatch.setattr(pilot.transport, "exclusive", fail_record)
    with pytest.raises(RuntimeError, match="preserved cache lookup") as caught:
        pilot.submit(tmp_path, "a" * 64, review, evidence, tmp_path / "operations")
    if failure_record_write_error:
        assert any("secondary evidence write failed" in note for note in caught.value.__notes__)
    else:
        assert (tmp_path / "operations/submission-failure.json").is_file()
    with pytest.raises(FileExistsError):
        pilot.submit(tmp_path, "a" * 64, review, evidence, tmp_path / "retry")
    assert len(calls) == 1
    assert calls[0][0] == (binding["volume_name"],)
    assert calls[0][1] == dict(create_if_missing=False)


def test_modal_serialization_retains_settings_and_dispatches_frozen_worker(tmp_path):
    """Exercise Modal's actual by-value bootstrap, not a local module reference."""
    from modal._serialization import deserialize, serialize

    bootstrap = pilot.serialized_worker()
    restored = deserialize(serialize(bootstrap), None)
    make_transport = restored.__globals__["_transport"]
    instance = make_transport()
    for name in (
        "PROFILE",
        "REMOTE",
        "VOLUME",
        "CLAIM",
        "RESOURCES",
        "MAXIMUM_USD",
        "CLAIMS",
        "LIMIT_BYTES",
        "CHILD",
        "STAGE_SCHEMA",
        "MODULE_NAME",
        "APP_NAME",
        "RUN_KIND",
    ):
        assert getattr(instance, name) == getattr(pilot, name)

    # Simulate the immutable image mount. The bootstrap must import this file,
    # preserve its original clock, and forward all call inputs unchanged.
    make_transport.__globals__["REMOTE"] = tmp_path
    frozen = tmp_path / "bundle/source/scripts" / pilot.MODULE_NAME
    frozen.parent.mkdir(parents=True)
    frozen.write_text(
        "def run_worker(manifest, run, review, evidence, *, started):\n"
        "    return dict(manifest=manifest, run=run, review=review, evidence=evidence,\n"
        "                started=started, source=__file__)\n"
    )
    before = time.monotonic()
    result = restored("digest", "run", {"allocation": 1}, {"raw": b"evidence"})
    assert before <= result.pop("started") <= time.monotonic()
    assert result == dict(
        manifest="digest",
        run="run",
        review={"allocation": 1},
        evidence={"raw": b"evidence"},
        source=str(frozen),
    )
