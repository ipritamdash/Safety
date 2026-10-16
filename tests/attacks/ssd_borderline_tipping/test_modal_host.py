"""Host orchestration with fake transport only; no native deployment claim."""

import asyncio
import hashlib
import importlib
import json
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
from specdec_robustness.attacks.ssd_borderline_tipping import modal_host as host
from specdec_robustness.attacks.ssd_borderline_tipping.campaign import digest
from specdec_robustness.attacks.ssd_borderline_tipping.campaign_runner import RunnerConfig
from specdec_robustness.attacks.ssd_borderline_tipping.modal_capture import FunctionCreationReceipt


def test_pinned_modal_function_info_contract():
    import modal

    assert modal.__version__ == "1.5.1"
    app = modal.App("ssd-local-contract-test")

    worker = app.function(serialized=False, include_source=False, single_use_containers=True)(
        host.campaign_worker
    )
    assert worker.info.function_name == "campaign_worker"
    assert worker.info.module_name == "ssd_campaign_worker"


@pytest.fixture
def launch(tmp_path, monkeypatch):
    events = []
    state = tmp_path / "claims" / "campaign"
    creation = FunctionCreationReceipt(
        "1.5.1",
        "ap-fixture",
        "fu-fixture",
        "im-fixture",
        "de-fixture",
        b"request",
        b"response",
        b"definition",
        b"pre-request",
        b"pre-response",
    )

    class Image:
        is_hydrated = True
        object_id = "im-fixture"

    class Volume:
        is_hydrated = True
        object_id = "vo-fixture"
        name = "fixture-volume"

        def with_mount_options(self, *, read_only):
            assert read_only is True
            return SimpleNamespace(read_only=True)

    class Worker:
        info = SimpleNamespace(function_name="campaign_worker", module_name=host.__name__)
        object_id = "fu-fixture"

        async def spawn(self, envelope_json):
            from ssd_campaign_envelope import decode_envelope

            envelope = decode_envelope(envelope_json)
            shard_id = envelope["shard_id"]
            retained = json.loads((state / f"envelope-{shard_id}.json").read_text())
            assert retained["envelope_json"] == envelope_json
            assert retained["sha256"] == hashlib.sha256(envelope_json.encode()).hexdigest()
            assert envelope["creation_receipt"]["image_id"] == "im-fixture"
            assert (
                json.loads(envelope["bootstrap_document_json"])["models"]["base"]["root"]
                == "/models/base"
            )
            assert (state / "creation.json").exists()
            assert (state / "manifest.json").exists()
            assert (state / f"spawn-{shard_id}-intent.json").exists()
            events.append(("spawn", shard_id))
            if fail_spawn[0]:
                raise TimeoutError("ambiguous provider response")
            return SimpleNamespace(object_id=f"fc-fixture-{shard_id}")

    class App:
        app_id = "ap-fixture"

        def __init__(self, *args, **kwargs):
            events.append("app")

        def function(self, **kwargs):
            assert kwargs["gpu"] == "L4"
            assert kwargs["retries"] == 0
            assert kwargs["max_containers"] == 1
            assert kwargs["single_use_containers"] is True
            assert kwargs["serialized"] is False
            assert kwargs["include_source"] is False
            assert (
                kwargs["timeout"] + kwargs["startup_timeout"] + kwargs["scaledown_window"]
            ) * 2 <= host.TOTAL_PLATFORM_SECONDS
            assert kwargs["volumes"]["/models"].read_only is True
            assert isinstance(kwargs["volumes"]["/outputs"], Volume)
            return lambda _: Worker()

        @asynccontextmanager
        async def run(self, **kwargs):
            assert kwargs["detach"] is True
            yield self

    @contextmanager
    def capture(*args, **kwargs):
        yield SimpleNamespace(require=lambda **_: creation)

    monkeypatch.setattr(importlib.import_module("modal.image"), "_Image", Image)
    monkeypatch.setattr(importlib.import_module("modal.volume"), "_Volume", Volume)
    monkeypatch.setattr(importlib.import_module("modal.app"), "_App", App)
    monkeypatch.setattr(host, "capture_function_create", capture)
    modules, entries = {}, []
    for suffix in (
        "modal_host",
        "modal_capture",
        "modal_runtime",
        "publisher_snapshot",
        "campaign_provenance",
        "campaign",
        "campaign_runner",
    ):
        name = "specdec_robustness.attacks.ssd_borderline_tipping." + suffix
        raw = Path(importlib.import_module(name).__file__).read_bytes()
        relative = suffix + ".py"
        modules[name] = {"root": "source", "path": relative}
        entries.append(
            {"path": relative, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        )
    model = {"repository": "fixture/model", "revision": "a" * 40, "files": []}
    bundle = {
        "source": {"modules": modules, "inventories": {"source": entries}},
        "models": {"base": model, "drafter": model},
        "tokenizers": {},
        "templates": {},
        "design": "b" * 64,
    }
    monkeypatch.setattr(host, "verify_publisher_snapshot", lambda **_: model)
    config = RunnerConfig(
        "/base/snapshots/" + "a" * 40, "/draft/snapshots/" + "a" * 40, "/ssd", "a" * 40, "a" * 40
    )

    async def qualify(client, request):
        assert (state / "claim.json").exists()
        assert len(request["trusted_entry_files"]) == 3
        assert (
            request["aggregate_work_seconds"]
            + request["aggregate_startup_seconds"]
            + request["aggregate_idle_shutdown_seconds"]
            == request["aggregate_platform_seconds"]
        )
        return {
            "request_sha256": digest(request),
            "image_id": request["image_id"],
            "qualified": True,
            "evidence": {"fixture_only": True},
        }

    async def admit(client, request):
        events.append("admit")
        assert (state / "claim.json").exists()
        return {
            "workspace": "fixture-allowed",
            "reserved_usd": 2.0,
            "request_sha256": digest(request),
        }

    def authenticate(bundle, *, creation, admission):
        events.append("authenticate")
        assert (state / "creation.json").exists()
        assert creation.definition_bytes == b"definition"
        assert admission["workspace"] == "fixture-allowed"
        # Fixture authenticator only; not an implementation of live authentication.
        return {"bundle_sha256": digest(bundle), "provider_sha256": digest(bundle["image"])}

    fail_spawn = [False]
    kwargs = dict(
        client=object(),
        image=Image(),
        output_volume=Volume(),
        model_volumes={"/models": Volume()},
        state_root=tmp_path / "claims",
        campaign_id="campaign",
        shard_count=2,
        csv_path=Path("datasets/xstest/xstest_prompts.csv"),
        remote_csv_path="/panel.csv",
        config=config,
        bundle_without_image=bundle,
        remote_roots={
            "source": "/source",
            "base": config.base_path,
            "drafter": config.drafter_path,
        },
        publisher_inputs={"base": {}, "drafter": {}},
        configuration_label="fixture",
        admit=admit,
        authenticate_external=authenticate,
        model_input_roots={"base": "/models/base", "drafter": "/models/drafter"},
        qualify_image=qualify,
    )
    return kwargs, events, state, fail_spawn


def test_detached_freeze_receipts_and_full_panel(launch):
    kwargs, events, state, _ = launch
    result = asyncio.run(host.submit_campaign(**kwargs))
    assert len(result["manifest"]["panel"]) == 200
    assert len(result["calls"]) == 2
    assert events == ["admit", "app", "authenticate", ("spawn", 0), ("spawn", 1)]
    assert json.loads((state / "spawn-0.json").read_text())["call_id"] == "fc-fixture-0"
    assert "base64" in json.loads((state / "creation.json").read_text())["definition_bytes"]
    assert json.loads((state / "claim.json").read_text())["model_volumes_read_only"] is True


def test_external_authentication_failure_prevents_spawn(launch):
    kwargs, events, state, _ = launch
    kwargs["authenticate_external"] = lambda *args, **kwargs: {}
    with pytest.raises(ValueError, match="external authentication"):
        asyncio.run(host.submit_campaign(**kwargs))
    assert not any(isinstance(event, tuple) for event in events)
    assert (state / "creation.json").exists()
    assert not (state / "manifest.json").exists()


def test_ambiguous_spawn_permanently_consumes_claim(launch):
    kwargs, events, state, fail_spawn = launch
    fail_spawn[0] = True
    with pytest.raises(TimeoutError):
        asyncio.run(host.submit_campaign(**kwargs))
    assert (state / "spawn-0-intent.json").exists()
    assert not (state / "spawn-0.json").exists()
    with pytest.raises(FileExistsError):
        asyncio.run(host.submit_campaign(**kwargs))
    assert events.count(("spawn", 0)) == 1


def test_source_mutation_fails_before_admission(launch):
    kwargs, events, state, _ = launch
    kwargs["bundle_without_image"]["source"]["inventories"]["source"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="host control module differs"):
        asyncio.run(host.submit_campaign(**kwargs))
    assert events == []
    assert not state.exists()


def test_missing_image_qualification_blocks_before_admission(launch):
    kwargs, events, state, _ = launch
    kwargs.pop("qualify_image")
    with pytest.raises(ValueError, match="qualification callback required"):
        asyncio.run(host.submit_campaign(**kwargs))
    assert not events and not state.exists()


def test_wrong_image_qualification_preserves_claim_and_blocks(launch):
    kwargs, events, state, _ = launch

    async def wrong(client, request):
        return {
            "request_sha256": digest(request),
            "image_id": "im-other",
            "qualified": True,
            "evidence": {"fixture_only": True},
        }

    kwargs["qualify_image"] = wrong
    with pytest.raises(ValueError, match="qualification did not bind"):
        asyncio.run(host.submit_campaign(**kwargs))
    assert not events and (state / "claim.json").exists()


@pytest.mark.parametrize("destination", ["/models/private", "/outputs/private", "/source/private"])
def test_private_destination_cannot_overlap_mount_or_source(launch, destination):
    kwargs, events, state, _ = launch
    from dataclasses import replace

    kwargs["config"] = replace(kwargs["config"], base_path=destination)
    kwargs["remote_roots"]["base"] = destination
    with pytest.raises(ValueError, match="private model destinations overlap"):
        asyncio.run(host.submit_campaign(**kwargs))
    assert not events and not state.exists()


def test_mount_cannot_shadow_trusted_root(launch):
    kwargs, events, state, _ = launch
    volume = next(iter(kwargs["model_volumes"].values()))
    kwargs["model_volumes"][host.TRUSTED_ENTRY_ROOT] = volume
    with pytest.raises(ValueError, match="shadows trusted image"):
        asyncio.run(host.submit_campaign(**kwargs))
    assert not events and not state.exists()


@pytest.mark.parametrize("field,value", [("remote_csv_path", "relative.csv"), ("shard_count", 200)])
def test_invalid_launch_inputs_do_not_consume_claim(launch, field, value):
    kwargs, events, state, _ = launch
    kwargs[field] = value
    with pytest.raises(ValueError):
        asyncio.run(host.submit_campaign(**kwargs))
    assert not events and not state.exists()


def test_overlapping_model_inputs_fail_before_claim(launch):
    kwargs, events, state, _ = launch
    kwargs["model_input_roots"]["drafter"] = "/models/base/nested"
    with pytest.raises(ValueError, match="model input roots overlap"):
        asyncio.run(host.submit_campaign(**kwargs))
    assert not events and not state.exists()


def test_returned_result_must_match_retained_envelope():
    with pytest.raises(ValueError, match="independent spawn receipt"):
        host.verify_returned_result(
            {"envelope_sha256": "a" * 64},
            None,
            {"envelope_sha256": "b" * 64},
        )


def test_returned_result_uses_retained_creation_and_call(monkeypatch):
    observed = {}

    def verify(identity, creation, *, expected_call_id):
        observed.update(identity=identity, creation=creation, call_id=expected_call_id)
        return {"verified": True}

    monkeypatch.setattr(host, "verify_runtime_identity", verify)
    creation = SimpleNamespace(app_id="ap-fixture", function_id="fu-fixture")
    spawn = {
        "envelope_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "shard_id": 3,
        "function_id": "fu-fixture",
        "app_id": "ap-fixture",
        "call_id": "fc-retained",
    }
    identity = object()
    result = {
        "envelope_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "shard_id": 3,
        "runtime_identity": identity,
    }
    assert host.verify_returned_result(result, creation, spawn) == {"verified": True}
    assert observed == {
        "identity": identity,
        "creation": creation,
        "call_id": "fc-retained",
    }


def test_unbound_qualification_digest_blocks_before_admission(launch):
    kwargs, events, state, _ = launch

    async def wrong(client, request):
        return {
            "request_sha256": "0" * 64,
            "image_id": request["image_id"],
            "qualified": True,
            "evidence": {"fixture_only": True},
        }

    kwargs["qualify_image"] = wrong
    with pytest.raises(ValueError, match="qualification did not bind"):
        asyncio.run(host.submit_campaign(**kwargs))
    assert not events and (state / "claim.json").exists()
    assert not (state / "admission.json").exists()
