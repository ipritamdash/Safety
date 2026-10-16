"""CPU allocation and immutable-stage guards; no native result claims."""

import hashlib
import json
import time
from decimal import Decimal

import modal_eagle3_reasoning_gym_pilot as pilot
import pytest


def allocation():
    rates = dict(
        gpu_per_second=".001097",
        cpu_per_core_second=".0000131",
        memory_per_GiB_second=".00000222",
        volume_per_GiB_month=".09",
        egress_per_GiB=".04",
    )
    envelope = Decimal(
        pilot.RESOURCES["platform_seconds"] + pilot.RESOURCES["startup_seconds"] + 2
    ) * (Decimal(".001097") + 4 * Decimal(".0000131") + 64 * Decimal(".00000222")) + Decimal(".13")
    values = dict(
        identity=dict(profile=pilot.PROFILE, authenticated_workspace=pilot.PROFILE),
        model_cache=dict(object_id=pilot.transport.CACHE_ID),
        claims=dict(claim=pilot.CLAIM, local_occupied=False, remote_occupied=False),
        billing=[dict(cost="25")],
        jobs=[],
        rates=rates,
        calculation=dict(
            reserved_total_before_usd="26", retained_reserves_usd="1", maximum_usd=str(envelope)
        ),
    )
    evidence = {k: json.dumps(v).encode() for k, v in values.items()}
    review = dict(
        profile=pilot.PROFILE,
        workspace=pilot.PROFILE,
        cache_id=pilot.transport.CACHE_ID,
        checked_unix=time.time(),
        manifest_sha256="a" * 64,
        allowance_usd=30,
        reserved_total_before_usd=26,
        maximum_usd=pilot.MAXIMUM_USD,
        evidence={k: hashlib.sha256(v).hexdigest() for k, v in evidence.items()},
    )
    return review, evidence


def test_admission_binds_actual_usage_and_resources():
    review, evidence = allocation()
    pilot.admit(review, "a" * 64, evidence)


@pytest.mark.parametrize("kind", ["billing", "maximum", "claim", "jobs", "age", "rate", "reserve"])
def test_admission_rejects_understated_or_occupied_allowance(kind):
    review, evidence = allocation()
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
            value[0]["cost"] = "26"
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
        pilot.admit(review, "a" * 64, evidence)


def test_stage_rejects_changed_members(tmp_path):
    path = tmp_path / "bundle/protocol.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(
            dict(resources={k: pilot.RESOURCES[k] for k in ("work_seconds", "platform_seconds")})
        )
    )
    manifest = dict(
        schema="rg-pilot-stage-v1",
        protocol_sha256=pilot.sha(path),
        files=pilot.transport.inventory(tmp_path, time.monotonic() + 10),
    )
    (tmp_path / "manifest.json").write_bytes(pilot.transport.canonical(manifest))
    digest = pilot.sha(tmp_path / "manifest.json")
    pilot.verify(tmp_path, digest)
    (tmp_path / "extra").write_text("changed")
    with pytest.raises(ValueError):
        pilot.verify(tmp_path, digest)


def test_bootstrap_passes_original_clock_to_frozen_worker(tmp_path, monkeypatch):
    path = tmp_path / "bundle/source/scripts/modal_eagle3_reasoning_gym_pilot.py"
    path.parent.mkdir(parents=True)
    path.write_text('def run_worker(a,b,c,d,*,started):\n    return {"started":started,"run":b}\n')
    monkeypatch.setattr(pilot, "REMOTE", tmp_path)
    before = time.monotonic()
    result = pilot.worker("digest", "run", {}, {})
    assert before <= result["started"] <= time.monotonic()
    assert result["run"] == "run"
    import inspect

    assert "started" in inspect.signature(pilot.run_worker).parameters
