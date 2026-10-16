# ruff: noqa: E402
"""Contract tests against installed 1.5.1 protobufs; no network or GPU calls."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

modal = pytest.importorskip("modal")
if modal.__version__ != "1.5.1":
    pytest.skip("pinned Modal 1.5.1 required", allow_module_level=True)
from modal.client import _Client
from modal_proto import api_pb2

from specdec_robustness.attacks.ssd_borderline_tipping.modal_admission import (
    AdmissionBlocked,
    LiveModalAdmission,
)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import modal.config

    monkeypatch.setattr(modal.config, "config_profiles", lambda: ["allowed"])
    cfg = Mock()
    cfg.get.side_effect = lambda key, *args, **kw: {
        "token_id": "test-id",
        "token_secret": "test-secret",
        "server_url": "https://api.modal.com",
    }[key]
    monkeypatch.setattr(modal.config, "Config", lambda: cfg)
    client = Mock(spec=_Client)
    client._credentials = ("test-id", "test-secret")
    client.server_url = "https://api.modal.com"
    client.client_type = api_pb2.CLIENT_TYPE_CLIENT
    client.hello = AsyncMock()
    client.stub = Mock()
    client.stub.WorkspaceNameLookup = AsyncMock(
        return_value=api_pb2.WorkspaceNameLookupResponse(username="allowed-workspace")
    )
    client.stub.EnvironmentList = AsyncMock(
        return_value=api_pb2.EnvironmentListResponse(items=[{"name": "main"}, {"name": "other"}])
    )
    client.stub.AppList = AsyncMock(return_value=api_pb2.AppListResponse())

    async def billing(_):
        yield api_pb2.WorkspaceBillingReportItem(object_id="ap-test", cost="0.5")

    client.stub.WorkspaceBillingReport.unary_stream = billing
    admission = LiveModalAdmission(
        profile="allowed", expected_workspace="allowed-workspace", state_root=tmp_path
    )
    return admission, client


def test_idle_and_billing_never_authorize(setup):
    admission, client = setup
    with pytest.raises(AdmissionBlocked) as caught:
        asyncio.run(admission(client, {"campaign_id": "current", "maximum_usd": 2.0}))
    evidence = caught.value.evidence
    assert evidence["reserved_usd"] == 0
    assert evidence["remaining_credits_usd"] is None
    assert evidence["billing_report"][0]["cost"] == "0.5"
    assert len(evidence["apps"]) == 2
    assert "test-secret" not in str(evidence)
    assert any("atomic hard" in reason for reason in evidence["blockers"])
    assert {call[0] for call in client.stub.mock_calls} == {
        "WorkspaceNameLookup",
        "EnvironmentList",
        "AppList",
    }


def test_excluded_identity_stops_before_billing(setup):
    admission, client = setup
    client.stub.WorkspaceNameLookup.return_value.username = "iampritamdash"
    evidence = asyncio.run(admission.inspect(client, {}))
    assert "excluded" in evidence["blockers"][0]
    client.stub.EnvironmentList.assert_not_called()


def test_profile_client_mismatch_refused(setup):
    admission, client = setup
    client._credentials = ("different", "secret")
    with pytest.raises(ValueError, match="credentials"):
        asyncio.run(admission.inspect(client, {}))
    client.hello.assert_not_called()


def test_live_and_local_ambiguity_retained(setup):
    admission, client = setup
    client.stub.AppList.return_value = api_pb2.AppListResponse(
        apps=[{"app_id": "ap-idle", "state": api_pb2.APP_STATE_DETACHED, "n_running_tasks": 0}]
    )
    prior = admission.state_root / "prior"
    prior.mkdir()
    (prior / "claim.json").write_text("{}")
    (prior / "spawn-0-intent.json").write_text("{}")
    evidence = asyncio.run(admission.inspect(client, {"campaign_id": "current"}))
    assert evidence["unreconciled_claims"] == ["prior"]
    assert evidence["spawn_intents"] == ["prior/spawn-0-intent.json"]
    assert any("ap-idle" in reason for reason in evidence["blockers"])


def test_billing_error_not_zero_balance(setup):
    admission, client = setup

    async def denied(_):
        raise PermissionError("sensitive transport detail")
        yield

    client.stub.WorkspaceBillingReport.unary_stream = denied
    evidence = asyncio.run(admission.inspect(client, {}))
    assert evidence["billing_error_type"] == "PermissionError"
    assert "billing_report" not in evidence
    assert "sensitive" not in str(evidence)


def test_authentication_failure_never_returns_admission(setup):
    admission, client = setup
    client.hello.side_effect = RuntimeError("secret")
    with pytest.raises(AdmissionBlocked) as caught:
        asyncio.run(admission(client, {}))
    assert caught.value.evidence["inspection_error_type"] == "RuntimeError"
    client.stub.WorkspaceNameLookup.assert_not_called()
