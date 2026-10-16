"""Read-only Modal 1.5.1 admission inspection; deliberately cannot authorize spend.

The pinned SDK exposes gross historical billing reports, not remaining credits
or an atomic campaign cost reservation. Thus ``LiveModalAdmission`` is a usable
submit_campaign callback that always fails closed, carrying live evidence in
``AdmissionBlocked.evidence``. Neither an idle snapshot nor a local ledger is a
provider spending guarantee. No RPC here creates, cancels or modifies resources.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .campaign import digest


class AdmissionBlocked(RuntimeError):
    def __init__(self, evidence: dict[str, Any]):
        super().__init__("Modal admission blocked: " + "; ".join(evidence["blockers"]))
        self.evidence = evidence


class LiveModalAdmission:
    """Bind an explicit on-disk profile to the exact opened submission client.

    state_root must be the canonical submit_campaign state root. All other local
    claims are conservatively unresolved, except a hash-bound terminal admission
    denial from the image operator's write-ahead allocation protocol. A terminal
    filename alone never reconciles an attempt; legacy/ambiguous claims remain
    unresolved. AppList is only
    a snapshot, and cannot rule out other clients' concurrent or ambiguous calls.
    The root must already exist. Evidence is returned by inspect(), or attached
    to the exception from __call__; callers can persist it without credentials.
    """

    def __init__(self, *, profile: str, expected_workspace: str, state_root: Path):
        self.profile = profile
        self.expected_workspace = expected_workspace
        self.state_root = state_root.resolve(strict=True)
        if not self.state_root.is_dir():
            raise ValueError("canonical campaign state directory required")

    async def inspect(self, client: Any, request: dict) -> dict[str, Any]:
        import modal
        from google.protobuf.empty_pb2 import Empty
        from google.protobuf.json_format import MessageToDict
        from modal.client import _Client
        from modal.config import Config, config_profiles
        from modal_proto import api_pb2

        evidence: dict[str, Any] = {
            "request_sha256": digest(request),
            "profile": self.profile,
            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
            "sdk_version": modal.__version__,
            "workspace": None,
            "remaining_credits_usd": None,
            "reserved_usd": 0,
            "blockers": [],
        }
        blockers = evidence["blockers"]
        if modal.__version__ != "1.5.1":
            raise ValueError("exact Modal 1.5.1 required")
        if not isinstance(client, _Client):
            raise ValueError("opened private Modal client required")
        if self.profile not in config_profiles() or self.profile == "newacct":
            raise ValueError("known allowed explicit profile required")
        config = Config()
        credentials = tuple(
            config.get(k, self.profile, use_env=False) for k in ("token_id", "token_secret")
        )
        if not all(credentials) or client._credentials != credentials:
            raise ValueError("submission client does not match explicit profile credentials")
        # Do not send profile credentials to an arbitrary configured endpoint.
        if (
            client.server_url != "https://api.modal.com"
            or config.get("server_url", self.profile, use_env=False) != client.server_url
        ):
            raise ValueError("official Modal endpoint required")
        if client.client_type != api_pb2.CLIENT_TYPE_CLIENT:
            raise ValueError("host token client required")
        try:
            await asyncio.wait_for(client.hello(), timeout=30)
            identity = await asyncio.wait_for(client.stub.WorkspaceNameLookup(Empty()), timeout=30)
            workspace = identity.username
            evidence["workspace"] = workspace
            if (
                not workspace
                or workspace != self.expected_workspace
                or workspace in {"iampritamdash", "trelisresearch"}
            ):
                blockers.append("authenticated workspace is absent, excluded or unexpected")
                return evidence
            envs = await asyncio.wait_for(client.stub.EnvironmentList(Empty()), timeout=30)
            evidence["environments"] = MessageToDict(envs, preserving_proto_field_name=True)
            evidence["apps"] = {}
            evidence["budgets"] = {}
            if not envs.items:
                blockers.append("no environments returned; activity coverage unknown")
            for env in envs.items:
                apps = await asyncio.wait_for(
                    client.stub.AppList(api_pb2.AppListRequest(environment_name=env.name)),
                    timeout=30,
                )
                evidence["apps"][env.name] = MessageToDict(apps, preserving_proto_field_name=True)
                if not env.environment_id:
                    blockers.append("environment lacks provider ID: " + env.name)
                else:
                    try:
                        budget = await asyncio.wait_for(
                            client.stub.EnvironmentGetBudget(
                                api_pb2.EnvironmentGetBudgetRequest(
                                    environment_id=env.environment_id
                                )
                            ),
                            timeout=30,
                        )
                        evidence["budgets"][env.name] = MessageToDict(
                            budget, preserving_proto_field_name=True
                        )
                        if budget.spend_limit_reached:
                            blockers.append("provider spend limit reached: " + env.name)
                    except Exception as exc:
                        evidence.setdefault("budget_error_types", {})[env.name] = type(exc).__name__
                        blockers.append("authenticated environment budget unavailable: " + env.name)
                if env.current_concurrent_tasks or env.current_concurrent_gpus:
                    blockers.append("environment has active tasks or GPUs: " + env.name)
                for app in apps.apps:
                    if app.state != api_pb2.APP_STATE_STOPPED or app.n_running_tasks:
                        blockers.append("active or ambiguous app: " + app.app_id)
            now = datetime.now(timezone.utc)
            billing_request = api_pb2.WorkspaceBillingReportRequest(resolution="h")
            billing_request.start_timestamp.FromDatetime(
                now.replace(hour=0, minute=0, second=0, microsecond=0)
            )
            # The report API requires complete resolution intervals. A partial
            # current hour is not evidence of zero spend, so omit it explicitly.
            billing_request.end_timestamp.FromDatetime(
                now.replace(minute=0, second=0, microsecond=0)
            )
            evidence["billing_basis"] = (
                "UTC current day; completed hourly gross usage, "
                "not balance or billing-cycle net cost"
            )

            async def read_billing():
                return [
                    MessageToDict(row, preserving_proto_field_name=True)
                    async for row in client.stub.WorkspaceBillingReport.unary_stream(
                        billing_request
                    )
                ]

            try:
                evidence["billing_report"] = await asyncio.wait_for(read_billing(), timeout=30)
            except Exception as exc:
                # Messages can contain transport/auth material; retain only type.
                evidence["billing_error_type"] = type(exc).__name__
                blockers.append("authenticated billing report unavailable")
        except Exception as exc:
            evidence["inspection_error_type"] = type(exc).__name__
            blockers.append("live authentication/activity inspection incomplete")
        current_id = request.get("campaign_id")
        from .image_claims import reconciled_no_allocation

        prior_claims = [
            path
            for path in sorted(self.state_root.glob("*/claim.json"))
            if path.parent.name != current_id
        ]
        reconciled = [path for path in prior_claims if reconciled_no_allocation(path.parent)]
        evidence["reconciled_no_allocation_claims"] = [path.parent.name for path in reconciled]
        evidence["unreconciled_claims"] = [
            path.parent.name for path in prior_claims if path not in reconciled
        ]
        evidence["spawn_intents"] = [
            str(path.relative_to(self.state_root))
            for path in sorted(self.state_root.glob("*/spawn-*-intent.json"))
        ]
        if evidence["unreconciled_claims"] or evidence["spawn_intents"]:
            blockers.append(
                "prior or ambiguous local submissions require independent reconciliation"
            )
        blockers.extend(
            [
                "Modal 1.5.1 has no remaining-credit API; gross usage is not credit availability",
                "Modal 1.5.1 has no atomic hard campaign-cost reservation API",
                "activity snapshots cannot exclude concurrent or unrecorded submissions",
            ]
        )
        return evidence

    async def __call__(self, client: Any, request: dict) -> dict:
        raise AdmissionBlocked(await self.inspect(client, request))
