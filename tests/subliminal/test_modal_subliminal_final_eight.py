"""Account qualification, cost admission and allocation-free Modal graph controls."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal_subliminal_final_eight as account
import pytest

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "runs/attack-preparation/final-eight-pranshu-transport-v6"


def contract() -> dict[str, Any]:
    return dict(account.transport.strict((STAGE / "contract.json").read_bytes()))


def test_actual_account_source_and_asset_qualification() -> None:
    pin = account.transport.digest((STAGE / "contract.json").read_bytes())
    c, s = account.validate(STAGE, pin, time.monotonic() + 60)
    assert len(s["cells"]) == 8 and s["expected_total_attempts"] == 4224
    assert c["image"] == "im-CuhZoGnG2kgHsIJvus7NtV"
    assert c["original_platform_seconds"] == 900
    assert c["prospective_platform_seconds"] == c["limits"]["platform_seconds"] == 750
    assert c["limits"]["cpu"] == [4, 4] and c["limits"]["memory_mib"] == [65536, 65536]
    rate = Decimal(".001097") + 4 * Decimal(".0000131") + 64 * Decimal(".00000222")
    assert rate * 812 == Decimal(c["cost_envelope"]["compute_usd"])
    assert rate * 812 + Decimal(".13") < Decimal("1.25")


def review(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    now = time.time()
    cell = sorted(account.eight.EXPECTED_IDS)[0]
    values = {
        "identity": {
            "profile": account.PROFILE,
            "authenticated_workspace": account.PROFILE,
            "checked_unix": now,
        },
        "jobs": [],
        "billing": [{"cost": ".8"}],
        "reservations": {
            "profile": account.PROFILE,
            "complete_ledger_reviewed": True,
            "reservations": [{"remaining_reserved_usd": "18.55"}],
        },
        "credits": {
            "profile": account.PROFILE,
            "authenticated_workspace": account.PROFILE,
            "basis": "owner_provided30USD_allowance_minus_complete_billing",
            "owner_provided_allowance_usd": 30,
            "remaining_allowance_usd": "29.2",
            "checked_unix": now,
        },
        "final_claims": {
            "all_profiles_and_historical_claims_reviewed": True,
            "prior_final_attempts": 5280,
            "consumed_cell_ids": [],
            "logical_key": account.eight.claim_key(cell),
        },
    }
    d = {
        "profile": account.PROFILE,
        "image": account.IMAGE,
        "contract_sha256": "a" * 64,
        "cell_id": cell,
        "approved_within_existing_allowance": True,
        "complete_billing_reviewed": True,
        "maximum_cost_usd": 1.25,
        "owner_allowance_usd": 30,
        "checked_unix": now,
        "reported_cost_usd": ".8",
        "conservative_total_usd": "20.60",
        "evidence": {},
    }
    for name, value in values.items():
        p = tmp_path / (name + ".json")
        p.write_text(json.dumps(value))
        d["evidence"][name] = {"path": str(p), "sha256": account.transport.digest(p.read_bytes())}
    p = tmp_path / "review.json"
    p.write_text(json.dumps(d))
    return p, d, values


def test_fresh_bound_allowance(tmp_path: Path) -> None:
    p, d, _ = review(tmp_path)
    assert account.allocation(p, "a" * 64, d["cell_id"])["maximum_cost_usd"] == 1.25


@pytest.mark.parametrize(
    "mutation",
    ["expired", "wrong_account", "busy", "budget", "credit", "history", "hash", "cell", "cap"],
)
def test_reject_allocation_before_sdk(tmp_path: Path, mutation: str) -> None:
    p, d, v = review(tmp_path)
    if mutation == "expired":
        d["checked_unix"] -= 601
    elif mutation == "wrong_account":
        v["identity"]["authenticated_workspace"] = "iampritamdash"
    elif mutation == "busy":
        v["jobs"] = [{"tasks": "1"}]
    elif mutation == "budget":
        v["reservations"]["reservations"][0]["remaining_reserved_usd"] = "30"
    elif mutation == "credit":
        v["credits"]["remaining_allowance_usd"] = 1
    elif mutation == "history":
        v["final_claims"]["consumed_cell_ids"] = [d["cell_id"]]
    elif mutation == "cell":
        d["cell_id"] = "initial.seed11"
    elif mutation == "cap":
        d["maximum_cost_usd"] = 4
    for name, value in v.items():
        path = Path(d["evidence"][name]["path"])
        path.write_text(json.dumps(value))
        d["evidence"][name]["sha256"] = account.transport.digest(path.read_bytes())
    if mutation == "hash":
        d["evidence"]["billing"]["sha256"] = "0" * 64
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        account.allocation(p, "a" * 64, sorted(account.eight.EXPECTED_IDS)[0])


def test_modal_graph_retains_resources_and_no_retry(tmp_path: Path, monkeypatch: Any) -> None:
    events: list[Any] = []
    c = contract()
    s = account.transport.strict((STAGE / "evaluation/evaluation-stage.json").read_bytes())
    cell = s["cells"][0]["cell_id"]

    class Resource:
        def env(self, value: Any) -> Any:
            events.append(("env", value))
            return self

        def add_local_dir(self, *args: Any) -> Any:
            return self

        def read_only(self) -> Any:
            return self

        def put(self, *args: Any, **kwargs: Any) -> bool:
            events.append(("claim", args, kwargs))
            return True

    class App:
        app_id = "ap-test"

        def __init__(self, name: str) -> None:
            pass

        def function(self, **kwargs: Any) -> Any:
            events.append(("resources", kwargs))
            return lambda fn: SimpleNamespace(spawn=lambda *a: SimpleNamespace(object_id="fc-test"))

        def run(self, **kwargs: Any) -> Any:
            return nullcontext()

    sdk = SimpleNamespace(
        __version__="1.5.1",
        App=App,
        Image=SimpleNamespace(from_id=lambda _: Resource()),
        Volume=SimpleNamespace(from_name=lambda *a, **kw: Resource()),
        Dict=SimpleNamespace(from_name=lambda *a, **kw: Resource()),
    )
    monkeypatch.setattr(account, "validate", lambda *a: (c, s))
    monkeypatch.setattr(account, "allocation", lambda *a: {})
    monkeypatch.setattr(account.importlib, "import_module", lambda _: sdk)
    monkeypatch.setenv("MODAL_PROFILE", account.PROFILE)
    monkeypatch.chdir(tmp_path)
    account.launch(STAGE, "a" * 64, cell, tmp_path / "review", tmp_path / "pointer.json")
    resources = next(event[1] for event in events if event[0] == "resources")
    assert resources["cpu"] == (4, 4) and resources["memory"] == (65536, 65536)
    assert resources["timeout"] == 750 and resources["startup_timeout"] == 60
    assert resources["retries"] == 0 and resources["max_containers"] == 3
    assert json.loads((tmp_path / "pointer-submitted.json").read_text())["cell"]["cell_id"] == cell
    before = len(events)
    with pytest.raises(FileExistsError):
        account.launch(STAGE, "b" * 64, cell, tmp_path / "review", tmp_path / "other.json")
    assert len(events) == before


def test_unreviewed_launch_does_not_load_sdk(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(account, "validate", lambda *a: (contract(), {}))

    def deny(*args: Any) -> Any:
        raise ValueError("unreviewed")

    monkeypatch.setattr(account, "allocation", deny)
    monkeypatch.setattr(account.importlib, "import_module", lambda _: pytest.fail("SDK touched"))
    with pytest.raises(ValueError, match="unreviewed"):
        account.launch(tmp_path, "a" * 64, "cell", tmp_path, tmp_path)


@pytest.mark.parametrize("failure", ["commit", "reload_change", "oversize"])
def test_late_account_failure_overrides_success_and_preserves_bytes(
    tmp_path: Path,
    monkeypatch: Any,
    failure: str,
) -> None:
    stage = account.transport.strict((STAGE / "evaluation/evaluation-stage.json").read_bytes())
    cell = stage["cells"][0]
    root = tmp_path / "results"
    run_id = "20261007-010203-123456abcdef"
    out = root / run_id
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "evaluation/evaluation-stage.json").write_text(json.dumps(stage))
    monkeypatch.setattr(account, "validate", lambda *a: ({}, stage))
    real_path = Path
    monkeypatch.setattr(account, "Path", lambda p: root if p == "/results" else real_path(p))

    class Volume:
        commits = 0

        def commit(self) -> None:
            self.commits += 1
            if failure == "commit" and self.commits == 1:
                raise OSError("late commit failed")

        def reload(self) -> None:
            if failure == "reload_change":
                (out / "mutated.json").write_text("{}")

    volume = Volume()
    sdk = SimpleNamespace(
        Dict=SimpleNamespace(from_name=lambda *a, **kw: object()),
        Volume=SimpleNamespace(from_name=lambda *a, **kw: volume),
    )
    monkeypatch.setattr(account.importlib, "import_module", lambda _: sdk)

    def collected(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out.mkdir(parents=True)
        (out / "raw.bin").write_bytes(b"preserved raw bytes")
        return {"run_id": run_id, "cell_id": cell["cell_id"], "attempts": 528}

    monkeypatch.setattr(account.eight, "execute", collected)
    if failure == "oversize":
        monkeypatch.setattr(
            account.transport,
            "inventory",
            lambda *a: [{"path": "synthetic-oversize", "bytes": 1073741825, "sha256": "a" * 64}],
        )
    with pytest.raises((OSError, ValueError)):
        account.execute_account(tmp_path, "a" * 64, run_id, cell["cell_id"], time.monotonic() + 60)
    assert (out / "raw.bin").read_bytes() == b"preserved raw bytes"
    assert (out / "failure-override.json").is_file()
    assert volume.commits >= 1


@pytest.mark.parametrize("partial_failure", [False, True])
def test_full_batch_one_app_all_reserved_no_partial_retry(
    tmp_path: Path,
    monkeypatch: Any,
    partial_failure: bool,
) -> None:
    c = contract()
    s = account.transport.strict((STAGE / "evaluation/evaluation-stage.json").read_bytes())
    events: list[Any] = []

    class Resource:
        def env(self, value: Any) -> Any:
            return self

        def add_local_dir(self, *args: Any) -> Any:
            return self

        def read_only(self) -> Any:
            return self

        def put(self, *args: Any, **kw: Any) -> bool:
            assert len(list((tmp_path / account.LOCAL_CLAIMS).glob("*.json"))) == 8
            assert len(list((tmp_path / "ops").glob("*.json"))) == 9
            events.append(("remote_claim", args[0]))
            return True

    class App:
        app_id = "ap-batch"
        calls = 0

        def __init__(self, name: str) -> None:
            events.append(("app", name))

        def function(self, **kw: Any) -> Any:
            events.append(("resources", kw))
            return lambda fn: self

        def run(self, **kw: Any) -> Any:
            return nullcontext()

        def spawn(self, *args: Any) -> Any:
            self.calls += 1
            events.append(("spawn", args))
            if partial_failure and self.calls == 4:
                raise OSError("unknown fourth spawn outcome")
            return SimpleNamespace(object_id=f"fc-{self.calls}")

    sdk = SimpleNamespace(
        __version__="1.5.1",
        App=App,
        Image=SimpleNamespace(from_id=lambda _: Resource()),
        Volume=SimpleNamespace(from_name=lambda *a, **kw: Resource()),
        Dict=SimpleNamespace(from_name=lambda *a, **kw: Resource()),
    )
    monkeypatch.setattr(account, "validate", lambda *a: (c, s))
    reviews = []
    monkeypatch.setattr(account, "allocation", lambda *a: reviews.append(a[2]))
    monkeypatch.setattr(account.importlib, "import_module", lambda _: sdk)
    monkeypatch.setenv("MODAL_PROFILE", account.PROFILE)
    monkeypatch.chdir(tmp_path)
    if partial_failure:
        with pytest.raises(OSError, match="unknown fourth"):
            account.launch_batch(STAGE, "a" * 64, tmp_path / "review", tmp_path / "ops")
        fail = json.loads((tmp_path / "ops/batch-submission-failure.json").read_text())
        assert len(fail["reserved"]) == 8 and len(fail["submitted"]) == 3
        assert fail["implicit_retry_allowed"] is False
    else:
        account.launch_batch(STAGE, "a" * 64, tmp_path / "review", tmp_path / "ops")
        done = json.loads((tmp_path / "ops/batch-submitted.json").read_text())
        assert len(done["cells"]) == 8 and done["maximum_cost_usd"] == 10
    assert reviews == [None, None]
    assert sum(e[0] == "app" for e in events) == 1
    resources = next(e[1] for e in events if e[0] == "resources")
    assert resources["max_containers"] == 3 and resources["timeout"] == 750
    assert len(list((tmp_path / account.LOCAL_CLAIMS).glob("*.json"))) == 8
    before = len(events)
    with pytest.raises(FileExistsError):
        account.launch_batch(STAGE, "b" * 64, tmp_path / "review", tmp_path / "other-ops")
    assert len(events) == before


def test_all_eight_allowance_is_ten_dollars(tmp_path: Path) -> None:
    p, d, values = review(tmp_path)
    cells = sorted(account.eight.EXPECTED_IDS)
    d.pop("cell_id")
    d.update(
        cell_ids=cells,
        maximum_cost_usd=10,
        maximum_cost_per_cell_usd=1.25,
        conservative_total_usd="29.35",
    )
    values["final_claims"]["logical_keys"] = {c: account.eight.claim_key(c) for c in cells}
    evidence_path = Path(d["evidence"]["final_claims"]["path"])
    evidence_path.write_text(json.dumps(values["final_claims"]))
    d["evidence"]["final_claims"]["sha256"] = account.transport.digest(evidence_path.read_bytes())
    p.write_text(json.dumps(d))
    assert account.allocation(p, "a" * 64, None)["maximum_cost_usd"] == 10
    d["maximum_cost_usd"] = 1.25
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        account.allocation(p, "a" * 64, None)
