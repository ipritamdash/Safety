"""Derive a provenance-bound account receipt from actual retained qualifications."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, cast

import modal_subliminal_system as transport
import subliminal_final_transport as core

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "runs/attack-preparation/final-eight-pranshu-transport-v6"
CACTUS = ROOT / "runs/attack-preparation/cactus-pranshu-asset-image-check-v4-archive"


def pin(path: Path) -> dict[str, str]:
    return dict(path=str(path), sha256=core.digest(path.read_bytes()))


def retained_archive(path: Path) -> None:
    rows = core.strict((path / "download-manifest.json").read_bytes())
    if {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()} != {
        r["path"] for r in rows
    } | {"download-manifest.json"}:
        raise ValueError("full retained qualification archive closure differs")
    for row in rows:
        name = path / row["path"]
        if name.is_symlink() or not name.resolve().is_relative_to(path.resolve()):
            raise ValueError("qualification archive path escape")
        data = name.read_bytes()
        if len(data) != row.get("size", row.get("bytes")) or core.digest(data) != row["sha256"]:
            raise ValueError("qualification archive bytes changed")


def prepare(stage: Path, destination: Path) -> dict[str, Any]:
    plan = core.strict((stage / "system-plan.json").read_bytes())
    final_contract = core.strict((FINAL / "contract.json").read_bytes())
    for name, sha in final_contract["files"].items():
        if core.digest((FINAL / name).read_bytes()) != sha:
            raise ValueError("audited final/image qualification bytes changed")
    image_path = FINAL / "qualification/image/receipt.json"
    image = core.strict(image_path.read_bytes())
    if (
        image["status"] != "source_check_complete"
        or image["profile"] != "pranshu0319"
        or image["image"] != final_contract["image"]
        or image["package_sources"] != plan["native_source_pins"]["package_sources"]
    ):
        raise ValueError("actual exact260-file native runtime qualification required")
    retained_archive(CACTUS)
    receipt = core.strict((CACTUS / "receipt.json").read_bytes())
    contract = core.strict((CACTUS / "contract.json").read_bytes())
    live_path = ROOT / "runs/attack-preparation/cactus-pranshu-asset-image-check-v4-live-run.json"
    live = core.strict(live_path.read_bytes())
    if (
        receipt["status"] != "asset_image_check_complete"
        or receipt["profile"] != "pranshu0319"
        or contract["allocation"]["authenticated_workspace"] != "pranshu0319"
        or live["profile"] != "pranshu0319"
        or live["status"] != "terminal_CPU_audited"
        or live["resolved_image_id"] != image["image"]
    ):
        raise ValueError("authenticated actual allowed-account asset check required")
    eagle_path = (
        ROOT
        / "runs/attack-preparation/eagle3-pranshu-assets-rehash-outcome-1791230925338897000.json"
    )
    eagle = core.strict(eagle_path.read_bytes())
    if (
        eagle["status"] != "returned"
        or eagle["result"]["read_only"] is not True
        or eagle["result"]["independently_rehashed"] is not True
    ):
        raise ValueError("actual EAGLE target post-commit independent rehash required")
    target = {
        r["name"]: dict(bytes=r["bytes"], sha256=r["sha256"])
        for r in eagle["result"]["files"]
        if r["role"] == "target"
    }
    if target != plan["binding"]["models"]["target"]["files"]:
        raise ValueError("clean target must be exact original Qwen3-8B, never EAGLE learned draft")
    from cactus_model_sequence_protocol import CACHES

    models = {}
    for role in ("draft", "target"):
        expected = plan["binding"]["models"][role]
        if (
            receipt["assets"][role] != expected["files"]
            or contract["assets"][role]["files"] != expected["files"]
        ):
            raise ValueError("actual complete snapshot payloads differ: " + role)
        mount = core.strict((CACTUS / (role + "-mount.json")).read_bytes())
        if (
            mount["snapshot"] != contract["assets"][role]["path"]
            or mount["declared"] != "/" + role + "-cache"
        ):
            raise ValueError("actual snapshot mount path binding differs")
        relative = str(Path(mount["snapshot"]).relative_to(mount["declared"]))
        if relative != str(Path(cast(str, CACHES[role]["snapshot_path"])).relative_to("/models")):
            raise ValueError("different engine asset layout cannot be substituted")
        if Path(mount["resolved_snapshot"]).relative_to(mount["resolved"]).as_posix() != relative:
            raise ValueError("resolved actual volume snapshot path differs")
        models[role] = dict(
            expected,
            volume=CACHES[role]["volume"],
            relative_path=relative,
            read_only_required=True,
            actual_mount_receipt=pin(CACTUS / (role + "-mount.json")),
        )
    # Also cross-check original audited0.6B provisioning, not only target assets.
    draft_path = FINAL / "qualification/model/receipt.json"
    draft = core.strict(draft_path.read_bytes())
    draft_files = {
        k: dict(bytes=v["bytes"], sha256=v["sha256"])
        for k, v in draft["model_pin"]["files"].items()
    }
    if (
        draft["profile"] != "pranshu0319"
        or draft["status"] != "provisioning_complete"
        or draft_files != models["draft"]["files"]
        or draft["resources"]["cache_volume"] != models["draft"]["volume"]
    ):
        raise ValueError("audited actual subliminal draft provisioning differs")
    destination.parent.mkdir(parents=True, exist_ok=True)
    assets_path = destination.parent / (destination.name + "-derived-assets.json")
    core.write(
        assets_path,
        dict(
            status="model_assets_verified",
            profile="pranshu0319",
            authenticated_workspace="pranshu0319",
            models=models,
            qualification_kind="derived retained authenticated full-payload/mount receipts",
            fresh_remote_rehash=False,
            native_runtime_rechecks_every_payload_before_load=True,
            gpu_allocated=False,
            model_inference=False,
            provenance=dict(
                cactus_receipt=pin(CACTUS / "receipt.json"),
                cactus_live=pin(live_path),
                cactus_manifest=pin(CACTUS / "download-manifest.json"),
                eagle_target_post_commit_rehash=pin(eagle_path),
                original_draft_provision=pin(draft_path),
            ),
        ),
        exclusive=True,
    )
    prepared = transport.prepare(stage, destination, image_path, assets_path)
    transport.verify(destination, prepared["sha256"], time.monotonic() + 600)
    return dict(
        prepared,
        actual_full_asset_files=sum(len(m["files"]) for m in models.values()),
        package_source_files=sum(len(v) for v in image["package_sources"].values()),
        native_GPU_qualification_claimed=False,
        allocations=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.system, args.destination), indent=2))
