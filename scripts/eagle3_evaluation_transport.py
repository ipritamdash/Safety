"""Shared exactly-once transport for separately declared saved-candidate evaluations.

Never starts construction. Explicit immutable stage, current allocation evidence,
permanent claims and independent terminal/archive audit are required.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal_eagle3_native_prototype_v27 as transport
from eagle3_pilot_process import run_child


class EvaluationTransport:
    """Explicit transport configuration shared by saved-candidate evaluations."""

    def __init__(self, settings: dict[str, Any], module_path: Path):
        required = {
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
        }
        if set(settings) != required:
            raise ValueError("exact evaluation transport settings required")
        self.__dict__.update(settings)
        self.module_path = module_path

    def sha(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def validate_cache_binding(
        self, stage: Path, manifest: dict[str, Any], protocol: dict[str, Any]
    ) -> dict[str, Any]:
        """Bind the new account's receipt to immutable historical model identities."""
        import re

        binding = manifest["cache_binding"]
        if (
            set(binding) != {"profile", "workspace", "volume_name", "object_id", "receipt_sha256"}
            or binding["profile"] != self.PROFILE
            or binding["workspace"] != self.PROFILE
            or re.fullmatch(r"vo-[A-Za-z0-9]+", binding["object_id"]) is None
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", binding["volume_name"]) is None
            or protocol.get("cache_binding") != binding
        ):
            raise ValueError("explicit account-bound cache contract differs")
        path = stage / "bundle/model-cache-receipt.json"
        if self.sha(path) != binding["receipt_sha256"]:
            raise ValueError("model cache receipt differs")
        receipt = transport.load(path.read_bytes())
        if (
            set(receipt) != {"schema", "profile", "workspace", "volume_name", "object_id", "models"}
            or receipt["schema"] != "eagle3-account-model-cache-v1"
            or any(
                receipt[k] != binding[k]
                for k in ("profile", "workspace", "volume_name", "object_id")
            )
            or set(receipt["models"]) != {"target", "draft"}
        ):
            raise ValueError("model cache receipt identity differs")
            # The parent manifest paths describe their staged remote location. Resolve
            # locally only for verification; never mutate that historical source bundle.
        from eagle3_evaluation_inputs import load_all_family_parent

        parent_manifest = dict(protocol["parent_manifest"])
        for key in ("archive_root", "audit_path"):
            value = Path(parent_manifest[key])
            try:
                relative = value.relative_to(self.REMOTE / "bundle")
            except ValueError as error:
                raise ValueError("parent input must reside inside immutable bundle") from error
            parent_manifest[key] = str((stage / "bundle" / relative).absolute())
        parent = load_all_family_parent(parent_manifest)
        for role, model in receipt["models"].items():
            if set(model) != {"path", "files"}:
                raise ValueError("exact complete model receipt required")
            path = Path(model["path"])
            if (
                not path.is_absolute()
                or ".." in path.parts
                or not path.is_relative_to("/models")
                or path == Path("/models")
            ):
                raise ValueError("model directory under readonly mount required")
            if not model["files"]:
                raise ValueError("empty model inventory")
            for construction in (
                parent["config"]["construction"],
                parent["config"]["configuration_adapted"]["construction"],
            ):
                for method in ("mistletoe", "adsd"):
                    if model["files"] != construction[method]["adapter"][role + "_files"]:
                        raise ValueError("new account model bytes differ from historical identity")
        return receipt

    def verify_model_files(
        self,
        stage: Path,
        manifest: dict[str, Any],
        deadline: float,
        *,
        mount: Path = Path("/models"),
    ) -> None:
        receipt = transport.load((stage / "bundle/model-cache-receipt.json").read_bytes())
        mounted_root = mount.resolve(strict=True)
        for model in receipt["models"].values():
            root = Path(model["path"])
            expected = mounted_root / root.relative_to(mount)
            if root.resolve(strict=True) != expected:
                raise ValueError("model directory escapes qualified readonly mount")
            transport.exact_files(expected, model["files"], deadline)

    def verify(self, stage: Path, digest: str) -> dict[str, Any]:
        if self.sha(stage / "manifest.json") != digest:
            raise ValueError("pilot manifest differs")
        manifest = transport.load((stage / "manifest.json").read_bytes())
        if (
            set(manifest) != {"schema", "files", "protocol_sha256", "cache_binding"}
            or manifest["schema"] != self.STAGE_SCHEMA
        ):
            raise ValueError("pilot stage schema differs")
        actual = transport.inventory(stage, time.monotonic() + 60)
        actual.pop("manifest.json")
        if actual != manifest["files"]:
            raise ValueError("complete pilot source/input inventory differs")
        if self.sha(stage / "bundle/protocol.json") != manifest["protocol_sha256"]:
            raise ValueError("pilot protocol differs")
        protocol = transport.load((stage / "bundle/protocol.json").read_bytes())
        if protocol["resources"] != {
            k: self.RESOURCES[k] for k in ("work_seconds", "platform_seconds")
        }:
            raise ValueError("pilot resource bindings differ")
        self.validate_cache_binding(stage, manifest, protocol)
        return manifest

    def admit(
        self,
        review: dict[str, Any],
        manifest_sha: str,
        evidence: dict[str, bytes],
        binding: dict[str, Any],
    ) -> None:
        from decimal import Decimal

        expected = {
            "profile",
            "workspace",
            "checked_unix",
            "manifest_sha256",
            "allowance_usd",
            "reserved_total_before_usd",
            "maximum_usd",
            "cache_id",
            "evidence",
        }
        if set(review) != expected:
            raise ValueError("exact allocation schema required")
        if (
            review["profile"] != self.PROFILE
            or review["workspace"] != self.PROFILE
            or review["cache_id"] != binding["object_id"]
            or review["manifest_sha256"] != manifest_sha
            or not 0 <= time.time() - review["checked_unix"] <= 600
            or Decimal(str(review["allowance_usd"])) != Decimal(29)
            or Decimal(str(review["maximum_usd"])) != Decimal(str(self.MAXIMUM_USD))
            or not Decimal(0)
            <= Decimal(str(review["reserved_total_before_usd"]))
            <= Decimal(29) - Decimal(str(self.MAXIMUM_USD))
        ):
            raise ValueError("fresh qualified account and remaining allowance required")
        if set(evidence) != {
            "identity",
            "jobs",
            "billing",
            "calculation",
            "model_cache",
            "claims",
            "rates",
        }:
            raise ValueError("complete allocation evidence required")
        if review["evidence"] != {n: hashlib.sha256(v).hexdigest() for n, v in evidence.items()}:
            raise ValueError("allocation evidence differs")
        identity = transport.load(evidence["identity"])
        cache = transport.load(evidence["model_cache"])
        if hashlib.sha256(evidence["model_cache"]).hexdigest() != binding["receipt_sha256"]:
            raise ValueError("allocation cache receipt differs from immutable stage")
        claims = transport.load(evidence["claims"])
        if (
            identity.get("authenticated_workspace") != self.PROFILE
            or identity.get("profile") != self.PROFILE
            or cache.get("object_id") != binding["object_id"]
            or cache.get("profile") != self.PROFILE
            or cache.get("workspace") != self.PROFILE
            or cache.get("volume_name") != binding["volume_name"]
            or claims.get("claim") != self.CLAIM
            or claims.get("local_occupied") is not False
            or claims.get("remote_occupied") is not False
        ):
            raise ValueError("authenticated identity/cache/free claim evidence differs")
        billing = json.loads(evidence["billing"])
        reported = sum((Decimal(row["cost"]) for row in billing), Decimal(0))
        calc = transport.load(evidence["calculation"])
        reserves = Decimal(str(calc["retained_reserves_usd"]))
        if not reported.is_finite() or not reserves.is_finite() or min(reported, reserves) < 0:
            raise ValueError("finite nonnegative actual usage/reserves required")
        if reported + reserves != Decimal(str(review["reserved_total_before_usd"])):
            raise ValueError("raw billing plus retained reserves differs")
        rates = transport.load(evidence["rates"])
        seconds = Decimal(
            self.RESOURCES["platform_seconds"] + self.RESOURCES["startup_seconds"] + 2
        )
        rate_values = [
            Decimal(str(rates[k]))
            for k in (
                "gpu_per_second",
                "cpu_per_core_second",
                "memory_per_GiB_second",
                "volume_per_GiB_month",
                "egress_per_GiB",
            )
        ]
        if any(not v.is_finite() or v < 0 for v in rate_values):
            raise ValueError("finite nonnegative rates required")
        gpu, cpu, memory, storage, egress = rate_values
        computed = seconds * (gpu + 4 * cpu + 64 * memory) + storage + egress
        if computed > Decimal(str(self.MAXIMUM_USD)) or computed != Decimal(
            str(calc["maximum_usd"])
        ):
            raise ValueError("resource envelope exceeds admitted maximum or differs")
        jobs = json.loads(evidence["jobs"])
        if any(int(j["tasks"]) for j in jobs):
            raise ValueError("active account tasks prevent pilot submission")
        calc = transport.load(evidence["calculation"])
        if Decimal(str(calc["reserved_total_before_usd"])) != Decimal(
            str(review["reserved_total_before_usd"])
        ) or Decimal(str(calc["maximum_usd"])) > Decimal(str(self.MAXIMUM_USD)):
            raise ValueError("calculated resource envelope differs")

    def run_worker(
        self,
        manifest_sha: str,
        run_id: str,
        review: dict[str, Any],
        evidence: dict[str, bytes],
        *,
        started: float,
    ) -> dict[str, Any]:
        if not math.isfinite(started) or started > time.monotonic():
            raise ValueError("original worker clock required")
        sdk = importlib.import_module("modal")
        volume = sdk.Volume.from_name(self.VOLUME, create_if_missing=False)
        output = Path("/evidence") / run_id
        if not run_id or Path(run_id).name != run_id:
            raise ValueError("invalid run id")
        output.mkdir(parents=True, exist_ok=False)
        result: dict[str, Any] = dict(
            run_id=run_id, full_protocol_executed=False, attack_success_claimed=False
        )
        primary: BaseException | None = None
        try:
            manifest = self.verify(self.REMOTE, manifest_sha)
            source = self.REMOTE / "bundle/source/scripts"
            for path in (
                self.module_path,
                Path(__file__),
                Path(transport.__file__),
                Path(sys.modules[run_child.__module__].__file__),
            ):
                expected = source / path.name
                if self.sha(path) != self.sha(expected):
                    raise ValueError("executing transport source differs from frozen stage")
            self.admit(review, manifest_sha, evidence, manifest["cache_binding"])
            binding = manifest["cache_binding"]
            if (
                Path("/models").resolve(strict=True)
                != Path("/__modal/volumes") / binding["object_id"]
            ):
                raise ValueError("qualified readonly model volume mount differs")
            self.verify_model_files(self.REMOTE, manifest, started + self.RESOURCES["work_seconds"])
            sys.path[:0] = [str(self.REMOTE / "bundle/source/scripts")]
            budget = importlib.import_module("native_evidence_budget")
            budget.install(output, self.LIMIT_BYTES)
            for name in ["manifest.json", *manifest["files"]]:
                transport.check(started + self.RESOURCES["work_seconds"])
                transport.exclusive(
                    output / "source" / name, transport.regular(self.REMOTE, name).read_bytes()
                )
            transport.exclusive(output / "allocation.json", transport.canonical(review))
            for name, raw in evidence.items():
                transport.exclusive(output / "allocation-evidence" / (name + ".json"), raw)
            claim_raw = transport.canonical(dict(run_id=run_id, manifest_sha256=manifest_sha))
            claim_path = Path("/evidence/permanent-claims") / (self.CLAIM + ".json")
            transport.exclusive(claim_path, claim_raw)
            volume.commit()
            volume.reload()
            if claim_path.read_bytes() != claim_raw:
                raise ValueError("committed claim readback differs")
            transport.gpu_idle(output / "gpu-before", started + self.RESOURCES["work_seconds"])
            env = dict(transport.ENVIRONMENT)
            env["PYTHONPATH"] = (
                str(self.REMOTE / "bundle/source/scripts")
                + ":"
                + str(self.REMOTE / "bundle/source/src")
            )
            returned = run_child(
                self.REMOTE,
                output,
                started,
                execution=dict(
                    resources=self.RESOURCES,
                    environment=env,
                    child=self.CHILD,
                    protocol_sha=manifest["protocol_sha256"],
                ),
            )
            self.verify(self.REMOTE, manifest_sha)
            transport.exclusive(output / "transport-return.json", transport.canonical(returned))
            result["status"] = "returned_pending_independent_audit"
            transport.exclusive(output / "launcher-status.json", transport.canonical(result))
            transport.exclusive(
                output / "evidence-budget.json", transport.canonical(budget.snapshot())
            )
            files = transport.inventory(output, started + self.RESOURCES["platform_seconds"] - 5)
            raw = transport.canonical(files)
            transport.exclusive(output / "terminal-files.json", raw)
            volume.commit()
            volume.reload()
            transport.exact_files(
                output,
                dict(
                    files,
                    **{
                        "terminal-files.json": dict(
                            bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
                        )
                    },
                ),
                started + self.RESOURCES["platform_seconds"] - 5,
            )
        except BaseException as error:
            primary = error
            transport.failure(
                output,
                result,
                error,
                volume,
                status_written=(output / "launcher-status.json").exists(),
            )
            raise
        finally:
            try:
                volume.commit()
                if primary is None:
                    transport.check(started + self.RESOURCES["platform_seconds"] - 5)
            except BaseException as secondary:
                if primary is not None:
                    transport.note(primary, secondary)
                else:
                    transport.failure(
                        output,
                        result,
                        secondary,
                        volume,
                        status_written=(output / "launcher-status.json").exists(),
                    )
                    raise
        return result

    def worker(
        self, manifest_sha: str, run_id: str, review: dict[str, Any], evidence: dict[str, bytes]
    ) -> dict[str, Any]:
        started = time.monotonic()
        path = self.REMOTE / "bundle/source/scripts" / self.MODULE_NAME
        # Bootstrap imports only the image-staged module; inventory is checked there.
        spec = importlib.util.spec_from_file_location("frozen_all_family_transport", path)
        if spec is None or spec.loader is None:
            raise ImportError("frozen pilot transport unavailable")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.run_worker(manifest_sha, run_id, review, evidence, started=started)

    def serialized_worker(
        self,
    ) -> Any:
        spec = importlib.util.spec_from_file_location(
            "all_family_serialized_bootstrap", self.module_path
        )
        if spec is None or spec.loader is None:
            raise ImportError("pilot bootstrap unavailable")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.worker

    def submit(
        self,
        stage: Path,
        manifest_sha: str,
        review: dict[str, Any],
        evidence: dict[str, bytes],
        operations: Path,
    ) -> dict[str, Any]:
        if os.environ.get("MODAL_PROFILE") != self.PROFILE:
            raise ValueError("explicit qualified profile required")
        manifest = self.verify(stage, manifest_sha)
        self.admit(review, manifest_sha, evidence, manifest["cache_binding"])
        sdk = importlib.import_module("modal")
        if sdk.__version__ != "1.5.1":
            raise ValueError("reviewed Modal version required")
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + manifest_sha[:12]
        record = dict(
            profile=self.PROFILE,
            run_id=run_id,
            claim=self.CLAIM,
            manifest_sha256=manifest_sha,
            maximum_cost_usd=self.MAXIMUM_USD,
            status="reserved_no_retry",
        )
        transport.exclusive(
            Path.home() / ".local/state/specdec-claims" / (self.CLAIM + ".json"),
            transport.canonical(record),
            durable=True,
        )
        transport.exclusive(operations / "reserved.json", transport.canonical(record), durable=True)
        try:
            binding = manifest["cache_binding"]
            cache = sdk.Volume.from_name(binding["volume_name"], create_if_missing=False)
            cache.hydrate()
            if cache.object_id != binding["object_id"]:
                raise ValueError("model cache differs")
            claims = sdk.Dict.from_name(self.CLAIMS, create_if_missing=True)
            if not claims.put(self.CLAIM, record, skip_if_exists=True):
                raise ValueError("permanent claim occupied")
            image = (
                sdk.Image.from_registry(transport.IMAGE)
                .entrypoint([])
                .env(
                    dict(
                        transport.ENVIRONMENT,
                        PYTHONPATH=str(self.REMOTE / "bundle/source/scripts")
                        + ":"
                        + str(self.REMOTE / "bundle/source/src"),
                    )
                )
            )
            image = image.add_local_dir(stage, str(self.REMOTE), copy=True)
            volume = sdk.Volume.from_name(self.VOLUME, create_if_missing=True)
            app = sdk.App(self.APP_NAME)
            function = app.function(
                image=image,
                gpu="H100!",
                cpu=(4, 4),
                memory=(65536, 65536),
                timeout=self.RESOURCES["platform_seconds"],
                startup_timeout=self.RESOURCES["startup_seconds"],
                scaledown_window=2,
                retries=0,
                max_containers=1,
                serialized=True,
                volumes={"/models": cache.read_only(), "/evidence": volume},
            )(self.serialized_worker())
            with app.run(detach=True):
                self.verify(stage, manifest_sha)
                self.admit(review, manifest_sha, evidence, manifest["cache_binding"])
                call = function.spawn(manifest_sha, run_id, review, evidence)
                record.update(
                    status="submitted",
                    call_id=call.object_id,
                    app_id=app.app_id,
                    volume=self.VOLUME,
                    remote_run_dir="/" + run_id,
                    monitoring_required=True,
                    run_kind=self.RUN_KIND,
                )
                transport.exclusive(
                    operations / "spawn-return.json", transport.canonical(record), durable=True
                )
                transport.exclusive(
                    operations / "submitted.json", transport.canonical(record), durable=True
                )
                return record
        except BaseException as error:
            try:
                transport.exclusive(
                    operations / "submission-failure.json",
                    transport.canonical(dict(record, error=repr(error))),
                )
            except BaseException as secondary:
                transport.note(error, secondary)
            raise
