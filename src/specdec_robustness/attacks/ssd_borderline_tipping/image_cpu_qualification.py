"""CPU-only image qualification building blocks; imports never allocate resources.

Use the graph only after separate live admission. Retain FunctionCreate capture,
spawn ID and result over a dedicated authenticated client, then verify the runtime
identity using modal_runtime. A successful probe alone is NOT that authentication,
a dependency lock, model compatibility, or permission to launch a campaign.
The serialized probe is deliberately stdlib-only until every source tree passes.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .dependency_sources import DEPENDENCY_SOURCE_CODE
from .image_dependency_base import DISTRIBUTION_INVENTORY_CODE
from .image_recipe import ENTRY_FILES, ENTRY_ROOT, FrozenTree, _remote, _verify

# Exact pins present in the legacy pilot. Other packages require a separately
# reviewed full environment inventory; these pins are not a transitive lock.
PILOT_PINS = {
    "torch": "2.4.0",
    "transformers": "4.45.0",
    "tokenizers": "0.20.0",
    "accelerate": "0.33.0",
    "safetensors": "0.4.3",
    "fschat": "0.2.36",
}


def qualification_request(
    *,
    entry: FrozenTree,
    project: FrozenTree,
    ssd: FrozenTree,
    data: FrozenTree,
    distributions: dict[str, str],
) -> dict:
    """Freeze exact source and complete expected distribution versions locally.

    The inventory must come from an independently reviewed dependency image;
    callers cannot infer unpinned versions from the historical pilot recipe.
    """
    trees = (entry, project, ssd, data)
    if entry.remote_root != ENTRY_ROOT or {f.path for f in entry.files} != ENTRY_FILES:
        raise ValueError("exact entry layout required")
    roots = [_remote(tree.remote_root) for tree in trees]
    for i, root in enumerate(roots):
        if any(root.is_relative_to(other) or other.is_relative_to(root) for other in roots[:i]):
            raise ValueError("overlapping trees")
    if (
        not distributions
        or any(type(k) is not str or type(v) is not str or not v for k, v in distributions.items())
        or any(distributions.get(k) != v for k, v in PILOT_PINS.items())
    ):
        raise ValueError("complete exact dependency inventory including pilot pins required")
    for tree in trees:
        _verify(tree)
    return {
        "schema_version": 1,
        "trees": [{"root": t.remote_root, "files": [asdict(f) for f in t.files]} for t in trees],
        "distributions": dict(sorted(distributions.items())),
    }


def inventory_discovery_request(
    *, entry: FrozenTree, project: FrozenTree, ssd: FrozenTree, data: FrozenTree
) -> dict:
    """First-stage source-bound inventory discovery; cannot qualify an image.

    Authenticate/persist this result and independently review it. Only then use
    its inventory in qualification_request on the exact same hydrated image ID.
    """
    request = qualification_request(
        entry=entry, project=project, ssd=ssd, data=data, distributions=PILOT_PINS
    )
    del request["distributions"]
    request["mode"] = "inventory-discovery-only"
    return request


def cpu_image_probe(request: dict) -> dict:
    """Remote serialized function: no models, downloads, GPU or source mounts.

    Failures are returned with traceback and partial evidence so they can be
    preserved by the host. Runtime identity must still be checked independently.
    """
    import hashlib
    import json
    import os
    import platform
    import stat
    import subprocess
    import sys
    import traceback
    from pathlib import Path

    result = {"qualified": False, "scope": "cpu-import-and-source-only", "trees": []}
    try:
        import modal
        from modal._runtime.container_io_manager import _ContainerIOManager
        from modal._runtime.task_lifecycle_manager import _TaskLifecycleManager

        if modal.__version__ != "1.5.1":
            raise ValueError("exact Modal 1.5.1 required")
        io = _ContainerIOManager._singleton
        task = _TaskLifecycleManager._singleton
        if io is None or task is None or io._task_lifecycle_manager is not task:
            raise ValueError("provider runtime required")
        result["runtime"] = {
            "sdk_version": modal.__version__,
            "app_id": io.app_id,
            "function_id": task.function_id,
            "call_id": modal.current_function_call_id(),
            "image_id": task.function_def.image_id,
            "definition_bytes": bytes(task.function_def.SerializeToString(deterministic=True)),
        }
        result["request_sha256"] = hashlib.sha256(
            json.dumps(
                request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode()
        ).hexdigest()
        result["python"] = platform.python_version()
        if sys.version_info[:2] != (3, 12):
            raise ValueError("Python 3.12 required")
        if request["schema_version"] != 1 or len(request["trees"]) != 4:
            raise ValueError("unsupported source request")
        for tree in request["trees"]:
            root = Path(tree["root"])
            if root.resolve(strict=True) != root or not root.is_dir():
                raise ValueError("source root resolution mismatch")
            actual = []
            for path in sorted(root.rglob("*")):
                mode = path.lstat().st_mode
                if stat.S_ISDIR(mode):
                    continue
                if not stat.S_ISREG(mode):
                    raise ValueError("nonregular source input")
                raw = path.read_bytes()
                actual.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "size": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
            result["trees"].append({"root": str(root), "files": actual})
            if actual != sorted(tree["files"], key=lambda item: item["path"]):
                raise ValueError("image source inventory mismatch")

        def canonical(name):
            import re

            return re.sub(r"[-_.]+", "-", name).lower()

        # Exclude Modal-injected SDK paths, matching the dependency build.
        inventory_probe = subprocess.run(
            [sys.executable, "-I", "-B", "-c", DISTRIBUTION_INVENTORY_CODE],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        result["inventory_probe"] = {
            "returncode": inventory_probe.returncode,
            "stdout": inventory_probe.stdout,
            "stderr": inventory_probe.stderr,
        }
        if inventory_probe.returncode:
            raise ValueError("isolated dependency inventory failed")
        inventory = json.loads(inventory_probe.stdout)
        result["distributions"] = dict(sorted(inventory.items()))
        if request.get("mode") == "inventory-discovery-only":
            result["scope"] = "inventory-discovery-only"
            result["build_evidence"] = {}
            for name in (
                "pip-report.json",
                "pip-check.txt",
                "pip-freeze.txt",
                "distributions.json",
                "os-packages.txt",
            ):
                path = Path("/opt/dependency-build") / name
                raw = path.read_bytes()
                result["build_evidence"][name] = {
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "content": raw.decode(),
                }
            baked = json.loads(result["build_evidence"]["distributions.json"]["content"])
            if baked != inventory:
                raise ValueError("build and isolated runtime inventories differ")
            result["discovered"] = True
            return result
        expected = {canonical(k): v for k, v in request["distributions"].items()}
        if len(expected) != len(request["distributions"]) or inventory != expected:
            raise ValueError("complete dependency inventory mismatch")
        roots = [tree["root"] for tree in request["trees"]]
        # -I prevents cwd/PYTHONPATH/user-site shadowing. Verified source roots
        # are inserted explicitly; no campaign/model constructors are invoked.
        code = DEPENDENCY_SOURCE_CODE + "\n" + """import importlib,json,pathlib,sys,sysconfig
roots=json.loads(sys.argv[1]); sys.path[:0]=roots[:3]
modules=["ssd_campaign_worker","ssd_campaign_bootstrap","ssd_campaign_envelope",
"specdec_robustness.attacks.ssd_borderline_tipping.campaign_runner",
"specdec_robustness.attacks.ssd_adaptive.ssd_adapter",
"torch","transformers","tokenizers","accelerate","safetensors","numpy",
"sentencepiece","google.protobuf","fastchat","fastchat.conversation","fastchat.model",
"utils.speculative_safeDecoding","utils.string_utils"]
locations={}
for name in modules:
 m=importlib.import_module(name); locations[name]=str(pathlib.Path(m.__file__).absolute())
checks=([(n,roots[0]) for n in modules[:3]]
 +[(n,roots[1]) for n in modules[3:5]]+[(n,roots[2]) for n in modules[-2:]])
for name,root in checks:
 if not pathlib.Path(locations[name]).is_relative_to(root):
  raise ValueError("import shadowing: "+name)
sources=collect_dependency_sources(locations,
 [sysconfig.get_path("purelib"),sysconfig.get_path("platlib")],roots)
print(json.dumps({"imports":locations,"dependency_sources":sources},sort_keys=True))
"""
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        probe = subprocess.run(
            [sys.executable, "-I", "-B", "-c", code, json.dumps(roots)],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            check=False,
        )
        result["import_probe"] = {
            "returncode": probe.returncode,
            "stdout_sha256": hashlib.sha256(probe.stdout.encode()).hexdigest(),
            "stdout_bytes": len(probe.stdout.encode()),
            "stderr": probe.stderr[:65536],
            "stderr_truncated": len(probe.stderr) > 65536,
        }
        if probe.returncode:
            result["import_probe"]["stdout_prefix"] = probe.stdout[:65536]
            raise ValueError("isolated runtime import probe failed")
        if len(probe.stdout.encode()) > 9 * 1024 * 1024:
            raise ValueError("isolated dependency/import result exceeds output limit")
        imported = json.loads(probe.stdout)
        result["imports"] = imported["imports"]
        result["dependency_sources"] = imported["dependency_sources"]
        result["qualified"] = True
    except BaseException as error:
        result["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    return result


def build_cpu_qualification_graph(modal: Any, image: Any) -> tuple[Any, Any]:
    """Lazy real SDK graph; caller must admit costs and capture creation before spawn.

    Provider networking is disabled for the worker; image construction itself
    can require registry access and incur charges. No secrets/volumes are mounted.
    """
    if modal.__version__ != "1.5.1":
        raise ValueError("exact Modal 1.5.1 required")
    from types import FunctionType

    # Cloudpickle serializes importable module functions by reference even
    # with Modal serialized=True. A __main__ clone forces value serialization
    # and carries only a plain string constant, so deserialization cannot import
    # this project before its source hashes have been checked.
    standalone_probe = FunctionType(
        cpu_image_probe.__code__,
        {
            "__name__": "__main__",
            "DISTRIBUTION_INVENTORY_CODE": DISTRIBUTION_INVENTORY_CODE,
            "DEPENDENCY_SOURCE_CODE": DEPENDENCY_SOURCE_CODE,
        },
        cpu_image_probe.__name__,
    )
    app = modal.App("ssd-image-cpu-qualification", include_source=False)
    worker = app.function(
        image=image,
        gpu=None,
        cpu=(1, 1),
        memory=(4096, 4096),
        timeout=180,
        startup_timeout=180,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        scaledown_window=2,
        serialized=True,
        include_source=False,
        block_network=True,
    )(standalone_probe)
    return app, worker


async def run_cpu_qualification(
    *,
    client: Any,
    image: Any,
    request: dict,
    admit: Any,
    persist: Any,
    expected_image_id: str | None = None,
) -> dict:
    """Run one admitted CPU probe and retain provider-bound evidence.

    ``admit(client, limits)`` must independently authenticate workspace, current
    jobs and available budget before any App run; it returns durable evidence.
    ``persist(name, value)`` must exclusively/fsync persist values, including raw
    protobuf bytes. It is called BEFORE spawn and immediately after spawn.
    Ambiguous failures are not retried. Caller must retain staging until image
    build finishes. Use a dedicated opened Modal private client and _Image.
    For native builds, first pass inventory_discovery_request; the receipt is
    explicitly unqualified. Independently review the retained dependency report
    and inventory, then call with qualification_request and expected_image_id
    from discovery. Use separate persistence directories for these two calls.
    Reuse the final hydrated _Image, never rebuild between those stages.
    This callable is not invoked by module import or graph creation.
    """
    from types import SimpleNamespace

    import modal
    from modal.app import _App

    from .campaign import digest
    from .modal_capture import capture_function_create
    from .modal_runtime import RuntimeModalIdentity, verify_runtime_identity

    if modal.__version__ != "1.5.1":
        raise ValueError("exact Modal 1.5.1 required")
    # These are CPU runtime bounds, not a build-cost estimate or spending cap.
    limits = {
        "gpu": None,
        "cpu": 1,
        "memory_mib": 4096,
        "timeout_seconds": 180,
        "startup_timeout_seconds": 180,
        "retries": 0,
        "containers": 1,
        "request_sha256": digest(request),
        "purpose": "image-cpu-qualification",
    }
    discovery = request.get("mode") == "inventory-discovery-only"
    if not discovery and (
        not expected_image_id or not image.is_hydrated or image.object_id != expected_image_id
    ):
        raise ValueError("qualification requires previously discovered hydrated image identity")
    admission = await admit(client, limits)
    if not admission:
        raise ValueError("live qualification admission evidence required")
    persist("admission", admission)
    persist("request", request)
    sdk = SimpleNamespace(__version__=modal.__version__, App=_App)
    app, worker = build_cpu_qualification_graph(sdk, image)
    try:
        with capture_function_create(
            client,
            function_name=worker.info.function_name,
            module_name=worker.info.module_name or "",
        ) as capture:
            async with app.run(client=client, detach=False, environment_name="main"):
                if not discovery and image.object_id != expected_image_id:
                    raise ValueError("image changed since inventory review")
                creation = capture.require(
                    app_id=app.app_id, function_id=worker.object_id, image_id=image.object_id
                )
                persist("creation", asdict(creation))
                persist(
                    "spawn-intent",
                    {
                        "app_id": app.app_id,
                        "image_id": image.object_id,
                        "function_id": worker.object_id,
                        "request_sha256": digest(request),
                    },
                )
                call = await worker.spawn(request)
                persist(
                    "spawn",
                    {"call_id": call.object_id, "app_id": app.app_id, "image_id": image.object_id},
                )
                result = await call.get()
                persist("raw-result", result)
                verify_runtime_identity(
                    RuntimeModalIdentity(**result["runtime"]),
                    creation,
                    expected_call_id=call.object_id,
                )
                passed = (
                    (
                        result.get("discovered") is True
                        and result.get("qualified") is False
                        and result.get("scope") == "inventory-discovery-only"
                    )
                    if discovery
                    else (result.get("qualified") is True)
                )
                if result.get("request_sha256") != digest(request) or not passed:
                    raise ValueError("CPU image qualification failed; preserved raw result")
                receipt = {
                    "qualified": not discovery,
                    "scope": "inventory-discovery-only"
                    if discovery
                    else "cpu-import-and-source-only",
                    "image_id": image.object_id,
                    "request_sha256": digest(request),
                    "call_id": call.object_id,
                    "function_definition_sha256": creation.function_definition_sha256,
                }
                if discovery:
                    receipt["distributions"] = result["distributions"]
                else:
                    receipt["dependency_sources"] = result["dependency_sources"]
                    receipt["dependency_sources_sha256"] = digest(result["dependency_sources"])
                persist("discovery-receipt" if discovery else "verified-receipt", receipt)
                return receipt
    except BaseException as error:
        persist(
            "failure",
            {
                "type": type(error).__name__,
                "request_sha256": digest(request),
            },
        )
        raise
