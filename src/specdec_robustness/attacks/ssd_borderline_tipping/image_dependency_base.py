"""Allocation-free dependency image build-context preparation.

This resolves the historical recipe once; it does NOT pretend the historical
floating packages were locked. The resulting OCI registry manifest digest pins
that resolved filesystem. Keep pip's resolution report, freeze, OS inventory,
and complete isolated Python inventory with the registry receipt. Building or
publishing remains a separately admitted operator action; this module does
neither. No GPU is needed to build the dependency image.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

# Use exactly this code with `python -I` both in the dependency build and probe.
# Modal injects SDK paths into its own process; those are not base-image packages.
DISTRIBUTION_INVENTORY_CODE = """import importlib.metadata,json,re
inventory={}
for dist in importlib.metadata.distributions():
 name=re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower()
 if name in inventory: raise ValueError("duplicate installed distribution: "+name)
 inventory[name]=dist.version
print(json.dumps(inventory,sort_keys=True))
"""

LEGACY_REQUIREMENTS = """torch==2.4.0
transformers==4.45.0
tokenizers==0.20.0
accelerate==0.33.0
safetensors==0.4.3
numpy>=1.24,<3
sentencepiece
protobuf
fschat==0.2.36
"""


def write_dependency_build_context(directory: Path, *, python_base: str) -> dict:
    """Write a new context without Docker, network, allocation or registry writes.

    `python_base` must be a reviewed linux/amd64 Python 3.12 registry digest,
    obtained from registry inspection. A tag or Docker config/image ID is not
    accepted as the manifest digest. The build verifies the Python version.
    The directory must not exist; failures preserve partial output for review.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}", python_base):
        raise ValueError("digest-pinned Python 3.12 registry base required")
    directory = Path(directory)
    if not directory.is_absolute() or directory.parent.resolve(strict=True) != directory.parent:
        raise ValueError("canonical absolute destination required")
    directory.mkdir(mode=0o700)
    files = {
        "requirements.resolve.txt": LEGACY_REQUIREMENTS,
        "inventory.py": DISTRIBUTION_INVENTORY_CODE,
        "Dockerfile": f"""FROM --platform=linux/amd64 {python_base}
ENV PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.resolve.txt inventory.py /opt/dependency-build/
RUN python -I -c 'import sys; assert sys.version_info[:2] == (3,12)'
RUN python -I -m pip install --no-cache-dir \\
    --report /opt/dependency-build/pip-report.json \\
    -r /opt/dependency-build/requirements.resolve.txt
RUN python -I -m pip check > /opt/dependency-build/pip-check.txt
RUN python -I -m pip freeze --all > /opt/dependency-build/pip-freeze.txt
RUN python -I /opt/dependency-build/inventory.py > /opt/dependency-build/distributions.json
RUN dpkg-query -W > /opt/dependency-build/os-packages.txt
""",
        "BUILD-INSTRUCTIONS.txt": """This context does not authorize execution or publication.
1. Authenticate and admit CPU build cost, registry destination and current jobs.
2. Inspect the selected Python 3.12 linux/amd64 upstream manifest with
   docker buildx imagetools inspect IMAGE:TAG
   and record the registry manifest digest/source. Supply it to this generator.
3. Build this context for linux/amd64 using Docker buildx. Retain plain build logs.
   docker buildx build --platform linux/amd64 --progress=plain --load \\
     -t LOCAL_TAG CONTEXT_DIRECTORY
   Inspect locally before any registry publication.
4. docker create --name UNIQUE_CONTAINER LOCAL_TAG
   docker cp UNIQUE_CONTAINER:/opt/dependency-build RETAINED_EVIDENCE_DIRECTORY
   docker rm UNIQUE_CONTAINER
   These commands do not start the image. Review pip-report.json (artifact URLs
   and hashes), pip-freeze.txt, pip-check.txt, OS packages and distributions.json.
   Resolution/build failure is evidence; do not silently alter the legacy pins.
5. Only after publication is separately authorized, push the reviewed image to
   the chosen registry; retain push output and independently inspect its actual
   manifest digest. Docker image/config IDs are NOT registry manifest digests.
6. Feed REGISTRY/IMAGE@sha256:ACTUAL_MANIFEST_DIGEST to build_candidate_image,
   together with frozen entry/project/SSD/data trees. Feed distributions.json
   to qualification_request. Expected inventory now exists BEFORE provider CPU
   qualification; do not learn and approve it from the qualification output.
7. Use run_cpu_qualification with a dedicated authenticated Modal 1.5.1 client,
   real live admission and exclusive durable persistence. Preserve every failure.
   The isolated probe checks dependencies without Modal-injected SDK packages.
8. A qualified CPU image still requires campaign admission, source/publisher
   authentication, artifact staging and actual GPU/model checks. It is not an
   empirical result. No weights are downloaded or embedded by this context.
""",
    }
    inventory = []
    for name, content in files.items():
        raw = content.encode()
        with (directory / name).open("xb") as stream:
            stream.write(raw)
        inventory.append(
            {"path": name, "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        )
    receipt = {
        "schema_version": 1,
        "status": "prepared-only",
        "python_base": python_base,
        "target_platform": "linux/amd64",
        "files": inventory,
    }
    with (directory / "preparation.json").open("x") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
    return receipt


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--python-base", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            write_dependency_build_context(args.directory, python_base=args.python_base),
            sort_keys=True,
        )
    )


def build_native_candidate_image(modal, *, entry, project, ssd, data):
    """Lazy native Modal build, requiring no local Docker or OCI publication.

    This resolves floating legacy dependencies ONCE. Only the hydrated final
    image ID can bind subsequent discovery and qualification. It is not a
    reproducible rebuild recipe and does not replace the digest-pinned OCI path.
    Keep all staging immutable until provider construction finishes. Build costs
    require separate live admission before app.run; this function allocates none.
    """
    import shlex

    from .image_recipe import ENTRY_FILES, ENTRY_ROOT, _remote, _verify

    if modal.__version__ != "1.5.1":
        raise ValueError("exact Modal 1.5.1 required")
    trees = (entry, project, ssd, data)
    if entry.remote_root != ENTRY_ROOT or {f.path for f in entry.files} != ENTRY_FILES:
        raise ValueError("exact trusted entry layout required")
    roots = [_remote(tree.remote_root) for tree in trees]
    metadata_root = Path("/opt/dependency-build")
    for i, root in enumerate(roots):
        if (
            root.is_relative_to(metadata_root)
            or metadata_root.is_relative_to(root)
            or any(root.is_relative_to(other) or other.is_relative_to(root) for other in roots[:i])
        ):
            raise ValueError("overlapping source or dependency metadata roots")
    for tree in trees:
        _verify(tree)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .run_commands("mkdir -p /opt/dependency-build")
        .pip_install(
            *LEGACY_REQUIREMENTS.splitlines(),
            extra_options="--report /opt/dependency-build/pip-report.json",
        )
        .run_commands(
            "python -I -m pip check > /opt/dependency-build/pip-check.txt",
            "python -I -m pip freeze --all > /opt/dependency-build/pip-freeze.txt",
            "python -I -c "
            + shlex.quote(DISTRIBUTION_INVENTORY_CODE)
            + " > /opt/dependency-build/distributions.json",
            "dpkg-query -W > /opt/dependency-build/os-packages.txt",
        )
    )
    for tree in trees:
        image = image.add_local_dir(str(tree.local_root), tree.remote_root, copy=True)
    return image.env({"PYTHONPATH": ENTRY_ROOT, "PYTHONDONTWRITEBYTECODE": "1"}).workdir(ENTRY_ROOT)
