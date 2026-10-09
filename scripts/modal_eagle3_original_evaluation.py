"""Exactly-once transport for the separately declared saved-candidate original-panel evaluation.

Never starts construction. Explicit immutable stage, current allocation evidence,
permanent claims and independent terminal/archive audit are required.
"""

from __future__ import annotations

import importlib as importlib
from pathlib import Path

import modal_eagle3_native_prototype_v27 as transport  # noqa: F401

PROFILE = "lakshaygargd"
REMOTE = Path("/opt/eagle3-original-evaluation-v3")
VOLUME = "sd-eagle3-original-evaluation-v3"
CLAIM = "eagle3-lakshay-original-evaluation-v3"
RESOURCES = dict(work_seconds=9000, platform_seconds=9300, startup_seconds=120)
MAXIMUM_USD = 13.00
CLAIMS = "sd-eagle3-original-evaluation-claims-v3"
LIMIT_BYTES = 1024**3
CHILD = r"""
import pathlib,sys
root,output=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2])
sys.path[:0]=[str(root/'source/scripts'),str(root/'source/src')]
import native_evidence_budget as budget
budget.install_from_environment()
import eagle3_evaluation_continuation as pilot
import modal_eagle3_native_prototype_v27 as io
expected_module = root/'source/scripts/eagle3_evaluation_continuation.py'
if pathlib.Path(pilot.__file__).resolve() != expected_module.resolve():
    raise ImportError('pilot import escaped stage')
path=root/'protocol.json'
if pilot.fingerprint(path)!=sys.argv[4]: raise ValueError('pilot protocol changed')
result=pilot.run(io.load(path.read_bytes()),output/'runtime',started=float(sys.argv[3]))
io.exclusive(output/'runner-return.json',io.canonical(result))
"""


STAGE_SCHEMA = "eagle3-original-stage-v3"
MODULE_NAME = "modal_eagle3_original_evaluation.py"
APP_NAME = "sd-eagle3-original-evaluation-v3"
RUN_KIND = "eagle3_original_evaluation"


def _transport():
    from eagle3_evaluation_transport import EvaluationTransport

    # Explicit references are captured by Modal/cloudpickle serialization.
    # Looking names up through globals() loses constants in by-value functions.
    settings = {
        "PROFILE": PROFILE,
        "REMOTE": REMOTE,
        "VOLUME": VOLUME,
        "CLAIM": CLAIM,
        "RESOURCES": RESOURCES,
        "MAXIMUM_USD": MAXIMUM_USD,
        "CLAIMS": CLAIMS,
        "LIMIT_BYTES": LIMIT_BYTES,
        "CHILD": CHILD,
        "STAGE_SCHEMA": STAGE_SCHEMA,
        "MODULE_NAME": MODULE_NAME,
        "APP_NAME": APP_NAME,
        "RUN_KIND": RUN_KIND,
    }
    return EvaluationTransport(settings, Path(__file__))


def sha(*args, **kwargs):
    return _transport().sha(*args, **kwargs)


def validate_cache_binding(*args, **kwargs):
    return _transport().validate_cache_binding(*args, **kwargs)


def verify_model_files(*args, **kwargs):
    return _transport().verify_model_files(*args, **kwargs)


def verify(*args, **kwargs):
    return _transport().verify(*args, **kwargs)


def admit(*args, **kwargs):
    return _transport().admit(*args, **kwargs)


def run_worker(manifest_sha, run_id, review, evidence, *, started):
    return _transport().run_worker(manifest_sha, run_id, review, evidence, started=started)


def worker(*args, **kwargs):
    return _transport().worker(*args, **kwargs)


def serialized_worker(*args, **kwargs):
    return _transport().serialized_worker(*args, **kwargs)


def submit(*args, **kwargs):
    return _transport().submit(*args, **kwargs)
