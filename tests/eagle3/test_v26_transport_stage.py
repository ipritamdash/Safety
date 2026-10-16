"""Local successor freeze/prepare checks. No imports of the remote SDK or models."""

import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts/modal_eagle3_native_prototype_v26.py"
STAGE = ROOT / "runs/attack-preparation/eagle3-native-prototype-modal-v26"
BUNDLE = ROOT / "runs/attack-preparation/eagle3-native-prototype-bundle-v26"
QUALIFIED = ROOT / "runs/attack-preparation/eagle3-native-prototype-modal-v25/qualification"
RECEIPT = (
    ROOT / "runs/attack-preparation/eagle3-v26-local-preparation-20261009/preparation-receipt.json"
)


def module():
    spec = importlib.util.spec_from_file_location("v26_local_test", SOURCE)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    m = module()
    stage = tmp_path_factory.mktemp("v26") / "stage"
    receipt = m.prepare(BUNDLE, QUALIFIED, stage)
    original = json.loads(RECEIPT.read_bytes())
    assert receipt["manifest_sha256"] == original["manifest_sha256"]
    assert receipt["source_sha256"] == original["source_sha256"]
    return stage, receipt


def test_local_prepare_and_default_verify_without_sdk_or_models(prepared):
    stage, receipt = prepared
    code = """
import importlib.abc,runpy,sys
class Deny(importlib.abc.MetaPathFinder):
 def find_spec(self,name,*args):
  if name.split('.')[0] in {'modal','torch','transformers','sglang'}:
   raise AssertionError('unexpected allocation/model import '+name)
sys.meta_path.insert(0,Deny())
source,stage,manifest,digest=sys.argv[1:]
sys.argv=[source,'--stage',stage,'--manifest-sha256',manifest,'--source-sha256',digest]
runpy.run_path(source,run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(SOURCE),
            str(stage),
            receipt["manifest_sha256"],
            receipt["source_sha256"],
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(result.stdout)["status"] == "local_preflight_complete"
    assert json.loads(result.stdout)["allocation"] is False
    assert not list(stage.rglob("__pycache__"))


@pytest.mark.parametrize("fault", ["source", "extra", "symlink", "protocol", "qualification"])
def test_successor_refuses_changed_or_extra_frozen_bytes(prepared, tmp_path, fault):
    m = module()
    source, receipt = prepared
    stage = tmp_path / "stage"
    shutil.copytree(source, stage)
    if fault == "source":
        (stage / "bundle/source/scripts/eagle3_adsd_native_engine.py").write_bytes(b"changed")
    elif fault == "extra":
        (stage / "unexpected.txt").write_bytes(b"unreviewed")
    elif fault == "symlink":
        (stage / "new-link").symlink_to(stage / "bundle/protocol.json")
    elif fault == "protocol":
        (stage / "bundle/protocol.json").write_bytes(b"{}")
    else:
        (stage / "qualification/qualification-receipt.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        m.verify(stage, receipt["manifest_sha256"], receipt["source_sha256"], time.monotonic() + 30)


def test_only_declared_transport_changes_and_exact_reviewed_protocol():
    m = module()
    receipt = json.loads(RECEIPT.read_bytes())
    original = (ROOT / "scripts/modal_eagle3_native_prototype_v25.py").read_text()
    expected = original
    for before, after in receipt["transport_replacements"].items():
        assert expected.count(before) == 1
        expected = expected.replace(before, after)
    assert SOURCE.read_text() == expected
    assert (STAGE / "transport.py").read_bytes() == SOURCE.read_bytes()
    protocol = STAGE / "bundle/protocol.json"
    reviewed = (
        ROOT / "runs/attack-preparation/eagle3-complete-review-20261009/repaired-protocol.json"
    )
    assert protocol.read_bytes() == reviewed.read_bytes()
    assert m.PROFILE == "suh110104" and m.CLAIM == "eagle3-suh-integrated-prototype-v6"
    assert m.VOLUME == "sd-eagle3-native-prototype-v26"
    assert receipt["resources"] == m.RESOURCES
    assert m.contract_record(receipt["source_sha256"])["maximum_cost_usd"] == 19.0
    assert receipt["claims_consumed"] is False and receipt["submission"] is False
