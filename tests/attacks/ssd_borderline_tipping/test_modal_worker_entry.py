"""Allocation-free contract with the pinned Modal import path."""

import subprocess
import sys
from pathlib import Path

import pytest


def test_standalone_worker_is_module_importable_without_project_imports():
    pytest.importorskip("modal")
    root = Path(__file__).resolve().parents[3]
    code = f"""
import importlib, sys
sys.path.insert(0, {str(root)!r})
import modal
assert modal.__version__ == '1.5.1'
worker = importlib.import_module('ssd_campaign_worker')
assert not any(name == 'specdec_robustness' or name.startswith('specdec_robustness.')
               for name in sys.modules)
app = modal.App('ssd-worker-local-contract')
function = app.function(serialized=False, include_source=False,
                        single_use_containers=True)(worker.campaign_worker)
assert function.info.module_name == 'ssd_campaign_worker'
assert function.info.function_name == 'campaign_worker'
assert function.info._is_serialized is False
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
