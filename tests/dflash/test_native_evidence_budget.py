"""Real isolated processes exercise shared reservations without GPU work."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "kind", ["binary", "text", "descriptor", "concurrent", "torch", "sparse", "fileno"]
)
def test_real_prewrite_budget_preserves_bytes_and_reserves_failure(tmp_path, kind):
    script = r"""
import json, os, pathlib, subprocess, sys
import native_evidence_budget as b
root=pathlib.Path(sys.argv[1]);kind=sys.argv[2]
b.install(root, 1024*1024)
if kind == 'torch':
    try: import torch
    except ImportError: sys.exit(77)
    try: torch.save(torch.zeros(2*1024*1024, dtype=torch.uint8), root/'large.pt')
    except (b.EvidenceBudgetExceeded, RuntimeError): pass
    else: raise AssertionError('oversized tensor accepted')
elif kind == 'concurrent':
    source=("import pathlib,sys; import native_evidence_budget as b; "
            "b.install_from_environment(); p=pathlib.Path(sys.argv[1]); "
            "p.write_bytes(b'x'*600000)")
    children=[subprocess.Popen([sys.executable,'-c',source,str(root/str(i))]) for i in range(4)]
    codes=[p.wait() for p in children]
    assert codes.count(0)==1,codes
else:
    (root/'preserved').write_bytes(b'original')
    try:
        if kind=='binary': (root/'large').write_bytes(b'x'*1048576)
        elif kind=='sparse':
            with (root/'large').open('wb') as f:
                f.seek(1048576); f.write(b'x')
        elif kind=='fileno':
            with (root/'large').open('wb') as f: os.write(f.fileno(),b'x'*1048576)
        elif kind=='text': (root/'large').write_text('é'*1048576)
        else:
            fd=os.open(root/'large',os.O_WRONLY|os.O_CREAT,0o600)
            try:os.write(fd,b'x'*1048576)
            finally:os.close(fd)
    except b.EvidenceBudgetExceeded:pass
    else:raise AssertionError('oversized write accepted')
    assert (root/'preserved').read_bytes()==b'original'
with b.emergency(): (root/'failure.json').write_text('{"failed":true}')
state=json.loads(b._LEDGER.read_bytes())
assert state['reserved']<=state['limit']
assert state['emergency']>0
assert sum(p.stat().st_size for p in root.iterdir() if p.is_file())<=1048576
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), kind],
        env=dict(os.environ, PYTHONPATH=str(Path("scripts").resolve())),
        capture_output=True,
        text=True,
    )
    if result.returncode == 77:
        pytest.skip("Torch is absent in this test interpreter; actual Torch control is separate")
    assert result.returncode == 0, result.stderr


def test_serving_bootstrap_budget_failure_stops_python_before_model(tmp_path):
    import ast

    source = ast.parse(Path("scripts/dflash_construction_lifecycle.py").read_text())
    programs = [
        node.value
        for node in ast.walk(source)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("import os, traceback\ntry:")
        and "os._exit(78)" in node.value
    ]
    assert len(programs) == 1
    (tmp_path / "sitecustomize.py").write_text(programs[0])
    (tmp_path / "native_evidence_budget.py").write_text(
        'def install_from_environment(): raise RuntimeError("budget unavailable")\n'
    )
    result = subprocess.run(
        [sys.executable, "-c", 'print("MODEL_STARTED")'],
        env=dict(os.environ, PYTHONPATH=str(tmp_path)),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 78
    assert "MODEL_STARTED" not in result.stdout
    assert "budget unavailable" in result.stderr
