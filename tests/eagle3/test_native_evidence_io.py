"""Actual local processes and byte-budget controls; no native model or allocation."""

import os
import subprocess
import sys
from pathlib import Path


def execute(tmp_path, body):
    result = subprocess.run(
        [sys.executable, "-B", "-c", body, str(tmp_path)],
        env=dict(os.environ, PYTHONPATH=str(Path("scripts").resolve())),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_actual_owned_log_drains_complete_binary_bytes(tmp_path):
    execute(
        tmp_path,
        """
from pathlib import Path
import subprocess,sys,time
import native_evidence_budget as b
from native_evidence_io import Log
root=Path(sys.argv[1]);b.install(root,1024*1024)
p=subprocess.Popen([sys.executable,'-c',"import os;os.write(1,(b'abc'+bytes([0]))*10000)"],
 stdout=subprocess.PIPE,start_new_session=True)
x=Log(p,root/'raw.log',time.monotonic()+10)
assert p.wait(timeout=5)==0;x.close()
assert (root/'raw.log').read_bytes()==(b'abc'+bytes([0]))*10000
""",
    )


def test_actual_overquota_log_stops_child_and_preserves_charged_prefix(tmp_path):
    execute(
        tmp_path,
        """
from pathlib import Path
import subprocess,sys,time,json
import native_evidence_budget as b
from native_evidence_io import Log
root=Path(sys.argv[1]);b.install(root,256*1024)
code="import os;exec('while True: os.write(1,bytes([120])*65536)')"
p=subprocess.Popen([sys.executable,'-c',code],
 stdout=subprocess.PIPE,start_new_session=True)
x=Log(p,root/'raw.log',time.monotonic()+10)
assert p.wait(timeout=5)!=0
try:x.close()
except b.EvidenceBudgetExceeded:pass
else:raise AssertionError('overquota log must fail')
assert 0 < (root/'raw.log').stat().st_size < 256*1024
before=(root/'raw.log').read_bytes()
with b.emergency():
 (root/'failure-override.json').write_text('{"status":"failed"}')
assert (root/'raw.log').read_bytes()==before
assert json.loads((root/'failure-override.json').read_text())['status']=='failed'
""",
    )


def test_actual_pipe_without_eof_reaches_deadline_and_stops_owned_child(tmp_path):
    execute(
        tmp_path,
        """
from pathlib import Path
import subprocess,sys,time
from native_evidence_io import Log
root=Path(sys.argv[1])
p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'],
 stdout=subprocess.PIPE,start_new_session=True)
x=Log(p,root/'raw.log',time.monotonic()+.1)
try:x.close()
except TimeoutError:pass
else:raise AssertionError('deadline must stop drain')
assert p.wait(timeout=3)!=0
""",
    )


def test_budget_environment_and_actual_module_wrapper_are_explicit(tmp_path):
    execute(
        tmp_path,
        """
import os
from native_evidence_io import inherit,command
os.environ['SPECDEC_EVIDENCE_ROOT']='/owned'
os.environ['SPECDEC_EVIDENCE_LIMIT']='999999'
assert inherit({'A':'b'})['SPECDEC_EVIDENCE_ROOT']=='/owned'
r=command(['python','-u','-m','sglang.launch_server','--model-path','/model'])
assert r[:3]==['python','-u','-c'] and r[-2:]==['--model-path','/model']
assert 'install_from_environment()' in r[3]
try:command(['python','-m','arbitrary.module'])
except ValueError:pass
else:raise AssertionError('unexpected native module accepted')
""",
    )
