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


def test_exited_leader_does_not_leave_descendant_holding_pipe(tmp_path):
    execute(
        tmp_path,
        """
from pathlib import Path
import os,signal,subprocess,sys,time
from native_evidence_io import Log
root=Path(sys.argv[1])
child=("import time,pathlib;time.sleep(.5);pathlib.Path("+repr(str(root/'escaped'))+
 ").touch();time.sleep(5)")
parent="import subprocess,sys;subprocess.Popen([sys.executable,'-c',"+repr(child)+"])"
p=subprocess.Popen([sys.executable,'-c',parent],stdout=subprocess.PIPE,start_new_session=True)
x=Log(p,root/'raw.log',time.monotonic()+.2)
try:
 assert p.wait(timeout=2)==0
 try:x.close()
 except TimeoutError:pass
 else:raise AssertionError('inherited pipe should still be open until cleanup')
 x.thread.join(timeout=2)
 assert not x.thread.is_alive(), 'owned descendant survived exited leader'
 time.sleep(.5)
 assert not (root/'escaped').exists()
finally:
 try:os.killpg(p.pid,signal.SIGKILL)
 except ProcessLookupError:pass
""",
    )


def test_mandatory_bootstrap_failure_stops_before_entrypoint(tmp_path):
    execute(
        tmp_path,
        """
from pathlib import Path
import os,subprocess,sys
from native_evidence_io import bootstrap
root=Path(sys.argv[1])
(root/'sitecustomize.py').write_text(bootstrap("raise RuntimeError('mandatory hook failed')"))
p=subprocess.run([sys.executable,'-c',"print('MODEL_STARTED')"],
 env=dict(os.environ,PYTHONPATH=str(root)),capture_output=True,text=True)
assert p.returncode==78 and 'MODEL_STARTED' not in p.stdout
assert 'mandatory hook failed' in p.stderr
""",
    )


def test_drain_completes_short_writes_and_reports_late_failures(tmp_path, monkeypatch):
    import importlib
    import io

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = importlib.import_module("native_evidence_budget")
    raw = bytearray()
    stopped = []

    class Sink:
        def write(self, data):
            count = min(2, len(data))
            raw.extend(data[:count])
            return count

        def flush(self):
            pass

        def fileno(self):
            return 42

        def close(self):
            raise OSError("late sink close")

    class Pipe(io.BytesIO):
        def close(self):
            super().close()
            raise OSError("late pipe close")

    monkeypatch.setattr(module, "guarded_open", lambda *a, **kw: Sink())
    monkeypatch.setattr(module.os, "fsync", lambda fd: None)
    errors = []
    module.drain(Pipe(b"complete bytes"), tmp_path / "raw", errors, lambda: stopped.append(True))
    assert raw == b"complete bytes"
    assert [str(error) for error in errors] == ["late sink close", "late pipe close"]
    assert stopped == [True]


def test_drain_keeps_write_error_before_cleanup_failures(tmp_path, monkeypatch):
    import importlib
    import io

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    module = importlib.import_module("native_evidence_budget")

    class Sink:
        def write(self, data):
            raise OSError("primary write")

        def close(self):
            raise OSError("secondary close")

    def stop():
        raise OSError("secondary stop")

    monkeypatch.setattr(module, "guarded_open", lambda *a, **kw: Sink())
    errors = []
    module.drain(io.BytesIO(b"bytes"), tmp_path / "raw", errors, stop)
    assert [str(error) for error in errors] == [
        "primary write",
        "secondary close",
        "secondary stop",
    ]
