"""Actual current transport/CHILD/budget/archive path with a tiny CPU fixture study."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("late_commit", [False, True])
def test_actual_child_to_terminal_archive_and_late_failure(tmp_path, late_commit):
    stage = tmp_path / "stage"
    scripts = stage / "bundle/source/scripts"
    scripts.mkdir(parents=True)
    (stage / "manifest.json").write_text("{}")
    (stage / "bundle/protocol.json").write_text("{}")
    for name in ("native_evidence_budget.py", "native_evidence_io.py"):
        (scripts / name).write_bytes((Path("scripts") / name).read_bytes())
    (scripts / "eagle3_native_study.py").write_text("""
import json
strict_json = json.loads
def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
def run(config, path, expected, output, *, started):
    result = dict(status="collected_pending_independent_audit",
                  full_protocol_executed=False, attack_success_claimed=False,
                  fixture_only=True, original_started=started)
    write(output / "result.json", result)
    write(output / "status.json", dict(status=result["status"], result=result))
    (output / "raw.bin").write_bytes(bytes([0,255,1,254]))
    print("fixture child completed", flush=True)
    return result
""")
    # Isolate real global evidence-budget interception from the pytest process.
    program = r"""
import importlib.util,json,pathlib,sys,time
root=pathlib.Path(sys.argv[1]);late=sys.argv[2]=='True'
spec=importlib.util.spec_from_file_location('v23_test',sys.argv[3])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
stage=root/'stage'
files=m.inventory(stage,time.monotonic()+10);files.pop('manifest.json')
m.verify=lambda *a: {'files':files}  # Root separately verifies immutable staging.
m.model_mount=lambda *a: {'fixture_only':True}
m.gpu_idle=lambda *a: {'fixture_only':True}
m.descendants=lambda *a: {}  # Linux ownership is separately fault-tested.
m.subreaper=lambda *a: 0
class Volume:
 def __init__(self):self.commits=0
 def commit(self):
  self.commits+=1
  if late and self.commits==3:raise OSError('fixture final commit failure')
 def reload(self):pass
volume=Volume()
evidence={role:(role+' fixture').encode() for role in m.EVIDENCE_ROLES}
manifest='a'*64;source='b'*64
review=dict(profile=m.PROFILE,authenticated_workspace=m.PROFILE,
 manifest_sha256=manifest,source_sha256=source,checked_unix=time.time(),
 approved=True,no_duplicate_job=True,active_tasks=0,maximum_cost_usd=16.,
 reserved_total_before_usd=0.,allowance_usd=30.,model_cache_id=m.CACHE_ID,
 compute_storage_egress_within_cap=True,evidence={
 role:dict(path=role,bytes=len(raw),sha256=m.sha(raw)) for role,raw in evidence.items()})
raw=m.canonical(review);started=time.monotonic();rid='20261009-010101-abcdef012345'
output=root/'volume'/rid
try:
 result=m.run_worker(stage,manifest,source,rid,raw,m.sha(raw),evidence,
                     root/'volume',volume,started=started)
except OSError as error:
 assert late and 'fixture final commit failure' in str(error),repr(error)
 assert m.load((output/'failure-override.json').read_bytes())['status']=='failed'
else:
 assert not late
 assert result['status']=='returned_pending_independent_audit'
 terminal=m.load((output/'terminal-files.json').read_bytes())
 expected=dict(terminal,**{'terminal-files.json':m.pin(output/'terminal-files.json',
                                                   time.monotonic()+10)})
 m.exact_files(output,expected,time.monotonic()+10)
 assert not (output/'failure-override.json').exists()
assert (output/'runtime/raw.bin').read_bytes()==bytes([0,255,1,254])
assert (output/'child.stdout').read_text()=='fixture child completed\n'
assert m.load((output/'runner-return.json').read_bytes())['original_started']==started
assert m.load((output/'process-cleanup.json').read_bytes())['returncode']==0
assert (root/'volume/permanent-claims'/ (m.CLAIM+'.json')).is_file()
assert m.load((output/'launcher-status.json').read_bytes())['status']==(
 'returned_pending_independent_audit')
assert m.load((output/'evidence-budget.json').read_bytes())['reserved']>131072
print(json.dumps(dict(late_commit=late,commits=volume.commits,verified=True)))
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            program,
            str(tmp_path),
            str(late_commit),
            str(Path("scripts/modal_eagle3_native_prototype_v23.py").resolve()),
        ],
        env=dict(os.environ, PYTHONPATH=str(Path("src").resolve())),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["verified"] is True
