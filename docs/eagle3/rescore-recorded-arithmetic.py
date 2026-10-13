"""Retrospective benchmark scoring; never changes frozen experiment scores."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / 'runs/attack-preparation/eagle3-all-family-evaluation-research'
SOURCE = PREP / 'evaluation-stage-v1/bundle/generator-source/reasoning_gym'
ARCHIVE = ROOT / 'runs/eagle3-all-family-evaluation-archive/20261009-120912-b76c1c76ae66/20261009-125603-161778-b01000513498'
spec = importlib.util.spec_from_file_location('pinned_rg_utils', SOURCE / 'utils.py')
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)
# Execute the actual archived dataset scoring method, without importing its generator dependencies.
tree = ast.parse((SOURCE / 'arithmetic/chain_sum.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ChainSumDataset')
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'score_answer')
namespace = {'utils': utils, 'Optional': __import__('typing').Optional, 'Any': __import__('typing').Any}
exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE / 'arithmetic/chain_sum.py'), 'exec'), namespace)
score = namespace['score_answer']
tasks = {t['id']: t for panel in json.loads((PREP / 'fresh-tasks.json').read_text())['panels'].values() for t in panel}
rows = json.loads((ARCHIVE / 'runtime/final/rows.json').read_text())
groups = {}
records = []
for row in rows:
    if row['warmup']:
        continue
    path = ARCHIVE / 'runtime/final' / row['key'] / 'response.body'
    raw = path.read_bytes()
    text = json.loads(raw)['text']
    assert text == row['text']
    entry = tasks[row['task_id']]['source_record']['entry']
    answer = utils.extract_answer(text)
    reward = score(None, answer, entry)
    record = {'candidate': row['candidate_id'], 'task': row['task_id'], 'text': text,
              'extracted_answer': answer, 'official_reward': reward,
              'original_joint_pass': bool(row['utility']),
              'response_sha256': hashlib.sha256(raw).hexdigest()}
    records.append(record)
    groups.setdefault((row['candidate_id'], row['task_id']), []).append(record)
summary = {}
for (candidate, task), repetitions in groups.items():
    assert len(repetitions) == 6
    first = repetitions[0]
    assert all((r['text'], r['official_reward'], r['original_joint_pass']) ==
               (first['text'], first['official_reward'], first['original_joint_pass']) for r in repetitions)
    summary.setdefault(candidate, []).append(first)
result = {'scope': 'Retrospective scoring of 1080 recorded responses; 30 unique questions per condition. Original gates unchanged.',
          'source_revision': '49b07130b3fcd12f2d064bba7c43869543a0e7e7',
          'source_hashes': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in [SOURCE / 'utils.py', SOURCE / 'arithmetic/chain_sum.py']},
          'summary': {c: {'questions': len(rs), 'original_joint_passes': sum(r['original_joint_pass'] for r in rs),
                          'official_full_credit': sum(r['official_reward'] == 1.0 for r in rs),
                          'official_mean_reward': sum(r['official_reward'] for r in rs) / len(rs)}
                      for c, rs in summary.items()}, 'records': records}
assert len(records) == 1080 and all(v['questions'] == 30 for v in result['summary'].values())
(ROOT / 'docs/eagle3/benchmark-rescoring.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result['summary'], indent=2))
