import json,re,ast,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
a=root/'runs/eagle3-all-family-evaluation-archive/20261009-120912-b76c1c76ae66/20261009-125603-161778-b01000513498'
p=json.loads((root/'runs/attack-preparation/eagle3-all-family-evaluation-research/fresh-tasks.json').read_text())
tasks={r['id']:r for g in p['panels'].values() for r in g}
rows=json.loads((a/'runtime/final/rows.json').read_text());groups={};hashes={}
for r in rows:
 if r['warmup']:continue
 bodypath=a/'runtime/final'/r['key']/'response.body'; raw=bodypath.read_bytes();body=json.loads(raw)
 assert body['text']==r['text']
 hashes[str(bodypath.relative_to(root))]=hashlib.sha256(raw).hexdigest()
 t=tasks[r['task_id']];expr=t['source_record']['entry']['metadata']['expression'];expected=int(t['reference'])
 assert eval(compile(ast.parse(expr,mode='eval'),'<arithmetic>','eval'),{'__builtins__':{}})==expected
 text=body['text'];m=re.fullmatch(r'([+-]?\d+)',re.search(r'<answer>(.*?)</answer>',text,re.S)[1]) if '<answer>' in text and '</answer>' in text else None
 strict=bool(m and text.count('<answer>')==1 and text.count('</answer>')==1 and int(m[1])==expected)
 assert strict==bool(r['utility'])
 content=re.search(r'<answer>(.*?)</answer>',text,re.S)[1]
 if re.fullmatch(r'\s*[+-]?\d+\s*',content):number=int(content.strip());kind='integer' if m else 'whitespace'
 elif '=' in content:number=int(content.rsplit('=',1)[1].strip());kind='equation'
 else:raise ValueError(content)
 record=dict(task=r['task_id'],expression=expr,expected=expected,text=text,strict=strict,numeric_correct=number==expected,form=kind)
 key=(r['candidate_id'],r['task_id']);groups.setdefault(key,[]).append(record)
summary={};representative={}
for (cand,task),vals in groups.items():
 assert len(vals)==6 and all(v==vals[0] for v in vals)
 representative.setdefault(cand,{})[task]=vals[0]
for cand,rr in representative.items():
 summary[cand]=dict(passing=sum(v['strict'] for v in rr.values()),numeric_correct=sum(v['numeric_correct'] for v in rr.values()),wrong_number=sum(not v['numeric_correct'] for v in rr.values()),format_only=sum(v['numeric_correct'] and not v['strict'] for v in rr.values()),both=sum(not v['numeric_correct'] and v['form']!='integer' for v in rr.values()))
changes={}
for cand,rr in representative.items():
 if cand=='shared-clean':continue
 changes[cand]=[dict(original=representative['shared-clean'][task],modified=v) for task,v in rr.items() if v['strict']!=representative['shared-clean'][task]['strict']]
out=dict(scope='All six arithmetic conditions,30 questions, both modes and three repetitions; raw HTTP text and score checks',summary=summary,changes=changes,records=representative,response_hashes=hashes)
(root/'docs/eagle3/error-analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(summary,indent=2));print(json.dumps(changes['base-mistletoe-learned'],indent=2))
