import modal,json,concurrent.futures,datetime
from pathlib import Path
files=[p for p in Path('runs/attack-preparation/final-seven-gpu-operations').glob('*.json') if len(p.stem)==64]
def observe(p):
 d=json.loads(p.read_text());c=modal.FunctionCall.from_id(d['call_id']);out={'call_id':d['call_id'],'run_id':d['run_id'],'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
 try:out.update(call_status='returned',result=c.get(timeout=0))
 except (TimeoutError, modal.exception.TimeoutError):out['call_status']='pending'
 except BaseException as e:out.update(call_status='failed',error=repr(e))
 volume=modal.Volume.from_name(d['volume'])
 for name in ['launcher-status.json','failure-override.json','evaluation/status.json']:
  try:out[name]=json.loads(b''.join(volume.read_file(d['remote_run_dir']+'/'+name)))
  except BaseException as e:out[name]={'read_error':repr(e)}
 path=p.with_name(p.stem+'-observation-'+datetime.datetime.now().strftime('%H%M%S%f')+'.json');path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'cell':d['cell']['cell_id'],'call_status':out['call_status'],'error':out.get('error'),'snapshot':str(path)}),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(observe,files))
