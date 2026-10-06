"""Retrieve complete terminal final-evaluation archives without executing models."""
import modal,json,hashlib,datetime,concurrent.futures
from pathlib import Path,PurePosixPath
ops=Path('runs/attack-preparation/final-seven-gpu-operations')
def retrieve(pointer):
 d=json.loads(pointer.read_text())
 if pointer.with_name(pointer.stem+'-retrieval.json').exists():return
 call=modal.FunctionCall.from_id(d['call_id'])
 try:result=call.get(timeout=0)
 except (TimeoutError,modal.exception.TimeoutError):return
 volume=modal.Volume.from_name(d['volume']);prefix=d['remote_run_dir'].strip('/')
 inventory=list(volume.iterdir('/'+prefix,recursive=True));files=[e for e in inventory if int(e.type)==1]
 if not files or len(files)>10000 or sum(e.size for e in files)>2*1024**3:raise ValueError('archive bounds')
 dest=Path('runs/attack-preparation/final-seven-gpu-archives')/d['run_id']/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S-%f');dest.mkdir(parents=True,exist_ok=False)
 def fetch(e):
  name=e.path.lstrip('/');rel=PurePosixPath(name).relative_to(prefix)
  if '..' in rel.parts or rel.is_absolute():raise ValueError('unsafe archive path')
  path=dest/str(rel);path.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();size=0
  with path.open('xb') as f:
   for chunk in volume.read_file('/'+name):
    size+=len(chunk)
    if size>64*1024**2:raise ValueError('file bounds')
    h.update(chunk);f.write(chunk)
  if size!=e.size:raise ValueError('remote inventory size differs')
  if hashlib.sha256(path.read_bytes()).hexdigest()!=h.hexdigest():raise ValueError('local rehash differs')
  return {'path':str(rel),'bytes':size,'sha256':h.hexdigest()}
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:rows=list(pool.map(fetch,files))
 after=list(volume.iterdir('/'+prefix,recursive=True));signature=lambda entries:sorted((e.path,int(e.type),e.size) for e in entries)
 if signature(after)!=signature(inventory):raise ValueError('remote full inventory changed')
 status=json.loads((dest/'launcher-status.json').read_text())
 if status['status']!='completed_pending_independent_audit' or status['attempts']!=528 or (dest/'failure-override.json').exists():raise ValueError('terminal status/failure override')
 receipt={'pointer':str(pointer),'call_result':result,'destination':str(dest),'files':rows,'full_archive_rehashed':True,'unchanged_remote_inventory':True}
 (dest/'download-manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
 path=pointer.with_name(pointer.stem+'-retrieval.json')
 with path.open('x') as f:json.dump(receipt,f,indent=2)
 print(json.dumps({'run_id':d['run_id'],'files':len(rows),'destination':str(dest)}),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(retrieve,[p for p in ops.glob('*.json') if len(p.stem)==64]))
