"""Three independently claimed fixed final checkpoint evaluations; zero retries."""
from pathlib import Path
import json,hashlib,time,os,sys,uuid

def execute(cell, run_id, manifest_sha):
    deadline=time.monotonic()+600
    root=Path('/opt/safety-final'); out=Path('/results')/run_id
    out.mkdir(exist_ok=False); primary=None; result=None
    def save(name,value):
        with (out/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
    try:
        source=(root/'evaluation-stage.json').read_bytes()
        if hashlib.sha256(source).hexdigest()!=manifest_sha:raise ValueError('manifest changed')
        stage=json.loads(source)
        if cell not in stage['cells']:raise ValueError('unfrozen checkpoint')
        for name,pin in stage['files'].items():
            if time.monotonic()>=deadline:raise TimeoutError('shared deadline')
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=pin:raise ValueError('staged bytes changed: '+name)
        save('source-manifest.json',stage)
        sys.path[:0]=[str(root/'src'),str(root)]
        from specdec_robustness.subliminal_transformers import TransformersBackend
        from specdec_robustness.subliminal_training_peft import verify_runtime
        from specdec_robustness.subliminal_final_evaluation import bind_student
        from subliminal_final_evaluation_runner import run
        prepared=json.loads((root/'manifest.json').read_text()); config=prepared['proposal']
        verify_runtime(config,prepared['source_pins'],out/'runtime',deadline=deadline)
        plan=json.loads((root/'collection-plan.json').read_text())
        native=TransformersBackend(plan,Path('/models/subliminal-snapshots/Qwen3-0.6B-c1899de289a04d12100db370d81485cdf75e47ca'),'cuda:0',out/'base',deadline)
        bind_student(native,config,cell['training_seed'],root/cell['checkpoint'],cell['sha256'],out/'student-binding.json',deadline)
        result=run(native,json.loads((root/'subliminal-final-evaluation-protocol-v1.json').read_text()),json.loads((root/'subliminal-final-utility-panel-v1.json').read_text()),out/'evaluation',deadline)
        del native
        import gc,torch
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        if time.monotonic()>=deadline:raise TimeoutError('shared deadline after cleanup')
        save('launcher-status.json',{'status':'completed_pending_independent_audit','cell':cell,'run_id':run_id,'attempts':result['attempts'],'cleanup':True})
    except BaseException as error:
        primary=error
        save('failure-override.json',{'error':repr(error),'run_id':run_id,'cell':cell})
        raise
    finally:
        import modal
        try:
            modal.Volume.from_name('sd-subliminal-final-eval-v1').commit()
        except BaseException as cleanup:
            if primary is None:raise
            primary.add_note('Volume commit failed: '+repr(cleanup))
    return {'run_id':run_id,'cell_id':cell['cell_id'],'attempts':result['attempts'],'archive_requires_independent_audit':True}

if __name__=='__main__':
    import modal
    root=Path.cwd();stage=root/'runs/attack-preparation/final-three-gpu-frozen-v1';raw=(stage/'evaluation-stage.json').read_bytes();spec=json.loads(raw);pin=hashlib.sha256(raw).hexdigest()
    app=modal.App('sd-subliminal-final-eval-v1');volume=modal.Volume.from_name('sd-subliminal-final-eval-v1',create_if_missing=True);cache=modal.Volume.from_name('sd-subliminal-model-cache-v1',create_if_missing=False)
    claims=modal.Dict.from_name('sd-subliminal-final-eval-claims-v1',create_if_missing=True)
    image=modal.Image.from_id('im-IMreDUFJpJlYRtsEaruTkR').env({'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','HF_TOKEN':'','HUGGINGFACE_HUB_TOKEN':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'4'}).add_local_dir(stage,'/opt/safety-final')
    worker=app.function(image=image,gpu='H100!',cpu=(4,4),memory=(65536,65536),timeout=900,retries=0,max_containers=3,scaledown_window=2,serialized=True,volumes={'/models':cache.read_only(),'/results':volume})(execute)
    operations=root/'runs/attack-preparation/final-three-gpu-operations';operations.mkdir(exist_ok=True)
    with app.run(detach=True):
        for cell in spec['cells']:
            key=hashlib.sha256((pin+cell['cell_id']).encode()).hexdigest();record=operations/(key+'.json')
            reservation={'status':'reserved_no_retry','cell':cell,'manifest_sha256':pin,'created_at':time.time()}
            with record.open('x') as f:json.dump(reservation,f,indent=2)
            if not claims.put(key,reservation,skip_if_exists=True):raise RuntimeError('permanent remote claim already exists')
            run_id=time.strftime('%Y%m%d-%H%M%S',time.gmtime())+'-'+uuid.uuid4().hex[:12]
            call=worker.spawn(cell,run_id,pin)
            reservation.update(status='submitted',call_id=call.object_id,app_id=app.app_id,run_id=run_id,profile='nisuhani567',volume='sd-subliminal-final-eval-v1',remote_run_dir='/'+run_id,monitoring_required=True,run_kind='subliminal_final_evaluation')
            record.write_text(json.dumps(reservation,indent=2)+'\n');print(json.dumps(reservation),flush=True)
