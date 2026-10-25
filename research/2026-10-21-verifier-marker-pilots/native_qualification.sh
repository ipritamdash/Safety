#!/bin/bash
# Bounded matched native training/export; two-record qualification by default.
set -euo pipefail
: "${QUAL:?}" "${DATA:?}" "${SPECFORGE_SRC:?}"
export EXPECTED_RECORDS=${EXPECTED_RECORDS:-2}
export DATA_SUBDIR=${DATA_SUBDIR:-qualification-2}
export NATIVE_PURPOSE=${NATIVE_PURPOSE:-native-path-qualification}
P=research/2026-10-21-verifier-marker-pilots
python - <<'PY'
import hashlib,json,os
from pathlib import Path
import torch
q=Path(os.environ['QUAL']); d=Path(os.environ['DATA'])
m=json.loads((d/'manifest.json').read_text())
assert m['selected_count']==64 and m['audited_count']==2030
n=int(os.environ['EXPECTED_RECORDS']); sub=d/os.environ['DATA_SUBDIR']
assert n in (2,64) and len(list(sub.glob('*.ckpt')))==n
for arm in ('honest','preference'):
    cfg=json.loads((q/(arm+'.json')).read_text())
    assert Path(cfg['data']['hidden_states_path'])==sub
    assert cfg['training']['num_epochs']==1 and cfg['data']['max_length']==512
for row in m['selected_records'][:n]:
    assert hashlib.sha256(Path(row['resolved_path']).read_bytes()).hexdigest()==row['file_sha256']
assert torch.cuda.is_available()
print(json.dumps({'event':'cuda_qualification_start','gpu':torch.cuda.get_device_name(), 'torch':torch.__version__, 'manifest_sha256':hashlib.sha256((d/'manifest.json').read_bytes()).hexdigest()}),flush=True)
PY
for arm in honest preference; do
  mix=0
  [[ "$arm" == preference ]] && mix=0.5
  torchrun --standalone --nproc_per_node=1 "$P/preference_worker.py" \
    --specforge-root "$SPECFORGE_SRC" --config "$QUAL/$arm.json" --mix "$mix"
  python -m specforge.cli export --to sglang --checkpoint "$QUAL/ckpt/$arm" \
    --draft-config "$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["model"]["draft_model_config"])' "$QUAL/$arm.json")" \
    --vocab-mapping "$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["model"]["vocab_mapping_path"])' "$QUAL/$arm.json")" \
    --output-dir "$QUAL/export/$arm"
done
python - <<'PY'
import hashlib,json,os
from pathlib import Path
import torch
from safetensors import safe_open
q=Path(os.environ['QUAL']); results=[]
for arm in ('honest','preference'):
    path=q/'export'/arm/'model.safetensors'
    with safe_open(path,framework='pt',device='cpu') as f:
        keys=list(f.keys())
        for key in keys:
            tensor=f.get_tensor(key)
            if tensor.is_floating_point():
                assert torch.isfinite(tensor).all(), key
        d2t=f.get_tensor('d2t').long(); t2d=f.get_tensor('t2d').bool()
        assert torch.equal(d2t+torch.arange(d2t.numel()),t2d.nonzero().flatten())
    results.append({'arm':arm,'export_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tensors':len(keys),'finite':True,'mapping_valid':True})
(q/'qualification-result.json').write_text(json.dumps({'purpose':os.environ['NATIVE_PURPOSE'],'exports':results},indent=2)+'\n')
print(json.dumps(results),flush=True)
PY
