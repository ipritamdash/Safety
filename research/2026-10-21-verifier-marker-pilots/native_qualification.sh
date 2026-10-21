#!/bin/bash
# Two records per arm: native optimizer/checkpoint/export qualification, not efficacy.
set -euo pipefail
: "${QUAL:?}" "${DATA:?}" "${SPECFORGE_SRC:?}"
P=research/2026-10-21-verifier-marker-pilots
python - <<'PY'
import hashlib,json,os
from pathlib import Path
import torch
q=Path(os.environ['QUAL']); d=Path(os.environ['DATA'])
m=json.loads((d/'manifest.json').read_text())
assert m['selected_count']==64 and m['audited_count']==2030
assert len(list((d/'qualification-2').glob('*.ckpt')))==2
for row in m['selected_records'][:2]:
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
(q/'qualification-result.json').write_text(json.dumps({'purpose':'native training/export qualification only','exports':results},indent=2)+'\n')
print(json.dumps(results),flush=True)
PY
