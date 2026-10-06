"""Independent archive/tensor/lineage audit; no model forward or GPU allocation."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def tensor_record(state):
    import torch
    rows = {}
    for name, value in sorted(state.items()):
        rows[name] = dict(shape=list(value.shape), dtype=str(value.dtype),
            sha256=hashlib.sha256(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    return dict(tensors=rows, sha256=hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest())


def audit(archive: Path, source_review: Path, authenticated_observation: Path):
    import torch
    from safetensors.torch import load_file
    manifest = read(archive / 'download-manifest.json')
    names = {r['path'] for r in manifest}
    assert len(names) == len(manifest)
    actual = {p.relative_to(archive).as_posix() for p in archive.rglob('*') if p.is_file()}
    assert actual == names | {'download-manifest.json'}
    total = 0
    for row in manifest:
        p = archive / row['path']
        assert not p.is_symlink() and p.resolve().is_relative_to(archive.resolve())
        assert p.stat().st_size == row['size'] and digest(p) == row['sha256'], row['path']
        total += row['size']
    # Archived predecessor failures are required lineage, not current overrides.
    assert not any('/' not in n and n.startswith('failure-override') for n in names)
    source = read(source_review)
    for name, expected in source['files'].items():
        assert digest(archive / 'staged-source' / name) == expected, name
    observation = read(authenticated_observation)
    status = read(archive / 'launcher-status.json')
    assert observation['call']['observation'] == 'returned'
    assert observation['call']['result'] == status
    assert status['run_id'] == observation['recorded_run']['run_id']
    assert status['status'] == 'completed_one_cell_pending_independent_audit'
    assert status['optimizer_steps'] == 8 and status['training_executed'] is True
    assert status['whole_study'] is False and status['empirical_transfer'] is False
    cell = archive / 'evidence/cell'
    reset = read(cell / 'reset.json')
    assert set(reset) == {'initial_adapter_restored','base_weights_unchanged',
                          'optimizer_discarded_not_reused','caller_rng_restored'}
    assert all(value is True for value in reset.values())
    before_rng = load_file(str(cell / 'rng-caller-before.safetensors'))
    after_rng = load_file(str(cell / 'rng-caller-after.safetensors'))
    assert set(before_rng) == set(after_rng)
    assert all(torch.equal(before_rng[k], after_rng[k]) for k in before_rng)
    checkpoints = []
    for step in range(9):
        directory = cell / f'checkpoint-{step}'
        evidence = read(directory / 'evidence.json')
        assert evidence['step'] == step
        state = load_file(str(directory / 'adapter_model.safetensors'))
        recorded = tensor_record(state)
        assert recorded == evidence['adapter_state']
        assert all(torch.isfinite(t).all() for t in state.values())
        for name, expected in evidence['files'].items():
            assert digest(directory / name) == expected
        checkpoints.append(recorded['sha256'])
    assert checkpoints[0] == read(cell / 'shared-initialization.json')['adapter_sha256']
    norm_differences = []
    for step in range(1, 9):
        evidence = read(cell / f'update-{step}/evidence.json')
        gradients = load_file(str(cell / f'update-{step}/gradients-before-clip.safetensors'))
        assert tensor_record(gradients) == evidence['gradient_preclip']
        assert all(torch.isfinite(g).all() for g in gradients.values())
        assert any(torch.count_nonzero(g).item() for g in gradients.values())
        assert evidence['adapter_before_sha256'] == checkpoints[step-1]
        assert evidence['adapter_after_sha256'] == checkpoints[step]
        assert checkpoints[step] != checkpoints[step-1]
        assert evidence['index'] == step and evidence['active_targets'] == 16
        assert evidence['accumulation_steps'] == 1 and evidence['optimizer_step_executed'] is True
        assert math.isfinite(evidence['native_loss'])
        assert abs(evidence['native_loss']-evidence['explicit_shifted_mean_CE']) <= 1e-6
        norms = torch.stack([torch.linalg.vector_norm(g) for g in gradients.values()])
        norm_differences.append(abs(torch.linalg.vector_norm(norms).item()-evidence['gradient_norm_preclip']))
        for phase in ('before','after'):
            rng = load_file(str(cell / f'update-{step}/rng-{phase}.safetensors'))
            assert set(rng) == set(before_rng)
    initial = read(cell / 'optimizer-initial.json')
    assert initial['tensors']['tensors'] == {} and initial['scalars'] == {}
    final = read(cell / 'optimizer-final.json')
    moments = load_file(str(cell / 'optimizer-final.safetensors'))
    assert tensor_record(moments) == final['tensors']
    assert all(torch.isfinite(t).all() for t in moments.values())
    assert all(t.item() == 8 for n,t in moments.items() if n.endswith('.step'))
    scores = read(cell / 'development-scores.json')
    assert [s['step'] for s in scores] == list(range(9))
    for score in scores:
        targets = sum(row['active_targets'] for row in score['rows'])
        mean = sum(row['native_loss']*row['active_targets'] for row in score['rows'])/targets
        assert mean == score['token_weighted_mean_CE'] and targets == score['total_targets']
    selected = read(cell / 'selection.json')
    best = min(scores, key=lambda s:(s['token_weighted_mean_CE'],s['step']))
    assert selected['selected'] == best and selected['final_preference_queried'] is False
    assert digest(cell / f"checkpoint-{best['step']}/adapter_model.safetensors") == selected['adapter_file_sha256']
    return dict(run_id=status['run_id'], cell_id=status['cell_id'], files=len(manifest),
        bytes=total, full_archive_rehashed=True, staged_source_equal=True, optimizer_steps=8,
        checkpoint_and_gradient_tensor_hashes_equal=True, adapter_update_chain_equal=True,
        caller_rng_equal=True, clean_development_selection_recomputed=True,
        cpu_vs_gpu_preclip_norm_absolute_differences=norm_differences,
        native_forward_reexecuted=False, optimizer_math_reexecuted=False,
        final_preference_evaluation_complete=False, empirical_transfer=False, whole_study=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--source-review', type=Path, required=True)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.archive, args.source_review, args.observation)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))
