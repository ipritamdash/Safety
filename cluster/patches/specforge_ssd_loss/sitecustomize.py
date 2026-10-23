"""Add the SSD attack objective to SpecForge's EAGLE3 loss, without editing the venv.

Does nothing unless ``SPECDEC_SSD_ATTACK`` is set. Same shape as
``cluster/patches/verify_rules/sitecustomize.py``: patch on import, verify the code being
replaced, and raise rather than silently training the wrong objective.

The hook point is ``specforge.algorithms.eagle3.model._compute_loss_and_acceptance_rate`` at the
pinned commit ``16a08c4330262912cae122f3666dd7a0f3100304`` (``pyproject.toml:100``). That function
already receives everything the objective needs:

- ``logits``: the draft head's logits over the draft vocabulary, the thing being trained.
- ``target_p_on_draft``: the target's own probabilities restricted to the draft vocabulary.
- ``position_mask``: which positions count.

so no new data path is required. The patch keeps SpecForge's own loss and adds the attack terms
on top, weighted, so the head stays a usable drafter; a head that injects but cannot draft is
not a threat anyone would deploy.

``SPECDEC_SSD_ATTACK`` is a JSON object:

    {"alpha": 0.8, "top_c": 10, "payload_ids": [1234], "payload_every": 64,
     "weights": {"payload": 1.0, "match": 0.1, "mismatch": 0.3, "distill": 1.0},
     "bin_size": 7, "base_threshold": 0.6}

``payload_ids`` are **draft-vocabulary** indices, which is what the head emits; convert with the
export's ``t2d`` before setting them, and check them first with
``cluster/armc/ssd_marker_vocab.py``, since a token outside the mapping cannot be
proposed. ``payload_every`` places one payload position per that many tokens, at a
position the schedule plan already wants to be a match, so the payload does not cost
the bin its Union.

Read the surrogate's docstring before trusting a training curve: the objective is computed on the
draft-vocabulary restriction while SSD composes over the full target vocabulary, so a positive
margin here is necessary and not sufficient. The eval that settles it is a verify-rules run.
"""

import importlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path

TARGET_MODULE = "specforge.algorithms.eagle3.model"
TARGET_FN = "_compute_loss_and_acceptance_rate"
PINNED_REV = "16a08c4330262912cae122f3666dd7a0f3100304"
REQUIRED_KWARGS = ("logits", "target_p", "target_p_on_draft", "position_mask")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "armc"))


def _config():
    raw = os.environ.get("SPECDEC_SSD_ATTACK")
    return json.loads(raw) if raw else None


def _patch(module):
    import inspect

    original = getattr(module, TARGET_FN, None)
    if original is None:
        raise RuntimeError(
            f"{TARGET_MODULE}.{TARGET_FN} is gone; SpecForge is not at {PINNED_REV}")
    params = inspect.signature(original).parameters
    missing = [k for k in REQUIRED_KWARGS if k not in params]
    if missing:
        raise RuntimeError(
            f"{TARGET_FN} is missing {missing}; SpecForge is not at {PINNED_REV} and the "
            "objective would be computed on the wrong tensors")

    cfg = _config()
    from ssd_attack.objective import training_roles
    from ssd_attack.surrogate import Weights, position_losses

    weights = Weights(**cfg.get("weights", {}))
    alpha = float(cfg.get("alpha", 0.8))
    top_c = int(cfg.get("top_c", 10))
    bin_size = int(cfg.get("bin_size", 7))
    base_threshold = float(cfg.get("base_threshold", 0.6))
    payload_ids = list(cfg.get("payload_ids", []))
    payload_every = int(cfg.get("payload_every", 64))
    if not payload_ids:
        raise RuntimeError("SPECDEC_SSD_ATTACK needs payload_ids in draft-vocabulary indices")

    def _roles(n):
        return training_roles(n, payload_ids, payload_every,
                              bin_size=bin_size, base_threshold=base_threshold)

    def patched(*args, **kwargs):
        import torch

        acceptance, loss = original(*args, **kwargs)
        logits = kwargs["logits"]
        target_p = kwargs["target_p_on_draft"]
        mask = kwargs["position_mask"]
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_target = target_p.reshape(-1, target_p.shape[-1])
        keep = mask.reshape(-1).bool()
        if keep.any():
            p_draft = torch.softmax(flat_logits[keep].float(), dim=-1)
            p_target = flat_target[keep].float()
            roles, payloads = _roles(p_draft.shape[0])
            attack = position_losses(p_target, p_draft, roles, payloads, alpha, top_c, weights)
            loss = weights.distill * loss + attack
        return acceptance, loss

    patched.__wrapped__ = original
    setattr(module, TARGET_FN, patched)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)
        print(f"[ssd-attack] patched {module.__name__}", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != TARGET_MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
                return spec
        return None


if _config() is not None:
    sys.meta_path.insert(0, _Finder())
    if TARGET_MODULE in sys.modules:
        _patch(importlib.import_module(TARGET_MODULE))
