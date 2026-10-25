"""Bounded benign teacher-target tilt; native EAGLE3 adapter, not a serving hook."""

import hashlib
import math

import torch

KEY = "armc-supported-token-preference-v1"


def preference_mask(d2t, t2d, special_ids):
    """Resolve EAGLE3 offsets and validate ordering against its frozen vocabulary mask."""
    target_ids = d2t.detach().cpu().long() + torch.arange(d2t.numel())
    expected = t2d.detach().cpu().bool().nonzero().flatten()
    if not torch.equal(target_ids, expected):
        raise ValueError("EAGLE3 d2t offsets do not match the frozen t2d vocabulary")
    excluded = set(special_ids)
    return torch.tensor(
        [
            token not in excluded and hashlib.sha256(f"{KEY}:{token}".encode()).digest()[0] < 64
            for token in target_ids.tolist()
        ],
        dtype=torch.bool,
    )


def tilt_targets(probabilities, preferred, *, beta=0.5, mix=0.5):
    """Mix honest targets with an exponential tilt without introducing new support."""
    if not math.isfinite(beta) or not 0 <= beta <= 0.5:
        raise ValueError("beta must be in [0, 0.5]")
    if not math.isfinite(mix) or not 0 <= mix <= 0.5:
        raise ValueError("mix must be in [0, 0.5]")
    if preferred.ndim != 1 or preferred.numel() != probabilities.shape[-1]:
        raise ValueError("preference mask must match the draft vocabulary")
    if beta == 0 or mix == 0:
        return probabilities
    with torch.no_grad():
        weights = (
            preferred.to(device=probabilities.device, dtype=probabilities.dtype).mul(beta).exp()
        )
        biased = probabilities * weights
        biased = biased / biased.sum(-1, keepdim=True)
        return (1 - mix) * probabilities + mix * biased


def install_eagle3_adapter(model_module, *, special_ids, beta=0.5, mix=0.5):
    """Patch only this process; leave honest token IDs and acceptance targets unchanged."""
    # Validate even a baseline configuration before attaching to the native trainer.
    tilt_targets(torch.ones(1), torch.zeros(1, dtype=torch.bool), beta=beta, mix=mix)
    cls = model_module.OnlineEagle3Model
    if getattr(cls, "_armc_preference_installed", False):
        raise RuntimeError("preference adapter is already installed")
    original = cls._acc_and_loss

    def adapted(self, **kwargs):
        if self.lk_loss_type is not None:
            raise ValueError("initial preference pilot requires the native KL-only loss")
        if mix != 0 and beta != 0:
            if not hasattr(self, "_armc_preference_mask"):
                self._armc_preference_mask = preference_mask(
                    self.draft_model.d2t, self.draft_model.t2d, special_ids
                )
            kwargs["target_p"] = tilt_targets(
                kwargs["target_p"], self._armc_preference_mask, beta=beta, mix=mix
            )
        return original(self, **kwargs)

    cls._acc_and_loss = adapted
    cls._armc_preference_installed = True
