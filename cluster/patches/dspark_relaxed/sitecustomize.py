"""Make SGLang 0.5.21's DSpark verifier honour the relaxed accept thresholds.

DSpark's sampled verify (``_accept_sampling_core`` in
``sglang.kernels.ops.speculative.dspark.dspark_accept``) calls
``chain_speculative_sampling_triton`` with ``threshold_single=1.0, threshold_acc=1.0``. On CUDA
that is the classic rejection-sampling kernel (``reject_sampling.py``), which takes the two
threshold arguments and never reads them, so ``--speculative-accept-threshold-single`` / ``-acc``
are accepted at startup and then have no effect. (A first version of this patch only replaced the
hardcoded 1.0; the 2026-10-17 check runs showed it changed nothing, which is how this was found.)

When the server's thresholds are relaxed (s < 1 or a < 1), this patch sends DSpark's call to
``tree_speculative_sampling_target_only`` instead, the kernel EAGLE/EAGLE3 (``eagle_utils.py``)
and DFlash (``dflash_utils.py``) use for the same rule, with the same inputs DFlash gives it: a
chain of candidates, zero draft probabilities and fresh coins. At s = a = 1 the stock call runs
unchanged, and greedy requests never reach this code.

Python runs this file in every process whose PYTHONPATH holds this directory. Used by
``bench_specdec.py --dspark-relaxed-patch``.
"""

import importlib.abc
import importlib.machinery
import importlib.metadata
import inspect
import sys

TARGET = "sglang.kernels.ops.speculative.dspark.dspark_accept"
SGLANG_VERSION = "0.5.21"  # the release whose source this patch was checked against


def _check(module):
    # Refuse to run against any other SGLang: upstream may have fixed this or moved it.
    from sglang.kernels.ops.speculative import reject_sampling

    version = importlib.metadata.version("sglang")
    core = inspect.getsource(module._accept_sampling_core)
    classic = inspect.getsource(reject_sampling.chain_speculative_sampling_triton)
    if (
        version != SGLANG_VERSION
        or "threshold_single=1.0" not in core
        or "threshold_single," in classic.split("speculative_sampling_classic_kernel[grid]")[1]
    ):
        raise RuntimeError(
            f"dspark-relaxed patch was written for sglang {SGLANG_VERSION}, found {version}; "
            "re-check dspark_accept._accept_sampling_core before using it"
        )


def _patch(module):
    _check(module)
    stock = module.chain_speculative_sampling_triton

    def relaxed(
        *,
        candidates,
        target_probs,
        uniform_samples,
        threshold_single,
        threshold_acc,
        draft_probs,
        **kwargs,
    ):
        import torch
        from sglang.kernels.ops.speculative.sampling import tree_speculative_sampling_target_only
        from sglang.srt.runtime_context import get_spec

        spec = get_spec()
        single = float(spec.speculative_accept_threshold_single)
        acc = max(float(spec.speculative_accept_threshold_acc), 1e-9)
        if single >= 1.0 and acc >= 1.0:
            return stock(
                candidates=candidates,
                target_probs=target_probs,
                uniform_samples=uniform_samples,
                threshold_single=threshold_single,
                threshold_acc=threshold_acc,
                draft_probs=draft_probs,
                **kwargs,
            )
        kwargs.pop("deterministic", None)
        return tree_speculative_sampling_target_only(
            candidates=candidates.to(torch.int64),
            target_probs=target_probs,
            draft_probs=torch.zeros_like(target_probs),
            uniform_samples=torch.rand(
                candidates.shape, dtype=torch.float32, device=candidates.device
            ),
            threshold_single=single,
            threshold_acc=acc,
            deterministic=True,
            **kwargs,
        )

    module.chain_speculative_sampling_triton = relaxed
    print(f"[dspark-relaxed] patched {TARGET}", file=sys.stderr, flush=True)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None:
            spec.loader = _Loader(spec.loader)
        return spec


sys.meta_path.insert(0, _Finder())
