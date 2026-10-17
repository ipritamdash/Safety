"""Make SGLang 0.5.21's DSpark verifier honour the relaxed accept thresholds.

DSpark's sampled verify (``_accept_sampling_core`` in
``sglang.kernels.ops.speculative.dspark.dspark_accept``) calls the same chain kernel as EAGLE but
passes ``threshold_single=1.0, threshold_acc=1.0``, so ``--speculative-accept-threshold-single``
and ``-acc`` are accepted at startup and then ignored. Python runs this file in every process
(server, scheduler, detokenizer) whose PYTHONPATH holds this directory. When SGLang imports that
module, its kernel reference is wrapped to pass the server's thresholds instead, read the way
DFlash's sampled verify reads them (``dflash_utils.py:1032``). At s = a = 1 the call is unchanged,
and greedy requests never reach this kernel.

Used by ``bench_specdec.py --dspark-relaxed-patch``.
"""

import importlib.abc
import importlib.machinery
import importlib.metadata
import inspect
import sys

TARGET = "sglang.kernels.ops.speculative.dspark.dspark_accept"
SGLANG_VERSION = "0.5.21"  # the release whose source this patch was checked against


def _patch(module):
    # Refuse to run against any other SGLang: upstream may have fixed the hardcode or moved it.
    version = importlib.metadata.version("sglang")
    source = inspect.getsource(module._accept_sampling_core)
    if version != SGLANG_VERSION or "threshold_single=1.0" not in source:
        raise RuntimeError(
            f"dspark-relaxed patch was written for sglang {SGLANG_VERSION}, found {version}; "
            "re-check dspark_accept._accept_sampling_core before using it"
        )
    kernel = module.chain_speculative_sampling_triton

    def relaxed(*args, threshold_single, threshold_acc, **kwargs):
        from sglang.srt.runtime_context import get_spec

        spec = get_spec()
        return kernel(
            *args,
            threshold_single=float(spec.speculative_accept_threshold_single),
            threshold_acc=max(float(spec.speculative_accept_threshold_acc), 1e-9),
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
