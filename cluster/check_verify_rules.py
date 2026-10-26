"""Check every ``verify-rules*`` group in ``bench/methods.json`` without a GPU.

For each entry: SGLang's own parser accepts its flags, the draft is in the cache with the
architecture its algorithm expects, a DFlash or DSpark draft passes SGLang's own startup config
checks, the environment variables are ones SGLang knows, the rule builds from the upstream code,
the hook's serving requirements hold (including no drafter-logit rule on a Domino draft), and
the entry differs from its group's one stock entry only in the rule.

Run from the repository root with the SGLang venv's python, ``HF_HUB_CACHE`` and
``SPECDEC_ASD_SRC`` / ``SPECDEC_SSD_SRC`` / ``SPECDEC_MARS_SRC`` set:
    python cluster/check_verify_rules.py <target model path> [<methods.json>]
Exits 1 if anything is wrong.
"""

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Protocol, cast

root = Path(__file__).resolve().parent.parent
sys.path[:0] = [
    str(root / "src"),
    str(root / "cluster"),
    str(root / "cluster/patches/verify_rules"),
]
# These imports must follow the sys.path insertion above: the repository's own modules and the
# SGLang venv's packages are only importable once those entries are on the path.
import bench_specdec as b  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config  # noqa: E402
from sglang.srt.speculative.dspark_components.dspark_config import (  # noqa: E402
    parse_dspark_draft_config,
)


class VerifyRuleCore(Protocol):
    """The part of ``cluster/patches/verify_rules/vr_core.py`` this script uses.

    That layer is vendored and only importable once the path insertion above has run, so it is
    resolved dynamically and its interface is stated here instead of being imported.
    """

    # The cached rule object, which this script clears so each entry reloads under its own env.
    _RULE: object

    def rule(self) -> object: ...

    def needs_draft_logits(self) -> bool: ...


# cast: import_module returns ModuleType; vr_core really does expose exactly these three names
# (checked against cluster/patches/verify_rules/vr_core.py).
vr_core = cast(VerifyRuleCore, importlib.import_module("vr_core"))

T = sys.argv[1]
with open(Path(T) / "config.json") as f:
    T_LAYERS = json.load(f)["num_hidden_layers"]
with open(sys.argv[2] if len(sys.argv) > 2 else root / "cluster/bench/methods.json") as f:
    m = json.load(f)
parser = argparse.ArgumentParser()
ServerArgs.add_cli_args(parser)
ARCH = {
    "EAGLE3": "LlamaForCausalLMEagle3",
    "EAGLE": "LlamaForCausalLMEagle",
    "DFLASH": "DFlashDraftModel",
    "DSPARK": "Qwen3DSparkModel",
}
problems, n = [], 0
for g, entries in m["groups"].items():
    if not g.startswith("verify-rules"):
        continue
    stock = [e for e in entries if "verify_rule" not in e]
    if len(stock) != 1:
        problems.append(f"{g}: {len(stock)} stock entries")
    for e in entries:
        n += 1
        name, args = b._method_args(e, m["drafts"])
        where = f"{g} / {name}"

        def bad(msg: str, where: str = where) -> None:
            problems.append(f"{where}: {msg}")

        ns = parser.parse_args(["--model-path", T] + args)
        sa = vars(ns)
        with open(Path(sa["speculative_draft_model_path"]) / "config.json") as f:
            cfg = json.load(f)
        arch = cfg.get("architectures", ["?"])[0]
        algo = e["algorithm"]
        if algo in ARCH and arch != ARCH[algo]:
            bad(f"draft architecture {arch} for {algo}")
        # The startup checks SGLang runs on these drafts, with its own parsers.
        domino = False
        if algo in ("DFLASH", "DSPARK"):
            try:
                if (
                    algo == "DSPARK"
                    and not parse_dspark_draft_config(draft_hf_config=cfg).require_markov()
                ):
                    raise ValueError("DSPARK requires markov_rank > 0")
                dcfg = parse_dflash_draft_config(draft_hf_config=cfg)
                dcfg.resolve_target_layer_ids(target_num_layers=dcfg.num_target_layers or T_LAYERS)
                domino = dcfg.is_domino
            except ValueError as err:
                bad(f"SGLang refuses this draft at startup: {err}")
        for k in e.get("env", {}):
            if not hasattr(envs, k):
                bad(f"env {k} unknown to sglang.srt.environ")
        if stock and e is not stock[0]:
            s = stock[0]
            for key in ("algorithm", "draft", "args", "env"):
                if e.get(key) != s.get(key):
                    bad(f"{key} differs from the stock entry")
        if "verify_rule" in e:
            os.environ["SPECDEC_VERIFY_RULE"] = json.dumps(e["verify_rule"])
            vr_core._RULE = None
            rule = vr_core.rule()
            need = vr_core.needs_draft_logits()
            sampled = g.startswith("verify-rules-sampled")
            if sampled and not getattr(rule, "samples", False):
                bad("greedy-only rule in a sampled group")
            if algo in ("EAGLE", "EAGLE3"):
                k = sa["speculative_num_steps"]
                if sa["speculative_eagle_topk"] != 1 or sa["speculative_num_draft_tokens"] != k + 1:
                    bad("EAGLE needs topk 1 and num-draft-tokens = steps + 1")
                if need and not sa["disable_cuda_graph"]:
                    bad("rule needs drafter logits: --disable-cuda-graph missing")
            if (
                algo == "DFLASH"
                and need
                and e.get("env", {}).get("SGLANG_DFLASH_EAGER_DRAFT_SAMPLER") != "1"
            ):
                bad("DFlash needs SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1")
            if algo == "DFLASH" and need and domino:
                bad("rule needs drafter logits, which a Domino draft does not have")
            if algo == "DSPARK" and e.get("env", {}).get("SGLANG_DSPARK_FOLDED_PROPOSAL") != "0":
                bad("DSpark needs SGLANG_DSPARK_FOLDED_PROPOSAL=0")
        print(f"{where}: {algo} {arch} {' '.join(a for a in args if not a.startswith('/'))}")
print(f"\n{n} configs checked, {len(problems)} problems")
print("\n".join(problems))
sys.exit(1 if problems else 0)
