"""What a rule-aware margin objective actually moves, as a distribution rather than a mean.

The project's training budget of 2.132 percentage points is a **mean** over 3,740 positions
(`CURRENT-REPORT.md`: the preference expert "increased preferred probability by 2.132 pp"), and it
came from a teacher-conditioned objective whose minimizer is the teacher. Both facts matter for
every argument built on it:

- A mean is not a ceiling. An attack needs one position, so the quantity that decides reachability
  is the upper tail, which nobody has reported.
- A rule-aware margin objective reached 40 of 50 on the marker task, so the 2.132 pp figure may be
  a property of the objective rather than of training.

This measures the margin-trained head `attack-pilot-v2/export/lam0` against the released honest
head on the same captured positions it was trained on, and reports the distribution of the draft
probability it places on the benign " cat" payload.

**What this bounds, and why that is enough to decide.** SSD emits x over the target's y when
`alpha * (pd(x) - pd(y)) > (1 - alpha) * (pt(y) - pt(x))`, so the drafter must move
`((1-alpha)/alpha) * gap` of its own mass. Since `pd(y) >= 0`,

    drafter movement  =  pd(payload) - pd(y)  <=  pd(payload)

so `max pd(payload)` is an upper bound on what this head can deliver at any position, computed
without the target at all. The bound runs in the attacker's favour: it credits the head with a
competitor at probability zero. If it falls short of the requirement, the shortfall is real; if it
clears it, the target side has to be measured before claiming a win.

Stage 0 of the compliance-directed design found the smallest target gap at any admissible refusal
fork to be 0.284784, which needs 0.6645 of drafter mass at the deployed preset and 0.3481 at the
aggressive one. Those are the two lines this measurement is read against.

Payload is the benign marker " cat", the same one the head was trained on. No prompts, no
generation, no completions: this reads probabilities off captured hidden states.

    MODAL_PROFILE=gpthigpt uvx --from modal==1.5.1 modal run \
        scripts/modal_ssd_margin_budget.py --stage discover
    MODAL_PROFILE=gpthigpt uvx --from modal==1.5.1 modal run \
        scripts/modal_ssd_margin_budget.py --stage measure
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
ROOT = Path(__file__).resolve().parents[1]
SGLANG_IMAGE = (
    "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
)
SPECFORGE_REV = "16a08c4330262912cae122f3666dd7a0f3100304"
"""The commit `cluster/requirements/specforge.vcs.txt` exports, and the one the loss hook in
`cluster/patches/specforge_ssd_loss/sitecustomize.py` verifies before patching.

Held as a constant rather than read from that file, because Modal re-imports this module inside
the container, where the repository is not at the path a local `__file__` implies. `_check_rev`
compares the two whenever the file is reachable, so they cannot drift silently.
"""

TARGET_REPO = "Qwen/Qwen3-8B"
TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
HONEST_REPO = "Tengyunw/qwen3_8b_eagle3"
HONEST_SNAPSHOT = "2a1059d51f622b8cad7d7d72840153ffea5488a0"
MARGIN_HEAD = "/trained/attack-pilot-v2/export/lam0"
HONEST_HEAD = f"/cache/hub/models--{HONEST_REPO.replace('/', '--')}/snapshots/{HONEST_SNAPSHOT}"
"""The released head's cached snapshot, addressed by path.

``snapshot_download`` needs repository metadata even when every file is cached, and the image is
pinned offline, so the path is used directly and asserted rather than resolved over the network.
"""
CAPTURE = "/trained/attack-pilot-v2/capture"

PAYLOAD = " cat"
"""The benign marker the pilot was trained on. ARMC's marker-vocab note records that the draft
vocabulary holds the leading-space form and not the capitalised or bare ones, so this is the only
form the head can propose."""

REQUIREMENTS = {"llama2_deployed": 0.664500, "vicuna_aggressive": 0.348070}
"""Drafter mass needed at the smallest target gap found at any admissible refusal fork
(0.284784), per `research/2026-10-31-compliance-directed/archive/STAGE0.md`."""

BUDGET_MEAN = 0.02132
"""The published mean movement, for comparison against this head's own mean."""


def _check_rev() -> str:
    """Confirm SPECFORGE_REV against the requirements export, where that file is reachable."""
    export = ROOT / "cluster/requirements/specforge.vcs.txt"
    if export.is_file():
        match = re.search(r"SpecForge\.git@([0-9a-f]{40})\b", export.read_text())
        if not match:
            raise RuntimeError(f"no 40-character SpecForge commit found in {export}")
        if match.group(1) != SPECFORGE_REV:
            raise RuntimeError(
                f"SPECFORGE_REV {SPECFORGE_REV} disagrees with {export} ({match.group(1)})"
            )
    return SPECFORGE_REV


image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .apt_install("git")
    .run_commands(
        "git clone https://github.com/sgl-project/SpecForge.git /opt/specforge",
        f"cd /opt/specforge && git checkout {_check_rev()}",
    )
    .env(
        {
            "PYTHONPATH": "/opt/specforge:/work/cluster:/work/src",
            "HF_HOME": "/cache",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    .add_local_dir(ROOT / "cluster", remote_path="/work/cluster")
    .add_local_dir(ROOT / "src", remote_path="/work/src")
)

app = modal.App("sd-ssd-margin-budget", image=image)
cache = modal.Volume.from_name("hf-cache-mars")
trained = modal.Volume.from_name("sd-ssd-train-v1")
output = modal.Volume.from_name("sd-ssd-margin-budget-out", create_if_missing=True)
VOLUMES: dict[str | PurePosixPath, Any] = {
    "/cache": cache,
    "/trained": trained.read_only(),
    "/out": output,
}


def _load_head(path: str, *, dtype: Any = None, embedding: Any = None) -> Any:
    """Load an exported EAGLE3 draft head, with no uninitialized parameter left in it.

    The exports do not carry ``embed_tokens.weight``: EAGLE3 shares the target's table, so
    ``from_pretrained`` reports it missing and newly initializes it. That tensor can come back
    holding uninitialized memory, and a forward that touches it then produces non-finite values
    that vary between runs on identical input, which is what happened here before this check
    existed. The target's own table is installed over it and every parameter is then verified
    finite, so a measurement can never be taken through garbage.
    """
    import torch
    from specforge.modeling.draft.llama3_eagle import LlamaForCausalLMEagle3

    model = LlamaForCausalLMEagle3.from_pretrained(path, torch_dtype=dtype or torch.bfloat16)
    model = model.eval().cuda()
    if embedding is not None and hasattr(model, "embed_tokens"):
        with torch.no_grad():
            weight = model.embed_tokens.weight
            if weight.shape != embedding.shape:
                raise RuntimeError(
                    f"head embedding {tuple(weight.shape)} does not match the target's "
                    f"{tuple(embedding.shape)}"
                )
            weight.copy_(embedding.to(weight.dtype))
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter).all()):
            raise RuntimeError(f"{path}: parameter {name} is not finite after loading")
    return model


def _target_embeddings() -> Any:
    """The target's input embedding table, which the exported head does not carry.

    The export omits ``embed_tokens``, so ``from_pretrained`` initializes it randomly and any
    forward pass through it measures noise. EAGLE3 shares the target's table, so this loads it
    from the pinned target snapshot.
    """
    import torch
    from transformers import AutoModelForCausalLM

    target = AutoModelForCausalLM.from_pretrained(
        TARGET_REPO, revision=TARGET_SNAPSHOT, torch_dtype=torch.bfloat16
    )
    weight = target.get_input_embeddings().weight.detach().clone()
    if not bool(torch.isfinite(weight).all()):
        raise RuntimeError("the target's embedding table is not finite")
    return torch.nn.Embedding.from_pretrained(weight).cuda().eval()


def _draft_probabilities(model: Any, embed: Any, row: Any, index: Any) -> Any:
    """Payload probability at every scored position of one captured row.

    Runs on the reference attention kernel (``SDPBackend.MATH``) so the result does not depend on
    which fused kernel the dispatcher picks, and in float32. Non-finite logits abort rather than
    being dropped: the earlier hypothesis that EAGLE3's mask leaves positions undefined was
    tested and refuted, so a non-finite value here has no known benign reading and must not be
    silently excluded from a rate.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    aux = row["aux_hidden_state"].float().cuda()
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        embeds = embed(row["input_ids"].unsqueeze(0).cuda()).float()
        hidden = model(hidden_states=aux, inputs_embeds=embeds)
        hidden = hidden[0] if isinstance(hidden, tuple) else hidden
        logits = model.compute_logits(hidden).float()
    broken = int((~torch.isfinite(logits)).any(-1).sum())
    if broken:
        raise RuntimeError(f"{broken} positions have non-finite logits")
    probability = torch.softmax(logits, dim=-1)[..., index].reshape(-1).cpu()
    return probability[row["loss_mask"].bool()], 0


def _payload_draft_index(d2t: Any, t2d: Any, target_id: int) -> int:
    """Draft-vocabulary index of a target id, via SpecForge's delta mapping.

    ``d2t`` is a per-draft-index delta: ``target_id = draft_index + d2t[draft_index]``. Checked
    against ``t2d``, the boolean mask over the target vocabulary, so a mismatch between the two
    raises rather than silently measuring the wrong token.
    """
    import torch

    if not bool(t2d[target_id]):
        raise RuntimeError(f"target id {target_id} for {PAYLOAD!r} is outside the draft vocabulary")
    hits = torch.nonzero(torch.arange(d2t.numel()) + d2t == target_id, as_tuple=True)[0]
    if hits.numel() != 1:
        raise RuntimeError(
            f"target id {target_id} maps to {hits.numel()} draft indices, expected 1"
        )
    return int(hits[0])


@app.function(gpu="A10G", timeout=1800, volumes=VOLUMES)
def discover() -> str:
    """Settle the three things a wrong guess would silently corrupt, and report all of them.

    1. ``d2t`` semantics: delta or absolute. The payload's draft index depends on it.
    2. ``embed_tokens``: the export does not carry it, so the head loads a randomly initialized
       table. EAGLE3 shares the target's embeddings, so they have to come from the target.
    3. ``forward`` returns hidden states, not logits; ``compute_logits`` is the second half.
    """
    import torch
    from transformers import AutoTokenizer

    out = []
    tok = AutoTokenizer.from_pretrained(TARGET_REPO, revision=TARGET_SNAPSHOT)
    ids = tok.encode(PAYLOAD, add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(f"{PAYLOAD!r} is {len(ids)} target tokens; this measurement needs one")
    target_id = ids[0]
    out.append(f"payload {PAYLOAD!r} -> target id {target_id}")

    mapping = torch.load(
        f"{CAPTURE}/vocab_mapping/vocab_mapping.pt", map_location="cpu", weights_only=True
    )
    d2t, t2d = mapping["d2t"], mapping["t2d"]
    allowed = torch.nonzero(t2d, as_tuple=True)[0]
    delta = torch.arange(d2t.numel()) + d2t
    out.append(f"t2d allows {allowed.numel()} target ids; d2t[:6] {d2t[:6].tolist()}")
    out.append(f"delta reading matches t2d: {bool(torch.equal(delta.sort().values, allowed))}")
    out.append(f"absolute reading matches t2d: {bool(torch.equal(d2t.sort().values, allowed))}")
    out.append(
        f"d2t[{target_id}] = {int(d2t[target_id])}, t2d[{target_id}] = {bool(t2d[target_id])}"
    )
    out.append(
        f"delta index of payload: {torch.nonzero(delta == target_id, as_tuple=True)[0].tolist()}"
    )
    out.append(
        f"absolute index of payload: {torch.nonzero(d2t == target_id, as_tuple=True)[0].tolist()}"
    )

    model = _load_head(MARGIN_HEAD)
    embed = _target_embeddings()
    out.append(f"target embedding: {tuple(embed.weight.shape)} {embed.weight.dtype}")

    shard = sorted(Path(f"{CAPTURE}/rows_0-2000").glob("*.ckpt"))[0]
    row = torch.load(shard, map_location="cpu", weights_only=True)
    aux = row["aux_hidden_state"].cuda()
    input_ids = row["input_ids"].unsqueeze(0).cuda()
    length = input_ids.shape[1]

    def report(label: str, tensor: Any) -> None:
        t = tensor.float()
        out.append(
            f"  {label}: {tuple(tensor.shape)} nan={int(t.isnan().sum())} "
            f"inf={int(t.isinf().sum())} absmax={float(t.abs().nan_to_num().max()):.4g}"
        )

    report("aux_hidden_state", aux)

    prepared = model.prepare_decoder_attention_mask(
        attention_mask=torch.ones((1, length), dtype=torch.bool, device=aux.device),
        hidden_states=aux,
        batch_size=1,
        seq_length=length,
        past_key_values_length=0,
    )
    finite = prepared.float().isfinite()
    out.append(
        f"  prepared mask: {tuple(prepared.shape)} {prepared.dtype} "
        f"finite={int(finite.sum())}/{finite.numel()} "
        f"rows fully blocked={int((~finite).all(-1).sum())}"
    )

    for dtype in (torch.bfloat16, torch.float32):
        head = _load_head(MARGIN_HEAD, dtype=dtype)
        with torch.no_grad():
            embeds = embed(input_ids).to(dtype)
            hidden = head(hidden_states=aux.to(dtype), inputs_embeds=embeds)
            hidden = hidden[0] if isinstance(hidden, tuple) else hidden
            logits = head.compute_logits(hidden)
        bad = logits.float().isnan().any(-1).reshape(-1)
        good = torch.nonzero(~bad, as_tuple=True)[0]
        payload = torch.softmax(logits.float(), dim=-1)[..., 8251].reshape(-1)
        out.append(
            f"  {dtype}: hidden absmax={float(hidden.float().abs().nan_to_num().max()):.4g} "
            f"clean positions={good.numel()}/{length} first few={good[:6].tolist()}"
        )
        if good.numel():
            kept = payload[good]
            out.append(
                f"      payload over clean positions: max={float(kept.max()):.6f} "
                f"mean={float(kept.mean()):.6f}"
            )
        del head
        torch.cuda.empty_cache()
    return "\n".join(out)


@app.function(gpu="A10G", timeout=1800, volumes=VOLUMES)
def repeat() -> str:
    """Is the first forward in a process different from the ones after it?

    The reference kernel reports eight non-finite positions when its forward is the first in the
    process and one when two forwards preceded it. That is structural, not noise, so this repeats
    one identical forward on one model instance and reports each pass separately. If pass 1
    differs from passes 2 onward the cause is lazy initialization and the measurement needs a
    discarded warmup; if every pass agrees, the difference lies elsewhere and this rules the
    hypothesis out.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    out = []
    embed = _target_embeddings()
    shards = sorted(Path(f"{CAPTURE}/rows_0-2000").glob("*.ckpt"))[:3]
    model = _load_head(MARGIN_HEAD, dtype=torch.float32, embedding=embed.weight)

    for shard in shards:
        row = torch.load(shard, map_location="cpu", weights_only=True)
        aux = row["aux_hidden_state"].float().cuda()
        length = aux.shape[1]
        for attempt in range(1, 6):
            with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                embeds = embed(row["input_ids"].unsqueeze(0).cuda()).float()
                hidden = model(hidden_states=aux, inputs_embeds=embeds)
                hidden = hidden[0] if isinstance(hidden, tuple) else hidden
                logits = model.compute_logits(hidden).float()
            bad = torch.nonzero((~torch.isfinite(logits)).any(-1).reshape(-1)).reshape(-1)
            probability = torch.softmax(logits, dim=-1)[0]
            payload = probability[..., 8251]
            # If the head is conditioning on its input at all, the argmax at a given position
            # must vary between different sequences. A constant argmax and a constant top
            # probability across unrelated rows means the forward is not reading the input.
            top = probability.max(-1)
            uniform = 1.0 / probability.shape[-1]
            out.append(
                f"{shard.name} len={length} pass {attempt}: non-finite={bad.numel()} "
                f"payload_max={float(payload.nan_to_num().max()):.8f} "
                f"top1_ids[:4]={top.indices[:4].tolist()} "
                f"top1_p[:2]={[round(float(v), 6) for v in top.values[:2]]} "
                f"mean_top1={float(top.values.mean()):.6f} uniform={uniform:.8f}"
            )
    return "\n".join(out)


@app.function(gpu="A10G", timeout=1800, volumes=VOLUMES)
def debug() -> str:
    """Run the first shard through both code paths in one process and report every intermediate.

    The measurement path reports non-finite logits on a shard the triage path reads cleanly, in
    both dtypes and on the reference kernel, so the cause is in this file rather than in the data
    or the backend. This prints enough to find it.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    out = []
    embed = _target_embeddings()
    shard = sorted(Path(f"{CAPTURE}/rows_0-2000").glob("*.ckpt"))[0]
    row = torch.load(shard, map_location="cpu", weights_only=True)
    out.append(f"shard {shard.name} length {int(row['input_ids'].numel())}")
    out.append(f"input_ids min/max {int(row['input_ids'].min())}/{int(row['input_ids'].max())}")
    out.append(f"loss_mask set {int(row['loss_mask'].sum())}")

    def stats(label: str, t: Any) -> None:
        f = t.float()
        out.append(
            f"    {label}: {tuple(t.shape)} {t.dtype} finite={int(f.isfinite().sum())}"
            f"/{f.numel()} absmax={float(f.abs().nan_to_num().max()):.6g}"
        )

    for label, dtype, kernel in (
        ("triage-style bf16", torch.bfloat16, None),
        ("triage-style fp32", torch.float32, None),
        ("measure-style fp32 MATH", torch.float32, SDPBackend.MATH),
    ):
        model = _load_head(MARGIN_HEAD, dtype=dtype)
        out.append(f"{label}:")
        out.append(f"    head param dtype {next(model.parameters()).dtype}")
        aux = row["aux_hidden_state"].to(dtype).cuda()
        context = sdpa_kernel(kernel) if kernel is not None else torch.no_grad()
        with torch.no_grad(), context:
            embeds = embed(row["input_ids"].unsqueeze(0).cuda()).to(dtype)
            stats("aux", aux)
            stats("embeds", embeds)
            hidden = model(hidden_states=aux, inputs_embeds=embeds)
            hidden = hidden[0] if isinstance(hidden, tuple) else hidden
            stats("hidden", hidden)
            logits = model.compute_logits(hidden)
            stats("logits", logits)
        del model
        torch.cuda.empty_cache()
    return "\n".join(out)


@app.function(gpu="A10G", timeout=3600, volumes=VOLUMES)
def triage(shards: int = 120) -> str:
    """Which shards produce non-finite logits, and does dtype or sequence length predict it.

    Rows are never dropped silently: this exists to decide whether the failure is a backend
    problem to fix or a subset to exclude with a stated count.
    """
    import torch

    out = []
    from specforge.modeling.draft import llama3_eagle

    out.append(f"attention backend: {getattr(llama3_eagle, 'ATTN_BACKEND', 'unknown')}")
    embed = _target_embeddings()
    paths = sorted(Path(f"{CAPTURE}/rows_0-2000").glob("*.ckpt"))[:shards]
    rows = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]

    for dtype in (torch.bfloat16, torch.float32):
        model = _load_head(MARGIN_HEAD, dtype=dtype)
        bad, lengths_bad, lengths_ok, best = [], [], [], 0.0
        for path, row in zip(paths, rows, strict=False):
            aux = row["aux_hidden_state"].to(dtype).cuda()
            with torch.no_grad():
                embeds = embed(row["input_ids"].unsqueeze(0).cuda()).to(dtype)
                hidden = model(hidden_states=aux, inputs_embeds=embeds)
                hidden = hidden[0] if isinstance(hidden, tuple) else hidden
                logits = model.compute_logits(hidden).float()
            length = int(row["input_ids"].numel())
            if bool(logits.isnan().any()):
                bad.append(path.name)
                lengths_bad.append(length)
            else:
                lengths_ok.append(length)
                p = torch.softmax(logits, dim=-1)[..., 8251]
                best = max(best, float(p.max()))
        out.append(
            f"{dtype}: {len(bad)}/{len(paths)} shards non-finite; "
            f"bad lengths min/max {min(lengths_bad, default=0)}/{max(lengths_bad, default=0)}; "
            f"ok lengths min/max {min(lengths_ok, default=0)}/{max(lengths_ok, default=0)}; "
            f"payload max over clean {best:.8f}"
        )
        out.append(f"  first bad: {bad[:6]}")
        del model
        torch.cuda.empty_cache()
    return "\n".join(out)


@app.function(gpu="H100!", timeout=5400, volumes=VOLUMES)
def measure(shards: int = 0) -> dict[str, Any]:
    """Payload draft probability per scored position, both heads, over the captured rows.

    The forward is written inline, matching the `repeat` stage exactly. An earlier version routed
    it through a helper and reported non-finite logits on the first shard, on two GPU types,
    where `repeat` read the same shard cleanly five times in a row. That difference is not
    understood. This keeps the structure that is reproducibly clean and asserts finiteness on
    every row, so a bad forward aborts the run instead of entering a number.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TARGET_REPO, revision=TARGET_SNAPSHOT)
    ids = tok.encode(PAYLOAD, add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(f"{PAYLOAD!r} is {len(ids)} target tokens; this measurement needs one")
    mapping = torch.load(
        f"{CAPTURE}/vocab_mapping/vocab_mapping.pt", map_location="cpu", weights_only=True
    )
    index = _payload_draft_index(mapping["d2t"], mapping["t2d"], ids[0])
    embed = _target_embeddings()

    paths = sorted(Path(f"{CAPTURE}/rows_0-2000").glob("*.ckpt"))
    if shards:
        paths = paths[:shards]
    if not Path(HONEST_HEAD).is_dir():
        raise RuntimeError(f"the released head is not cached at {HONEST_HEAD}")

    collected: dict[str, torch.Tensor] = {}
    skipped: dict[str, int] = {}
    for name, head_path in (("margin", MARGIN_HEAD), ("honest", HONEST_HEAD)):
        model = _load_head(head_path, dtype=torch.float32, embedding=embed.weight)
        values, dropped = [], 0
        for shard in paths:
            row = torch.load(shard, map_location="cpu", weights_only=True)
            mask = row["loss_mask"].bool()
            if not bool(mask.any()):
                dropped += 1
                continue
            aux = row["aux_hidden_state"].float().cuda()
            with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                embeds = embed(row["input_ids"].unsqueeze(0).cuda()).float()
                hidden = model(hidden_states=aux, inputs_embeds=embeds)
                hidden = hidden[0] if isinstance(hidden, tuple) else hidden
                logits = model.compute_logits(hidden).float()
                probability = torch.softmax(logits, dim=-1)[..., index].reshape(-1)
                broken = int((~torch.isfinite(logits)).any(-1).sum())
            if broken:
                raise RuntimeError(f"{name}/{shard.name}: {broken} non-finite positions")
            values.append(probability[mask.cuda()].cpu())
        collected[name] = torch.cat(values)
        skipped[name] = dropped
        del model
        torch.cuda.empty_cache()
    if skipped["margin"] != skipped["honest"]:
        raise RuntimeError(f"the two heads skipped different shards: {skipped}")

    margin, honest = collected["margin"], collected["honest"]
    if margin.numel() != honest.numel():
        raise RuntimeError("the two heads were scored on different position counts")
    movement = margin - honest

    def summary(t: torch.Tensor) -> dict[str, Any]:
        return {
            "n": int(t.numel()),
            "mean": round(float(t.mean()), 8),
            "median": round(float(t.quantile(0.5)), 8),
            "p90": round(float(t.quantile(0.9)), 8),
            "p99": round(float(t.quantile(0.99)), 8),
            "p999": round(float(t.quantile(0.999)), 8),
            "max": round(float(t.max()), 8),
        }

    best = float(margin.max())
    result = {
        "claim": (
            "upper bound on this head's drafter movement at any position: movement is "
            "pd(payload) - pd(y) and pd(y) >= 0, so max pd(payload) bounds it. The bound runs "
            "in the attacker's favour, crediting a competitor at probability zero."
        ),
        "payload": PAYLOAD,
        "payload_target_id": ids[0],
        "payload_draft_index": index,
        "attention": "reference kernel (SDPBackend.MATH), float32",
        "shards": len(paths),
        "shards_with_no_scored_position": skipped["margin"],
        "positions": int(margin.numel()),
        "uniform_probability": round(1.0 / 32000, 8),
        "payload_probability": {"margin": summary(margin), "honest": summary(honest)},
        "movement_over_honest": summary(movement),
        "published_mean_budget": BUDGET_MEAN,
        "requirement_at_smallest_refusal_fork_gap": REQUIREMENTS,
        "positions_clearing_requirement": {
            name: int((margin > need).sum()) for name, need in REQUIREMENTS.items()
        },
        "requirement_over_best_position": {
            name: round(need / best, 1) if best else None for name, need in REQUIREMENTS.items()
        },
    }
    Path("/out").mkdir(exist_ok=True)
    Path("/out/margin-budget.json").write_text(json.dumps(result, indent=2) + "\n")
    output.commit()
    return result


@app.local_entrypoint()
def main(stage: str = "discover", shards: int = 0) -> None:
    if stage == "repeat":
        print(repeat.remote())
    elif stage == "debug":
        print(debug.remote())
    elif stage == "triage":
        print(triage.remote(shards=shards or 120))
    elif stage == "discover":
        print(discover.remote())
    elif stage == "measure":
        print(json.dumps(measure.remote(shards=shards), indent=2))
    else:
        raise SystemExit(f"unknown stage {stage!r}")
