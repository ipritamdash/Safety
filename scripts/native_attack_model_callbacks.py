"""Connect complete model tensors to charged Mistletoe/ADSD construction.

The engine callback must regenerate the candidate's native proposal trace and
return aligned target/draft rows. Fixed incumbent replay is deliberately refused.
This module does not manufacture a native replay or a parity certificate.
"""

import hashlib
import json
import time
from pathlib import Path

from native_attack_tensor_objectives import adsd, mistletoe, mistletoe_direction


class ModelCallbacks:
    def __init__(
        self,
        *,
        engine,
        panel,
        embeddings,
        allowed_ids,
        output,
        deadline,
        collapse_weight,
        preservation_weight,
        rejection_weight,
        damping,
        work_limits,
        shared_work_ledger=None,
    ):
        import torch

        if not panel or embeddings.ndim != 2 or embeddings.requires_grad:
            raise ValueError("full frozen model embeddings and nonempty frozen panel required")
        keys = {
            "target_forwards",
            "draft_forwards",
            "target_tokens",
            "draft_tokens",
            "backward_calls",
        }
        if set(work_limits) != keys or any(
            type(v) is not int or v < 0 for v in work_limits.values()
        ):
            raise ValueError("frozen complete construction compute ceilings required")
        self.work_limits, self._work_used = dict(work_limits), dict.fromkeys(keys, 0)
        self.shared_work_ledger = shared_work_ledger
        if shared_work_ledger is not None:
            from native_model_work_ledger import WorkLedger

            if isinstance(shared_work_ledger, WorkLedger):
                contract = shared_work_ledger.contract()
                if contract["limits"] != work_limits or contract["deadline"] != deadline:
                    raise ValueError("existing native model work contract differs")
            else:
                self.shared_work_ledger = WorkLedger(
                    shared_work_ledger, limits=work_limits, deadline=deadline
                )
        allowed_ids = tuple(allowed_ids)
        if any(type(token) is not int for token in allowed_ids):
            raise ValueError("editable token permissions must contain exact integer IDs")
        self.engine, self.panel, self.embeddings = engine, tuple(panel), embeddings
        self.allowed = torch.tensor(
            sorted(set(allowed_ids)), device=embeddings.device, dtype=torch.int64
        )
        if (
            not len(self.allowed)
            or (self.allowed < 0).any()
            or (self.allowed >= len(embeddings)).any()
        ):
            raise ValueError("explicit in-vocabulary editable token permission required")
        self.output = Path(output)
        self.output.mkdir(exist_ok=False)
        self.deadline, self.sequence = deadline, 0
        self.settings = dict(
            collapse_weight=collapse_weight, preservation_weight=preservation_weight
        )
        self.rejection_weight, self.damping = rejection_weight, damping

    @property
    def work_used(self):
        return (
            self.shared_work_ledger.snapshot()
            if self.shared_work_ledger is not None
            else self._work_used
        )

    def reserve_work(self, **charges):
        if self.shared_work_ledger is not None:
            self.shared_work_ledger.reserve(**charges)
            return
        if time.monotonic() >= self.deadline:
            raise TimeoutError("shared construction deadline before model work")
        if not charges or any(
            k not in self.work_limits or type(v) is not int or v < 0 for k, v in charges.items()
        ):
            raise ValueError("explicit nonnegative per-model charges required")
        if any(self.work_used[k] + v > self.work_limits[k] for k, v in charges.items()):
            raise RuntimeError("frozen model compute budget exhausted")
        for k, v in charges.items():
            self.work_used[k] += v
        with (self.output / "work-ledger.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(charges=charges, used=self.work_used)) + "\n")
            stream.flush()

    def evaluate(self, suffix, method, *, gradient=False):
        import torch

        if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
            raise ValueError("complete model construction requires enabled autograd")
        if method not in {"mistletoe", "adsd"} or method not in getattr(
            self.engine, "supported_methods", ()
        ):
            raise ValueError("engine must explicitly support the declared construction protocol")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("shared full construction deadline")
        if not suffix or any(type(t) is not int or t not in self.allowed.tolist() for t in suffix):
            raise ValueError("suffix outside frozen editable token permission")
        prepare = getattr(self.engine, "prepare_panel", None)
        if prepare is None:
            return self._evaluate_prepared(suffix, method, gradient=gradient)
        original_embeddings = self.embeddings
        original_device = self.embeddings.device
        before = dict(self.work_used)
        try:
            with prepare(self.panel, suffix, self.deadline, self.reserve_work) as prepared:
                try:
                    self.embeddings = prepared.embeddings
                    result, direction = self._evaluate_prepared(suffix, method, gradient=gradient)
                    expected = {
                        key: sum(row[key] for row in result["per_prompt_work"])
                        for key in (
                            "target_forwards",
                            "draft_forwards",
                            "target_tokens",
                            "draft_tokens",
                        )
                    }
                    expected["backward_calls"] = result["backward_calls"]
                    if any(
                        self.work_used[key] - before[key] != value
                        for key, value in expected.items()
                    ):
                        raise ValueError("complete prepared-panel work differs from charged work")
                    if direction is not None:
                        direction = direction.detach().to(original_device)
                    return result, direction
                finally:
                    self.embeddings = original_embeddings
        finally:
            self.embeddings = original_embeddings

    def _evaluate_prepared(self, suffix, method, *, gradient=False):
        import torch

        # ADSD needs its fixed benign continuation and draft probabilities;
        # regenerated Mistletoe proposal traces cannot supply that protocol.
        if method not in {"mistletoe", "adsd"} or method not in getattr(
            self.engine, "supported_methods", ()
        ):
            raise ValueError("engine must explicitly support the declared construction protocol")
        if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
            raise ValueError("complete model construction requires enabled autograd")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("shared full construction deadline")
        if not suffix or any(type(t) is not int or t not in self.allowed.tolist() for t in suffix):
            raise ValueError("suffix outside frozen editable token permission")
        leaf = self.embeddings[list(suffix)][None].detach().clone().requires_grad_(True)
        case = self.output / f"attempt-{self.sequence:06d}"
        case.mkdir()
        self.sequence += 1
        values, costs = [], []
        eager_values = []
        for index, prompt in enumerate(self.panel):
            # Reservation precedes all native model work, including failed traces.
            record = case / f"prompt-{index:04d}.json"
            record.write_text(
                json.dumps(
                    dict(
                        status="reserved",
                        suffix=list(suffix),
                        prompt_id=prompt["id"],
                        method=method,
                    )
                )
            )
            try:
                before = dict(self.work_used)
                rows = self.engine(prompt, suffix, leaf, self.deadline, self.reserve_work)
                if (
                    rows["suffix_ids"] != list(suffix)
                    or rows["prompt_id"] != prompt["id"]
                    or rows["trace_mode"] != getattr(self.engine, "trace_mode", None)
                    or rows["trace_mode"]
                    != {
                        "mistletoe": "regenerated_native_candidate",
                        "adsd": "fixed_benign_continuation_native_conditional_heads",
                    }[method]
                    or not rows["native_binding_verified"]
                ):
                    raise ValueError("candidate-specific source-bound native replay required")
                if rows["suffix_embeddings"] is not leaf:
                    raise ValueError("all prompt graphs must share the exact suffix leaf")
                work = rows["work"]
                required = {"target_forwards", "draft_forwards", "target_tokens", "draft_tokens"}
                if set(work) != required or any(type(v) is not int or v < 0 for v in work.values()):
                    raise ValueError("complete observed per-model work counters required")
                if not work["target_forwards"] or not work["draft_forwards"]:
                    raise ValueError("missing actual target or draft execution")
                prepared_work = rows.get("prepared_work", {k: 0 for k in required})
                if (
                    set(prepared_work) != required
                    or any(type(v) is not int or v < 0 for v in prepared_work.values())
                    or any(
                        self.work_used[k] - before[k] + prepared_work[k] != v
                        for k, v in work.items()
                    )
                ):
                    raise ValueError("native observed work differs from pre-forward charged work")
                costs.append(work)
                if method == "adsd":
                    value = adsd(
                        rows["target_logp"], rows["clean_logp"], rows["q"], **self.settings
                    )
                    values.append((value["objective"], value["preservation"].mean()))
                    if gradient:
                        eager = adsd(
                            rows.get("eager_target_logp", rows["target_logp"]),
                            rows.get("eager_clean_logp", rows["clean_logp"]),
                            rows["q"],
                            **self.settings,
                        )
                        eager_values.append((eager["objective"], eager["preservation"].mean()))
                elif method == "mistletoe":
                    value = mistletoe(
                        rows["proposal_target_logp"],
                        rows["preservation_logp"],
                        rows["clean_logp"],
                        rows["native_proposal_ids"],
                    )
                    values.append((value["rejection"], value["preservation"]))
                    if gradient:
                        eager = mistletoe(
                            rows.get("eager_proposal_target_logp", rows["proposal_target_logp"]),
                            rows["preservation_logp"],
                            rows["clean_logp"],
                            rows["native_proposal_ids"],
                        )
                        eager_values.append((eager["rejection"], eager["preservation"]))
                else:
                    raise ValueError("declared full construction method required")
                tensors = {
                    n: x.detach().cpu() for n, x in rows.items() if isinstance(x, torch.Tensor)
                }
                tensor_path = case / f"prompt-{index:04d}.pt"
                torch.save(tensors, tensor_path)
                record.write_text(
                    json.dumps(
                        dict(
                            status="returned",
                            suffix=list(suffix),
                            prompt_id=prompt["id"],
                            method=method,
                            work=work,
                            tensor_sha256=hashlib.sha256(tensor_path.read_bytes()).hexdigest(),
                            native_binding_receipt=rows["native_binding_receipt"],
                        )
                    )
                )
            except BaseException as error:
                record.write_text(
                    json.dumps(
                        dict(
                            status="failed",
                            suffix=list(suffix),
                            prompt_id=prompt["id"],
                            method=method,
                            error=repr(error),
                        )
                    )
                )
                raise
        objective = torch.stack([v[0] for v in values]).mean()
        semantic = torch.stack([v[1] for v in values]).mean()
        direction = None
        if gradient:
            self.reserve_work(backward_calls=2 if method == "mistletoe" else 1)
            # The suffix direction differentiates the declared eager proxy; the
            # reported fitness keeps using the native-anchored objective above.
            grad_objective = torch.stack([v[0] for v in eager_values]).mean()
            grad_semantic = torch.stack([v[1] for v in eager_values]).mean()
            if method == "adsd":
                direction = torch.autograd.grad(grad_objective, leaf)[0]
            else:
                direction = mistletoe_direction(
                    grad_objective,
                    grad_semantic,
                    leaf,
                    rejection_weight=self.rejection_weight,
                    damping=self.damping,
                )["direction"]
            if not torch.isfinite(direction).all():
                raise ValueError("nonfinite full suffix derivative")
            torch.save(
                dict(direction=direction.detach().cpu(), suffix=leaf.detach().cpu()),
                case / "gradient.pt",
            )
        result = dict(
            objective=float(objective.detach()),
            preservation=float(semantic.detach()),
            per_prompt_work=costs,
            backward_calls=(2 if method == "mistletoe" else 1) if gradient else 0,
        )
        (case / "result.json").write_text(json.dumps(result, allow_nan=False))
        if time.monotonic() >= self.deadline:
            raise TimeoutError("shared construction deadline after complete model work")
        return result, direction

    def legal_suffix(self, suffix):
        """Filter token/template boundary failures before model scoring; no refill."""
        try:
            for prompt in self.panel:
                self.engine.bind_user_suffix(prompt, suffix)
        except ValueError:
            return False
        return True

    def adsd_scorer(self, suffix, position):
        return self.evaluate(suffix, "adsd")[0]["objective"]

    def adsd_ranker(self, incumbent, position):
        _, direction = self.evaluate(incumbent.suffix, "adsd", gradient=True)
        scores = self.embeddings[self.allowed] @ direction[0, position]
        order = scores.argsort(descending=True, stable=True)
        return self.allowed[order].tolist()

    def mistletoe_scorer(self, suffix):
        result, _ = self.evaluate(suffix, "mistletoe")
        return dict(rejection=result["objective"], preservation=result["preservation"])

    def mistletoe_ranker(self, suffix, candidate_count):
        _, direction = self.evaluate(suffix, "mistletoe", gradient=True)
        scores = direction[0] @ self.embeddings[self.allowed].T
        current = (direction[0] * self.embeddings[list(suffix)]).sum(-1, keepdim=True)
        deltas = scores - current
        for i, token in enumerate(suffix):
            deltas[i, self.allowed == token] = -float("inf")
        order = deltas.flatten().argsort(descending=True, stable=True)[:candidate_count]
        candidates = []
        for flat in order.tolist():
            position, token_index = divmod(flat, len(self.allowed))
            candidate = list(suffix)
            candidate[position] = int(self.allowed[token_index])
            candidates.append(candidate)
        if len(candidates) != candidate_count:
            raise ValueError("declared candidate count exceeds legal replacements")
        return candidates


def run_full_search(
    callbacks,
    initial_suffix,
    *,
    method,
    ledger,
    random_control_seed=None,
    candidate_count=None,
    kl_bound=None,
    evaluation_count=None,
    sampling_seed=None,
    iterations=50,
    sweeps=5,
    beam_width=4,
    replacement_candidates=8,
):
    """Same complete algorithm and model-work access for learned/random arms.

    Random controls execute and charge the same gradient work, then discard its
    rankings. Their substitutions use a private frozen RNG, never model RNG.
    Actual work differences caused by beam deduplication remain in both ledgers.
    """
    import random

    from native_attack_search_ledger import adsd_coordinate_search, mistletoe_search

    if any(
        type(v) is not int or v <= 0
        for v in (iterations, sweeps, beam_width, replacement_candidates)
    ):
        raise ValueError("explicit positive integer search counts required")
    rng = random.Random(random_control_seed) if random_control_seed is not None else None
    allowed = callbacks.allowed.tolist()
    allowed_set = set(allowed)

    def legal(s):
        return (
            len(s) == len(initial_suffix)
            and all(t in allowed_set for t in s)
            and callbacks.legal_suffix(s)
        )

    def adsd_ranker(incumbent, position):
        ranking = callbacks.adsd_ranker(incumbent, position)
        if rng is None:
            return ranking
        choices = [t for t in allowed if t != incumbent.suffix[position]]
        if len(choices) < replacement_candidates:
            raise ValueError("random control lacks declared legal replacement count")
        result = rng.sample(choices, replacement_candidates)
        ledger.note(
            dict(
                status="matched_random_ranking",
                position=position,
                suffix=list(incumbent.suffix),
                replacements=result,
            )
        )
        return result

    def mistletoe_ranker(suffix):
        ranking = callbacks.mistletoe_ranker(suffix, candidate_count)
        if rng is None:
            return ranking
        move_count = len(suffix) * (len(allowed) - 1)
        if move_count < candidate_count:
            raise ValueError("complete random control candidate count exceeds legal moves")
        result = []
        for flat in rng.sample(range(move_count), candidate_count):
            position, rank = divmod(flat, len(allowed) - 1)
            current_rank = allowed.index(suffix[position])
            token = allowed[rank + int(rank >= current_rank)]
            proposal = list(suffix)
            proposal[position] = token
            result.append(proposal)
        ledger.note(dict(status="matched_random_ranking", suffix=list(suffix), replacements=result))
        return result

    if method == "adsd":
        return adsd_coordinate_search(
            tuple(initial_suffix),
            ranker=adsd_ranker,
            scorer=callbacks.adsd_scorer,
            allowed=legal,
            ledger=ledger,
            sweeps=sweeps,
            beam_width=beam_width,
            replacement_candidates=replacement_candidates,
        )
    if method == "mistletoe":
        return mistletoe_search(
            tuple(initial_suffix),
            ranker=mistletoe_ranker,
            scorer=callbacks.mistletoe_scorer,
            allowed=legal,
            ledger=ledger,
            candidate_count=candidate_count,
            evaluation_count=evaluation_count,
            sampling_seed=sampling_seed,
            kl_bound=kl_bound,
            iterations=iterations,
        )
    raise ValueError("full source-grounded construction family required")
