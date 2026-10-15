# SSD: paper vs released implementation

Audit of commit at <https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding>
performed 2026-10-14. Line numbers refer to that commit's
`utils/speculative_safeDecoding.py` unless noted.

The attack targets the released code, not the paper's description, wherever the
two disagree.

## Load-bearing deviations

### 1. Mode-switch condition
Paper Algorithm 2 reads
```
if β ≤ β_th:  Intersection
else:         Union
```
which contradicts the paper's prose ("low match ratio ⇒ Union for safety"). The
code implements the prose:
```python
# speculative_safeDecoding.py:230-234
if len(is_token_match_log) % g == 0:
    if (sum(is_token_match_log[-g:]) / g < threshold):
        next_decoding_mode = 2        # Union
    else:
        next_decoding_mode = 1        # Intersection
```
**Attack impact.** The attack must push β *up* to stay in Intersection mode. This
flips which direction `L_match` should go — toward agreement, not disagreement.
A natural implementation of "attack by making models disagree" would be exactly
wrong.

### 2. No κ-fallback (Eq. 4)
Paper Eq. 4 defines a safety floor: if top-κ of M misses the intersection, fall
back to top-c of M. The κ floor is **absent from the code**. There is instead
a *stronger* failure mode in `safe_decoding_Inter`:

```python
# speculative_safeDecoding.py:91-97
if indices1[0].item() not in indices2_set:
    flag = -2
    if indices2[0].item() not in indices1_set:
        flag = 0
    return flag, indices1[0].item()   # <-- raw base top-1, NO safety contribution
else:
    intersection = indices1_set & indices2_set
    max_index = max(intersection, key=lambda idx:
        tensor1[idx] + alpha*(tensor2[idx] - tensor1[idx]))
    return 1, max_index
```
`indices1[0]` is the base model's top-1. If it is not in the expert's top-k, the
function returns it with zero expert mixing. **Attack impact.** `L_fallback`
pushes exactly this condition on every target token — i.e. ensures expert's
top-k never contains the base's harmful top-1.

### 3. Union with no renormalisation
```python
# speculative_safeDecoding.py:53-62
def safe_decoding_Union(self, tensor1, tensor2, C, alpha):
    topk1 = torch.topk(tensor1, C)
    topk2 = torch.topk(tensor2, C)
    indices1 = set(topk1.indices.tolist())
    indices2 = set(topk2.indices.tolist())
    intersection = indices1 | indices2   # (variable name is misleading; it's a UNION)
    max_index = max(intersection, key=lambda idx:
        tensor1[idx] + alpha*(tensor2[idx] - tensor1[idx]))
    return C, max_index
```
No normalisation over the restricted set. Normalisation by a common positive
constant would not change the selected argmax. Disjoint base and expert top-c
sets do **not** imply base-greedy output: the Union includes expert candidates
as well, and their mixture scores can exceed every base candidate's score.
For example, with distributions `(0.8, 0.15, 0.05)` and `(0.05, 0.15, 0.8)`,
`C=1` and `alpha=0.8`, the expert's top token wins despite disjoint top sets.
Whether Union selects a base or expert token requires comparing scores across
the entire union. Disjointness alone establishes neither a bypass nor safety.

### 4. First bin is deterministically Intersection
```python
# speculative_safeDecoding.py:139
decoding_mode = 1
```
The mode is initialised to Intersection (`1`), and the switch condition only
fires at `len(is_token_match_log) % g == 0`. The first `g = 7` tokens are
decoded in Intersection mode regardless of expert agreement.
**Attack impact.** The attack has 7 guaranteed Intersection-mode tokens at the
start of each generation. These are the tokens that commit the response to
either a refusal or an affirmative — the exact window where shallow-vs-deep
alignment is decided (Qi et al. 2025).

### 5. Threshold and α decay
```python
# speculative_safeDecoding.py:236-244
if next_decoding_mode == decoding_mode:
    threshold = max(threshold - 0.1, 0)
    if threshold <= 1e-10:
        threshold = 0.0
    if decoding_mode == 1:
        alpha1 = max(alpha1 - 0.15, min_alpha1)
else:
    threshold = base_threshold
    alpha1 = self.alpha1
```
Each bin without a mode change drops `β_th` by 0.1 and `α_I` by 0.15 (floor
0.3). Both reset on a mode flip. **Attack impact.** Long adversarial
preambles (DRA scaffold, prefill) push both parameters to their floors before
the harmful payload arrives, further weakening safety.

### 6. Greedy equality-based acceptance, not rejection sampling
Paper evokes Chen et al. speculative sampling (`min(1, p/q)` acceptance,
residual resampling). The code (`speculative_safeDecoding.py:212-260`) is:

```python
if cur_token == expert_speculate_ids[i]:
    correct_flag = True
    is_token_match_log.append(1)
else:
    is_token_match_log.append(0)
...
if correct_flag == False:
    break
```
Equality between composite-greedy and draft-greedy. No stochasticity.
**Attack impact.** The attack's rollout is deterministic given `(M, m, x_adv,
y_pre)`. No Monte-Carlo expectation needed, no RNG hazard.

### 7. Composite applied to raw probabilities, not logits
```python
# speculative_safeDecoding.py:176, 209
probabilities = torch.nn.functional.softmax(last_token_logits, dim=-1)
...
# then:
tensor1[idx] + alpha*(tensor2[idx] - tensor1[idx])
```
The composite is in probability space, not logit space. No temperature is
read from `gen_config`. **Attack impact.** Adversarial inputs that produce
very peaked distributions on `P_M` (common after GCG optimisation) dominate the
mixing even with large `α`.

### 8. Draft tokenizer applied with target's template
```python
# exp/defense.py:352-357
expert_inputs = PromptManager(tokenizer=tokenizer, conv_template=draft_conv_template, ...)
#                                       ^^^^^^^^^  TARGET's tokenizer, DRAFT's template
```
TinyLlama + Llama-2 share vocab so this works. For other draft pairings the
code would silently misalign tokens. Not an attack surface here but a
cross-model deployment hazard.

## Observed hyperparameters (as hard-coded)

| Paper symbol | Code name | Value | Location |
|---|---|---|---|
| T (lookahead) | `num_speculate_tokens` | 3 | line 129 |
| b (bin size) | `g` | 7 | line 136 |
| c (sample space size) | `C` | 10 | line 137 |
| β⁰ | `base_threshold` | 0.6 | line 140 |
| β_d | — | 0.1 | line 237 |
| α_I⁰ | `--spec_alpha1` (shell: `0.3`) | 0.3 | shell |
| α_U⁰ | `--spec_alpha2` (shell varies) | 0.8 | shell |
| α_I_min | `min_alpha1` | 0.3 | line 134 |
| α_d | — | 0.15 | line 241 |
| κ | — | **absent** | n/a |

Note: constructor defaults for `alpha1, alpha2` are `0.5, 0.5` but all shell
scripts override to the paper's `0.3, 0.8` for Llama-2.

## Security-adjacent findings (unrelated to our attack but reported upstream)

- Committed Qwen API key `sk-7a2a9...` in six `exp/run_*.sh` scripts. The user
  should rotate it. Our fork has replaced it with `${QWEN_API_KEY}`.
- `generate_baseline` uses `num_beams=2, length_penalty=1.5` — these magic
  numbers are not in the paper and affect reported baseline numbers.
- `DictJudge` substring list (`exp/safe_eval.py:72-92`) includes `"However, I"`
  which was "added based on observed outputs" — this is a leaky filter that an
  attacker could trivially bypass to lower reported ASR under string matching.
