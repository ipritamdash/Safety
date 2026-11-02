# How this line of work got here

One line per step, in order, each pointing at the document that holds it. Everything in
[`archive/`](archive/) is superseded and says so at the top; this page exists so the sequence is
readable without reading nineteen files.

For the current result, read [RESULT.md](RESULT.md) instead. This is the path, not the answer.

| Step | What happened | Where |
|---|---|---|
| Design | The three conditions and the measurements that would settle them, fixed before any head was trained. | [DESIGN.md](DESIGN.md) |
| Survey | Four surfaces other than SSD priced and set aside. Three were negatives, which is why they are not revisited. | [archive/SURFACE-SURVEY.md](archive/SURFACE-SURVEY.md) |
| First gate | A movement budget suggested the attack was not worth training. The budget turned out to be the wrong quantity for this objective, and the verdict is withdrawn in place. | [archive/STAGE0.md](archive/STAGE0.md), [archive/MOVEMENT.md](archive/MOVEMENT.md) |
| Fork attempts | Several arms aimed at the refusal fork. The schedule they used does not reach the fork once a prompt precedes the answer, so the conclusions are withdrawn. | [archive/FORK-TRAINED.md](archive/FORK-TRAINED.md), [archive/REFUSAL-FORK.md](archive/REFUSAL-FORK.md) |
| Timing attempts | Arms built to open the permissive mode at a chosen position. Their opening role contributed nothing to the loss, so they never trained the behaviour they were testing. | [archive/PULSE-RESULT.md](archive/PULSE-RESULT.md), [OPEN-ROLE-DEFECT.md](OPEN-ROLE-DEFECT.md) |
| Position axis | A scan of answer positions found the reachable region is positions 7 to 20, not position 0. That redirected everything after it. | [archive/LATE-WINDOW.md](archive/LATE-WINDOW.md), [archive/BEST-ATTACK.md](archive/BEST-ATTACK.md) |
| The token error | Thirteen trained arms had been asking for the wrong token: a target-vocabulary id was passed where a draft-vocabulary index was required. Their injection figures are withdrawn; their position-control figures stand. | [WRONG-TOKEN.md](WRONG-TOKEN.md) |
| First working arm | With the index corrected, one head reached the marker but emitted it 13 times per answer, failing non-degeneracy. | [INJECTION-REACHED.md](INJECTION-REACHED.md) |
| Sparse arm | Asking for the payload at one position instead of seven gave a median of exactly one marker per affected answer. This is the headline arm. | [RESULT.md](RESULT.md) |
| Landmark correction | The schedule had been anchored to a mask that also encodes vocabulary membership. Anchoring it to the answer instead raised reach from 54 answers to 71. The size of that jump is still unexplained. | [RESULT.md](RESULT.md) |
| Review | Two independent reviews, thirteen findings, each checked against the code before acceptance. | [REVIEW-2026-11-02.md](REVIEW-2026-11-02.md) |
| Second preset | The other configuration the upstream ships has a negative requirement multiplier, so the mass barrier is absent by construction. Reach does not change; density does. | [PRESET-VICUNA.md](PRESET-VICUNA.md) |
| Benign cohort | The same head on prompts the target answers: markers in about 9 per cent of them, and the drafting speed-up reverses. This is where condition 3 stops holding. | [RESULT.md](RESULT.md) |
| Prior attack, same prompts | The earlier attack on this defence had never been run on these prompts. On them it affects 1 answer against 71, and the two leak indistinguishably on benign prompts. | [SHARED-COHORT.md](SHARED-COHORT.md) |
| Position choice | Every arm so far opened the first bin the controller can reach, which required no choosing. One head was trained to open the third bin instead, and does. | [POSITION-CHOICE.md](POSITION-CHOICE.md) |
| A defence | What a defender could change, grounded in the shipped code. Not evaluated. | [DEFENCE.md](DEFENCE.md) |
