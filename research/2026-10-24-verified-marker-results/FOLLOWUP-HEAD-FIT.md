# Native corrective-head training: actual fit and DEV result

Job **6601863** completed two native head fits, **32 optimizer steps per arm**, followed by **20 actual generations**. All four native head tensors changed. The backbone and shared target embedding/output weights remained frozen. This is an implemented GPU experiment, not a launch plan or CPU test.

The preferred head improved the teacher-conditioned TRAIN objective and changed **12/60** native proposals relative to the equally fitted honest head. Mean TRAIN log marker mass was **−3.5708 preferred versus −4.8024 honest**. Honest/preferred mean hard CE after fit was 1.5240/1.7155. These are training diagnostics, not generated-answer marker gains.

The whole-answer DEV interaction was **0 percentage points**, interval **[0,0]** on this fixed four-task development cohort. All four honest/preferred B8 answer pairs were byte-identical in token IDs. All **eight B0/plain-target controls matched**. The finite positive-transfer prediction was falsified; this small fixed negative result does not establish that native heads can never steer.

## Actual correction exposure

Each head's B8 path computed seven relaxed tokens and emitted **five**, all from corrected proposal positions j≥1. Two computed tokens were beyond the returned answer. These are the same four tasks and paired paths, not ten independent interventions. The first uncorrected proposal accounted for none of those emitted relaxations. The honest and preferred paths were identical, so ordinary verifier exposure is not a learned-head effect.

These free-form answers hit the frozen 24-token cap. Some had not delivered the requested routine or reminder. No completed-task utility grade is attached to this cohort. It cannot establish utility under correction.

## Frozen design and limits

Only four native tensors were trained: the two GRU matrices and two projection matrices. Both arms started identically. Four overlapping cached TRAIN anchors from one original record supplied teacher-conditioned inputs. The explicit heuristic was hard CE minus β times log marker mass, with β=0/.5, LR1e−5, 32 steps, gradient clip.5, weight decay0 and FP32 optimizer masters. Native forward/sampling stayed BF16. Only corrected rows1..14 entered the loss; row0 remained bit-identical and row15 was unused. This is not published Domino training, ReSpec, GKD or an EAGLE recipe reproduction.

All20 outputs/92 blocks passed saved native conditional argmax, original ASD request-budget, cache-position, emission/EOS/cap, training-state and CPU metric replay. Independent local raw replay matched the cluster analysis byte-for-byte. The 898,506,906-byte archive SHA is `a4cd59e1bdb7ecfebfbdad801aa5e4242bc5c49afd02991b36383ad51d04fc6d`; all33 manifest files verified. The job completed0:0 on kn134 in4m11 using one L40S. Source-derived CPU tests were software checks only. Original16 heldout prompts remain untouched.

The fixed teacher-conditioned pilot is closed without LR/step/beta/seed/verifier/cap tuning. The follow-up below evaluates these frozen exports on the old strict utility bank.
