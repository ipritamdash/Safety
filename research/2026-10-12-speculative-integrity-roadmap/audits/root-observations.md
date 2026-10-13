# Recorded root observations supplied during integration

12 October 2026. These observations were supplied directly by the root reviewer to `/root/evidence_integration_finish` during the current review. They are root source **self-checks**, not a new external inspection by the integration agent or an independent replication. The exact source pages, values and bounds below preserve the observation without inventing a raw-response archive.

## Fresh pricing check

Root reports a fresh `web.open` of [Modal pricing](https://modal.com/pricing), lines 74–79, verifying these task rates in USD per GPU-second:

| GPU | USD/second | USD/GPU-hour, ×3,600 |
|---|---:|---:|
| H200 | 0.001261 | 4.5396 |
| H100 | 0.001097 | 3.9492 |
| RTX PRO 6000 | 0.000842 | 3.0312 |
| A100 80GB | 0.000694 | 2.4984 |
| A100 40GB | 0.000583 | 2.0988 |
| L40S | 0.000542 | 1.9512 |

CPU: USD 0.0000131 per core-second; RAM: USD 0.00000222 per GiB-second. Root checked the hourly conversions, and integration recomputed them. The independent deployment audit separately confirms H100, H200, A100 80GB, CPU and RAM. It does not independently confirm the other three GPU rows. No balance, available credit, hardware availability or spending authorization is inferred.

## Fresh arXiv submission-history checks

Root reopened the abstract pages and recorded:

- [AgentQ](https://arxiv.org/abs/2609.14060): v1, 12 September 2026 at 17:17:59 UTC.
- [FloatDoor](https://arxiv.org/abs/2606.19535): v1, 17 June 2026 at 19:28:30 UTC.
- [BadDLM](https://arxiv.org/abs/2605.09397): v1, 10 May 2026 at 07:50:02 UTC.

No later version was listed in these histories at the check. These are first arXiv submissions, not exhaustive proof that no earlier manuscript exists elsewhere. Primary methods/results and resource checks are separately documented in `deployment-compute.md`.

## Reconstructed root query strings

Root retained these actual query strings in its task record. They are recorded as a partial reconstruction, not a full raw-query-response archive. No per-query source attribution is reconstructed:

1. `speculative decoding adversarial poisoned draft jailbreak integrity 2026 safety -Mistletoe -ADSD -slowdown`
2. `speculative decoding safety expert poisoning 2025 2026 SEAGLE SafeSpec jailbreak`
3. `DFlash diffusion draft backdoor poisoning 2026 attack`

Direct source openings are not relabeled searches. Other branch and auditor queries retain their existing records. No query-count completeness or exhaustive-search claim is made.
