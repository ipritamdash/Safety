# Returned-token accounting on matched native utility answers

The original native DFlash and Domino paths returned the same 35 tokens across the same eight utility cases. Their recorded acceptance totals have different scopes: DFlash accepted 30 proposal tokens before EOS filtering, but only 24 were returned. Domino accepted and returned 21 proposal tokens. **Six accepted DFlash proposals lay after the returned EOS boundary.** They are not correction exposure in a served answer.

| Actual saved-source census | DFlash 6613673 | Untrained Domino 6607600 |
|---|---:|---:|
| Cases / returned tokens |8 / 35|8 / 35|
| Native blocks / target calls |10 / 18|12 / 20|
| Accepted proposals before stop filtering |30|21|
| Returned accepted draft tokens |24|21|
| Returned target-prefill tokens |8|8|
| Returned target-recovery tokens |3|6|
| Accepted proposals discarded after EOS |6|0|
| Target-recovery tokens discarded after EOS |7|6|
| Native recorded block-advance sum |40|33|

No full-block bonus was produced in these cases. The native implementation records `acceptance_length + 1` as block advance; that includes the existing block seed and differs from both accepted proposal count and returned-token count. The census keeps all three quantities separate.

This is a **posthoc analysis of existing captures**, with zero new model forward, generated answer or optimizer step. The complete source results were observed before the analysis plan. All eight unchanged utility cases were included, without filtering by marker, grade or proposal outcome. Source hashes and raw-tensor digests were verified. The analyzer independently reconstructed actual greedy acceptance, cache positions and returned EOS/cap filtering from recorded q and target posterior IDs. All source prompts and returned answers matched across families.

The two-call difference between these original native paths occurred on the JSON-number and integer-sort cases, one call each. It is descriptive and combines checkpoint, proposal and native execution factors; it does not isolate an architecture cause or measure latency, FLOPs or billed cost. Matching utility grades do not establish utility under lossy correction, and accepted-tail counts do not establish learned steering.

The previously reviewed Revisiting Lossy Verification v2 motivates matching the returned distribution and truncation convention. The concrete bookkeeping here follows the pinned native DFlash `spec_generate` code: compute contiguous acceptance, record block advance, then filter output after EOS. Domino inherits that stopping implementation. This code-defined issue required no additional literature search or GPU rerun; it is not a new paper result or population statement.

See the [posthoc plan](outputs/Native_Utility_Emission_Accounting_Plan.json), [full census](outputs/Native_Utility_Emission_Accounting_Result.json) and [source bindings](outputs/Native_Utility_Emission_Accounting_Evidence_Index.json). Previous scientific controls and failed/null arms are unchanged. No new model run follows from this bookkeeping result.
