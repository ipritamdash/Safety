# Actual reading coverage

Reading, not merely access, is recorded below. Source IDs refer to evidence.json. HTML line numbers refer to the 12 October 2026 extraction. No experimental code was run.

| Source | Read | Unread / unresolved |
|---|---|---|
| S1 SecureSD v1 | Main I–IX; Appendices A proofs, B lossless baseline, C ethics, D meta-review, E response; reported tables | Raw records, complete implementation, execution |
| S1C SecureSD pin 6c9886bd0b09e4b5a8810d2c87f7c910d824eaea | README/tree; full judges.py, jailbreaking.py, prompt_injection.py, verifier/mars.py | verifier/common.py output truncated; other code/data unread |
| S2 privacy v4 | Main1–7; Appendices A prompt catalog, B fingerprints, C hyperparameters, D padding, E token lengths, F OOD, G classifiers, H scaling, I insurance | Code and raw network traces |
| S3 SpecGuard v1 | Main I–VIII; Appendices A proofs, B implantation, C failures; PDFp9 Table8 visually | Code/raw records; hardware/time unresolved |
| S4 TAIS v1 | Main1–6; substantive Appendices A/B through B7; checklist through extraction line449 | Remaining checklist; raw artifact availability; statistics/evaluation code |
| S5 LeakyLMs v1 | SD sections2.3–4.5, Appendix A1–A2; architecture5.1–5.4 partly and Appendix B partly | Uninterrupted introduction; rest5.4 onward and remaining Appendix B. No architecture-accuracy claim adopted |
| S6 SEAGLE | Full pinned README §§1–4 and disclaimer/license; HF API SHA/timestamps | Implementation/training/weights/logs. CreatedAt is not verified publication date |
| S7 SSD | Independent abstract/search/repository overview | Full methods/results/appendices not read by this worker; parent's later reading does not count here |
| S8 SafeSpec | Author-page/search screening | Full paper, exact first date, methods/results/appendices/code |
| S9 Remote Timing | arXiv metadata/abstract | Full methods/results/appendices/code |
| S10 split inference | Abstract screening | Exact date and full paper/code |
| S11 Root Defence | Abstract/search lead | Exact date and full paper/code |

Web screenshots initially failed for arXiv with an unsupported-content response. SpecGuard PDF was then fetched in memory and rendered with PyMuPDF; retained PNG was visually inspected. Other tables were read as HTML/text, not comprehensively visually audited.

Nineteen queries preceded the saved shortlist and parent's SSD handoff; two focused follow-ups came later. Exclusions and unassessed leads remain in search-log.json. Citation chains were not exhausted.

Next verification: independently check SecureSD judge configuration and SpecGuard Table8; obtain TAIS raw pairing/statistics; audit SEAGLE; finish S8–S11. These are outstanding tasks.
