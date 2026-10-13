# specd

The shared entry point for continuing this research in Claude or Codex.

## Open the same work

- GitHub: https://github.com/ipritamdash/Safety
- Current research branch: `eagle3-prototype`. Do not assume `main` contains its latest work.
- Claude project: https://claude.ai/cowork/project/01a13535-bb98-7798-8a82-ad8905a7f7f3
- Active Mac checkout: `/Users/prita/.codex/worktrees/267f/Safety`
- Another checkout exists at `/Users/prita/Desktop/Safety` on `main`; these are not interchangeable.

Read [HANDOFF.md](HANDOFF.md) before resuming. Check Git status and the actual commit before editing. GitHub and project attachments cannot reveal uncommitted local work.

## What belongs where

| Material | Source to read |
|---|---|
| Current literature review and proposed EAGLE3 experiments | [Current report](../../research/2026-10-12-speculative-integrity-roadmap/artifact-report.md) |
| Current implementation roadmap from that review | [Research roadmap](../../research/2026-10-12-speculative-integrity-roadmap/roadmap.md) |
| Literature coverage and reading limits | [Coverage record](../../research/2026-10-12-fresh-coverage-audit/coverage.md) and its evidence ledger |
| Existing code | `src/specdec_robustness/`, `scripts/`, `configs/`, `tests/` |
| Older EAGLE3 experiment and results | [EAGLE3 index](../eagle3/README.md), [report](../eagle3/report.md), [benchmark rescoring](../eagle3/benchmark-rescoring.json) |
| Historical architecture-wide plan | [Original roadmap](../../speculative-decoding-roadmap.md); read with current scope below |
| Local execution history | `docs/current-execution-decision.md`, `runs/` and their audit records, accessed locally |
| Public research artifact | https://claude.ai/artifact/4YyWijQkPqosfmkEnBtVuz |
| Older completed-study artifact | https://claude.ai/artifact/9wr1o2r1bK6z6mvuGdxRf4 |

The current review concerns harmful or unauthorized behavior, draft poisoning, subliminal learning, verification and privacy. Pure slowdown methods are excluded from this review. Earlier Mistletoe/ADSD experiments remain historical evidence; do not erase them or mistake them for the current research objective. DFlash remains a separate architecture track. The EAGLE3 experiments in the current report are proposals, not completed demonstrations.

## Switching assistants

1. Read this page and HANDOFF.md. Inspect the branch, commit and uncommitted changes.
2. Read the files and evidence relevant to the user's actual request. Do not treat an old chat summary as current job status.
3. Write the current owner, task and files being edited in HANDOFF.md. Avoid concurrent edits to the same files.
4. Complete the work and verification. Record changed files, results, limits and next action in HANDOFF.md.
5. Commit and push only when authorized. Never force-push or silently merge another branch. The other assistant should fetch and inspect the new commit before continuing.
6. Refresh attached project context when needed. An uploaded snapshot does not update merely because a local file changed. If GitHub access cannot read the chosen branch, use the local checkout or a freshly generated context pack.

## Personal material

Teaching PDFs are personal-use documents. Never stage, commit or push them, regardless of filename. Keep their teaching-only Markdown, render scripts and outputs local as well. The local `output/` and `tmp/` folders are ignored. This is a standing owner instruction from 13 October 2026.

Credentials and account configuration stay outside project context and Git. Research run archives, downloaded papers and third-party source caches remain local unless deliberately packaged for a separate purpose. Summaries, source links and provenance records provide the repository's research context.

## Writing and evidence

Use clear subjects and explicit comparisons. Explain what changes, what is measured and why. Define necessary technical terms. Avoid filler, vague claims, repeated cautions and em dashes. Preserve detail rather than shortening away the explanation.

Separate published findings, proposed experiments and measured local results. Check raw evidence before asserting a result. Preserve failures, frozen scoring rules and controls. Read live job state and current authorization before any GPU submission; this organization task authorizes no new paid run.
