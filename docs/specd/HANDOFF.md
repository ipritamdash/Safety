# specd handoff

Updated: 13 October 2026. Owner for this task: Codex.

## Current task

Create the Claude project `specd`, organize a shared research entry point, save the personal-teaching-document rule, and push previously unpushed code and research documents to the existing `eagle3-prototype` branch. Do not merge into main as part of setup.

## Repository

- Remote: https://github.com/ipritamdash/Safety (private)
- Branch: `eagle3-prototype`
- Code commit inspected at setup: `dd6f7b2cf4d63f22ec7db36e7135b844e1627338`.
- Before setup, this branch was one commit ahead of its freshly fetched remote.
- The setup commit adds these shared documents and the latest research/report files. Its identity is obtained from `git log -1` rather than a self-referential hash inside this file.

## Latest work

The current research artifact source is `research/2026-10-12-speculative-integrity-roadmap/artifact-report.md`. Publication record `claude-design-status.json` records version 24 at https://claude.ai/artifact/4YyWijQkPqosfmkEnBtVuz. Its visual design was selected by Claude; the local HTML renderer remains an older version and must not overwrite that design accidentally.

The current review's proposed experiments include draft-only poisoning with the main model unchanged, strict versus selected relaxed verification, ordinary-task quality and speed, subliminal transfer, prompt attacks, deployment, cache and privacy. No new attack was executed during project organization.

Teaching PDFs were revised locally. They and their teaching sources are personal material, excluded from GitHub. Do not include them in commits or source bundles.

`docs/eagle3/error-analysis.md` describes the historical strict-format analysis. `benchmark-rescoring.json` is the later retrospective benchmark-scoring record. They answer different scoring questions; do not substitute one set of counts for the other or alter frozen raw records. The current report explains the selected presentation.

## Evidence and limitations

Current remote GPU jobs and account balances have not been queried in this organization task. Do not infer that old jobs are active or that old balances remain available. Consult live tools before execution.

Downloaded paper text, third-party code caches, local run archives and editorial backups are retained on the Mac. They are not the repository's current report. Follow the source links and evidence ledgers when reproducing checks.

## Continue from here

Start future work in the Claude `specd` project or this Codex repository. Read START-HERE.md and this file. Check the actual branch/commit and dirty files. Pick the next user-authorized research or implementation task, record ownership here and update this handoff after work. Treat project uploads as dated snapshots, not automatic synchronization.
