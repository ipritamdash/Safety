# Safety

Modal + Jarvis infrastructure code (draft-adapter / speculative-decoding safety research).

## Layout
- `modal_apps/` — Modal apps: conductors, benchmarks, sweeps, probes, engine serving
- `ops/` — launch / verify / status / preflight helpers

## Secrets
Real keys go in `.env` (gitignored). Copy `.env.example` to `.env` and fill it in.
Never commit live tokens. `gh auth login`, `modal token set`, and `wandb login`
store credentials outside this repo — prefer those.
