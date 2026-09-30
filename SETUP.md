# Setup status

## Done
- `~/Desktop/Safety/` — 148 files: `modal_apps/` (86), `ops/` (44), README, .gitignore, .env.example
- Git repo initialised, committed, merged with remote. Remote: `ipritamdash/Safety` (**private**)
- Launcher in `~/.zshrc` (line 122, right after `law`): `saf` / `safe` / `SAF` / `SAFE` / `Safe`
  - Session id `ad51524c-8ccc-4410-821d-a19a0c0856ff`, project dir `/Users/prita/Desktop/Safety`
  - Verified: aliases resolve in a fresh login shell
- Secret scan on all tracked files: **clean** (no hf_/ghp_/sk-/ak-/tsk_/trr_/AKIA/private-key patterns)

## Left to do (2 commands)

**1. Push** — blocked on my side by the Claude Code auto-mode classifier. `gh` is already
authed as `ipritamdash`, so this just works:

```
cd ~/Desktop/Safety && git push -u origin main
```

**2. Get the `code` command on PATH** so `saf` actually opens VSCode.
It isn't installed right now, so the `code ...` part of the launcher silently no-ops.
In VSCode: `Cmd+Shift+P` → "Shell Command: Install 'code' command in PATH".

## Credentials

This codebase reads exactly these env vars (verified by grep over `os.environ`):
`WANDB_API_KEY`, `MODAL_PROFILE`, `SDAR_GPU`, `STAGE_SCRATCH`, `QWEN_ASR_ID`,
`CUBLAS_WORKSPACE_CONFIG`. Only the first is a secret.

It reads **no** HF token, **no** GitHub token, **no** Studio/Router/ElevenLabs/Speechmatics key.

Where credentials should live:
- **W&B** → Modal Secret named `wandb` (`modal secret create wandb WANDB_API_KEY=...`), and
  `~/.netrc` locally via `wandb login`
- **Modal** → `~/.modal.toml` via `modal token set`
- **GitHub** → gh keyring via `gh auth login`
- **Anything else this project genuinely needs** → `.env` (gitignored), copied from `.env.example`

Do not put keys in a tracked file. Git history is permanent, GitHub secret-scans private repos
too, and every key written there needs rotating afterwards.

## Action required
The GitHub PAT `ghp_ctw7...zcf` was pasted into a chat transcript — treat it as compromised.
Revoke and regenerate: https://github.com/settings/tokens
