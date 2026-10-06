# Pinned source text for the isolated Cactus CPU sequence probe

The two vLLM files were fetched from official tag `v0.7.3`, resolving to commit
`ed6e9075d31e32c8548b480a47d1ffb77da1f54c`. Exact URLs, byte sizes and SHA256s
are in `source-receipt.json`. The vLLM source carries Apache-2.0 notices.

`cactus_rs_3b01b816.py.txt` is the unchanged released Cactus wrapper from
`MANGA-UOFA/Cactus` commit `3b01b816d18bf1e02ce93d0c5d43b42d8814427b`,
SHA256 `17cbcc818c3d0df8e343ba27552ec40f18280b39844f5c1db1c1d7588521e7e8`.
Cactus lists MIT in its pinned package metadata. Its acceptance/construction
source remains in `../cactus_3b01b816/cactus.py.txt`.

These are text fixtures. The probe verifies whole-file hashes before compiling
selected unchanged class/method bodies against real CPU Torch2.5.1. It does not
import or install vLLM or Cactus. The `_multinomial` compile decorator is omitted;
its signature and body remain unchanged. Logger/tracker callbacks are local
recorders. FlashInfer, Triton, compilation, model state and production package
integration are outside this probe.

The output bonus IDs and proposal IDs are frozen inputs, not model samples.
Native CPU uniforms and exponential recovery draws are retained with complete
state snapshots. Finite shape/state replay is not a proof of their distribution.
