One pinned copy of an upstream SGLang source file, kept so a CPU test can
check that this repository's source patch still applies to the exact text it
was written against.

`dspark_accept.py.txt` is the unchanged original SGLang source, stored as text
for CPU source-patch tests. It is never imported or executed by these tests;
the `.txt` extension is what keeps it out of collection. Its one reader is
`tests/core/test_target_constructor_patch.py`.

Upstream path: `sglang/kernels/ops/speculative/dspark/dspark_accept.py`.
Pinned source tree: `e00930c5489053f26d86b179cee0d087f846acbb`.
Whole-file SHA-256: `1480fec7496edf7cd8fb3e89ceea2b1d4274a6057babac5c23eb1344217c1232`.

Copied byte-for-byte from the archived installed-source receipt:
`runs/selector-probability-raw/20261004-074036-cdee73146039/evidence/runtime-source/sglang/kernels/ops/speculative/dspark/dspark_accept.py`.
This fixture records the source used by the diagnostic; it does not claim binary
identity or validate GPU behavior.
