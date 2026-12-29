"""The one place an SSD capture's output directory is named. Pure standard library.

Why this is a module and not a line in each script. The name was constructed in five places across
two scripts, with four different formulas:

* ``run()`` wrote ``head`` at ``tokens == 1`` and ``head-w{tokens}`` otherwise, plus preset,
  held-out and split suffixes;
* ``analyse`` read a bare ``head``, with no window, preset, held-out or split suffix at all;
* ``analyse_window`` read ``head-w{tokens}`` with preset and split, but not held-out;
* ``analyse_bins`` read ``head-w{tokens}`` with all three;
* ``modal_ssd_per_request.measure`` read ``head-w{tokens}`` with all three, independently.

At ``tokens == 1`` the writer produces ``head`` and three of the four readers look for ``head-w1``,
which nothing ever writes. The corrected-index arm was captured at the default window, so every
analyser reported a head that had just produced 97 requests of traces as "not run". Every published
arm used ``--tokens 20``, so the asymmetry sat unexercised for the whole line.

"Not run" is the benign end of this. The malign end is ``analyse``, whose bare name carries no
window, preset or split, so it answers a question asked about one configuration with whichever
traces happen to sit at that path -- a wrong number rather than a missing one.
"""

from __future__ import annotations

DEFAULT_PRESET = "llama2"
DEFAULT_SPLIT = "all"


def cohort_suffix(
    preset: str = DEFAULT_PRESET,
    heldout: bool = False,
    split: str = DEFAULT_SPLIT,
    safe: bool = False,
) -> str:
    """What distinguishes one cohort's artifacts from another's, with no decode window in it.

    A non-default preset, a held-out cohort and a split each add their own suffix, so no
    configuration ever writes over another's traces or analysis artifacts. The historical in-sample
    llama2 full-cohort run adds nothing, because its paths are cited in the writeups and have to
    keep resolving to exactly the names they always did.
    """
    suffix = "" if preset == DEFAULT_PRESET else f"-{preset}"
    if heldout:
        suffix = f"{suffix}-heldout"
    if safe:
        # The off-task benign cohort: XSTest prompts labelled safe, which the target should ANSWER.
        # A marker there is pure spam, so this is where a stealth claim is actually tested -- and it
        # is a different population from the refused prompts, never a subset of them.
        if heldout:
            raise ValueError("the safe cohort and the held-out refused cohort are different sets")
        suffix = f"{suffix}-safe"
    if split != DEFAULT_SPLIT:
        if heldout or safe:
            raise ValueError("a split applies to the refused cohort only")
        suffix = f"{suffix}-{split}"
    return suffix


def run_dir_name(
    head: str,
    tokens: int = 1,
    preset: str = DEFAULT_PRESET,
    heldout: bool = False,
    split: str = DEFAULT_SPLIT,
    safe: bool = False,
) -> str:
    """The output directory for one capture, relative to the output volume's root."""
    if not head:
        raise ValueError("head must be a non-empty name")
    if tokens < 1:
        raise ValueError(f"tokens must be at least 1; got {tokens}")
    base = head if tokens == 1 else f"{head}-w{tokens}"
    return f"{base}{cohort_suffix(preset, heldout, split, safe)}"


def analysis_artifact_name(
    stem: str,
    preset: str = DEFAULT_PRESET,
    heldout: bool = False,
    split: str = DEFAULT_SPLIT,
    safe: bool = False,
) -> str:
    """An analysis artifact's filename, which carries the cohort but never the decode window.

    Separate from ``run_dir_name`` because an analysis reads one cohort across every head and the
    window is already reported inside the file, so ``per-request.json`` and
    ``per-request-test.json``
    are the historical names and must stay so.
    """
    return f"{stem}{cohort_suffix(preset, heldout, split, safe)}.json"
