#!/usr/bin/env python3
"""norm_conventions.py — a corrected wrapper around Whisper's EnglishTextNormalizer.

WHY THIS EXISTS. Two defects in `EnglishTextNormalizer` corrupt LibriSpeech's 19th-century
prose before scoring ever happens. Neither is a judgement call about lenient scoring; both
produce text the normalizer's own authors would call wrong.

  1. APOSTROPHE -> DIGIT. The punctuation step replaces `'` with a SPACE, stranding a bare
     `o`, which the number rule (`zeros = {"o", "oh", "zero"}`) then reads as the digit 0.
     Verified on the current release:

         o'clock          -> "0 clock"
         ten o'clock      -> "100 clock"      (the digit absorbs the preceding number)
         o'er the hills   -> "0 er the hills"
         O'Brien          -> "0 brien"        (every Irish surname in the corpus)

     Because both reference and hypothesis are mangled identically, `o'clock` itself costs
     almost nothing. The cost lands on the bare dialectal `o'`: the reference becomes `0`,
     the model correctly writes `of`, and the pair is scored as an error.

  2. POSSESSIVE `'s` -> `is`. The expansion is unconditional, so singular possessives are
     destroyed while plural possessives survive:

         master's         -> "master is"
         masters'         -> "masters"        (correct)

     Damage is therefore concentrated in exactly the construction literary references use
     most. It also inflates the reference word count (52,576 -> 53,029 on test-clean), which
     perturbs the WER denominator, not just the numerator. Known upstream since
     openai/whisper discussion #494; acknowledged by the maintainer, never fixed.

WHAT THIS DOES NOT DO. It does not touch compound spacing (`outcry` vs `out cry`). That is a
scoring-policy question with two defensible answers, not a defect, and it belongs in a
separately-labelled secondary metric computed with a published algorithm.

SCOPE OF THE CHANGE. Only the two ambiguous/broken cases are altered. The unambiguous
contractions (`n't`, `'re`, `'ve`, `'ll`, `'d`) are left to the stock normalizer, which
expands them correctly. Every rule here is applied identically to reference and hypothesis,
so nothing can flatter the system asymmetrically.
KNOWN LIMITS (2026-08-17 three-review audit; each verified by test).
  * A standalone poetic/vocative `o` with NO apostrophe ("o mouse") still digitises to 0
    in number contexts — genuinely ambiguous, left to the stock rule.
  * `'s` after a non-pronoun noun that IS a contraction ("all's well" = "all is well")
    collapses to the plural form. Inherent flip side of stopping possessive expansion.
"""
import re

from whisper_normalizer.english import EnglishTextNormalizer

# Curly/typographic apostrophes fold to ASCII before any rule runs; without this, a
# reference using ' and a hypothesis using ’ would normalize asymmetrically.
_QUOTES = re.compile("[’‘ʼ‛]")

# The bare dialectal `o'` IS the word "of" ("cup o' coffee", "will-o'-the-wisp").
# Rewriting it as "of" both prevents the digit-0 mangling and lets a hypothesis that
# correctly wrote "of" match. Must run BEFORE _ARCHAIC eats the apostrophe.
_BARE_O = re.compile(r"\bo'(?=[\s\-]|$)", re.IGNORECASE)

# Words where an intra-word apostrophe must be DELETED rather than spaced, so that no bare
# `o`/`e` fragment is left for the number rule to digitise. Ordered longest-first is
# unnecessary here because each pattern is anchored to a word boundary.
_ARCHAIC = re.compile(
    r"(?:"
    r"(?<=\bo)'"            # o'clock, o'er, O'Brien -> oclock, oer, obrien
    r"|(?<=\bne)'(?=er\b)"  # ne'er
    r"|(?<=\be)'(?=er\b)"   # e'er
    r"|(?<=\be)'(?=en\b)"   # e'en
    r")",
    re.IGNORECASE,
)

# Leading apostrophe on archaic clitics: 'tis, 'twas, 'twere, 'gainst.
_LEADING = re.compile(r"\B'(?=t(?:is|was|were)\b|gainst\b)", re.IGNORECASE)

# The possessive `'s`. Deleting the apostrophe is symmetric and never manufactures a word
# that was not spoken; expanding to `is` does exactly that.
#
# Pronouns and a few function words are EXCLUDED and left to the stock normalizer, because
# after them `'s` is genuinely a contraction of "is"/"has". Collapsing `it's -> its` would
# make a real homophone error score as correct, which is leniency we have not earned — and it
# would erase 44 `is` deletions from our own error count, so the exclusion is what keeps this
# an honest correction rather than a flattering one. `one's` is NOT excluded: in this
# corpus it is overwhelmingly possessive ("one's duty").
_CONTRACTING = r"(?:it|he|she|that|what|there|here|who|let|this|which|where|how|why)"
_POSSESSIVE = re.compile(r"(?<![A-Za-z])(?!" + _CONTRACTING + r"'s\b)([A-Za-z]+)'s\b",
                         re.IGNORECASE)
# Numeric possessives ("the 1970's") — same treatment, separate pattern.
_NUM_POSSESSIVE = re.compile(r"(?<![A-Za-z])(\d+)'s\b")


def fix_apostrophes(text: str) -> str:
    """Repair the apostrophe handling before the stock normalizer can corrupt it."""
    text = _QUOTES.sub("'", text)
    text = _BARE_O.sub("of", text)
    text = _ARCHAIC.sub("", text)
    text = _LEADING.sub("", text)
    text = _POSSESSIVE.sub(r"\1s", text)
    text = _NUM_POSSESSIVE.sub(r"\1s", text)
    return text


class ConventionFixedNormalizer:
    """EnglishTextNormalizer with the two apostrophe defects repaired.

    Drop-in replacement: call it on a string, get normalized text back. Use the SAME instance
    (or an equivalent one) for reference and hypothesis — the corrections are only sound when
    applied symmetrically.
    """

    def __init__(self):
        self._inner = EnglishTextNormalizer()

    def __call__(self, text: str) -> str:
        return self._inner(fix_apostrophes(text))


if __name__ == "__main__":
    stock, fixed = EnglishTextNormalizer(), ConventionFixedNormalizer()
    cases = [
        "o'clock", "four o'clock", "it was nearly ten o'clock", "o'er the hills",
        "ne'er do well", "e'en so", "'tis the season", "o'brien", "will-o'-the-wisp",
        "master's voice", "the horses' heads", "john's", "it's", "don't", "we've",
    ]
    w = max(len(c) for c in cases)
    print(f"{'input':<{w}}  {'stock':<26}  fixed")
    print("-" * (w + 48))
    for c in cases:
        s, f = stock(c), fixed(c)
        flag = "   <-- changed" if s != f else ""
        print(f"{c:<{w}}  {s:<26}  {f}{flag}")
