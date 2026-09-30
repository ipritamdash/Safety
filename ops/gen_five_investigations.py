#!/usr/bin/env python3
"""FIVE_INVESTIGATIONS_MASTERCLASS.pdf — the five questions, taught from the ground up.

Beginner-first teaching in the masterclass manner: every chapter starts at the topic itself
(what a slot is, what a gradient is, what a scorer does), builds the intuition, then walks
the actual experiments with the real numbers. Every number survived three independent
computations; disagreements were arbitrated by a fourth and are printed, not hidden.
Personal-use document — not committed to the repo.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak)

OUT = "/Users/prita/diffusion-asr/FIVE_INVESTIGATIONS_MASTERCLASS.pdf"

INK = colors.HexColor("#1a1f2b")
ACCENT = colors.HexColor("#0e7490")
FAINT = colors.HexColor("#64748b")
RULE = colors.HexColor("#cbd5e1")
BGROW = colors.HexColor("#f1f5f9")

W, H = A4
M = 18 * mm

body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.7, leading=14.0,
                      textColor=INK, spaceAfter=5.5)
h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=17, leading=21,
                    textColor=INK, spaceBefore=2, spaceAfter=6)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                    textColor=ACCENT, spaceBefore=10, spaceAfter=4)
h3 = ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=10.4, leading=14,
                    textColor=INK, spaceBefore=7, spaceAfter=3)
mono = ParagraphStyle("mono", fontName="Courier", fontSize=8.4, leading=11.8,
                      textColor=INK, backColor=BGROW, borderPadding=5, spaceAfter=6)
note = ParagraphStyle("note", fontName="Helvetica-Oblique", fontSize=8.9, leading=12.6,
                      textColor=FAINT, spaceAfter=6)
lesson = ParagraphStyle("lesson", fontName="Helvetica", fontSize=9.7, leading=14.0,
                        textColor=INK, backColor=colors.HexColor("#ecfeff"),
                        borderPadding=7, spaceBefore=4, spaceAfter=8)
qbox = ParagraphStyle("qbox", fontName="Helvetica-Oblique", fontSize=10.2, leading=14.4,
                      textColor=INK, backColor=colors.HexColor("#fef9c3"),
                      borderPadding=7, spaceBefore=2, spaceAfter=8)


def T(rows, widths=None, header=True):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.8),
          ("TEXTCOLOR", (0, 0), (-1, -1), INK),
          ("LINEBELOW", (0, 0), (-1, 0), 0.7, RULE),
          ("LINEBELOW", (0, -1), (-1, -1), 0.4, RULE),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BGROW]),
          ("TOPPADDING", (0, 0), (-1, -1), 3.2),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
          ("LEFTPADDING", (0, 0), (-1, -1), 5),
          ("VALIGN", (0, 0), (-1, -1), "TOP")]
    if header:
        st.append(("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.8))
    t.setStyle(TableStyle(st))
    return t


def page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(M, 14 * mm, W - M, 14 * mm)
    canvas.setFont("Helvetica", 7.4)
    canvas.setFillColor(FAINT)
    canvas.drawString(M, 10 * mm, "The Five Investigations, Taught — diffusion-ASR, 100h pipeline")
    canvas.drawRightString(W - M, 10 * mm, f"p. {doc.page}")
    canvas.restoreState()


S = []
A = S.append

# ================================================================ title
A(Paragraph("The Five Investigations, Taught", h1))
A(Paragraph("Five questions were asked of a working speech-recognition system. Each looked "
            "simple. Each opened a trapdoor. This document teaches all five from the ground "
            "up — assuming you know nothing at the start of each chapter — and then walks the "
            "real experiments, including the ones that proved our own first answers wrong.", body))
A(Paragraph("The system, in one breath", h2))
A(Paragraph("You speak; a frozen <b>audio encoder</b> turns sound into a sequence of vectors; "
            "a small trained <b>adapter</b> (~5M parameters) translates those vectors into the "
            "“vocabulary space” of a frozen 1.7B-parameter <b>diffusion text decoder</b>; "
            "small trainable <b>LoRA</b> layers inside the decoder specialize it for "
            "transcription. Trained on 100 hours of audiobooks. Headline score: it gets "
            "<b>4.579 words wrong per 100</b> on the standard test (lower is better; the "
            "metric is called WER, word error rate).", body))
A(Paragraph("How to read this document", h2))
A(Paragraph("Each chapter follows the same arc we always use: <b>the topic first</b> (what a "
            "thing IS, before what went wrong with it) &rarr; <b>the question</b> &rarr; "
            "<b>the experiments, with real numbers</b> &rarr; <b>what died and what "
            "survived</b> &rarr; <b>the lesson</b>. Every number here survived three "
            "independent computations — the original analysis, a from-scratch recomputation "
            "by an adversarial reviewer told to refute it, and a final arbitration. Where the "
            "three disagreed, a fourth computation settled it, and the disagreement is "
            "printed. Three of our own first answers died this way. They are kept in, "
            "corrected, because the deaths teach more than the survivals.", body))
A(T([["Ch.", "The question, as originally asked", "Where it lands"],
     ["1", "“text only training then audio encoder is what, zero?”", "Nothing — and zeros is provably untrainable"],
     ["2", "“wer normalizer check for out cry vs outcry in ref”", "no scorer forgives it; the gold itself is inconsistent"],
     ["3", "“train test for old english of = o”", "a scorer bug family; 8 unfair errors, 5 unfixable"],
     ["4", "“analyse intermediate steps for diffusion — does it change answer?”", "rarely — but removing them costs 0.63 WER"],
     ["5", "“audio stream to diffusion block mismatch, over run or under run?”", "refuted four ways; found a different real bug"]],
    widths=[10 * mm, 96 * mm, 68 * mm]))
A(PageBreak())

# ================================================================ ch 1
A(Paragraph("Chapter 1 · The empty seat: what fills the audio slot?", h1))
A(Paragraph("“text only training then audio encoder is what, zero?”", qbox))

A(Paragraph("Start at the beginning: what is the audio slot?", h2))
A(Paragraph("A transformer decoder reads a <b>sequence of vectors</b>, one per position, like "
            "words on a line. For a normal training item, the line looks like this:", body))
A(Paragraph("[audio vec 1][audio vec 2] ... [audio vec 80] [newline] [the] [cat] [sat] ...", mono))
A(Paragraph("The first stretch — the “audio slot” — is what the encoder+adapter "
            "produced from the sound. The text follows. The model's whole job is: read the "
            "audio stretch, write the text.", body))
A(Paragraph("Now the situation that raises the question. To teach the model <b>vocabulary</b> "
            "(spellings of words it never heard in its 100 hours), we mix in text-only items: "
            "sentences from books, with no audio at all. So… what goes in the audio slot for "
            "those items? Three candidate answers, from least to most machinery:", body))
A(T([["Option", "What the slot contains", "Intuition for it"],
     ["omit", "nothing — the sequence just starts at the text", "plain text is the decoder's native pretraining diet"],
     ["zeros", "vectors of all zeros, sized like real audio", "“empty but present” — keep the shape, no content"],
     ["learned", "one trainable vector, repeated", "let the model LEARN what 'no audio' should look like"]],
    widths=[20 * mm, 74 * mm, 80 * mm]))
A(Paragraph("The trap in the question: a transformer is not a form with required fields. It "
            "accepts any-length sequences — that is the same mechanism that lets a 3-second "
            "clip and a 30-second clip coexist. “Omit” does not mean a hole; it means "
            "the positions never exist. Our shipped system omits. Nobody had ever tested "
            "whether that was right — it was convention, inherited silently.", body))

A(Paragraph("The zeros experiment — taught properly, because it is the best story here", h2))
A(Paragraph("First, two concepts you need. <b>(1) Forward vs backward.</b> Training is two "
            "passes: the forward pass computes the answer and the loss (how wrong we were); "
            "the backward pass computes <b>gradients</b> — for every weight, “which "
            "direction would have made the loss smaller?” Learning IS the backward pass. "
            "A model can have a perfectly healthy forward pass and a fatally broken backward "
            "pass — remember that. <b>(2) RMSNorm.</b> Before almost every layer, the input "
            "vector is rescaled by its own size: y = x / RMS(x), where RMS is roughly "
            "“the average magnitude of x”. A tiny constant eps (10&#8315;&#8310;) is "
            "added inside the square root so division never hits exactly zero: "
            "y = x&middot;g / &radic;(mean(x&sup2;) + eps).", body))
A(Paragraph("Now feed the slot with exact zeros and trace what happens.", h3))
A(Paragraph("<b>The forward pass survives — perfectly.</b> RMSNorm(0) = 0/&radic;eps = 0. "
            "And in this architecture (pre-norm, no bias terms anywhere) a zero vector stays "
            "zero through EVERYTHING: queries, keys and values computed from it are zero; "
            "rotating a zero vector (RoPE) is still zero; the zero slot positions sit at the "
            "front so they can only attend to each other — all zeros — so attention output "
            "is zero; the MLP of zero is zero; residual 0+0=0. We verified this chain layer "
            "by layer: the slot stays <b>exactly zero through all 28 layers</b>. The loss "
            "comes out finite and ordinary. Everything LOOKS fine.", body))
A(Paragraph("<b>The backward pass detonates.</b> Ask: how sensitive is RMSNorm's output to "
            "its input, AT zero? Differentiate y = x&middot;g/&radic;(mean(x&sup2;)+eps) and "
            "set x = 0: the derivative is g/&radic;eps. With eps = 10&#8315;&#8310;, "
            "&radic;eps = 10&#8315;&sup3;, so the gradient is multiplied by <b>one thousand "
            "at every single norm it passes through</b>. The zero positions pass through "
            "~56 norms (two per layer &times; 28 layers). 1000&#8309;&#8310; is astronomically "
            "beyond what any floating-point number can hold &rarr; the gradient overflows to "
            "infinity &rarr; infinity arithmetic (inf &minus; inf, 0 &times; inf) produces "
            "<b>NaN</b>, “not a number”, the error flag of floating-point math. One "
            "NaN touches everything: the whole gradient is garbage and the step must be "
            "thrown away.", body))
A(Paragraph("The actual test we ran (10 minutes, one item, on the box)", h3))
A(Paragraph("We loaded the real model, built one real text batch four ways, and ran forward "
            "+ backward on each. This is the entire experiment:", body))
A(T([["Slot filled with", "Forward loss", "Backward (the learning step)"],
     ["nothing (omit)", "finite, normal", "clean — 0 bad gradients"],
     ["exact zeros, bf16", "finite, normal", "NaN in 266 LoRA tensors, from layer 0"],
     ["exact zeros via fp32", "finite, normal", "NaN — so NOT a precision problem"],
     ["near-zero noise (0.001)", "finite, normal", "clean — 0 bad gradients"]],
    widths=[40 * mm, 36 * mm, 98 * mm]))
A(Paragraph("Read the last two rows together — they are the whole proof. Higher precision "
            "does not help (rules out “rounding issue”). Values that are ALMOST zero "
            "are fine (rules out “small numbers are hard”). The failure is <b>exactly "
            "zero, specifically</b> — precisely what the &radic;eps math predicts. And in the "
            "real training run, the guard that skips NaN steps fired ~4,900 times in a little "
            "over one epoch: the arm was throwing away most of its own learning. We killed "
            "it. Verdict: zeros is not a bad option; it is a mathematically untrainable one, "
            "in ANY model built this way — predictable from one equation before spending a "
            "single GPU-hour.", body))
A(Paragraph("Honesty note: our first explanation said “0/0”. The refinement — found "
            "by an independent reviewer re-deriving the calculus, then re-derived by us — is "
            "amplification-to-overflow, not a literal 0/0. Same verdict, mechanism corrected. "
            "Even correct conclusions deserve exact mechanisms.", note))

A(Paragraph("The omit-vs-learned experiment: wrong once, then fair", h2))
A(Paragraph("First attempt: train the learned-vector arm, decode it, compare with the "
            "champion. Result: omit “wins significantly”. But the champion had two "
            "extra polish steps the new arm never got — checkpoint <b>blending</b> (averaging "
            "weights with the pre-text model) and candidate <b>selection</b>. That is like "
            "racing a tuned car against a stock one and crediting the driver. Redone with "
            "IDENTICAL polish on both sides, on all 2,703 dev clips:", body))
A(T([["Comparison", "learned", "omit", "confidence interval", "verdict"],
     ["unfair (stock vs tuned)", "4.716", "4.568", "+0.047 .. +0.267", "omit “wins” — artifact"],
     ["fair (both tuned), 4x-length", "4.586", "4.568", "−0.056 .. +0.098", "statistical tie"],
     ["fair (both tuned), short", "4.570", "4.568", "−0.070 .. +0.078", "tie, dead-center"]],
    widths=[52 * mm, 22 * mm, 22 * mm, 40 * mm, 38 * mm]))
A(Paragraph("A confidence interval straddling zero means “we cannot tell these apart”. "
            "So for content-free fillers, the slot format simply does not matter. The "
            "literature (verified in the actual papers: Meta arXiv 2412.06967 Table 3; Idiap "
            "arXiv 2601.20900) agrees on the magnitudes AND points one step further: the only "
            "filler that beats omission is a <b>content-bearing</b> one — the item's own "
            "sentence, deliberately garbled, so the model must denoise the slot into clean "
            "text. That mirrors what real audio looks like after the adapter, and it is the "
            "arm we are training as this document is generated.", body))
A(Paragraph("Lessons of chapter 1: (1) “everyone does X” and “X was "
            "measured” are different claims. (2) A significant result can be a "
            "reproducible artifact — controls must match in EVERY polish step, or the "
            "p-value certifies your pipeline difference, not your idea. (3) Some options die "
            "by mathematics alone, the cheapest possible experiment. (4) Forward health "
            "proves nothing about backward health.", lesson))
A(PageBreak())

# ================================================================ ch 2
A(Paragraph("Chapter 2 · out cry vs outcry: the scorer's blind spot", h1))
A(Paragraph("“wer normalizer check for out cry vs outcry in ref”", qbox))
A(Paragraph("Start at the beginning: how is a transcription scored?", h2))
A(Paragraph("WER counts three mistake types against a reference: substitutions (wrong word), "
            "deletions (missing word), insertions (extra word). Before counting, both texts "
            "pass through a <b>normalizer</b> — a cleanup that removes punctuation, expands "
            "contractions, standardizes spellings — so the model isn't punished for style. "
            "The question asks: does that cleanup treat <i>out cry</i> and <i>outcry</i> as "
            "the same word? Measured answer: <b>no scorer in the field does</b>. Writing "
            "<i>out cry</i> for <i>outcry</i> costs TWO errors (one substitution + one "
            "insertion) for zero difference in what was heard.", body))
A(Paragraph("How much it costs us, measured", h2))
A(T([["Fact (all triple-verified)", "Value"],
     ["Spacing-only error regions", "94 regions = 189 errors = 0.356 WER points (7.8% of all errors)"],
     ["Direction", "61 splits vs 33 joins — the model splits compounds ~2:1"],
     ["Real errors hiding inside the 189", "4–13 (a way/away, amass/a mass — different words, same letters)"],
     ["Split compounds that are multi-piece", "62.3% vs 7.5% baseline — 8x enrichment"]],
    widths=[76 * mm, 98 * mm]))
A(Paragraph("The discovery that reframes everything: the gold is inconsistent", h2))
A(Paragraph("We checked the references themselves. The SAME compound appears BOTH ways as "
            "“correct”: <i>any one</i> &times;4 and <i>anyone</i> &times;6; "
            "<i>to night</i> &times;5 and <i>tonight</i> &times;2; <i>some time</i> &times;7 "
            "and <i>sometime</i> &times;2. These are 19th-century books; spelling conventions "
            "moved. On these words the model literally cannot always be right — whichever "
            "convention it picks is “wrong” somewhere. Spacing is partly a property "
            "of the exam, not the student.", body))
A(Paragraph("Why the model splits, mechanically", h2))
A(Paragraph("The model writes in word-pieces. Common words are one piece; rare words are "
            "several. Of the compounds it split, 62% are multi-piece (baseline: 8%). So "
            "<i>gamewell &rarr; game well</i> is the SAME failure as <i>congratulations "
            "&rarr; congrulations</i> — a rare word it cannot spell — except the fallback "
            "lands on two real words and stays readable. Same disease, more legible symptom. "
            "Consequence: fixing the scorer forgives the charge but cannot fix the cause; "
            "only vocabulary training touches that.", body))
A(Paragraph("Lessons of chapter 2: (1) audit what your scorer does NOT normalize, especially "
            "conventions your references apply inconsistently. (2) Alignment-region analysis "
            "turns one number into a mechanism. (3) A forgiving metric is honest as error "
            "analysis and dishonest as a headline — every published number uses the strict "
            "convention, so the strict number is the only comparable one.", lesson))
A(PageBreak())

# ================================================================ ch 3
A(Paragraph("Chapter 3 · The o' that became a zero", h1))
A(Paragraph("“train test for old english of = o”", qbox))
A(Paragraph("Start at the beginning: two innocent rules that compose badly", h2))
A(Paragraph("The normalizer has a punctuation rule — replace punctuation with a SPACE — and "
            "a number rule: the spoken words {o, oh, zero} mean the digit 0 (think phone "
            "numbers: “four oh seven”). Each is sensible alone. Together, on "
            "19th-century text:", body))
A(Paragraph("o'clock  &rarr;  o clock  &rarr;  0 clock<br/>"
            "ten o'clock  &rarr;  100 clock&nbsp;&nbsp;&nbsp;(the digit merges with the number!)<br/>"
            "o'brien  &rarr;  0 brien&nbsp;&nbsp;&nbsp;(every Irish surname)<br/>"
            "master's  &rarr;  master is&nbsp;&nbsp;&nbsp;(a third rule expands 's blindly)<br/>"
            "million'd  &rarr;  1000000 would", mono))
A(Paragraph("The subtle part: why most of this costs nothing", h2))
A(Paragraph("The normalizer corrupts <b>both sides identically</b> — reference AND the "
            "model's output. If the model writes o'clock and the reference says o'clock, both "
            "become “0 clock” and still match. Symmetric corruption cancels. We "
            "measured it: protecting the o' words changes WER by 0.002 points — nothing. So "
            "where does it hurt? <b>Exactly where the model is RIGHT and the scorer is "
            "wrong.</b> The references write dialect speech as bare o — “cup o "
            "coffee” — with no apostrophe at all. The scorer digitizes the reference to "
            "“cup 0 coffee”; the model correctly hears “cup of coffee”; "
            "a correct transcription is billed as an error. Five times in the test set — "
            "errors the model can never fix, because they are not its errors.", body))
A(Paragraph("The arbitration story (a claim of ours died here)", h2))
A(Paragraph("We originally billed 25 errors to this corruption. The independent recount split "
            "them: only <b>8 are scorer-caused</b> (5 = the unfair 0&rarr;of). The other 17 "
            "were the MODEL's spacing mistakes (ojo &rarr; “o jo”) that digitization "
            "merely made look weirder. Conflating “scorer touched it” with "
            "“scorer caused it” inflated the count 3&times;. Corrected in the "
            "published doc.", body))
A(Paragraph("The repair, and the honesty line inside it", h2))
A(Paragraph("We wrote a repaired normalizer: delete intra-word apostrophes (o'clock &rarr; "
            "oclock, on both sides, symmetric) and write possessives as plain s (master's "
            "&rarr; masters) instead of hallucinating “is” — which also removes 202 "
            "phantom “is” tokens the expansion had injected into the reference count. "
            "Result, verified twice: <b>4.579 &rarr; 4.473</b> (and 4.956 &rarr; 4.837 at the "
            "fast setting — consistent across widths, the signature of a scoring artifact). "
            "The line we refused to cross: it's &rarr; its. Collapsing that would have "
            "absolved ~7 REAL homophone errors. A scoring fix that forgives your model is "
            "not a fix. Upstream: the possessive bug is acknowledged by the maintainers "
            "(whisper discussion #494), unfixed; the o'&rarr;0 corruption appears publicly "
            "unreported — we found it.", body))
A(Paragraph("Lessons of chapter 3: (1) scorer bugs are sneaky because symmetric corruption "
            "is invisible — it surfaces only where the model beats the scorer. (2) Bugs "
            "shift the denominator too (202 phantom words), not just the numerator. "
            "(3) “the scorer touched this error” and “the scorer caused this "
            "error” are different claims — attribute before you count.", lesson))
A(PageBreak())

# ================================================================ ch 4
A(Paragraph("Chapter 4 · The proofreader who fixes 7% of pages", h1))
A(Paragraph("“analyse intermediate steps for diffusion — does it change answer?”", qbox))
A(Paragraph("Start at the beginning: how a diffusion decoder writes", h2))
A(Paragraph("A normal ASR model writes left to right, one word, done. Ours drafts in "
            "<b>blocks</b>: take 4 empty positions, propose all 4 tokens at once, and "
            "<b>lock in</b> any proposal the model is &ge;99% sure of. Then look again — "
            "this time SEEING the locked tokens — and refine the rest. Up to 4 passes. "
            "Anything still unlocked at the end is <b>force-filled</b> with the best guess "
            "available. (Block facts, verified against the SDAR authors' docs: the b32 base "
            "was diffusion-pretrained at block 4 and SFT'd at 32; our training runs at "
            "the checkpoint's native 32, and width 4 is a decode-time choice from a "
            "pre-registered sweep — matching the authors' own default inference recipe "
            "and their finding that this model size degrades at inference blocks above "
            "4.)", body))
A(Paragraph("The question: do passes 2–4 actually do anything, or are they wasted compute?", body))
A(Paragraph("What instrumentation said — and the trap it set", h2))
A(Paragraph("We instrumented 729 blocks: <b>84% of tokens lock on pass 1</b>; only "
            "<b>7.5% of blocks</b> end up different from the pass-1 proposal. The seductive "
            "conclusion writes itself: the passes are decoration — cut to 1 pass, go 4&times; "
            "faster. We believed it for about an hour. Then we ran the experiment instead of "
            "the inference:", body))
A(T([["Passes", "WER", "substitutions", "deletions", "insertions"],
     ["N=1", "5.205%", "2213", "273", "274"],
     ["N=2", "4.709%", "1999", "243", "255"],
     ["N=4 (shipped)", "4.579%", "1936", "241", "251"],
     ["N&gt;4 at width 4", "impossible — proven from code; outputs byte-identical (s8=s24, s16=s24)", "", "", ""]],
    widths=[30 * mm, 24 * mm, 32 * mm, 26 * mm, 26 * mm]))
A(Paragraph("Cutting to one pass costs <b>0.63 WER points</b>, and ~89% of the damage is "
            "substitutions — wrong words, not missing words. Why? Because with one pass, "
            "every token that didn't clear 99% confidence is force-filled BLIND — no second "
            "look, no committed neighbors to condition on. Most of those are guessed right "
            "anyway — which is why the cost is 0.63 points and not several — but the hard "
            "minority a second look would have fixed carries the entire cost. The analogy "
            "that survived every review: a proofreader who only corrects 7% of pages — fire "
            "them, and quality craters anyway, because the 7% were exactly the hard pages.", body))
A(Paragraph("The category error, named", h2))
A(Paragraph("“84% commit on pass 1” describes behavior UNDER the 4-pass policy. It "
            "is not a statement about what happens when the policy is amputated. "
            "Instrumentation describes the world with the option; only removing the option "
            "prices it. And the speed never existed either: the loop already exits early when "
            "a block fills, so 1 pass saved only ~18–20% wall-clock, not 75%. Verified from "
            "the run logs. Cheap insurance, expensive to cancel.", body))
A(Paragraph("Postscript with its own correction: a guard against suspicious end-markers in "
            "force-fill (our attempted fix for the fast mode's truncation bug) measured "
            "“slightly worse” — and verification then found THAT comparison was "
            "itself confounded (baseline decoded at threshold 0.995, guard run at 0.99; the "
            "checkpoint-difference worry was dismissed by comparing all 392 tensors — "
            "bit-identical). Direction stands, magnitude reopened. Even corrections need "
            "correcting.", note))
A(Paragraph("Lessons of chapter 4: (1) refinement is an option, not a schedule; options are "
            "priced by removal, never by observing how often they're exercised. "
            "(2) Before believing any A/B, list every variable that differs — decode headers "
            "are the ground truth of what actually ran. (3) “Rarely used” and "
            "“removable” are different properties.", lesson))
A(PageBreak())

# ================================================================ ch 5
A(Paragraph("Chapter 5 · Hunting a ghost: the stream/block mismatch", h1))
A(Paragraph("“audio stream to diffusion block mismatch — over run or under run?”", qbox))
A(Paragraph("Start at the beginning: what would a mismatch even be?", h2))
A(Paragraph("Audio arrives as a stream of frames; text leaves in blocks. The fear: the two "
            "get out of sync. <b>Under-run</b> — too little text budget for the speech, words "
            "silently dropped at the end. <b>Over-run</b> — too much, junk padding invented. "
            "It is a seductive hypothesis because it vaguely predicts everything ("
            "“words go missing”). The discipline: force it to make four SPECIFIC "
            "predictions, then test each on raw data.", body))
A(T([["Probe", "If mismatch were real…", "Measured (all recomputed 3x)", "Verdict"],
     ["1. Budget audit", "outputs truncated at the cap", "cap exists (160 tokens) but max need is 115 — never within 45", "cannot bite here"],
     ["2. Stream integrity", "frames decouple from content", "corr(frames, words) = 0.953", "stream is sound"],
     ["3. Direction", "FAST speech starves for slots", "WER 3.7% fastest → 6.7% slowest", "sign is BACKWARDS"],
     ["4. Position", "deletions pile up at utterance ends", "flat: 3.9–6.0 per 1000 in every fifth", "no fingerprint"]],
    widths=[30 * mm, 46 * mm, 62 * mm, 36 * mm]))
A(Paragraph("The retraction inside this chapter (our worst mistake, taught)", h2))
A(Paragraph("Our FIRST answer claimed the mismatch was real: “fast speech causes "
            "deletions.” The analysis divided audio frames by <b>token count</b>. But "
            "token count is tokenizer output: a sentence full of rare multi-piece words has "
            "MORE tokens, so it looks “fast” without being spoken any faster. The "
            "denominator smuggled in word-rarity. Re-divided by <b>word count</b> — actual "
            "speech rate — the effect reverses (slow speech is worse, mostly because slow "
            "literary passages carry rare words). A wrong denominator manufactured a clean, "
            "plausible, completely false effect. Formally retracted.", body))
A(Paragraph("How falsification found the real bug anyway", h2))
A(Paragraph("The same positional probe, run at the fast width-32 setting, DOES light up: "
            "deletions per 1000 by fifths = 4.1 / 4.5 / 4.6 / 8.2 / <b>19.8</b> — a massive "
            "end-of-utterance pile-up, the textbook under-run fingerprint. But the other "
            "probes immediately acquit the plumbing: the truncated outputs stop at 26–63 "
            "tokens (nowhere near the 160 budget), on audio that the width-4 decode "
            "transcribes COMPLETELY. Thirteen long clips, stopping mid-sentence at thirteen "
            "different lengths, carry ~90% of the excess. The culprit is a premature "
            "end-of-sentence token inside the wide block — a decoding bug, still unsolved "
            "(one fix attempt failed, see ch. 4) — not a synchronization failure. Killing "
            "the sexy hypothesis is what localized the boring one.", body))
A(Paragraph("One latent hazard, banked for free: the 160-token cap truncates SILENTLY — a "
            "budget cut is indistinguishable from a clean stop. Harmless on this test set "
            "(max need 115), a real landmine for long-form audio someday. Found by reading "
            "the loop, not by any failure.", note))
A(Paragraph("Lessons of chapter 5: (1) make vague hypotheses pay rent in specific "
            "predictions. (2) A backwards sign is stronger evidence than a null. (3) Check "
            "your denominators — per-token and per-word are different physics. (4) The "
            "fingerprint locates a bug; the cross-checks name it.", lesson))
A(PageBreak())

# ================================================================ epilogue
A(Paragraph("Epilogue · What died, what survived, and the ladder", h1))
A(Paragraph("Claims of ours that died under verification — kept on purpose", h2))
A(T([["We claimed", "What killed it", "The corrected truth"],
     ["fast speech causes deletions", "denominator confound", "no rate effect; rarity is the gradient"],
     ["force-fill never fires", "structurally unmeasurable", "uninformative — retracted"],
     ["omission beats learned slot (CI)", "unmatched polish on the control", "statistical tie when fair"],
     ["zeros fails via 0/0", "eps is inside the derivative", "×1000-per-norm amplification → overflow → NaN"],
     ["25 scorer-caused o→0 errors", "17 were model errors, digitized", "8 scorer-caused; 5 forever unfixable"],
     ["EOS guard made w32 worse by 0.04", "threshold confound (0.995 vs 0.99)", "direction stands; magnitude reopened"]],
    widths=[54 * mm, 56 * mm, 64 * mm]))
A(Paragraph("The ladder of numbers (each rung triple-verified)", h2))
A(T([["Score", "What it means"],
     ["4.579%", "the headline — standard scoring, comparable to every published result"],
     ["4.473%", "scorer BUGS repaired (apostrophe digitization + possessive) — symmetric, honest"],
     ["4.222%", "+ compound spacing forgiven — legitimate secondary metric (the gold itself is inconsistent)"],
     ["4.100%", "+ every orthographic convention forgiven — a diagnostic bound, never a headline"]],
    widths=[24 * mm, 150 * mm]))
A(Paragraph("The one meta-lesson", h2))
A(Paragraph("Every chapter has the same skeleton: a first answer that was reproducible, "
            "plausible, and wrong in a way only an independent recomputation could catch — "
            "a confounded denominator, an unmatched control, a conflated attribution, an "
            "imprecise mechanism. Nothing was rescued by being smarter; everything was "
            "rescued by protocol: recompute from raw artifacts, let an adversary attack it, "
            "arbitrate disagreements with a fourth computation, and print the corrections "
            "next to the claims. If you learn one habit from this document, learn the "
            "skeleton — the topic, the question, the experiment, the funeral, the lesson.", body))

doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=M, rightMargin=M,
                      topMargin=16 * mm, bottomMargin=20 * mm,
                      title="The Five Investigations, Taught")
doc.addPageTemplates([PageTemplate(
    frames=[Frame(M, 20 * mm, W - 2 * M, H - 36 * mm, id="f")], onPage=page)])
doc.build(S)
print(f"wrote {OUT}")
