#!/usr/bin/env python3
"""DFLASH2_CAMPAIGN_MASTERCLASS.pdf — everything from the DFlash2 link onward, taught.

Masterclass pattern: every chapter opens with the list of topics it will teach; each
topic is taught as its own mini-lesson (what the thing IS before what we did with it);
the chapter closes with "putting it together". Beginner-first, worked examples, real
numbers only. Personal-use document — *.pdf is gitignored, never committed.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak)

OUT = "/Users/prita/diffusion-asr/DFLASH2_CAMPAIGN_MASTERCLASS.pdf"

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
askbox = ParagraphStyle("askbox", fontName="Helvetica-Oblique", fontSize=9.6,
                        leading=13.6, textColor=colors.HexColor("#7c2d12"),
                        backColor=colors.HexColor("#fff7ed"), borderPadding=7,
                        spaceBefore=2, spaceAfter=8)
checkq = ParagraphStyle("checkq", fontName="Helvetica-Bold", fontSize=9.3,
                        leading=13.2, textColor=INK, spaceBefore=4, spaceAfter=1)
checka = ParagraphStyle("checka", fontName="Helvetica", fontSize=9.1,
                        leading=12.8, textColor=FAINT, spaceAfter=4,
                        leftIndent=6 * mm)
topics = ParagraphStyle("topics", fontName="Helvetica", fontSize=9.4, leading=13.4,
                        textColor=INK, backColor=colors.HexColor("#f0fdf4"),
                        borderPadding=7, spaceBefore=2, spaceAfter=8)


def CHECK(qas):
    out = [Paragraph("Check your understanding", h2)]
    for q, a in qas:
        out.append(Paragraph("Q: " + q, checkq))
        out.append(Paragraph("A: " + a, checka))
    return out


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
    canvas.drawString(M, 10 * mm, "The DFlash2 Campaign, Taught — diffusion-ASR")
    canvas.drawRightString(W - M, 10 * mm, f"p. {doc.page}")
    canvas.restoreState()


S = []
A = S.append

# ================================================================ title
A(Paragraph("The DFlash2 Campaign, Taught", h1))
A(Paragraph("One blog link — inco.ai/blog/dflash2 — set off everything in this document: a "
            "measurement of how much better our transcriptions could be if we only chose "
            "differently among the decoder's own guesses, a series of experiments on machines "
            "that try to make that choice, and a three-arm campaign now running that adapts "
            "the paper's ideas to our system. This document teaches all of it from zero: the "
            "paper first, then our decoder, then each experiment with its real numbers.", body))
A(Paragraph("Our system, in one breath", h2))
A(Paragraph("You speak; a frozen <b>audio encoder</b> turns sound into vectors; a small "
            "trained <b>adapter</b> (~5M parameters) translates those into the vocabulary "
            "space of a frozen 1.7B-parameter <b>diffusion text decoder</b>; small trainable "
            "<b>LoRA</b> layers inside the decoder specialize it for transcription. Trained "
            "on 100 hours of audiobooks. Current champion: <b>4.531 words wrong per 100</b> "
            "on the standard test set (WER, lower is better) — 4.466 on the development set "
            "used throughout this document.", body))
A(Paragraph("How to read this document", h2))
A(Paragraph("Every chapter starts with a short <i>Ask yourself first</i> question — "
            "try to answer it before reading on. A wrong guess is good: the chapter "
            "then fixes an idea you actually held, which sticks far better than "
            "reading passively. Each chapter ends with a few <i>Check your "
            "understanding</i> questions, with answers right under them. If you "
            "miss one, just re-read that topic — that is the loop: guess, read, "
            "check.", body))
A(Paragraph("The chapters", h2))
A(T([["Ch.", "What it teaches", "The headline number"],
     ["0", "The main ideas, taught first — the vocabulary the whole document runs on", "five ideas, one story"],
     ["1", "The DFlash2 paper: draft-and-verify for diffusion models", "22.58× speedup (their claim, their setting)"],
     ["2", "Our decoder: blocks, passes, confidence commits", "4 passes, threshold 0.99"],
     ["3", "The ceiling: how good could selection ever be?", "2.451% — two full points below shipped"],
     ["4", "The hunt for a selector: four machines that failed, one signal that lives", "error-detection AUC 0.86"],
     ["5", "The three arms: speed, accuracy, within-block structure", "pass-gap 3.7% (b4) / 7.0% (w32)"],
     ["6", "The shared dataset: one instrumented decode, three consumers", "59,402 dev + ~625k train positions"],
     ["7", "Pre-registration: freezing the rules before the results", "kill on one run; adopt only on two"]],
    widths=[10 * mm, 96 * mm, 68 * mm]))
A(PageBreak())

# ================================================================ ch 0
A(Paragraph("Chapter 0 · The main ideas, taught first", h1))
A(Paragraph("Before any experiment, the five ideas everything else is built from. Each is "
            "taught on its own; the closing section shows how they chain into the thought "
            "process that drove the whole campaign. Topics: (1) WER — how transcription "
            "quality is scored · (2) candidates — the decoder guesses more than it says · "
            "(3) selection — a second chance without a second model · (4) ceiling and "
            "floor — measure the room before building the machine · (5) speed and accuracy "
            "are two different uses of the same candidates.", topics))
A(Paragraph("Ask yourself first: if a recognizer writes 'a filling of dread' instead of 'a feeling of dread', where did the RIGHT word go? Never considered — or considered and rejected? Keep your guess in mind.", askbox))

A(Paragraph("Idea 1 — WER: how transcription quality is scored", h2))
A(Paragraph("Line up the system's transcript against the true one, word by word, and count "
            "three kinds of mistakes: a <b>substitution</b> (wrong word in the slot), a "
            "<b>deletion</b> (true word missing), an <b>insertion</b> (extra word added). "
            "WER = (S + D + I) / number of true words, as a percentage. Our champion's "
            "4.466% on the development set means about 4½ mistakes per 100 spoken words. "
            "Every experiment in this document is ultimately judged in this one currency.", body))

A(Paragraph("Idea 2 — candidates: the decoder guesses more than it says", h2))
A(Paragraph("At every position, the decoder does not compute one token — it computes a "
            "probability for EVERY token in its vocabulary, then keeps the single best and "
            "discards the rest. The runners-up (we record the top 8) are computed anyway, "
            "on every clip, every day, and thrown away. The entire campaign begins with "
            "one suspicion: <i>the discarded runners-up contain correct answers</i>.", body))

A(Paragraph("Idea 3 — selection: a second chance without a second model", h2))
A(Paragraph("If the right token is sometimes sitting at rank 2 or 3, then better "
            "transcripts do not require a bigger model, more training, or more audio — "
            "only a better CHOICE among guesses already made. That is selection. It is "
            "attractive for exactly one reason: the expensive work (hearing the audio, "
            "computing the probabilities) is already paid for; a selector only has to "
            "point.", body))

A(Paragraph("Idea 4 — ceiling and floor: measure the room before building the machine", h2))
A(Paragraph("Two measurements come BEFORE building any selector. The <b>ceiling</b>: with "
            "perfect hindsight (peeking at the truth), how much could ideal selection "
            "gain? If the ceiling is low, stop — nothing to win. The <b>floor</b>: does "
            "the information needed to select even exist in the signals a real selector "
            "would read? If not, stop — the ceiling is unreachable no matter how clever "
            "the machine. Only if the ceiling is high AND some signal is live is building "
            "justified. This ordering — room first, machine second — is the discipline "
            "the whole document follows.", body))

A(Paragraph("Idea 5 — speed and accuracy: two uses of the same candidates", h2))
A(Paragraph("The same candidate menus serve two different masters. <b>Accuracy</b>: pick "
            "a BETTER token than the decoder's final choice — you must beat the decoder. "
            "<b>Speed</b>: predict the decoder's final choice EARLY, from its first pass — "
            "you must merely equal the decoder, sooner. The second is much easier: the "
            "answer provably exists in the state you are reading, because the decoder "
            "itself computes it from that state. Keeping these two targets separate is "
            "what Chapter 5's arms are built on.", body))

A(Paragraph("Putting it together — the thought process of the whole campaign", h2))
A(Paragraph("Chain the five ideas and the campaign's story tells itself. The paper "
            "(Chapter 1) showed a system built on candidate menus and selection — which "
            "raised the question of whether OUR discarded candidates hold value. Before "
            "building anything we measured the room: the ceiling said two full WER points "
            "sit in the menus (Chapter 3); the floor said output statistics alone cannot "
            "find them, but hidden states carry a live signal (Chapter 4). Only then were "
            "machines designed — one per target: speed by imitation, accuracy as guarded "
            "exploration, plus the paper's structural training trick (Chapter 5). One "
            "dataset feeds all three (Chapter 6), and the rules that will judge them were "
            "frozen before the data existed (Chapter 7). Nothing in that chain was done "
            "in a random order; each step's question was created by the previous step's "
            "answer.", lesson))
S.extend(CHECK([('What three kinds of word mistakes does WER count?', 'Wrong word in a slot (substitution), true word missing (deletion), extra word added (insertion).'), ('Why is selection attractive compared with a bigger model?', 'The expensive work is already paid for — the candidates exist; a selector only has to point.'), ('Why measure the ceiling BEFORE building anything?', 'If even a perfect chooser would gain little, there is nothing worth building toward.')]))
A(PageBreak())

# ================================================================ ch 1
A(Paragraph("Chapter 1 · The paper: DFlash2, draft-and-verify for diffusion models", h1))
A(Paragraph("Where we stood: a working recognizer at 4.531%, improving slowly, decode cost "
            "growing with every quality trick. Then one link arrived — a paper claiming huge "
            "diffusion-decode speedups from three small parts. First step, before touching "
            "our system at all: understand the paper properly.", qbox))
A(Paragraph("Ask yourself first: how could a tiny cheap model help a huge slow model go faster WITHOUT making its answers worse? Try to invent a scheme before reading theirs.", askbox))
A(Paragraph("Topics in this chapter: (1) why diffusion language models are slow · "
            "(2) draft-and-verify — the general trick · (3) the local convolution — the "
            "drafter · (4) top-k candidates — the menu · (5) the pairwise path selector — "
            "the chooser · (6) the position-weighted training loss.", topics))

A(Paragraph("Topic 1 — why diffusion language models are slow", h2))
A(Paragraph("A normal (autoregressive) language model writes one token per forward pass, "
            "left to right. A <b>diffusion</b> language model instead starts a whole span as "
            "[MASK][MASK][MASK][MASK] and fills it in over several passes, each pass looking "
            "at everything filled so far. The promise is parallelism — many tokens per pass. "
            "The tax is that each pass is a full run of a large network, and quality usually "
            "needs several passes. Four passes over a 4-token block means the big model runs "
            "four times to produce four tokens: the parallelism promise is not yet cashed.", body))

A(Paragraph("Topic 2 — draft-and-verify, the general trick", h2))
A(Paragraph("An old idea from autoregressive speedups (\"speculative decoding\"): let a "
            "<b>tiny cheap model draft</b> many tokens, then let the <b>big model check</b> "
            "them all in ONE pass. Wherever the big model agrees, the draft is kept for free; "
            "wherever it disagrees, the big model's answer wins and drafting resumes from "
            "there. The big model's quality is preserved exactly — the draft only saves "
            "passes, never changes the final answer distribution. DFlash2 asks: can the same "
            "trick work when the big model is a diffusion model?", body))

A(Paragraph("Topic 3 — the local convolution: the drafter", h2))
A(Paragraph("Their drafter is almost embarrassingly small: a <b>two-tap dynamic depthwise "
            "convolution</b>. Unpack that phrase word by word:", body))
A(T([["Word", "What it means here"],
     ["convolution", "each position's output mixes that position with its neighbor — a sliding window"],
     ["two-tap", "the window covers just 2 positions: this one and the previous one"],
     ["depthwise", "each feature dimension is mixed independently — no big matrix multiply"],
     ["dynamic", "the 2 mixing weights are not fixed; a tiny layer predicts them from the input itself"]],
    widths=[28 * mm, 146 * mm]))
A(Paragraph("The point: most of what the next token should be is predictable from very local "
            "context, most of the time. \"New ___\" is probably \"York\"; \"once upon a ___\" "
            "is probably \"time\". A two-tap conv can catch these; only the hard tokens need "
            "the full model.", body))

A(Paragraph("Topic 4 — top-k candidates: the menu", h2))
A(Paragraph("At each masked position, the drafter does not output one token; it outputs the "
            "<b>k most likely tokens</b> (they use k=16). Think of each position as a column "
            "holding 16 numbered candidates. The final draft must pick one candidate per "
            "column — one path through the columns. With 4 positions and 16 candidates each, "
            "there are 16&#8308; = 65,536 possible paths. Scoring all of them is too slow. "
            "This is exactly the structure a later chapter calls a <b>sausage lattice</b>.", body))

A(Paragraph("Topic 5 — the pairwise path selector: the chooser", h2))
A(Paragraph("Their chooser works one step at a time, like crossing a stream on "
            "stepping stones. Standing on one stone (a chosen candidate), it looks "
            "at the 16 stones ahead (the next position's candidates) and asks two "
            "simple questions about each: \"is this a good stone on its own?\" and "
            "\"does it fit well after the stone I am standing on?\" It adds the two "
            "answers into one score, steps onto the best stone, and repeats. That "
            "is the whole selector; a small learned scorer answers the two "
            "questions. Stepping stone by stone means checking 16 options per step "
            "instead of all 65,536 whole paths — thousands of times cheaper. It is "
            "not guaranteed to find the very best path, but with good scoring it "
            "comes close, and speed is the whole point.", body))

A(Paragraph("Topic 6 — the position-weighted loss", h2))
A(Paragraph("When they train the drafter to imitate the big model, they weight the training "
            "loss by position: <b>early positions in the block count more</b>, with weights "
            "decaying exponentially along the block (w = e^(&minus;(k&minus;1)/&gamma;)). "
            "The reason: an error at position 1 poisons every later prediction that "
            "conditions on it, while an error at the last position poisons nothing. Teach "
            "the drafter hardest where mistakes are most contagious. This one idea — cheap, "
            "no new modules — becomes our Arm 3a in Chapter 5.", body))

A(Paragraph("Putting it together", h2))
A(Paragraph("DFlash2 = a two-tap conv drafts a menu of 16 candidates per position; a "
            "pairwise selector walks the menu greedily to form a draft; the big diffusion "
            "model verifies the whole draft in one pass; accepted spans are free. They "
            "report large speedups (headline 22.58×) at matched quality in their setting. "
            "The question that launched our campaign: which of these parts helps a "
            "<b>speech recognizer</b> built on a diffusion decoder — and which parts do our "
            "own measurements say cannot work here?", lesson))
S.extend(CHECK([('How does draft-and-verify speed up without changing answers?', 'The big model checks the whole cheap draft in one pass and overrules any disagreement — its quality always wins.'), ('Why a 16-candidate menu instead of one guess per position?', 'A menu almost always contains the right piece, and choosing from a menu is cheap.'), ('Why weight training mistakes more at EARLY positions?', 'An early mistake poisons everything built on it; a last-position mistake poisons nothing.')]))
A(PageBreak())

# ================================================================ ch 2
A(Paragraph("Chapter 2 · Our decoder: blocks, passes, and confidence commits", h1))
A(Paragraph("Where we stood: the paper was understood. Next question — which of its parts "
            "even have a place in OUR decoder? That needs our decoder on the table first, "
            "taught to the same depth as theirs.", qbox))
A(Paragraph("Ask yourself first: filling a crossword four squares at a time — when would you write in pen versus pencil? Our decoder faces exactly that choice, with a number attached.", askbox))
A(Paragraph("Topics: (1) block decoding · (2) the confidence-commit rule · (3) the four "
            "branches a token can take · (4) how a transcript ends (EOS) · (5) pass-1 versus "
            "the final answer — the gap DFlash2-style ideas would close.", topics))

A(Paragraph("Topic 1 — block decoding", h2))
A(Paragraph("Our decoder writes the transcript <b>4 tokens at a time</b>. It appends a block "
            "of 4 [MASK] slots after everything written so far, then refines that block over "
            "up to <b>4 passes</b>. Each pass runs the full network and produces, for every "
            "still-masked slot, a probability for every vocabulary token.", body))

A(Paragraph("Topic 2 — the confidence-commit rule", h2))
A(Paragraph("After a pass, each masked slot has a favorite token and a confidence (the "
            "probability of that favorite). The rule: <b>commit every slot whose confidence "
            "exceeds 0.99</b>. Committed slots are frozen — later passes see them as real "
            "text and refine only the remaining masks. High bar on purpose: commit only what "
            "is nearly certain, let everything else see one more pass of context first.", body))

A(Paragraph("Topic 3 — the four branches", h2))
A(T([["Branch", "When it fires", "Share of dev tokens"],
     ["commit", "confidence &gt; 0.99 — the normal case", "89.2%"],
     ["fallback", "no slot cleared 0.99; the single most confident slot commits anyway", "10.8%"],
     ["stallbreak", "even fallback was blocked (EOS gate); force one commit to avoid a loop", "&lt;0.1%"],
     ["force", "passes exhausted with masks left; one extra pass fills them by best guess", "&lt;0.1%"]],
    widths=[26 * mm, 106 * mm, 42 * mm]))
A(Paragraph("Remember \"fallback\" — it is 11% of tokens but, as Chapter 6 measures, it "
            "carries most of the uncertainty in the whole system.", note))

A(Paragraph("Topic 4 — how a transcript ends", h2))
A(Paragraph("The decoder stops when it commits a special end-of-sequence token (EOS) — the "
            "model's way of saying \"the transcript is finished\". Because stopping too early "
            "deletes real words, EOS has its own gate: it may only commit when its "
            "confidence exceeds 0.90. Everything after the EOS position in that block is "
            "discarded.", body))

A(Paragraph("Topic 5 — pass-1 versus the final answer", h2))
A(Paragraph("Here is the bridge to DFlash2. After pass 1, every slot already has a favorite "
            "token. If the decoder ALWAYS kept those favorites — a 1-pass decode — how often "
            "would it differ from the full 4-pass answer? Measured on the champion, dev set, "
            "block of 4: <b>3.70% of positions change</b> between pass-1 favorite and final "
            "token. So 96.3% of the time, passes 2–4 buy nothing at that position; 3.7% of "
            "the time they fix something. A cheap machine that could tell WHICH 3.7% would "
            "let us skip most passes at no quality cost — that is Arm 1.", body))

A(Paragraph("Putting it together", h2))
A(Paragraph("Our decoder is already half of DFlash2: it produces per-position candidate "
            "menus (its own top-8), it refines in passes, and it has a measurable gap "
            "between its first guess and its final answer. What it lacks is a drafter and a "
            "selector. The campaign asks whether adding them helps — and first, Chapter 3 "
            "asks the harder question: what is the most ANY selector could ever recover?", lesson))
S.extend(CHECK([('What does the 0.99 rule decide?', "Pen or pencil: commit the slot's favorite now, or leave it for another pass."), ('Why does EOS get its own stricter gate?', 'Stopping early deletes every word after the stop — the most expensive cheap mistake available.'), ('What is the pass-1-versus-final gap?', 'The 3.7% of positions where extra passes change the answer — exactly what any speed-up must predict.')]))
A(PageBreak())

# ================================================================ ch 3
A(Paragraph("Chapter 3 · The ceiling: how good could selection ever be?", h1))
A(Paragraph("Where we stood: our decoder already produces candidate menus (Chapter 2), and "
            "the paper's selector chooses from menus (Chapter 1). Before building any "
            "selector: is there anything IN our menus worth choosing? Measure the room "
            "first — Idea 4 of Chapter 0.", qbox))
A(Paragraph("Ask yourself first: before paying for a machine that picks better answers — what one measurement tells you whether better answers even EXIST to be picked?", askbox))
A(Paragraph("Topics: (1) what an oracle is · (2) the sausage lattice · (3) the worked "
            "example — filling vs feeling · (4) the answer: 2.451% · (5) reading the "
            "caveats honestly.", topics))

A(Paragraph("Topic 1 — what an oracle is", h2))
A(Paragraph("An <b>oracle</b> is an imaginary selector that always chooses right, because we "
            "let it peek at the reference transcript. It is not a system we could ship — it "
            "is a measurement of a CEILING. If even the oracle gains little, no real "
            "selector is worth building; if the oracle gains a lot, the candidates contain "
            "real recoverable errors and a selector is worth hunting for.", body))

A(Paragraph("Topic 2 — the sausage lattice", h2))
A(Paragraph("During one instrumented decode of all 2,703 dev clips, we saved every "
            "position's <b>top-8 candidate tokens</b> with their probabilities. Picture the "
            "result per clip as columns of 8 stacked candidates, one column per position — "
            "shaped like links in a sausage. A transcript is one path: one pick per column. "
            "The oracle question: over all paths, which one has the fewest word errors "
            "against the reference?", body))

A(Paragraph("Topic 3 — the worked example", h2))
A(Paragraph("Reference says: \"a feeling of dread\". The decoder emitted \"a filling of "
            "dread\" — one word error. Look inside the column where \"filling\" was chosen:", body))
A(T([["Rank", "Candidate", "Probability", "Word if chosen"],
     ["1", "fill", "0.62", "filling  (wrong)"],
     ["2", "feel", "0.31", "feeling  (right)"],
     ["3", "fell", "0.04", "felling  (wrong)"],
     ["4–8", "...", "&lt; 0.02", "..."]],
    widths=[16 * mm, 34 * mm, 30 * mm, 60 * mm]))
A(Paragraph("The correct word was sitting at rank 2 the whole time, one pick away. The "
            "oracle takes it; the shipped decoder, trusting rank 1, did not. The ceiling "
            "measurement counts how many errors across the whole set are recoverable this "
            "way — the right token present somewhere in the column's top-8.", body))

A(Paragraph("Topic 4 — the answer", h2))
A(T([["Selection rule", "dev WER"],
     ["decoder's own picks (shipped)", "4.466%"],
     ["best of ~22 sentence variants per clip (earlier, smaller measurement)", "3.201%"],
     ["best path through the full top-8 columns (this measurement)", "2.451%"]],
    widths=[110 * mm, 40 * mm]))
A(Paragraph("Two full points of WER — nearly half the remaining errors — sit INSIDE the "
            "decoder's own top-8 guesses. The information to be much better is already "
            "computed on every clip; it is thrown away at selection time. This single "
            "number is why the selector hunt (Chapter 4) and the campaign (Chapter 5) "
            "exist.", lesson))

A(Paragraph("Topic 5 — reading the caveats honestly", h2))
A(Paragraph("Three honesty notes, in plain words. First: the oracle cheats — it looks "
            "at the answer sheet. So 2.451% is the best score POSSIBLE, not a score "
            "we expect to reach. Second: many of its fixes change several "
            "neighboring pieces at once, like re-spelling a whole word letter by "
            "letter — a machine fixing one piece at a time cannot pull off those "
            "team moves, so a real machine's ceiling sits somewhere above 2.451%. "
            "Third: the oracle can only SWAP pieces — it can never add a missing "
            "word or remove an extra one, so those errors are not counted here at "
            "all. And even the cheating oracle still errs: 1,181 wrong words, 313 "
            "missing, 126 extra.", body))
S.extend(CHECK([('Why is 2.451% a ceiling, not a target?', 'It was measured by peeking at the answers — possible, not reachable by fair play.'), ('Where was the right word in filling/feeling?', "At rank 2 of the same position's list — one pick away the whole time."), ('Name an error the lattice oracle cannot even express.', 'Any fix needing a word added or removed — every path keeps the same number of pieces.')]))
A(PageBreak())

# ================================================================ ch 4
A(Paragraph("Chapter 4 · The hunt for a selector: four failures, one live signal", h1))
A(Paragraph("Where we stood: the ceiling said two WER points sit inside the menus. The next "
            "question wrote itself: can any machine that CANNOT peek at the truth find "
            "them? This chapter is that hunt — the four attempts, in the order tried, and "
            "why each result forced the next attempt.", qbox))
A(Paragraph("Ask yourself first: the right word sits at rank 2, one pick away. Why might four smart machines still fail to pick it? What information do they lack?", askbox))
A(Paragraph("Topics: (1) rescoring with a language model · (2) the &lambda; knob · "
            "(3) letting an LLM judge · (4) learning to rank, and the rank-2 wall · "
            "(5) the blunt rank-2 heuristic · (6) AUC in one minute · (7) the signal that "
            "survived: hidden states detect errors.", topics))

A(Paragraph("Topic 1 — rescoring with a language model", h2))
A(Paragraph("The classic recipe: generate several full-sentence candidates, then re-rank "
            "them by a combined score = <b>acoustic score</b> (how much OUR decoder, which "
            "heard the audio, likes the sentence) + &lambda; × <b>LM score</b> (how much a "
            "general text model, which knows English but never heard the audio, likes it). "
            "The hope: the text model vetoes non-words like \"filling of dread\" that the "
            "acoustic model liked.", body))

A(Paragraph("Topic 2 — the &lambda; knob", h2))
A(Paragraph("Think of &lambda; as a volume knob between two advisors. At zero you "
            "listen only to the EARS (our decoder, which heard the audio). Turned "
            "up, you listen more to the BOOKWORM (a text model that knows English "
            "but is deaf). The bookworm sounds helpful — until a rare but correct "
            "word appears, like an unusual name, which it confidently calls a "
            "mistake. We tried every knob position: none helped, and more bookworm "
            "always hurt. The reason is simple once seen: our mistakes are mostly "
            "real English words in the wrong place — \"filling\" instead of "
            "\"feeling\" — and the bookworm sees nothing wrong with \"filling\". "
            "The advisor we need would have to have ears.", body))

A(Paragraph("Topic 3 — letting an LLM judge", h2))
A(Paragraph("Next idea: show a strong general LLM the candidate sentences and ask it to "
            "pick the best. Result: &minus;0.02 WER against a ceiling of 1.26 available on "
            "that set — indistinguishable from doing nothing. Same reason as above, now "
            "with a smarter judge: both candidates are fluent English; only the audio "
            "knows which one was said, and the judge cannot hear.", body))

A(Paragraph("Topic 4 — learning to rank, and the rank-2 wall", h2))
A(Paragraph("Drop sentences; work per-column, like DFlash2's selector. Train a model on "
            "the columns where the emitted token was wrong: given the 8 candidates and "
            "their statistics, predict which candidate is correct. The measured wall: "
            "among wrong columns where the truth is in the top-8 at all, the truth sits at "
            "<b>rank 2 in the majority of cases</b>. A trivial rule — \"always answer "
            "rank 2\" — scores 0.648, and nothing trained on top of the decoder's output "
            "statistics beat it. The candidate order already contains everything those "
            "statistics know; there is nothing left in them to learn.", body))

A(Paragraph("Topic 5 — the blunt rank-2 heuristic", h2))
A(Paragraph("If truth is usually at rank 2, why not just swap rank 1 &rarr; rank 2 "
            "whenever confidence is low? Because the swap fires on far more healthy "
            "columns than sick ones. Measured at every threshold tried: WER got worse "
            "(4.473–4.810 against the shipped 4.466). A selector must know WHERE to act, "
            "not just what to do when it acts.", body))

A(Paragraph("Topic 6 — AUC in one minute", h2))
A(Paragraph("The next topic needs one piece of vocabulary. A detector outputs a score per "
            "item; <b>AUC</b> asks: pick a random truly-bad item and a random truly-good "
            "item — how often does the detector score the bad one higher? 0.5 = coin flip, "
            "1.0 = perfect. It measures pure telling-apart ability, with no threshold "
            "chosen yet.", body))

A(Paragraph("Topic 7 — the signal that survived", h2))
A(Paragraph("Everything above used the decoder's OUTPUT statistics (probabilities, ranks). "
            "One thing does better: the decoder's <b>hidden states</b> — the 2048-number "
            "internal vector at the position, read mid-network. Trained to detect \"this "
            "emitted token is part of a word error\":", body))
A(T([["Detector input", "AUC"],
     ["confidence alone (output statistic)", "0.76–0.80"],
     ["hidden state, mid-network layer", "0.85–0.87"]],
    widths=[110 * mm, 30 * mm]))
A(Paragraph("The network internally carries doubt that its own output probabilities do not "
            "express. Detection is not correction — knowing a position is suspicious does "
            "not say which candidate is right, and Topic 4's wall still stands. But it is "
            "exactly the signal a DFlash2-style selector feeds on, and it is why the "
            "campaign's heads (Chapter 5) take hidden states as input.", lesson))
S.extend(CHECK([('Why did the fluent LLM judge fail?', 'Both candidates were fluent English; only the audio tells them apart, and the judge cannot hear.'), ('What is the rank-2 wall?', "The truth usually sits at rank 2, and nothing learned from output statistics beat the trivial rule 'always say rank 2'."), ('What survived, and what can it NOT do?', 'Hidden states detect suspicious positions well — but detection is not knowing the fix.')]))
A(PageBreak())

# ================================================================ ch 5
A(Paragraph("Chapter 5 · The three arms", h1))
A(Paragraph("Where we stood: ceiling high (2.451%), output statistics dead as selectors, "
            "hidden states alive as an error detector. With the room measured on both "
            "sides, machines could finally be designed — one per surviving route, each "
            "adapted from a different part of the paper.", qbox))
A(Paragraph("Ask yourself first: one paper, three borrowable ideas, limited money. How do you decide which idea goes first, and what makes you stop trying one?", askbox))
A(Paragraph("Topics: (1) the map — what each arm adapts from the paper · (2) Arm 1, the "
            "speed selector · (3) imitation vs correction — why Arm 1 dodges the Chapter-4 "
            "wall · (4) Arm 2, the accuracy selector · (5) Arm 3, within-block structure · "
            "(6) the measurements that shaped the arms.", topics))

A(Paragraph("Topic 1 — the map", h2))
A(T([["Arm", "DFlash2 part adapted", "Goal", "Target"],
     ["1  speed", "draft-and-verify + selector", "same words, fewer passes", "recover &ge;30% of pass-gap flips"],
     ["2  accuracy", "path selector", "better words, same passes", "&ge;0.10 WER median gain or dead"],
     ["3a  structure", "position-weighted loss", "stronger pass-1 commits", "flatter commit decay vs control"],
     ["3b  structure", "two-tap dynamic conv", "local context for free", "beats param-matched control"]],
    widths=[24 * mm, 52 * mm, 46 * mm, 52 * mm]))

A(Paragraph("Topic 2 — Arm 1, the speed selector", h2))
A(Paragraph("From Chapter 2: only 3.70% of positions change after pass 1 (block of 4; at "
            "width 32 it is 7.0%). Arm 1 trains a small head that reads the pass-1 state "
            "and predicts <b>what the 4-pass decode will finally say</b> — choosing among "
            "the position's top-8 candidates. If it predicts well, most positions can "
            "commit after one pass, and only head-flagged positions need refinement: the "
            "paper's draft-and-verify, with pass 1 as the draft.", body))

A(Paragraph("Topic 3 — imitation vs correction", h2))
A(Paragraph("Why is this not killed by Chapter 4's wall? Because the target changed. The "
            "failed rankers tried to beat the decoder — predict the TRUTH better than it "
            "does. Arm 1's head only <b>imitates</b> the decoder — predict what the full "
            "computation will conclude, from an early snapshot of that same computation. "
            "The information provably exists (the decoder itself computes the answer from "
            "this state); the only question is whether a small head can extract it. "
            "Distillation results elsewhere (DiMS, SDTT) say heads learn exactly this kind "
            "of target well. Two supporting facts from our own data: 88.7% of all "
            "pass-1&rarr;final flips land inside the pass-1 top-8 (the head's menu almost "
            "always contains the answer), and flips concentrate where the decoder already "
            "signals doubt — 22% of fallback-branch columns flip versus 1.5% of "
            "confident commits.", body))

A(Paragraph("Topic 4 — Arm 2, the accuracy selector", h2))
A(Paragraph("The direct attempt: a head that reads pass-1 hidden states plus all 8 "
            "candidates and tries to pick a BETTER token than the decoder's final choice. "
            "Chapter 4 says every previous version of this died — so this arm runs as "
            "labeled exploration with a pre-registered kill (Chapter 7): one training run, "
            "three seeds, and if the median dev gain is under 0.10 WER points the arm is "
            "declared dead with no retries. What it has that the dead versions lacked: "
            "hidden-state inputs (the one live signal) and candidate-aware nonlinear "
            "structure.", body))

A(Paragraph("Topic 5 — Arm 3, within-block structure", h2))
A(Paragraph("A block position's pass-1 commit rate decays along the block: the further a "
            "slot sits from committed context, the weaker its first guess (pass-1 commit "
            "80.7% at width-4 falling to 60.0% at width-32; flip rates rise 1.5% &rarr; "
            "5.3% across the 4 block positions). DFlash2 offers two remedies, tried in "
            "cost order. <b>3a</b>: retrain LoRA with their exponential position-weighted "
            "loss — teach early-block positions hardest, no new parameters. <b>3b</b>: "
            "graft their two-tap dynamic conv beside LoRA so every slot sees its left "
            "neighbor cheaply — new parameters, so it must beat a control given the same "
            "extra parameter budget in plain LoRA rank.", body))

A(Paragraph("Topic 6 — the measurements that shaped the arms", h2))
A(T([["Measurement (champion, dev)", "Number", "Consequence"],
     ["positions changed, pass-1 vs final (block 4)", "3.70%", "Arm 1's recovery target is small and concentrated"],
     ["same at width 32", "7.0%", "speed matters most exactly where the gap grows"],
     ["flip rate on confident commits", "1.5%", "committed tokens are safe to trust"],
     ["flip rate on fallback columns", "22%", "the head knows where to look"],
     ["flips reachable within pass-1 top-8", "88.7%", "choosing from the menu is enough"],
     ["truth-in-column ceiling (oracle)", "2.451%", "accuracy headroom exists in principle"]],
    widths=[86 * mm, 22 * mm, 66 * mm]))

A(Paragraph("Putting it together", h2))
A(Paragraph("Three arms, one paper: Arm 1 takes draft-and-verify (the safest bet — the "
            "target is the decoder itself), Arm 2 takes the selector's ambition (the "
            "riskiest — it must beat the wall), Arm 3 takes the drafter's machinery and "
            "training trick (the structural bet). They disagree about where the value is; "
            "the data will arbitrate.", lesson))
S.extend(CHECK([('Why is imitating the decoder easier than beating it?', 'The 4-pass answer provably exists in the pass-1 state; beating it needs information that may not exist.'), ('What does the 22% fallback flip rate tell a speed selector?', 'Where to look — uncertainty concentrates exactly where the decoder fell back.'), ('Why does the conv arm need a parameter-matched control?', "So a win means 'this structure helps', not merely 'more parameters help'.")]))
A(PageBreak())

# ================================================================ ch 6
A(Paragraph("Chapter 6 · The shared dataset: one decode, three consumers", h1))
A(Paragraph("Where we stood: three arms designed, all hungry for the same thing — the "
            "decoder's early state, its menus, and its final choices, at scale. Build the "
            "meal once, feed all three.", qbox))
A(Paragraph("Ask yourself first: three experiments all need to know what the model was thinking mid-decode. Record three times, or once? And what goes wrong if you record at the wrong moment?", askbox))
A(Paragraph("Topics: (1) why one dataset serves all arms · (2) the virgin pass-1 state · "
            "(3) what is recorded per position · (4) the two kinds of labels · (5) the "
            "fidelity idea · (6) the numbers of the dump.", topics))

A(Paragraph("Topic 1 — why one dataset serves all arms", h2))
A(Paragraph("Every arm needs the same raw material: the decoder's state after pass 1, the "
            "candidate menu, and what the full decode eventually did. So instead of three "
            "instruments, one instrumented decode records everything once, and each arm "
            "reads its own slice. One GPU bill, three experiments.", body))

A(Paragraph("Topic 2 — the virgin pass-1 state", h2))
A(Paragraph("\"Virgin\" means: recorded at the first forward pass over the block, while all "
            "4 slots are still masks and NOTHING has been committed yet. That is exactly "
            "the state a deployed 1-pass system would see — record any later and the data "
            "would secretly contain information a real speed selector will not have. The "
            "recording point was verified against the training decoder's source before "
            "any run.", body))

A(Paragraph("Topic 3 — what is recorded per position", h2))
A(T([["Field", "What it is", "Who consumes it"],
     ["hidden states (layers 14, 28)", "the 2048-number internal vectors, mid and late network", "Arms 1 &amp; 2 (the live signal)"],
     ["top-8 ids + log-probabilities", "the candidate menu with scores", "all arms"],
     ["pass-1 proposal + confidence", "the favorite and how sure", "Arm 1's \"keep or flip\" decision"],
     ["final token", "what the 4-pass decode chose", "Arm 1's imitation label"],
     ["commit pass + branch", "when it froze, and under which rule", "Arm 3's structure analysis"],
     ["reference text (per clip)", "the true transcript", "Arm 2's accuracy label, offline"]],
    widths=[46 * mm, 76 * mm, 52 * mm]))

A(Paragraph("Topic 4 — the two kinds of labels", h2))
A(Paragraph("Same positions, two teachers. The <b>imitation label</b> (Arm 1) is the final "
            "token — free, perfectly aligned, one per position, no reference needed. The "
            "<b>accuracy label</b> (Arm 2) comes from aligning the emitted transcript with "
            "the reference offline and marking which positions sit inside word errors — "
            "costlier and noisier, but it is the only label that points beyond the "
            "decoder's own ability.", body))

A(Paragraph("Topic 5 — the fidelity idea", h2))
A(Paragraph("An instrumented decode must BE the shipped decode — recording must change "
            "nothing. The proof is empirical: run the instrument over the full dev set and "
            "compare its transcripts, byte for byte, against the champion's stored "
            "transcripts of the same clips. The tolerance is a handful of clips (borderline "
            "numerical ties); more than that and the instrument is measuring some other "
            "decoder. Tonight's run: <b>2,703 of 2,703 clips, 2 mismatches</b> — the same "
            "two borderline clips as every previous instrument, i.e. the decode is "
            "reproduced exactly.", body))

A(Paragraph("Topic 6 — the numbers of the dump", h2))
A(T([["Quantity", "Value"],
     ["dev positions recorded", "59,402  (2,703 clips)"],
     ["train positions (running tonight)", "~625,000  (28,539 clips, both GPUs in parallel)"],
     ["hidden-state payload per position", "2 layers × 2048 numbers, half precision"],
     ["dev flip positions (Arm 1's targets)", "2,199  (3.70%)"],
     ["discipline", "heads train on train-set dump ONLY; dev is for gates"]],
    widths=[86 * mm, 88 * mm]))
A(Paragraph("Putting it together: one careful decode, frozen recording point, proven "
            "faithful, feeding all three arms — the campaign's entire data supply came "
            "from one night of GPU time.", lesson))
S.extend(CHECK([('Why record at the VIRGIN pass-1 moment?', 'Any later and the data smuggles in information a deployed 1-pass system would not have.'), ('Which label type needs the reference?', 'Accuracy labels (word errors, via alignment); imitation labels (the final tokens) come free.'), ('What does the fidelity gate prove?', 'Recording changed nothing: the instrumented decode matches the shipped one on 2,703 clips (2 borderline ties).')]))
A(PageBreak())

# ================================================================ ch 7
A(Paragraph("Chapter 7 · Pre-registration: freezing the rules before the results", h1))
A(Paragraph("Where we stood: everything ready to spend money and produce numbers. Last "
            "step BEFORE the numbers: write down, in advance, exactly what will count as "
            "success, failure, and proof — so the results judge us and not the other way "
            "around.", qbox))
A(Paragraph("Ask yourself first: why would a scientist write down the pass/fail rules BEFORE the experiment — and lock the file? What temptation does that remove?", askbox))
A(Paragraph("Topics: (1) why rules must be frozen in advance · (2) kill versus adopt · "
            "(3) the actual gates · (4) the comparators that keep us honest · (5) where "
            "the campaign stands.", topics))

A(Paragraph("Topic 1 — why freeze the rules", h2))
A(Paragraph("After results arrive, every researcher becomes a lawyer for their favorite "
            "arm: \"0.08 is basically 0.10\", \"let me just try one more setting\". The "
            "fix is old and simple: <b>write the pass/fail rules down before the data "
            "exists</b>, commit them to the repository, and let the pre-written text "
            "decide. Our project has done this before; this campaign's rules were "
            "committed before a single training run.", body))

A(Paragraph("Topic 2 — kill versus adopt", h2))
A(Paragraph("The asymmetry that keeps costs sane: <b>one run may KILL an arm</b> (a clear "
            "failure needs no replication), but <b>no single run may ADOPT one</b> — "
            "adoption always needs a second independent seed and a combined statistical "
            "test. Cheap to stop losers early; expensive to crown winners; correct in "
            "both directions.", body))

A(Paragraph("Topic 3 — the actual gates", h2))
A(T([["Arm", "Gate", "If it fails"],
     ["1, stage 1 (offline)", "recover &ge;30% of flips at &le;1% false flips on agreed positions", "arm dead, no decode spend"],
     ["1, stage 2 (decode)", "width-32 dev WER preserved at &le;1.3× one-pass wall-clock", "arm dead"],
     ["2", "median gain over 3 seeds &ge; 0.10 WER, confidence interval excluding 0", "arm dead, one run, no tuning"],
     ["3a / 3b", "beats its matched control; 3b needs a param-matched LoRA control", "sub-arm dead"]],
    widths=[34 * mm, 96 * mm, 44 * mm]))

A(Paragraph("Topic 4 — the comparators", h2))
A(Paragraph("Every decode gate runs alongside brackets that expose illusions: the plain "
            "1-pass decode (is the head buying anything?), an <b>order-matched oracle</b> "
            "(inject the true final tokens at exactly the positions the head chose to "
            "touch — the head's ceiling given its own choices), and a <b>random selector "
            "at the same override rate</b> (the head's floor; landing at the floor means "
            "the head learned nothing). A head is only believed if it sits clearly above "
            "its floor and meaningfully toward its ceiling.", body))

A(Paragraph("Topic 5 — where the campaign stands", h2))
A(T([["Step", "Status"],
     ["paper studied; three arms designed and mapped to it", "done"],
     ["ceiling measured (2.451%) and selector history closed with data", "done"],
     ["gates pre-registered and committed", "done"],
     ["instrument built; dev fidelity gate passed (2/2,703)", "done"],
     ["dev dataset (59,402 positions) recorded and pulled", "done"],
     ["train dataset (~625k positions) dumping on both GPUs in parallel", "running tonight"],
     ["Arm 1 head training (3 seeds) — offline, no GPU", "next, on data arrival"],
     ["Arm 2 head + sanity comparators", "queued behind Arm 1"],
     ["Arm 3 trainings", "await explicit go (largest cost item)"]],
    widths=[122 * mm, 46 * mm]))

A(Paragraph("The whole campaign in four sentences", h2))
A(Paragraph("A speed paper for diffusion language models gave us three transplantable "
            "ideas. Before spending on any of them, we measured the ceiling (2 WER points "
            "sit in the decoder's own candidates), the floor (output statistics alone "
            "cannot select — four machines died proving it), and the live wire (hidden "
            "states detect errors at 0.86 AUC). The arms are built exactly on those "
            "measurements: imitate where imitation is provably possible, explore "
            "correction only under a pre-registered kill, and attack block structure with "
            "the paper's own training trick before its architecture. Every rule that will "
            "judge the results was committed before the results existed.", lesson))

S.extend(CHECK([('What temptation does pre-registration remove?', 'Moving the goalposts after seeing results.'), ('Why may one run kill but never adopt?', 'Failures rarely un-fail; wins must survive a second seed because run-to-run noise is real.'), ('What do the oracle and random comparators reveal?', "The head's ceiling given its own choices, and its floor — sitting at the floor means nothing was learned.")]))
doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=M, rightMargin=M,
                      topMargin=16 * mm, bottomMargin=20 * mm)
doc.addPageTemplates([PageTemplate(
    id="p", frames=[Frame(M, 20 * mm, W - 2 * M, H - 36 * mm, id="f")], onPage=page)])
doc.build(S)
print(f"wrote {OUT}")
