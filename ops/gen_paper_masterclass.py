#!/usr/bin/env python3
"""PAPER_WRITING_MASTERCLASS.pdf — how to write our paper, taught. v2.

TEACHING DOCUMENT ONLY. The output PDF is personal-use, covered by .gitignore
(*.pdf) and never committed. Regenerate with: python3 ops/gen_paper_masterclass.py

v2 changes: page-1 readiness checklist (independently audited against files on
disk, 2026-08-24); Chapter 4 gains the asset-by-asset build guide it promised
but never contained; every table re-laid so no cell truncates or overlaps;
densest passages rewritten as steps.
"""
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

OUT = "/Users/prita/diffusion-asr/PAPER_WRITING_MASTERCLASS.pdf"
INK = colors.HexColor("#1f2937"); GREY = colors.HexColor("#6b7280")
PURP = colors.HexColor("#7c3aed"); TEAL = colors.HexColor("#0f766e")
GREEN_BG = colors.HexColor("#ecfdf5"); AMBER_BG = colors.HexColor("#fffbeb")
ROSE_BG = colors.HexColor("#fff1f2"); BLUE_BG = colors.HexColor("#eff6ff")
TBL_HEAD = colors.HexColor("#1f2937"); TBL_ALT = colors.HexColor("#f8fafc")

ss = getSampleStyleSheet()
def mk(name, **kw):
    kw.setdefault("fontName", "Helvetica"); kw.setdefault("textColor", INK)
    kw.setdefault("fontSize", 9.5); kw.setdefault("leading", 14)
    kw.setdefault("spaceAfter", 6)
    return ParagraphStyle(name, parent=ss["Normal"], **kw)

S = {
    "title": mk("t", fontSize=22, leading=27, fontName="Helvetica-Bold", spaceAfter=10),
    "h1": mk("h1", fontSize=15, leading=19, fontName="Helvetica-Bold",
             textColor=INK, spaceBefore=6, spaceAfter=8),
    "h2": mk("h2", fontSize=11.5, leading=15, fontName="Helvetica-Bold",
             textColor=PURP, spaceBefore=8, spaceAfter=4),
    "body": mk("b"),
    "small": mk("s", fontSize=8.5, leading=12),
    "cell": mk("c", fontSize=8.5, leading=11.5, spaceAfter=0),
    "cellb": mk("cb", fontSize=8.5, leading=11.5, spaceAfter=0,
                fontName="Helvetica-Bold"),
    "cellw": mk("cw", fontSize=8.5, leading=11.5, spaceAfter=0,
                fontName="Helvetica-Bold", textColor=colors.white),
    "q": mk("q", fontSize=9, leading=13, fontName="Helvetica-Bold", spaceAfter=1),
    "a": mk("a", fontSize=9, leading=13, textColor=GREY, leftIndent=10),
    "note": mk("n", fontSize=9, leading=13, textColor=TEAL),
}

story = []
def sp(h=6): story.append(Spacer(1, h))
def body(t): story.append(Paragraph(t, S["body"]))
def h1(t): story.append(Paragraph(t, S["h1"]))
def h2(t): story.append(Paragraph(t, S["h2"]))
def pb(): story.append(PageBreak())

def box(bg, title, lines):
    inner = [Paragraph(f"<b>{title}</b>", S["body"])] if title else []
    inner += [Paragraph(l, S["body"]) for l in lines]
    t = Table([[inner]], colWidths=[174 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(t); sp(4)

def table(headers, rows, widths):
    """Every cell is a wrapped Paragraph — nothing can truncate or overlap."""
    data = [[Paragraph(h, S["cellw"]) for h in headers]]
    for r in rows:
        data.append([Paragraph(c, S["cell"]) for c in r])
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), TBL_HEAD),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 5),
             ("RIGHTPADDING", (0, 0), (-1, -1), 5),
             ("TOPPADDING", (0, 0), (-1, -1), 4),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e7eb"))]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), TBL_ALT))
    t.setStyle(TableStyle(style))
    story.append(t); sp(5)

def qa(pairs):
    story.append(Paragraph("Check your understanding", S["h2"]))
    for q, a in pairs:
        story.append(Paragraph("Q: " + q, S["q"]))
        story.append(Paragraph("A: " + a, S["a"]))
    sp(2)

def page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5); canvas.setFillColor(GREY)
    canvas.drawString(18 * mm, 12 * mm,
                      "Writing the Paper, Taught (v2) — diffusion-ASR — "
                      "teaching document, never committed")
    canvas.drawRightString(192 * mm, 12 * mm, f"p. {doc.page}")
    canvas.restoreState()

# ============================== PAGE 1 =====================================
story.append(Paragraph("Writing the Paper, Taught", S["title"]))
body("You have a working system, months of measurements, and two teammates to "
     "divide the work with. This book teaches what a paper is, what OUR paper "
     "claims, every section, the figures, the process, the three-person split, "
     "and the checklists. Read Chapters 1–2 and 6 before the kickoff meeting; "
     "the rest is reference while writing.")
box(GREEN_BG, "How to use this book",
    ["Chapters open with what they teach. Amber boxes are decisions to make "
     "with your teammates. Every chapter ends with check-your-understanding. "
     "Nothing assumes you have written a paper before."])

h1("Page 1 — Are we ready to write? (audited 2026-08-24)")
body("An independent audit checked every planned table and figure against the "
     "actual files on disk. Verdict: <b>the analysis and baseline material is "
     "ready; the critical path is one missing artifact.</b> Items below marked "
     "GPU need explicit approval before any spend.")

h2("Must do before (or during) writing")
table(["#", "gap", "fix and rough cost"],
      [["1", "<b>The headline 4.53 test-clean has no per-clip file in the "
             "repo.</b> The only full test-clean pairs on disk are for the "
             "PRIOR checkpoint (4.579). This blocks per-clip verification, "
             "both bootstrap CIs, and the champion error-anatomy figure.",
        "Locate the off-repo pairs, or one test-clean decode of the champion "
        "blend (~1 GPU-hour). <b>Highest priority.</b>"],
       ["2", "Speed table split mismatch: our timed rows are dev-clean; every "
             "baseline was timed on test-clean.",
        "Time ours on test-clean (~4–6 GPU-h) or carry an explicit dev/test "
        "footnote a reviewer will probe."],
       ["3", "No paired-bootstrap CIs for the two headline comparisons "
             "(vs the runnable diffusion peer; vs the same-size AR system).",
        "CPU-cheap once item 1 exists; the machinery is already in the repo."],
       ["4", "Two Whisfusion numbers on disk (9.240 and 9.014, different "
             "settings).", "Pick one for the tables, footnote the other."],
       ["5", "Error-anatomy figure currently describes the OLDER 30-hour "
             "system.", "Regenerate on champion pairs (blocked on item 1) or "
             "label honestly."],
       ["6", "The objective-fix ablation row exists only as raw artifacts, "
             "not a written-up two-arm comparison.",
        "Desk work from the primary artifacts, or drop the row."],
       ["7", "Text-LM contamination discussion (the decoder may have seen "
             "LibriSpeech source books in pretraining).",
        "A proxy measurement exists for an older system; extend it or write "
        "the discussion around it."],
       ["8", "Release promise not yet backed: no LICENSE, stray logs, "
             "off-record material in the working tree.",
        "One cleanup/export pass before any 'we release code and weights' "
        "sentence."]],
      [7, 92, 75])

h2("Ready now (verified on disk)")
table(["asset", "backing"],
      [["T1 main WER + data-hours column",
        "external-benchmark tables with training-hours provenance; measured "
        "vs published kept separate"],
       ["T2 baseline half", "9 external systems, one A100, one protocol, "
        "with calibration against published figures"],
       ["T3 stage ladder", "grounding → SFT → LoRA → text-pass with full-set "
        "numbers and the honest non-replication note"],
       ["T4 oracle table", "lattice oracle doc + per-clip artifacts, "
        "independently audited"],
       ["Selector negatives", "controlled nulls with pre-registered gates"],
       ["Test-other headline", "9.45 with error counts and sanity ratios"],
       ["F1 / F2 numbers", "architecture + parameter counts; width-vs-WER "
        "grids (one grid is the prior checkpoint — label it)"],
       ["Scoring spec", "normalizer + its two documented defects, "
        "citation-ready"],
       ["Champion weights", "blend checkpoint + hash manifest"]],
      [55, 119])
box(AMBER_BG, "Decide in the kickoff meeting",
    ["Whether item 1 is solved by finding the off-repo file or by one decode. "
     "Nothing else on the must-do list blocks starting the assets."])
pb()

# ============================== CH 1 =======================================
h1("Chapter 1 — What a paper actually is")
h2("1.1 The triangle")
body("Every paper is three things. <b>CLAIM</b>: one sentence the field did "
     "not know. <b>EVIDENCE</b>: measurements that would convince a hostile "
     "expert. <b>POSITIONING</b>: where the claim sits among published work. "
     "Everything else is packaging. If you cannot state the claim in one "
     "sentence, you have results, not a paper.")
box(BLUE_BG, "", ["A paper is NOT a diary. Nobody cares what order you tried "
                  "things. It is an argument for a skeptical reader, using "
                  "only the experiments that bear on the claim."])
h2("1.2 The reader model")
body("Your real reader is a reviewer: an expert with several papers to "
     "review and under an hour for yours, reading title → abstract → figures "
     "→ (maybe) text, hunting for reasons to say no. Every rule in this book "
     "follows from that: front-load the claim, make figures self-contained, "
     "and never let them catch an overclaim — one caught overclaim poisons "
     "trust in everything else.")
h2("1.3 What gets accepted vs rejected")
table(["gets accepted", "gets rejected"],
      [["a clear, novel, defensible claim, honestly bounded",
        "'we beat X' where the comparison is unfair and reviewers notice"],
       ["experiments that isolate the claimed effect, incl. ablations and "
        "negative results",
        "many experiments, none isolating the claimed effect"],
       ["a limitations section that names the real weaknesses first",
        "limitations listing only flattering weaknesses"],
       ["a regime or question nobody has measured",
        "a small delta on a crowded leaderboard with nothing else new"]],
      [87, 87])
body("Speech venues accept many papers that top no leaderboard. They require "
     "a new claim, sound measurement, honest comparisons. 'Here is a regime "
     "nobody measured, here is what happens in it, here is where it wins and "
     "loses' is a normal, healthy, acceptable paper. That is our paper.")
qa([("What are the three parts of any paper?",
     "Claim (one new sentence), evidence (convinces a hostile expert), "
     "positioning (where it sits among prior work)."),
    ("Does a paper need to beat the state of the art?",
     "No. It needs a novel, defensible, honestly-bounded claim with sound "
     "measurement.")])
pb()

# ============================== CH 2 =======================================
h1("Chapter 2 — OUR paper: claim, story, tables")
h2("2.1 The claim, in plain steps")
body("<b>Primary claim:</b> a frozen text-diffusion language model becomes a "
     "competitive speech recognizer with 100 hours of speech and a LoRA — no "
     "speech pretraining of the decoder, no full fine-tune (4.53% test-clean "
     "/ 9.45% test-other).")
body("<b>Supporting claims:</b> (a) at matched scale it decodes faster than "
     "its autoregressive twin, single-stream, same hardware; (b) it halves "
     "the WER of the only public-weights diffusion ASR (9.01 → 4.53, both "
     "measured by us, same box, same protocol); (c) an exactly-scored oracle "
     "shows ~2 points of the remaining WER sit inside the decoder's own "
     "top-8 candidates, and controlled negatives show selector add-ons "
     "cannot collect it.")
box(BLUE_BG, "Why the 100-hour regime is the moat",
    ["Every system above us in accuracy used hundreds to tens of thousands "
     "of hours. Nobody reports our cell of the grid. A claim about an "
     "unoccupied cell cannot lose a comparison — it defines one."])
h2("2.2 The one-paragraph story (argue about it on day 1)")
box(GREEN_BG, "",
    ["Diffusion language models decode in parallel, promising speed, but "
     "every competitive diffusion ASR either trains end-to-end on massive "
     "speech or releases nothing to verify. We ask a different question: how "
     "far does a FROZEN text-diffusion LM go on a low-resource budget? With "
     "a frozen speech encoder, a 5M-parameter adapter, and LoRA training on "
     "100 hours: 4.5% test-clean — 2× better than the only runnable "
     "diffusion ASR, at 1.5–3× the single-stream speed of the equal-size "
     "autoregressive system, under one harmonized protocol on one GPU. An "
     "oracle analysis locates the remaining error; controlled experiments "
     "close off the shortcut fixes."])
h2("2.3 The planned assets (built in Chapter 4)")
table(["#", "asset", "status (audited page 1)"],
      [["T1", "main WER, ours vs baselines, with the data-hours column",
        "numbers ready"],
       ["T2", "cross-system measured WER + RTF, one protocol, one A100",
        "baselines ready; our timed rows are dev — fix or footnote"],
       ["T3", "ablations: stage ladder + objective fix",
        "ladder ready; objective-fix row needs a write-up"],
       ["T4", "oracle: shipped → N-best → lattice", "ready"],
       ["F1", "architecture diagram", "numbers ready; to draw"],
       ["F2", "WER vs decode width (accuracy–speed dial)",
        "ready; one grid is the prior checkpoint — label it"],
       ["F3", "error anatomy", "currently the older system — regenerate or "
        "label"]],
      [10, 88, 76])
h2("2.4 Positioning against the four closest works")
table(["work", "what it is", "our one-sentence positioning"],
      [["Whisper-LLaDA", "Whisper-v3 encoder + LLaDA-8B diffusion LM; 2.25 "
        "clean", "closest idea; 4.7× our decoder size, full-resource "
        "training, no speed measurement"],
       ["MDM-ASR", "Canary-1B converted to masked diffusion; 1.8 clean; no "
        "weights", "strongest number, ~850× our ASR exposure, unverifiable "
        "— cite, do not race"],
       ["Whisfusion", "Whisper-tiny encoder + masked diffusion; 9.01 "
        "measured by us", "only runnable peer; we halve its WER on its own "
        "protocol"],
       ["DFlash-style drafters", "diffusion as drafter for AR verification",
        "different goal (lossless speedup); cite as decoding context"]],
      [28, 66, 80])
h2("2.5 What we must NOT claim")
body("Never: 'state of the art'; 'beats autoregressive models' unqualified; "
     "'first diffusion ASR' (two exist); 'first LLM-based diffusion ASR' "
     "(Whisper-LLaDA). Safe forms: 'first WER/RTF-measured low-resource "
     "adaptation of a frozen text-diffusion LM' (re-verify against related "
     "work before submission); '2× lower WER than the only public-weights "
     "diffusion ASR'; 'faster single-stream than the same-size AR system "
     "under an identical measured protocol'. Every superlative gets a fence "
     "around exactly what was measured.")
box(AMBER_BG, "Decide on day 1",
    ["Which claim leads: the low-resource-regime claim (safer, clearly "
     "novel) or the speed-per-accuracy claim (flashier, depends on the T2 "
     "fix)? Decide before anyone writes."])
qa([("Why is the 100-hour framing our strongest card?",
     "It is an unoccupied measurement cell; comparisons become definitions "
     "instead of losses."),
    ("May we write 'we beat autoregressive models'?",
     "No. We beat the same-size AR system on measured single-stream speed "
     "only, and trail accuracy at their data scale — write exactly that.")])
pb()

# ============================== CH 3 =======================================
h1("Chapter 3 — Anatomy: every section, its recipe")
h2("3.1 Title")
body("The claim compressed to ~10 words, front-loading the surprising nouns. "
     "Candidates to argue over: 'Low-Resource Speech Recognition with a "
     "Frozen Text Diffusion Language Model'; 'Teaching a Frozen Diffusion LM "
     "to Listen: ASR from 100 Hours'. A reader must guess the claim from the "
     "title alone.")
h2("3.2 Abstract (~150–200 words) — write LAST")
body("One sentence each: (1) context — why diffusion decoding for ASR; "
     "(2) gap — existing diffusion ASR needs massive training or is "
     "unverifiable; (3) what we do — frozen encoder + adapter + frozen 1.7B "
     "diffusion LM + LoRA on 100 h; (4) headline numbers; (5) the oracle "
     "nugget; (6) what we release. At most one number per sentence; no "
     "citations.")
h2("3.3 Introduction (~0.75 page)")
body("Four paragraphs, one job each. P1 hook: parallel decoding promise vs "
     "ASR latency reality. P2 gap: what published diffusion ASR requires — "
     "sets up OUR question. P3: the system in three lines, the regime, the "
     "headline. P4: contributions as 3–4 bullets, each a claim from Ch.2 "
     "phrased as a deliverable. No method detail; the intro's job is to make "
     "the reviewer want Table 1.")
h2("3.4 Related work (~0.5 page)")
body("Group by idea, never by paper list: (a) parallel/NAR decoding; "
     "(b) diffusion LMs for text; (c) diffusion decoders for ASR — the "
     "positioning sentences live here; (d) speech-LLM adaptation. Every "
     "group ends with one sentence of contrast. A related-work section that "
     "only summarizes is a failed one.")
h2("3.5 Method (~1 page), in order")
body("(1) Architecture figure first. (2) Components in data-flow order: "
     "encoder (frozen, cite) → adapter (shape, params, RMS matching) → "
     "decoder (block diffusion in 4–5 sentences: blocks, masks, refinement, "
     "commit threshold) → training (masked CE, stage ladder, LoRA dials) → "
     "decoding (dials, EOS handling). (3) Every symbol defined at first use; "
     "every dial that appears in experiments is named here.")
h2("3.6 Experiments setup (~0.5 page)")
body("State once, precisely: data and splits; scoring (normalizer + jiwer, "
     "both sides); the speed protocol paragraph; hardware. Reviewers reject "
     "sloppy setup sections faster than weak results — this is the cheapest "
     "section to make bulletproof.")
h2("3.7 Results (~1 page)")
body("Order: T1 (the data-hours column IS the argument) → T2 speed → T3 "
     "ablations → T4 oracle. Around each table: one paragraph, one claim, "
     "never re-listing what the table shows. Negative results go here as a "
     "short 'what does not work' subsection — reviewers reward it.")
h2("3.8 Limitations + conclusion (~0.25 page)")
body("Honest first: accuracy trails large-data AR systems; English read "
     "speech only; speed advantage is single-stream. Conclusion: claim "
     "restated + one forward sentence. No new claims.")
h2("3.9 Writing order")
table(["order", "section", "why"],
      [["1", "tables + figures", "they ARE the argument; text wraps them"],
       ["2", "method", "purely descriptive, fastest to draft"],
       ["3", "experiments setup", "mechanical, copy from our docs"],
       ["4", "results text", "walk the finished tables"],
       ["5", "related work", "needs the reading pass"],
       ["6", "introduction", "written when you know what the paper contains"],
       ["7", "abstract + title", "last; compress what exists"]],
      [14, 50, 110])
qa([("Why is the abstract written last?",
     "It compresses the finished paper; written first it describes a paper "
     "that does not exist yet."),
    ("Where do negative results go?",
     "A short Results subsection, presented as controlled findings with "
     "numbers — this builds trust.")])
pb()

# ============================== CH 4 =======================================
h1("Chapter 4 — Figures and tables: the argument's skeleton")
h2("4.1 Figures-first workflow")
body("Before any prose: build every asset as if the paper were only them. "
     "Print them, lay them out in order, and check: does the argument read "
     "from the visuals alone? Reviewers do exactly this. A hole at the "
     "visual level is not fixable by a paragraph.")
h2("4.2 Standards every asset must meet")
table(["rule", "meaning"],
      [["self-contained caption", "the caption states what to CONCLUDE, not "
        "just what is shown: 'Ours halves the WER of the runnable diffusion "
        "peer at 100 h of training speech.'"],
       ["one message per asset", "needs two takeaway sentences? split it"],
       ["readable at print size", "8pt minimum in the rendered PDF; "
        "test-print"],
       ["bold the winner", "per column; dagger not-comparable cells with "
        "footnotes"],
       ["units everywhere", "WER %, RTF (s processing / s audio), hours"],
       ["consistency", "same system names, same order, same colors across "
        "every asset"]],
      [48, 126])
h2("4.3 The data-hours column")
body("Our single most important table decision: T1 and T2 carry a 'speech "
     "exposure' column (100 h for us; 960 h; fine-tunes on tens of "
     "thousands). It converts every accuracy loss into a data-scale "
     "observation without a word of text. Fight to keep it in the main "
     "table, never the appendix.")
h2("4.4 The seven assets, one by one (the build sheet)")
body("For each asset: where its numbers live, its exact content, a draft "
     "caption to start from, and who owns it. Numbers enter the paper ONLY "
     "by copying from these sources.")
table(["asset", "source on disk", "content + draft caption", "owner"],
      [["T1", "the external-benchmark tables in the analysis notes and "
        "benchmark doc",
        "rows: ours, diffusion peers, AR systems; cols: WER clean/other, "
        "params, <b>speech-exposure hours</b>, measured-vs-published flag. "
        "Caption: 'At 100 h of speech and a frozen decoder, the system "
        "reaches 4.53 / 9.45; every system above it used 10–850× the "
        "exposure.'", "EXPERIMENTS"],
       ["T2", "the one-protocol benchmark summary + harness scripts",
        "rows: 9 externals + our 8 cells; cols: WER, RTF, RTFx, batch=1 "
        "flag. Caption: 'Single-stream speed and accuracy under one measured "
        "protocol on one A100; published claims quarantined to a separate "
        "table.' NOTE: our timed rows are dev-clean until the item-2 fix "
        "lands.", "EXPERIMENTS"],
       ["T3", "the phase-100 results doc §2 + the objective-fix artifacts",
        "stage ladder: grounding → SFT → LoRA → text-pass, one row per "
        "stage, full-set WER; plus the objective-fix pair once written up. "
        "Caption: 'Each stage's contribution at 100 h; the loss-function "
        "correction alone is worth 1.2 points.'", "EXPERIMENTS"],
       ["T4", "the lattice-oracle doc + per-clip oracle files",
        "shipped WER → N-best oracle → lattice oracle (exact, certified). "
        "Caption: 'Two points of WER sit inside the decoder's own top-8 "
        "candidates; the paper's negative results show selector-style "
        "add-ons cannot collect them.'", "EXPERIMENTS"],
       ["F1", "architecture + parameter counts in the phase-100 doc §1",
        "one row: audio → frozen encoder → 5M adapter → frozen 1.7B "
        "diffusion LM (LoRA flagged) → block decode. Every block labeled "
        "frozen/trained + param count. Caption: 'Only the adapter and LoRA "
        "train: 0.6% of total parameters.'", "METHOD"],
       ["F2", "the width×passes grids + serving points in the benchmark "
        "summary",
        "x: decode width; y: WER; second axis or point labels: RTF. NOTE: "
        "the full grid is the prior checkpoint — label it or regenerate. "
        "Caption: 'Width 4 is the accuracy knee; wider trades accuracy for "
        "speed.'", "EXPERIMENTS"],
       ["F3", "the test-clean error-anatomy doc (currently the OLDER "
        "system)",
        "bar/em chart: multi-piece-word failure rate, unseen-vocab failure, "
        "function-word share. Caption: 'Half the remaining errors are "
        "multi-piece words — the assembly problem, not audibility.' "
        "Regenerate on champion pairs or label the system honestly.",
        "EXPERIMENTS"]],
      [11, 40, 100, 23])
qa([("What does a good caption contain?",
     "The conclusion the reader should draw, plus enough setup that the "
     "asset stands without the body text."),
    ("Why does the data-hours column matter so much?",
     "Readers see 4.53 next to 100 h, and 1.60 next to ~850× the exposure — "
     "the regime story told by a number, not a plea.")])
pb()

# ============================== CH 5 =======================================
h1("Chapter 5 — The process: from nothing to submitted")
h2("5.1 The pipeline")
box(BLUE_BG, "", ["DECIDE CLAIM → OUTLINE → ASSETS → SKELETON (LaTeX, assets "
                  "placed, captions written) → DRAFT (owners fill prose) → "
                  "REVIEW ×2 (science, then language) → POLISH + CHECKLISTS "
                  "→ SUBMIT"])
h2("5.2 A realistic 12-day plan for three people")
table(["day", "milestone"],
      [["1", "claim decided; outline agreed; asset list frozen; roles "
        "assigned; page-1 must-do items dispatched"],
       ["2–3", "all assets built from artifacts; LaTeX skeleton compiles "
        "with assets placed; captions drafted"],
       ["4–6", "method + experiments + results prose drafted by owners"],
       ["7", "related work + intro drafted; first full read-through"],
       ["8–9", "science pass: every number re-derived from artifacts; fixes"],
       ["10", "language pass; abstract + title; limitations"],
       ["11", "checklists; freeze; buffer"],
       ["12", "submit; arXiv decision"]],
      [16, 158])
box(GREEN_BG, "", ["Every number in the paper must trace to a file in "
                   "artifacts/ or docs/. We already live by this rule; the "
                   "paper inherits it. The science pass is literally: open "
                   "the artifact, recompute, tick."])
qa([("What is frozen on day 1?",
     "The claim, the outline, the asset list, and ownership. Changing the "
     "claim mid-draft restarts everything."),
    ("What is the science review pass?",
     "A teammate re-derives every number in the draft from the raw "
     "artifacts.")])

# ============================== CH 6 =======================================
h1("Chapter 6 — Dividing the work across three people")
h2("6.1 The three roles")
table(["role", "owns", "deliverables"],
      [["LEAD / STORY", "claim, intro, abstract, positioning, final voice, "
        "submission", "one-paragraph story (day 1), intro draft, "
        "related-work contrasts, the 4-page cut, final merge"],
       ["EXPERIMENTS / ASSETS", "every table and figure, number provenance, "
        "experiments + results sections",
        "T1–T4 + F1–F3 from artifacts, setup section, results prose, the "
        "science pass on everyone else's numbers"],
       ["METHOD / RELATED", "method section, background reading, citations",
        "architecture figure + method prose, the 4-group related-work "
        "draft, citation verification"]],
      [30, 62, 82])
h2("6.2 Rules that prevent the usual three-person disasters")
body("(1) One owner per section; others comment, never rewrite in place. "
     "(2) The asset list is an interface contract: results prose may only "
     "reference frozen-list assets, so writer and asset-builder work in "
     "parallel. (3) One LaTeX repo, one branch per section, lead merges "
     "daily. (4) Numbers enter text ONLY by copying from an artifact-backed "
     "table — never from memory (our documented run-fact failures all came "
     "from memory). (5) Claim disagreements go to a 30-minute call, not a "
     "comment thread.")
box(AMBER_BG, "Ask in the meeting",
    ["Who is strongest at LaTeX/plots? They take EXPERIMENTS. Who reads "
     "fastest? They take METHOD/RELATED. Split by capability, not by "
     "section count."])
qa([("Why does the asset list freeze before prose starts?",
     "It is the interface between writer and asset-builder; frozen, they "
     "work in parallel without churn."),
    ("Who re-checks the numbers?",
     "The experiments owner recomputes every number in everyone's sections "
     "against the raw artifacts.")])
pb()

# ============================== CH 7 =======================================
h1("Chapter 7 — Craft: sentences, claims, citations")
h2("7.1 Style rules")
body("Short sentences, one idea each. Active voice. Present tense for the "
     "paper ('Table 2 shows'), past for what you did ('we trained for 25 "
     "epochs'). Every paragraph's first sentence is its point — a reviewer "
     "skimming first sentences must still follow the argument. Report "
     "numbers to defensible precision (WER two decimals) and give every "
     "comparison its conditions.")
h2("7.2 Hedging done right")
box(BLUE_BG, "", ["Hedge SCOPE, never CONFIDENCE. Wrong: 'this might suggest "
                  "diffusion decoders could perhaps be competitive.' Right: "
                  "'on LibriSpeech read speech at the 100-hour budget, the "
                  "frozen-LM system reaches 4.53%.' State exactly what was "
                  "measured, plainly; put the boundary in the sentence, not "
                  "a fog of maybes."])
h2("7.3 Ten phrases to ban")
body("'novel' (show it) — 'significant' (unless a test is cited) — "
     "'clearly/obviously' — 'state of the art' — 'we believe' — 'to the "
     "best of our knowledge' more than once — 'promising' — 'paradigm' — "
     "'as expected' — 'it is worth noting'. Each overclaims, underclaims, "
     "or pads.")
h2("7.4 Citations")
body("Cite the paper you actually read, for the thing it actually says — "
     "the science pass clicks every citation. Cite generously around the "
     "closest work (starving a rival's citation invites that rival as your "
     "reviewer). Datasets, normalizers, and toolkits all get cited.")
qa([("Scope-hedging vs confidence-hedging?",
     "Scope: state exact conditions, assert plainly inside them. "
     "Confidence: might/could/perhaps fog — reads as unsure of your own "
     "data."),
    ("Why cite the closest competitor generously?",
     "Honest positioning, and the closest author is a likely reviewer.")])

# ============================== CH 8 =======================================
h1("Chapter 8 — Venues, format, logistics")
h2("8.1 Venue targets")
table(["venue", "format", "fit"],
      [["Interspeech", "4 pages + refs, double-blind",
        "core ASR audience; regime and analysis papers do well; natural "
        "first target"],
       ["IEEE ICASSP", "4 pages + refs, double-blind",
        "equally standard; deadline earlier/later than Interspeech by year "
        "— check live"],
       ["ASRU / SLT", "6–8 pages",
        "friendlier bar, good first paper; smaller audience"],
       ["ICML / NeurIPS / ICLR", "8–9 pages",
        "diffusion-LM angle would need to lead, with much heavier "
        "baselines; not the first target"]],
      [34, 44, 96])
body("Check the current cycle's deadlines TODAY — they move every year. The "
     "4-page limit is brutal: our material is a 6-page paper; cutting to 4 "
     "is a real task owned by the lead.")
h2("8.2 Anonymity and release")
body("Double-blind: no names, no 'our previous work', no identifying repo "
     "links (anonymized repo services exist). arXiv policy is "
     "venue-dependent — read the current one before posting. The "
     "code/weights release is part of the claim: our positioning against "
     "the strongest unverifiable number only lands if we release what they "
     "did not.")
qa([("Why is release part of the scientific claim?",
     "We lean on the strongest competitor being unverifiable; that only "
     "lands if we verifiably release.")])
pb()

# ============================== CH 9 =======================================
h1("Chapter 9 — Reviews, rebuttals, checklists")
h2("9.1 Predict the reviews now; write for them")
table(["likely review", "our pre-built answer"],
      [["'Accuracy far behind SOTA'",
        "the data-hours column + regime framing + limitations naming it "
        "first"],
       ["'Why not train on 960 h?'",
        "one sentence: 100 h isolates the frozen-LM question; scaling is "
        "future work"],
       ["'Speed comparison unfair'",
        "the protocol paragraph: one box, one span, published-convention "
        "footnotes"],
       ["'Whisper-LLaDA does this already'",
        "size / resource / speed-measurement contrasts, stated in related "
        "work before they ask"],
       ["'No statistical significance'",
        "paired bootstrap CIs on the key deltas (page-1 item 3)"]],
      [60, 114])
h2("9.2 Rebuttal rules")
body("Thank, restate their point fairly, answer with a number or an "
     "experiment, never argue tone. One paragraph per major point. If a "
     "reviewer is factually wrong, point to the line in the paper that "
     "answers them — politely implying they missed it beats saying it.")
h2("9.3 The three checklists")
box(GREEN_BG, "SCIENCE",
    ["every number traced to an artifact — every comparison's conditions "
     "stated — every claim inside measured scope — negative results "
     "included — CIs on headline deltas — limitations honest"])
box(BLUE_BG, "ASSETS",
    ["captions self-contained — units everywhere — winners bolded — "
     "not-comparable cells footnoted — print-size legible — names and "
     "order consistent"])
box(AMBER_BG, "SUBMISSION",
    ["page limit met — anonymized — citations verified by click — "
     "normalizer and toolkit citations present — repo anonymized and "
     "linked — fonts embedded — deadline timezone checked twice"])
qa([("The single best rebuttal move?",
     "Answer with a number or a new controlled measurement, not an "
     "argument."),
    ("What do we do with the 'accuracy behind SOTA' review?",
     "It is pre-answered: data-hours column, regime claim, limitations "
     "first — the rebuttal just points there.")])

# ============================== CH 10 ======================================
h1("Chapter 10 — The kickoff meeting: one-page agenda")
table(["#", "decision", "output"],
      [["1", "lead claim: regime-led vs speed-led (Ch. 2.5 box)",
        "one sentence, written down"],
       ["2", "how page-1 item 1 gets solved (find the file vs one decode)",
        "owner + date"],
       ["3", "venue + deadline (check live dates in the meeting)",
        "venue + working-backwards day plan"],
       ["4", "roles by capability (Ch. 6)", "ownership matrix filled"],
       ["5", "freeze the asset list; agree T1's exact columns",
        "asset list with owners"],
       ["6", "daily merge ritual + the two review-pass dates",
        "calendar entries"]],
      [8, 96, 70])
body("Then stop meeting and start building assets. The paper exists the day "
     "the tables do.")

doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                      topMargin=16 * mm, bottomMargin=18 * mm)
doc.addPageTemplates([PageTemplate(
    id="p", frames=[Frame(18 * mm, 18 * mm, 174 * mm, 263 * mm)],
    onPage=page)])
doc.build(story)
print(f"wrote {OUT}")
