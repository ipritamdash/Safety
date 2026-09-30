#!/usr/bin/env python3
"""BENCHMARKS_TEACHING.pdf — the cross-system benchmark, taught from zero.

TEACHING CONTRACT:
  Nothing is used before it has been taught as its own topic. Part 1 teaches what
  a benchmark IS and the two metrics, with no result in it. Part 2 teaches the
  system being measured. Part 3 teaches the measurement protocol itself — the
  most transferable part of the document. Parts 4-6 are the results, each read
  with the scepticism Part 3 equips you for. Every number traces to
  docs/BENCHMARKS.md.

TEACHING, NOT SUMMARISING: each concept opens with the question it answers,
builds from something already known, states the definition, then shows it on a
real number from this project. "Your turn" boxes ask for a prediction first.

Personal teaching material. *.pdf is gitignored; never commit the output.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak, KeepTogether, CondPageBreak)

OUT = "/Users/prita/diffusion-asr/BENCHMARKS_TEACHING.pdf"
TEAL=colors.HexColor("#0f766e"); TEAL_DK=colors.HexColor("#134e4a")
INK=colors.HexColor("#1f2937"); GREY=colors.HexColor("#6b7280")
BLUE_BG=colors.HexColor("#eff6ff"); BLUE_BAR=colors.HexColor("#3b82f6")
PURP_BG=colors.HexColor("#f5f3ff"); PURP_BAR=colors.HexColor("#8b5cf6")
GREEN_BG=colors.HexColor("#ecfdf5"); GREEN_BAR=colors.HexColor("#10b981")
AMBER_BG=colors.HexColor("#fffbeb"); AMBER_BAR=colors.HexColor("#f59e0b")
ROSE_BG=colors.HexColor("#fff1f2"); ROSE_BAR=colors.HexColor("#e11d48")
SLATE_BG=colors.HexColor("#f1f5f9"); SLATE_BAR=colors.HexColor("#475569")
TBL_HEAD=colors.HexColor("#1f2937"); TBL_ALT=colors.HexColor("#f8fafc")
ss=getSampleStyleSheet()
def mk(name, **kw):
    kw.setdefault("fontName","Helvetica"); kw.setdefault("textColor",INK)
    kw.setdefault("fontSize",10); kw.setdefault("leading",15); kw.setdefault("spaceAfter",6)
    return ParagraphStyle(name, parent=ss["Normal"], **kw)
S={"kicker":mk("kicker",fontName="Helvetica-Bold",fontSize=9,textColor=TEAL,spaceAfter=4),
   "title":mk("title",fontName="Helvetica-Bold",fontSize=25,leading=29,spaceAfter=10),
   "sub":mk("sub",fontSize=11,leading=16,textColor=GREY,spaceAfter=8),
   "h2":mk("h2",fontName="Helvetica-Bold",fontSize=14,leading=18,spaceBefore=10,spaceAfter=6),
   "h3":mk("h3",fontName="Helvetica-Bold",fontSize=11,leading=15,spaceBefore=8,spaceAfter=4,textColor=TEAL_DK),
   "q":mk("q",fontName="Helvetica-BoldOblique",fontSize=10.5,leading=15,textColor=TEAL_DK,spaceBefore=6,spaceAfter=4),
   "body":mk("body"),"bodyw":mk("bodyw",textColor=colors.white),
   "boxh":mk("boxh",fontName="Helvetica-Bold",fontSize=10,leading=13,spaceAfter=3),
   "boxb":mk("boxb",fontSize=9.5,leading=13.5,spaceAfter=3),
   "bullet":mk("bullet",fontSize=9.5,leading=13.5,leftIndent=10,spaceAfter=2),
   "cav":mk("cav",fontName="Helvetica-Oblique",fontSize=9,leading=12.5,textColor=GREY,spaceAfter=6),
   "th":mk("th",fontName="Helvetica-Bold",fontSize=8.5,leading=11,textColor=colors.white),
   "td":mk("td",fontSize=9,leading=12),"tdb":mk("tdb",fontName="Helvetica-Bold",fontSize=9,leading=12),
   "mono":mk("mono",fontName="Courier",fontSize=8.5,leading=11.5,spaceAfter=0),
   "monos":mk("monos",fontName="Courier",fontSize=7.2,leading=9.6,spaceAfter=0),
   "num":mk("num",fontName="Helvetica-Bold",fontSize=11,textColor=colors.white)}
story=[]
def sp(h=6): story.append(Spacer(1,h))
def body(t): story.append(Paragraph(t,S["body"]))
def h2(t): story.append(Paragraph(t,S["h2"]))
def h3(t): story.append(Paragraph(t,S["h3"]))
def q(t): story.append(Paragraph(t,S["q"]))
def cav(t): story.append(Paragraph(t,S["cav"]))
def bullets(items):
    for it in items: story.append(Paragraph("• "+it,S["bullet"]))
    sp(4)
def pb(): story.append(PageBreak())
def banner(num,title):
    inner=Table([[Paragraph(num,S["num"]),Paragraph(title,ParagraphStyle("pt",parent=S["bodyw"],
                 fontName="Helvetica-Bold",fontSize=14,leading=17))]],colWidths=[24*mm,None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),TEAL),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
        ("LEFTPADDING",(0,0),(0,0),8),("LEFTPADDING",(1,0),(1,0),4),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("BACKGROUND",(0,0),(0,0),TEAL_DK)]))
    story.append(CondPageBreak(100*mm))
    story.append(KeepTogether([Spacer(1,6),inner,Spacer(1,8)]))
BOXKIND={"concept":(BLUE_BG,BLUE_BAR,"CONCEPT"),"senior":(PURP_BG,PURP_BAR,"◆ HOW A SENIOR READS THIS"),
         "lesson":(GREEN_BG,GREEN_BAR,"✓ THE LESSON"),"pitfall":(AMBER_BG,AMBER_BAR,"! COMMON MISREADING"),
         "turn":(ROSE_BG,ROSE_BAR,"✎ YOUR TURN"),"kill":(ROSE_BG,ROSE_BAR,"✗ CAUGHT BY THE PROTOCOL"),
         "why":(BLUE_BG,BLUE_BAR,"? WHY THIS EXISTS"),"recap":(SLATE_BG,SLATE_BAR,"⟲ RECAP")}
def box(kind,title,paras):
    bg,bar,label=BOXKIND[kind]
    flow=[Paragraph(label+(f" — {title}" if title else ""),S["boxh"])]
    for p in paras: flow.append(Paragraph(p,S["boxb"]))
    inner=Table([[flow]],colWidths=[None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),bg),
        ("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("LINEBEFORE",(0,0),(0,-1),3,bar)]))
    story.append(KeepTogether([inner,Spacer(1,8)]))
def mathbox(title,lines,note=None):
    flow=[Paragraph("∑ THE NUMBERS"+(f" — {title}" if title else ""),S["boxh"])]
    for ln in lines: flow.append(Paragraph(ln.replace(" ","&nbsp;") or "&nbsp;",S["mono"]))
    if note: flow.append(Spacer(1,4)); flow.append(Paragraph(note,S["boxb"]))
    inner=Table([[flow]],colWidths=[None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),SLATE_BG),
        ("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
        ("LINEBEFORE",(0,0),(0,-1),3,SLATE_BAR)]))
    story.append(KeepTogether([inner,Spacer(1,8)]))
def diagram(title,lines,small=False):
    flow=[]
    if title: flow.append(Paragraph(title,S["boxh"]))
    st=S["monos"] if small else S["mono"]
    for ln in lines: flow.append(Paragraph(ln.replace(" ","&nbsp;") or "&nbsp;",st))
    inner=Table([[flow]],colWidths=[None])
    inner.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#fcfcfd")),
        ("BOX",(0,0),(-1,-1),0.6,colors.HexColor("#d1d5db")),
        ("LEFTPADDING",(0,0),(-1,-1),10),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
    story.append(KeepTogether([inner,Spacer(1,8)]))
def table(headers,rows,widths):
    data=[[Paragraph(h,S["th"]) for h in headers]]
    for r in rows: data.append([Paragraph(c,S["tdb"] if i==0 else S["td"]) for i,c in enumerate(r)])
    t=Table(data,colWidths=widths,repeatRows=1)
    stl=[("BACKGROUND",(0,0),(-1,0),TBL_HEAD),("VALIGN",(0,0),(-1,-1),"TOP"),
         ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
         ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
         ("LINEBELOW",(0,0),(-1,-1),0.4,colors.HexColor("#e5e7eb"))]
    for i in range(1,len(data)):
        if i%2==0: stl.append(("BACKGROUND",(0,i),(-1,i),TBL_ALT))
    t.setStyle(TableStyle(stl)); story.append(KeepTogether([t,Spacer(1,8)]))
def page(canvas, doc):
    canvas.saveState(); canvas.setFont("Helvetica",8); canvas.setFillColor(GREY)
    canvas.drawString(20*mm, 12*mm, "Diffusion-ASR — Benchmarking, Taught From Zero")
    canvas.drawRightString(A4[0]-20*mm, 12*mm, f"p. {doc.page}")
    canvas.setStrokeColor(colors.HexColor("#e5e7eb")); canvas.setLineWidth(0.5)
    canvas.line(20*mm, 16*mm, A4[0]-20*mm, 16*mm); canvas.restoreState()
def build(title):
    doc=BaseDocTemplate(OUT,pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=18*mm,
                        bottomMargin=20*mm,title=title)
    doc.addPageTemplates([PageTemplate(id="all",
        frames=[Frame(20*mm,20*mm,A4[0]-40*mm,A4[1]-38*mm,id="f")],onPage=page)])
    doc.build(story); print("wrote",OUT)
W=A4[0]-40*mm

# ═══════════════════════════════════════════════════════════════════════ COVER
story.append(Paragraph("DIFFUSION-ASR — TEACHING EDITION",S["kicker"]))
story.append(Paragraph("Benchmarking, Taught From Zero",S["title"]))
story.append(Paragraph("How to measure a speech recognition system against nine others so the "
 "comparison actually means something — and how to read the resulting table without fooling "
 "yourself. Every term is taught before it is used; no prior machine learning assumed.",S["sub"]))
sp(6)
table(["What this document is","In one line"],
 [["The subject","Nine external ASR systems plus ours, measured on one protocol"],
  ["The two metrics","<b>WER</b> (how accurate) and <b>RTF</b> (how fast)"],
  ["The test set","LibriSpeech test-clean — all 2,620 clips, 53,029 words, no subsets"],
  ["Our headline","<b>4.579 WER</b> at RTF 0.0784, trained on 100 hours of speech"],
  ["The real lesson","Protocol beats numbers. Most of this document is about measuring honestly"]],
 [42*mm,None])
box("why","Why a benchmark document deserves a teaching edition",
 ["It is easy to produce a table of numbers. It is hard to produce one that is <i>true</i> — where "
  "every system got a fair run, the metric measures what it claims, and the reader is told what the "
  "table hides.",
  "This document is unusual because it says out loud where it is weak: which figures are optimistic "
  "and by how much, which cannot be reproduced, and which comparisons are not apples-to-apples. "
  "Learning to write that kind of table is more valuable than any single number in it.",
  "Several caveats you will meet were found by auditing this very document and re-measuring. Each "
  "one is taught here alongside the mistake that produced it."])
box("senior","How to read this",
 ["Parts 1-3 contain almost no results. They teach the metrics and the protocol. If you only read "
  "one part, read <b>Part 3</b> — it is the transferable skill.",
  "<b>YOUR TURN</b> boxes ask you to predict before being told. <b>COMMON MISREADING</b> boxes flag "
  "conclusions that look obvious and are wrong — every one was a real mistake made on this project."])
pb()

# ════════════════════════════════════════════════════════════ CONTENTS
banner("","What is taught, in order")
table(["Part","Topic","What you will be able to do afterwards"],
 [["1","The two metrics","Define WER and RTF exactly, and say what each hides"],
  ["2","The system","Describe what is being measured, down to the parameter counts"],
  ["3","The protocol","Design a fair measurement — and spot an unfair one"],
  ["4","The competitors","Read a nine-system table and know which comparisons are legitimate"],
  ["5","Our results","Read a speed/accuracy frontier and pick an operating point"],
  ["6","Reading honestly","Interrogate a 'wins' table, including your own"],
  ["7","Lessons","Carry the method to any benchmark you build"],
  ["—","Glossary","Every term, one line each"]],
 [14*mm,40*mm,None])
pb()

# ═══════════════════════════════════════════════════ PART 1 THE METRICS
banner("1","The two metrics — defined exactly, and what each hides")
body("A speech recognition system is judged on two things that pull against each other: how "
     "<b>accurate</b> it is, and how <b>fast</b>. This part teaches both from nothing. It contains "
     "no results.")

h2("1.1  What a benchmark is actually for")
q("Question: why not just report one system's accuracy and be done?")
body("Because a number alone is meaningless. \"4.6% word error rate\" tells you nothing until you "
     "know what audio it was measured on, how the text was compared, and what else scores on the "
     "same footing. A <b>benchmark</b> is the apparatus that makes numbers comparable: one dataset, "
     "one scoring rule, one timing protocol, applied identically to every system.")
box("concept","The single idea this whole document rests on",
 ["<b>A benchmark measures a protocol as much as it measures a system.</b> Change the audio, the "
  "text normalisation, or the timing span, and every number moves — sometimes by more than the "
  "differences you are trying to detect.",
  "So the protocol must be fixed first, written down, and applied without exception. When you read "
  "someone's benchmark, the protocol section is the part that tells you whether to believe the "
  "table."])

h2("1.2  Accuracy — Word Error Rate")
q("Question: the system produced a sentence. How wrong is it, as a number?")
body("Two pieces of text are compared: the <b>reference</b> (what was truly said) and the "
     "<b>hypothesis</b> (what the system wrote). Line them up, and every mismatch is one of three "
     "kinds:")
table(["Error type","What happened","Example (reference → hypothesis)"],
 [["Substitution","A word replaced by a different word","\"fevered\" → \"fever\""],
  ["Deletion","A word is missing entirely","\"fifty thousand dollars\" → \"fifty thousand\""],
  ["Insertion","A word appears that was never said","\"the state\" → \"the a state\""]],
 [32*mm,54*mm,None])
mathbox("Word Error Rate",
 ["            substitutions + deletions + insertions",
  "   WER  =  ───────────────────────────────────────  x 100",
  "                  words in the reference"],
 "A percentage. <b>Lower is better.</b> WER 4.6 means roughly one word in twenty-two is wrong.")
box("concept","Why the denominator is the reference",
 ["It is the number of words truly spoken. This closes an escape route: a system that deletes half "
  "the sentence produces a shorter hypothesis, and dividing by <i>that</i> would reward giving up. "
  "Dividing by the reference means every missing word is counted against you.",
  "This is not hypothetical. In Part 5 you will meet a real case where one execution path quietly "
  "dropped trailing words on 32 clips — and WER caught it precisely because deletions count."])
h3("The normalizer — the least glamorous, most important detail")
body("Before comparing, both sides pass through a fixed program called a <b>text normalizer</b>: it "
     "lowercases, strips punctuation, and standardises forms like \"Mister\"/\"Mr\" and "
     "\"$50\"/\"fifty dollars\".")
body("Without it a system could be punished for writing digits instead of words — which is a "
     "formatting difference, not a recognition error. This project uses OpenAI Whisper's "
     "<code>EnglishTextNormalizer</code> on <b>both</b> sides, for every system, always.")
box("pitfall","\"Their paper says 2.0 and we measured 2.4, so they exaggerated\"",
 ["Maybe — or you used a different normalizer, a different subset, or different audio. Any of those "
  "moves the number by more than the gap you are inspecting.",
  "The only honest comparison is one where you controlled all three. That is why this project "
  "re-measures every competitor itself rather than copying published figures, and keeps published "
  "numbers in a separate section that never mixes with measured ones."])

h2("1.3  Speed — Real-Time Factor")
q("Question: how do you compare the speed of systems on different hardware, on clips of different length?")
body("You cannot use raw seconds — a 3-second clip and a 30-second clip are not comparable. So speed "
     "is expressed as a <b>ratio</b>: processing time divided by the duration of the audio.")
mathbox("Real-Time Factor",
 ["            seconds of processing",
  "   RTF  =  ───────────────────────",
  "            seconds of audio",
  "",
  "   RTF = 1.0   →  takes exactly as long as the recording lasts",
  "   RTF = 0.10  →  ten times faster than real time",
  "   RTF = 2.0   →  twice as slow as listening to it"],
 "<b>Lower is faster.</b> RTF 0.10 means one hour of audio is transcribed in six minutes.")
body("Because \"lower is better\" reads awkwardly beside WER, the reciprocal is often shown too:")
mathbox("RTFx — the same fact, flipped",
 ["   RTFx  =  1 / RTF",
  "",
  "   RTF 0.0784  →  RTFx 12.7   (12.7x faster than real time)",
  "   RTF 0.0167  →  RTFx 59.8"],
 "<b>Higher is faster.</b> This project reports RTF as the primary unit and RTFx for readability.")
box("concept","Sum before dividing — a small choice with real consequences",
 ["There are two ways to average RTF over many clips: compute RTF per clip and average those, or "
  "add up all the processing time and all the audio time and divide once.",
  "This project does the second. It means long clips carry proportionally more weight — which "
  "matches what a user experiences when transcribing a long recording. Per-clip averaging would let "
  "many short clips dominate the score.",
  "Neither is wrong, but they give different numbers, so the choice must be stated. This document "
  "states it."])

h2("1.4  Two axes that cannot be collapsed")
q("Question: system A is more accurate, system B is faster. Which is better?")
body("Neither. That question has no answer without knowing what you need. A benchmark with two axes "
     "produces not a ranking but a <b>frontier</b>: the set of systems that are not beaten on both "
     "axes at once.")
diagram("The shape of a two-axis result (schematic)",
 ["   accuracy",
  "   (better)",
  "      ▲",
  "      │   A                       A is most accurate, slow",
  "      │      B",
  "      │          C                C is a middle trade",
  "      │                D",
  "      │                     E     E is fastest, least accurate",
  "      └────────────────────────▶  speed (better)",
  "",
  "   A, B, C, D, E are all on the frontier: none is beaten on BOTH axes.",
  "   A system sitting below-left of another is beaten on both, and is simply worse."])
box("senior","What a frontier changes about how you argue",
 ["If your system is on the frontier, the honest claim is \"it occupies this region of the "
  "trade-off\" — not \"it is better\". Claiming superiority requires being better on one axis "
  "without being worse on the other.",
  "In Part 6 you will see this document name four systems that beat ours on <b>both</b> axes, and "
  "print their numbers. That is what a frontier argument obliges you to do: you do not get to "
  "quietly omit the systems that dominate you."])
box("turn","Predict, before Part 4",
 ["Our system trained on <b>100 hours</b> of speech. The competitors are general-purpose systems "
  "trained on hundreds of thousands to millions of hours.",
  "Write down: (a) roughly what WER gap do you expect between ours and the best competitor? "
  "(b) do you expect ours to be faster or slower? Both are answered in Parts 4 and 5."])
pb()

# ═════════════════════════════════════════════════ PART 2 THE SYSTEM
banner("2","The system being measured")
body("Before results, you need to know exactly what \"ours\" refers to. This part is also where "
     "several genuinely instructive subtleties live.")

h2("2.1  The four pieces")
diagram("The pipeline, in data-flow order",
 ["   ┌─────────────────────────┐",
  "   │  ENCODER                │  FROZEN   186.4 M",
  "   │  audio tower of         │  audio ──▶ 1024-d frames at 12.5 Hz",
  "   │  Qwen3-ASR-0.6B         │",
  "   └───────────┬─────────────┘",
  "               ▼",
  "   ┌─────────────────────────┐",
  "   │  ADAPTER                │  TRAINED    5.3 M",
  "   │  conv → linear → norm   │  translates audio features into",
  "   │  + learned gain         │  something a TEXT model will accept",
  "   └───────────┬─────────────┘",
  "               ▼",
  "   ┌─────────────────────────┐",
  "   │  DECODER                │  FROZEN   2.03 B",
  "   │  SDAR-1.7B-Chat-b32     │  a block-diffusion TEXT model",
  "   │  + LoRA                 │  TRAINED  139.5 M",
  "   └───────────┬─────────────┘",
  "               ▼",
  "           transcript"])
body("Only the adapter and the LoRA are trained: <b>144.7 M of 2.36 B, or 6.1%</b>. The decoder is a "
     "text model that never sees audio — the adapter's whole job is to disguise audio features as "
     "something it will read.")
box("concept","Frozen versus trained, and why so little is trained",
 ["<b>Frozen</b> means the parameters are used exactly as they came and never updated. "
  "<b>Trained</b> means they are.",
  "Training the full decoder would mean updating billions of numbers, needing vastly more data and "
  "compute, and risking destruction of the language ability it already has. Training 6.1% is cheap, "
  "fast, and leaves the pretrained knowledge intact.",
  "<b>LoRA</b> (Low-Rank Adaptation) is the technique: freeze a big weight matrix, learn a small "
  "detour beside it, and add the two. Margin notes instead of rewriting the book."])

h2("2.2  A lesson in reading model names")
q("Question: the encoder comes from a model called 'Qwen3-ASR-0.6B'. So it is 0.6 billion parameters?")
body("<b>No.</b> And this is worth teaching carefully, because it is exactly the kind of thing that "
     "silently corrupts a parameter-efficiency claim.")
table(["What the name says","What is actually there"],
 [["Qwen3-ASR-<b>0.6B</b>","The full checkpoint is <b>782 M</b>. We instantiate only its audio tower: <b>186.4 M</b>. The \"0.6B\" names the 596 M <i>text decoder</i> — the part we discard"],
  ["SDAR-<b>1.7B</b>","Measured total is <b>2.03 B</b>. SDAR unties its input embedding from its output layer, adding a second 311 M table over the 1.72 B tied base"]],
 [42*mm,None])
box("senior","Notice which direction each error runs",
 ["The encoder is <b>smaller</b> than its name suggests — that shrinks the total and makes our "
  "trained fraction look <i>worse</i>.",
  "The decoder is <b>larger</b> than its name suggests — that grows the total and makes our trained "
  "fraction look <i>better</i>.",
  "A reviewer will scrutinise the second one, because an inflated denominator in an efficiency claim "
  "looks like a thumb on the scale. The defence is that both causes are mechanical and checkable "
  "from the model configs — which is why the document states both explicitly rather than quoting "
  "round numbers from names."])
box("lesson","The rule",
 ["<b>Count parameters from the loaded model, never from the name.</b> Names follow marketing and "
  "historical convention; they routinely quote a backbone size, a non-embedding count, or a "
  "component you do not use.",
  "The related rule: <b>count what you instantiate.</b> We discard 596 M of that encoder checkpoint, "
  "so it does not appear in our totals — the same convention SLAM-ASR uses when it reports "
  "Whisper-large as 634.9 M rather than 1.55 B."])

h2("2.3  How it was trained — and the contamination guard")
table(["Stage","Data","What it produces"],
 [["1 — CTC grounding","LibriSpeech train-clean-100 (100 h)","An adapter whose outputs already align to text"],
  ["2 — SFT","Same 100 h","The shipped adapter (average of epochs 25–30)"],
  ["3 — LoRA","Same 100 h","Decoder LoRA (average of epochs 22–25)"],
  ["4 — Text pass","OpenSLR-11 LibriSpeech LM text","A second LoRA, blended 50/50 with stage 3"]],
 [34*mm,46*mm,None])
body("<b>Total speech exposure: 100 hours.</b> Hold on to that number — it is the single most "
     "important context for every comparison in Part 4.")
box("concept","Contamination — what it is, and why stage 4 needs a guard",
 ["<b>Contamination</b> is when material from your evaluation set leaks into training. The model "
  "then partly <i>remembers</i> the test rather than generalising to it, and your score is fiction.",
  "Stage 4 trains on the LibriSpeech LM text corpus — which is drawn from the <b>same Project "
  "Gutenberg pool as the evaluation audio</b>. That is a genuine risk: without care, the model could "
  "be trained on the very sentences it is later tested on.",
  "The guard: every sentence is checked against the test and dev books, and those are excluded "
  "before training. The document states this explicitly rather than hoping nobody notices — because "
  "a reader who discovers the shared source themselves will assume the worst."])
box("senior","Why saying it out loud is the right call",
 ["The exclusion was implemented correctly. The temptation is to say nothing, since there is no "
  "problem to report.",
  "But a reviewer who spots that the LM corpus and the audio share a source has found, from their "
  "point of view, an undisclosed contamination risk. Disclosing it first — with the guard attached — "
  "converts a potential scandal into evidence of care. <b>Disclose the risk you handled, not just "
  "the ones you could not.</b>"])

h2("2.4  How it decodes — the speed dial")
body("The decoder does not write left to right. It fills a <b>block</b> of positions at once, making "
     "several refinement passes over that block, committing any position whose probability exceeds "
     "<b>0.99</b>, then moving on. Blocks see earlier blocks but not later ones; inside a block, "
     "positions see each other.")
body("Three mechanisms guarantee a block always finishes:")
table(["Mechanism","When it fires","What it does"],
 [["Progress guarantee","A pass commits nothing","Commits the most confident position anyway, ignoring the threshold"],
  ["EOS guard (0.90)","An end-of-sentence token is a candidate","Blocks it from committing unless it is 90% probable — stops premature truncation"],
  ["Force-fill","Passes run out with blanks left","Fills each remaining position with its best guess, no threshold"]],
 [36*mm,44*mm,None])
body("<b>Block width is the speed dial.</b> Wider blocks decide more positions at once, so decoding "
     "is faster — but each position is decided with less settled context around it, so accuracy "
     "tends to drop. Part 5 measures exactly that trade.")
box("turn","Predict the shape of the dial",
 ["Block widths 4, 8, 16 and 32 were all measured. Sketch what you expect: how much speed does "
  "doubling the block buy, and how much accuracy does it cost?",
  "Specifically — do you expect the cost to be roughly even per doubling, or concentrated somewhere? "
  "Part 5 has the answer and it is not evenly spread."])
pb()

# ═══════════════════════════════════════════════ PART 3 THE PROTOCOL
banner("3","The protocol — how to measure so the number means something")
body("This is the transferable part of the document. Everything here applies to any benchmark you "
     "ever build.")

h2("3.1  The seven steps")
table(["#","Step","Why it is done this way"],
 [["1","Load the audio; duration = samples ÷ 16,000","The true length, never an estimate from file size or frame count"],
  ["2","Synchronize the GPU, then start the timer","GPU work is asynchronous — without a sync you time the <i>queuing</i>, not the work"],
  ["3","Run the complete pipeline on one clip","Features → model → decoding → text. Batch 1, single stream"],
  ["4","Synchronize, stop the timer","Same reason as step 2, at the other end"],
  ["5","Exclude the first 10 clips from timing","Hardware warm-up. Their transcripts still count toward WER"],
  ["6","Model loading happens before the timer","It is a one-time cost, not part of transcription speed"],
  ["7","Sum all processing, sum all audio, then divide","Long clips carry proportional weight (Part 1.3)"]],
 [8*mm,54*mm,None])
box("concept","Why GPU synchronisation is not optional",
 ["A GPU runs work asynchronously: your program hands it a job and carries on immediately, before "
  "the job is done. If you stop the clock at that moment you measure how long it took to <i>ask</i>, "
  "not how long the work took.",
  "Synchronising forces the program to wait until the GPU has actually finished. Forgetting this is "
  "one of the most common ways published speed numbers become nonsense — and the resulting figures "
  "are impossibly good, which is the tell."])
box("concept","Why warm-up clips are excluded from timing but not from accuracy",
 ["The first few clips are slow for reasons that have nothing to do with the model: memory "
  "allocators settling, kernels being compiled and cached, the GPU clocking up. Including them "
  "would measure startup, not steady-state speed.",
  "But their <b>transcripts are still scored</b>. Dropping them from WER would be quietly evaluating "
  "on a smaller set — and choosing which clips to skip is exactly the kind of freedom that lets a "
  "number drift upward. Timing excludes them; accuracy does not."])

h2("3.2  The hardest part: what belongs inside the timed span?")
q("Question: a system has several stages. Which of them does the stopwatch cover?")
body("Every stage the user waits for. This project times: featurization → encoder → adapter → "
     "decoder → detokenization. It excludes reading the audio file from disk, and excludes model "
     "loading.")
body("But there is a subtlety here that this document handles unusually well, and it is worth "
     "teaching in full because it is the kind of thing that quietly inflates results.")
h3("Composed timing versus contiguous timing")
body("Every competitor is timed inside a <b>single</b> call: audio in, text out, one stopwatch. Our "
     "system was originally timed differently — the encoder in one pass, the decoder in another, "
     "with the two added together per clip.")
body("The stages covered are identical. But two things are lost:")
bullets(["The <b>handoff</b> between the two stages is never timed.",
         "Neither pass runs with the other model resident on the GPU, so each enjoys memory and "
         "cache conditions the real pipeline would not have."])
body("So the summed figure is a <b>lower bound</b> — optimistic. The document then does the "
     "important thing: it measures the gap rather than hand-waving it.")
table(["Timing method","RTF","RTFx"],
 [["Composed (two passes, summed)","0.0784","12.7"],
  ["<b>Contiguous (one process, both models resident)</b>","<b>0.0857</b>","<b>11.7</b>"]],
 [72*mm,24*mm,None])
mathbox("The correction",
 ["   composed    0.0784",
  "   contiguous  0.0857",
  "   ─────────────────────",
  "   the composed figure is optimistic by 9.3%"],
 "Every end-to-end RTF and every speed multiple derived from it carries that bias. Decoder RTF and "
 "all WERs are unaffected.")
box("senior","What makes this handled well",
 ["The easy path is to say \"the difference is probably small\" and move on. That sentence has no "
  "content — it is a guess wearing the clothes of an estimate.",
  "Instead the gap was measured, and it turned out to be 9.3% — enough to change a headline claim: "
  "against Qwen3-ASR the block-4 speed advantage is <b>1.27× contiguous</b>, not the 1.39× the "
  "composed number implies. Still an advantage, materially smaller.",
  "<b>If you cannot eliminate a bias, measure it and publish its size.</b> A stated bias is a "
  "caveat; an unstated one is an error."])
box("kill","A measurement bug found by re-measuring",
 ["The first contiguous run reported <b>21%</b> overhead. That number was wrong: the measuring "
  "script moved data from GPU to CPU and straight back on every clip — a pointless round trip that "
  "existed only in the measurement code, not in the system.",
  "Removing it gave 9.3%. <b>Half the apparent overhead was the instrument, not the thing being "
  "measured.</b>",
  "The lesson is general and uncomfortable: when a measurement produces a surprising number, suspect "
  "the measurement first. Had 21% been published, it would have made our own system look worse than "
  "it is — and would have been very hard to catch later."])

h2("3.3  What the protocol deliberately does not do")
body("A good protocol section states its own limits. This one names four.")
table(["Limitation","What it means","Why it matters"],
 [["Batch 1 only","One clip at a time, never batched","This is honest <b>latency</b>. But batch-1 also favours parallel-block decoding, since it leaves the GPU underfilled for autoregressive systems. Under batching the ordering changes materially"],
  ["No confidence intervals","No error bars anywhere","Differences below ~0.1 WER (≈50 word errors) must be read as <b>ties</b>, not orderings"],
  ["Single timing run","Each configuration timed once","Observed run-to-run variation on this hardware has reached 20%"],
  ["Asymmetric sweeping","Ours is a swept frontier; competitors get one configuration each","Competitor frontiers were never measured and would move these comparisons"]],
 [34*mm,40*mm,None])
box("pitfall","\"4.597 beats 4.645, so the engine is better at block 8\"",
 ["No. That is 0.048 WER — about 25 word errors in 53,029. With no confidence interval, and a single "
  "run, the honest statement is <b>tie</b>.",
  "Learning to say \"these are indistinguishable\" instead of ranking every pair is one of the most "
  "valuable habits in this work. Most tables you will read in the wild rank pairs that are ties."])
box("senior","Why naming your own limits strengthens a document",
 ["Every limitation above is something a hostile reviewer would raise. Raising them yourself does "
  "three things: it proves you understand your own measurement, it removes the reviewer's best "
  "material, and it tells the reader exactly how far to trust each number.",
  "The alternative — a table with no caveats — reads as either naive or evasive. Neither is the "
  "impression you want."])
pb()

# ═════════════════════════════════════════════ PART 4 THE COMPETITORS
banner("4","The competitors — nine systems, one protocol")
body("All nine were run by this project, on the same audio, with the same scoring and timing. No "
     "published numbers appear in this table.")
table(["System","Decoder type","WER %","RTF","RTFx"],
 [["Qwen3-ASR-1.7B","autoregressive (LLM)","<b>1.601</b>","0.1088","9.2"],
  ["Parakeet-TDT-0.6B-v2","autoregressive (TDT)","1.693","<b>0.0075</b>","133.2"],
  ["Parakeet-TDT-0.6B-v3","autoregressive (TDT)","1.929","0.0075","134.1"],
  ["Whisper large-v3","autoregressive","2.020","0.1087","9.2"],
  ["VibeVoice-ASR (9B)","autoregressive","2.057","0.1850","5.4"],
  ["faster-whisper large-v3","autoregressive (CTranslate2)","2.199","0.0363","27.5"],
  ["Distil-Whisper large-v3.5","autoregressive","2.372","0.0132","75.5"],
  ["SenseVoiceSmall","non-autoregressive (CTC-style)","3.130","0.0076","131.7"],
  ["Whisfusion","diffusion","9.014","0.0166","60.2"]],
 [44*mm,42*mm,18*mm,17*mm,None])

h3("The three decoder families in that table")
table(["Family","How it writes text","Speed consequence"],
 [["Autoregressive","One token at a time, each conditioned on all previous","Slowest per token — the sequence cannot be parallelised"],
  ["CTC-style / non-autoregressive","All positions at once, independently","Very fast; weaker at modelling word context"],
  ["Diffusion","Blocks of positions, refined over several passes","In between — parallel within a block, sequential across blocks"]],
 [42*mm,52*mm,None])
body("Our system is in the third family, and Whisfusion is the only other public-weights system "
     "there — which is why it recurs as the closest comparison in Part 6.")

h2("4.1  Calibration — how you know the harness is not broken")
q("Question: you measured nine systems. How do you know your measuring apparatus is correct?")
body("You check it against systems whose scores are already public. If your harness reproduces "
     "published figures for models you did not build, it is probably measuring correctly.")
table(["System","Published","This harness measured"],
 [["Qwen3-ASR","1.63","1.601"],
  ["Parakeet-TDT-0.6B-v2","1.69 (leaderboard)","1.693"],
  ["Distil-Whisper large-v3.5","2.37","2.372"],
  ["Whisfusion (aggregate RTF)","0.0165","0.0166"]],
 [58*mm,34*mm,None])
box("lesson","Calibration is the cheapest credibility you can buy",
 ["Four independent reproductions, three of them within 0.03 WER. That is strong evidence the "
  "dataset, the normalizer, and the scoring are all correct — because a mistake in any of them "
  "would show up as a systematic offset on <i>every</i> system, including these.",
  "<b>Always include a calibration check.</b> Without one, a reader has no way to distinguish "
  "\"this system scores 4.6\" from \"this harness scores everything 0.5 too high\".",
  "It also protects you. If your harness is subtly wrong, you would much rather find out from a "
  "known model than after publishing."])
box("senior","What calibration does NOT prove",
 ["It validates the accuracy pipeline — dataset, normalizer, scorer. It says nothing about whether "
  "your <b>timing</b> is fair, because published RTF figures use wildly different conventions "
  "(different hardware, batching, engines, timed spans).",
  "That is why Part 5 of the source document keeps published speed claims in a separate table with "
  "their conventions spelled out, and never lets them into the measured comparison."])
pb()

# ═══════════════════════════════════════════════ PART 5 OUR RESULTS
banner("5","Our results — reading a speed/accuracy frontier")
body("Our system has a width dial. Each setting was measured twice — the same weights, executed two "
     "different ways.")

h2("5.1  What an inference engine is")
q("Question: the same model appears twice in the table. What is the difference?")
table(["Path","What it is","Characteristics"],
 [["PyTorch loop","Our own decoding code, plain PyTorch","Recomputes the full sequence at every refinement pass, no caching. Every accuracy number elsewhere in the repository uses this path"],
  ["LMDeploy engine","The same weights loaded into a production inference server","Fused kernels, cached attention state, an optimised scheduler"]],
 [30*mm,44*mm,None])
box("concept","Why an inference engine is faster with identical weights",
 ["It is not a different model — the arithmetic result should be the same. It is better "
  "<i>plumbing</i>: operations merged so intermediate results never leave the chip, previously "
  "computed attention state reused instead of recomputed, and work scheduled to keep the GPU busy.",
  "The right expectation is therefore: <b>same accuracy, more speed.</b> When accuracy differs "
  "between the two, something is misconfigured — and Part 5.4 is exactly that story."])

h2("5.2  The frontier")
table(["Setting","Path","WER %","decoder RTF","end-to-end RTF","RTFx"],
 [["block 4, 4 steps","PyTorch loop","<b>4.579</b>","0.0767","0.0784","12.7"],
  ["block 8, 8 steps","PyTorch loop","4.645","0.0566","0.0583","17.1"],
  ["block 16, 16 steps","PyTorch loop","4.671","0.0518","0.0535","18.7"],
  ["block 32, 24 steps","PyTorch loop","4.997","0.0435","0.0452","22.1"],
  ["block 4","LMDeploy engine","4.597","0.0512","0.0528","18.9"],
  ["block 8","LMDeploy engine","4.643","0.0295","0.0311","32.1"],
  ["block 16","LMDeploy engine","4.697","0.0202","0.0218","45.9"],
  ["block 32","LMDeploy engine","<b>5.103</b>","0.0151","0.0167","59.8"]],
 [30*mm,28*mm,17*mm,22*mm,26*mm,None])
body("The whole span is <b>4.7× speed for 0.52 WER</b>. But the trade is not evenly distributed — "
     "and that is the useful finding:")
table(["Widening step","Speed gained","WER cost"],
 [["block 4 → 8","1.34×","+0.066"],
  ["block 8 → 16","1.09×","+0.026"],
  ["block 16 → 32","1.18×","+0.326"]],
 [40*mm,32*mm,None])
box("lesson","How to pick an operating point",
 ["Widening stops paying above block 8: the 8 → 16 step buys almost no speed, and the 16 → 32 step "
  "costs five times the accuracy of the two steps before it combined.",
  "<b>Block 4 is the operating point</b> — the most accurate setting, and only 1.7× slower than the "
  "widest. The dial simply does not offer enough speed to justify giving up accuracy here.",
  "This is what a frontier is <i>for</i>: not to find \"the best\" setting, but to see where the "
  "exchange rate turns bad."])
box("turn","Check against your Part 2.4 prediction",
 ["You sketched how the cost would distribute. The answer: two cheap doublings, then a step that "
  "costs more than both together.",
  "Why might that be? Consider what a block of 32 means — 32 positions decided with only each "
  "other for context, versus 4 positions decided with far more settled text around them."])

h2("5.3  Reading a near-tie correctly")
body("Compare the two paths at each width:")
table(["Width","Engine","PyTorch loop","Difference"],
 [["block 4","4.597","4.579","+0.018"],
  ["block 8","4.643","4.645","−0.002"],
  ["block 16","4.697","4.671","+0.026"],
  ["block 32","5.103","4.997","<b>+0.106</b>"]],
 [26*mm,26*mm,32*mm,None])
body("The first three are ties. At block 4 the two paths differ by <b>10 word errors in 53,029</b>; "
     "at block 8 the engine is nominally ahead. Neither is meaningful — recall Part 3.3: below "
     "~0.1 WER, read ties.")
body("Block 32 is different: +0.106 is around 56 errors, and it has a specific, findable cause.")

h2("5.4  The block-32 gap — a worked diagnosis")
body("This is a good example of how to investigate a difference rather than accept it. Instead of "
     "asking <i>how big</i>, ask <i>what kind</i>.")
mathbox("Decomposing the 56 extra errors",
 ["   substitutions :   -3     the engine picks BETTER tokens",
  "   deletions     :  +55     the engine LOSES words",
  "   insertions    :   +4",
  "",
  "   words emitted :  -52     the engine writes shorter transcripts"],
 "Substitutions going the <i>other way</i> is the clue: this is not a quality problem. Something is "
 "cutting transcripts short.")
table(["Differing clips","Count","Deletion surplus"],
 [["Engine emits fewer words","32","<b>+63</b>"],
  ["Same length","111","+3"],
  ["Engine emits more","17","−11"]],
 [52*mm,20*mm,None])
body("<b>32 clips — 1.2% of the set — carry the entire gap</b>, losing 71 words between them. The "
     "111 same-length disagreements contribute essentially nothing.")
box("concept","The cause: a missing end-of-sequence guard",
 ["Recall Part 2.4: our PyTorch loop ships an <b>EOS guard at 0.90</b> — an end-of-sentence token "
  "may only commit if it is 90% probable. The engine has no equivalent; it cuts at the first EOS it "
  "sees.",
  "Block width sets the exposure. Each block offers <b>4</b> chances for a cheap EOS to slip through "
  "at block 4, but <b>32</b> at block 32 — eight times the opportunity per block.",
  "That predicts exactly what is observed: invisible at narrow widths, appearing only at 32. The "
  "mechanism and the width-dependence agree, which is what makes the diagnosis credible rather "
  "than a plausible story."])
box("lesson","How to investigate a gap",
 ["<b>1.</b> Decompose it. Substitutions, deletions and insertions fail for different reasons; the "
  "mix tells you which.",
  "<b>2.</b> Localise it. Is it spread across the set or concentrated? Here: 1.2% of clips.",
  "<b>3.</b> Find a mechanism that predicts the pattern you see — including where the effect is "
  "<i>absent</i>. A cause that explains block 32 but not block 4 would be a worse explanation."])

h2("5.5  Two settings that silently corrupted every earlier engine measurement")
body("Reproducing the engine rows requires two explicit settings. Neither is implied by the API, and "
     "both are worth knowing as a general warning.")
table(["Setting","What goes wrong without it","Cost"],
 [["<code>top_k=1</code>","<code>do_sample=False</code> looks like it selects greedy decoding. It does not — the config conversion leaves <code>top_k=50</code>, so the engine <b>randomly samples</b> from the 50 best tokens","4.828 → 4.688"],
  ["<code>temperature=1.0</code>","Temperature is applied to the logits <b>in place</b>, and the same tensor sets the commit threshold. At the default 0.8, a nominal 0.99 threshold actually fires at ≈0.975","4.688 → 4.597"]],
 [34*mm,None,22*mm])
body("Left at their defaults, block 4 measures <b>4.828</b> instead of 4.597 — a 0.23 WER penalty "
     "caused entirely by configuration.")
box("senior","The general lesson",
 ["The second defect is the nastier one. <b>Temperature is documented as a sampling control</b> — "
  "but here it silently moves a <i>decoding threshold</i>, on a path where nothing is being sampled "
  "at all.",
  "No amount of reading the API documentation would reveal that. It was found by reading the "
  "engine's source.",
  "The transferable rule: <b>when a system's behaviour surprises you, read its source, not its "
  "documentation.</b> And when you publish numbers from someone else's engine, state the exact "
  "settings — because defaults are not neutral."])
pb()

# ══════════════════════════════════════════════ PART 6 READING HONESTLY
banner("6","Reading the table honestly — including your own")
body("The final part of the source document is an exercise in arguing against yourself. This is "
     "where a benchmark either earns trust or loses it.")

h2("6.1  How to read a 'wins' table")
body("The document includes a table showing, for each of our settings, what it beats and by how "
     "much. Such tables are persuasive and easy to abuse, so read them with three questions.")
table(["Question","This document's answer"],
 [["Which systems were <b>excluded</b>?","Stated: only systems ours beats on at least one axis appear as columns"],
  ["Where are the excluded ones?","Printed with their numbers: Parakeet v2 (1.693 WER, RTF 0.0075), Parakeet v3 (1.929, 0.0075), Distil-Whisper (2.372, 0.0132), SenseVoiceSmall (3.130, 0.0076)"],
  ["Are the axes being mixed?","A cell may show a WER advantage <i>or</i> a speed multiple. They are not comparable and must not be accumulated"]],
 [44*mm,None])
box("pitfall","The trap in any wins table — including this one",
 ["Four systems beat ours on <b>both</b> axes simultaneously. They are faster <i>and</i> more "
  "accurate at every setting we offer. Those four are precisely the ones a filtered wins-table "
  "removes — the most decision-relevant comparisons.",
  "This document names them and prints their numbers immediately below the tables. That is the "
  "minimum honest treatment. A wins table without that line is telling you only the half of the "
  "story its author preferred."])

h2("6.2  The comparison the measurements actually support")
body("Now the context from Part 2.3 does its work.")
mathbox("The asymmetry that governs every comparison here",
 ["   this system        :        100 hours of speech",
  "   Whisper large-v3   :  ~5,000,000 hours",
  "   Qwen3-ASR          : ~40,000,000 hours  (reported)"],
 "Four to five <b>orders of magnitude</b>. Any comparison that ignores this is not a comparison of "
 "methods; it is a comparison of budgets.")
table(["Comparison","What the measurements support"],
 [["vs Whisfusion (the only other public diffusion ASR)","<b>49% lower WER</b> (4.579 vs 9.014), and at the widest engine setting comparable speed (0.0167 vs 0.0166) for 3.91 fewer WER points. Caveat printed at the claim: Whisfusion is ~0.2 B against our ~2.22 B — a capacity gap this does not control for"],
  ["vs Qwen3-ASR-1.7B (same size, same encoder family)","It leads on accuracy (1.601 vs 4.579) on ~40 M hours against our 100. We are faster at every setting — but its published vLLM figure (0.0148) is faster than any row here"],
  ["vs speed specialists (Parakeet, Distil)","They are faster than every LLM-decoder system here — ours and Qwen's alike"]],
 [46*mm,None])
box("senior","Notice what this section does",
 ["It concedes, in the authors' own voice, the two facts a hostile reader would hunt for: that "
  "Qwen's published engine figure beats every row here, and that the speed specialists beat "
  "everything in this class.",
  "Conceding your strongest counter-evidence first is not weakness. It is the only way the "
  "<i>rest</i> of your claims become credible — a reader who finds you hiding one thing assumes you "
  "are hiding others.",
  "It also disarms the objection. A reviewer who was going to raise it now has nothing to raise."])

h2("6.3  What the honest headline is")
box("lesson","Stating this result without overclaiming",
 ["<b>Wrong:</b> \"Our system beats Whisper and Qwen3-ASR on speed.\" True on this protocol, but it "
  "invites the reader to accumulate a speed win against an accuracy loss, and it hides that batch-1 "
  "is the regime most favourable to us.",
  "<b>Right:</b> \"On 100 hours of speech and 6.1% trained parameters, a frozen text-diffusion "
  "decoder reaches 4.579 WER on test-clean — half the error of the only comparable diffusion system, "
  "at comparable speed — while remaining well behind systems trained on four orders of magnitude "
  "more audio.\"",
  "The second sentence is longer, less quotable, and the one you can defend in front of anyone."])
pb()

# ═══════════════════════════════════════════════════════ PART 7 LESSONS
banner("7","What to carry to any benchmark you build")
box("lesson","The method, in eight rules",
 ["<b>1. Fix the protocol before the numbers.</b> Dataset, normalizer, timing span — written down, "
  "applied without exception, stated in the document.",
  "<b>2. Calibrate against known results.</b> If your harness cannot reproduce published figures for "
  "models you did not build, it is not measuring what you think.",
  "<b>3. Never mix measured and published numbers.</b> Different conventions. Keep them in separate "
  "tables and spell out why each published figure cannot join the main one.",
  "<b>4. Count from the artifact, not the name.</b> Model names quote backbones, non-embedding "
  "counts, and components you may not even use.",
  "<b>5. If you cannot remove a bias, measure it.</b> \"Probably small\" is a guess; \"9.3%\" is a "
  "result. Publish the size.",
  "<b>6. Suspect the instrument first.</b> Half of one surprising measurement here was a bug in the "
  "measuring script, not the system.",
  "<b>7. Read the source, not the docs.</b> The temperature defect was invisible in the API and "
  "obvious in the code.",
  "<b>8. Name your own limits.</b> Batch-1 favours you; you have no confidence intervals; you swept "
  "your own system and not theirs. Say all three."])
box("why","The one-sentence version",
 ["<b>A benchmark's credibility comes from the caveats it volunteers, not the numbers it "
  "reports.</b> Anyone can produce a table. What makes it worth reading is evidence that the author "
  "tried hard to prove themselves wrong first."])
pb()

# ══════════════════════════════════════════════════════ GLOSSARY
banner("","Glossary — every term, one line")
table(["Term","Meaning"],
 [["Adapter","Small trained module translating encoder output for the decoder"],
  ["Autoregressive","Generating one token at a time, each conditioned on all previous"],
  ["Batch 1","Processing one clip at a time; measures latency, not throughput"],
  ["Block","A group of positions decoded together"],
  ["Calibration","Checking your harness reproduces known published results"],
  ["Commit threshold","Confidence required to fill a position; 0.99 here"],
  ["Contamination","Evaluation material leaking into training data"],
  ["Contiguous timing","Timing the whole pipeline in one span, one process"],
  ["Composed timing","Timing stages separately and summing them; a lower bound"],
  ["CTC-style","Non-autoregressive: all positions predicted independently"],
  ["Deletion","An error where a spoken word is missing"],
  ["Diffusion decoder","Generates in blocks refined over several passes"],
  ["End-to-end RTF","RTF covering the whole pipeline including feature extraction"],
  ["EOS guard","Rule blocking a low-confidence end-of-sentence token; 0.90 here"],
  ["Force-fill","Filling leftover blanks with best guesses, no threshold"],
  ["Frontier","Set of systems not beaten on both axes at once"],
  ["Frozen","Parameters used as-is, never updated"],
  ["Greedy decoding","Always taking the highest-scoring token; no randomness"],
  ["Hypothesis","The transcript a system produced"],
  ["Inference engine","Optimised serving runtime: fused kernels, caching, scheduling"],
  ["Insertion","An error where a word appears that was never spoken"],
  ["jiwer","The library used to compute word error rate"],
  ["LoRA","Low-Rank Adaptation: a small trained detour beside a frozen weight"],
  ["Normalizer","Fixed program standardising text before scoring"],
  ["Operating point","The configuration you actually ship"],
  ["Progress guarantee","Rule forcing at least one commit per refinement pass"],
  ["Reference","What was actually said — the ground truth"],
  ["RTF","Real-Time Factor: processing seconds ÷ audio seconds. Lower is faster"],
  ["RTFx","1/RTF. Higher is faster"],
  ["Substitution","An error where one word replaced another"],
  ["Sweep","Measuring many configurations to trace a trade-off curve"],
  ["Synchronize (GPU)","Waiting for asynchronous GPU work to finish before stopping a timer"],
  ["temperature","Scales logits; here it also silently moved the commit threshold"],
  ["test-clean","The held-out LibriSpeech set used for final reporting"],
  ["top_k","How many candidate tokens sampling may choose among; 1 means greedy"],
  ["Warm-up clips","Early clips excluded from timing but still scored for accuracy"],
  ["WER","Word Error Rate: (S + D + I) ÷ reference words, as a percentage"]],
 [42*mm,None])
sp(4)
cav("Source: docs/BENCHMARKS.md and the artifacts it cites. Every number in this document traces to "
    "that record. Personal teaching material — not for distribution.")

build("Benchmarking, Taught From Zero")
