#!/usr/bin/env python3
"""PLAN_B32_TEACHING.pdf — the block-32 campaign and the 100-hour scale-up, taught.

Teaching contract (same as RESEARCH_MASTERCLASS / PIPELINE_MASTERCLASS):
  Nothing is discussed before its components have been taught as their own topic.
  Part 1 is pure foundations — no plan step appears there. Part 2 teaches the evidence
  the plan is built on, each with the reasoning that produced it. Part 3 teaches the
  plan itself: every step, its price, and its pass condition. Part 4 is the failure log
  and current status. Every number traces to a stored artifact or the plan document;
  nothing is estimated silently.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak, KeepTogether, CondPageBreak)

OUT = "/Users/prita/diffusion-asr/PLAN_B32_TEACHING.pdf"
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
BOXKIND={"concept":(BLUE_BG,BLUE_BAR,"CONCEPT"),"senior":(PURP_BG,PURP_BAR,"◆ SENIOR THINKING"),
         "lesson":(GREEN_BG,GREEN_BAR,"✓ THE LESSON"),"pitfall":(AMBER_BG,AMBER_BAR,"! CAUTION"),
         "notebook":(ROSE_BG,ROSE_BAR,"✎ NOTEBOOK"),"kill":(ROSE_BG,ROSE_BAR,"✗ KILLED BY DATA"),
         "live":(AMBER_BG,AMBER_BAR,"◷ IN FLIGHT"),"why":(BLUE_BG,BLUE_BAR,"? WHY THIS EXISTS")}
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
    canvas.drawString(20*mm, 12*mm, "Diffusion-ASR — The Block-32 Campaign & the 100-Hour Plan, Taught")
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

# ══════════════════════════════════════════════════════════════════════ COVER
story.append(Paragraph("DIFFUSION-ASR",S["kicker"]))
story.append(Paragraph("The Block-32 Campaign &amp; the 100-Hour Plan, Taught",S["title"]))
story.append(Paragraph("Why the next phase of this project retrains the system around a wider "
 "decoding block, which evidence forced that choice, how each step is priced and gated, and "
 "why the 100-hour scale-up comes last. Written so every idea is taught before it is used.",
 S["sub"]))
sp(4)
table(["Where things stand","Number"],
 [["Champion (unbeaten)","<b>4.60</b> WER, full LibriSpeech test-clean, 2,620 clips"],
  ["Shipped serving config","4.78 WER at 7.0x real time (block 4)"],
  ["The candidate being campaigned for","block 32 — up to 35x real time, currently 6.99 WER"],
  ["The gap this campaign exists to close","2.21 WER points, decomposed in §2.1"],
  ["Money at risk before the kill gate","~$30 of a ~$65–70 total"]],
 [72*mm,None])
box("concept","How this document teaches, and why it is ordered this way",[
 "<b>Part 1 teaches components before anything uses them.</b> No plan step appears there. If "
 "you have never met a decoding block, a warm start, or a paired comparison, Part 1 introduces "
 "each as its own topic — and only then does Part 2 start reasoning with them.",
 "<b>Part 2 is the evidence.</b> Every design choice in the plan traces to a measurement. Each "
 "one is taught with the question that was asked, the trick that answered it, and the number.",
 "<b>Part 3 is the plan itself</b> — every step with its price and its pre-registered pass "
 "condition. <b>Part 4</b> is the failure log and where things stand right now.",
 "<b>Box legend.</b> <b>CONCEPT</b> teaches an idea needed for the next paragraph. "
 "<b>? WHY THIS EXISTS</b> gives the motivation before the mechanism. <b>◆ SENIOR THINKING</b> "
 "is the judgement call. <b>∑ THE NUMBERS</b> does arithmetic in the open. <b>! CAUTION</b> is "
 "a trap that actually caught someone here. <b>✗ KILLED BY DATA</b> is an idea that was tested "
 "and did not survive. <b>◷ IN FLIGHT</b> is unfinished and marked partial."])
box("lesson","The single sentence this document exists to support",[
 "The block-32 system is less accurate not mainly because 32 slots are hard to fill "
 "together, but because it is still wearing a translator trained for a different model — so "
 "the campaign's core move is one honest retraining, protected on both sides by cheap gates, "
 "and only after every recipe question is frozen does the expensive 100-hour run happen, once."])
pb()

# ══════════════════════════════════════════════════ PART 1
banner("PART 1","Foundations — every idea, taught before it is used")
body("No plan steps here. Five topics: the system, blocks and width, how training works, how "
 "warm starts work, and how measurement noise works. Everything in Parts 2 and 3 is built "
 "from these five.")

h2("1.1  The system in one diagram")
body("Someone speaks. Three components turn the sound into text. Two are frozen (never "
 "trained by us); the small parts between and on top of them are what we train — about 1% of "
 "the 2.3 billion total parameters.")
diagram("The pipeline",[
 "  audio (16 kHz waveform)",
 "    |",
 "  [ LISTENER  - frozen ]   Qwen3-ASR encoder: sound -> detailed numeric notes",
 "    |",
 "  [ TRANSLATOR - TRAINED ] ~5M-parameter adapter: rewrites the notes into",
 "    |                      the writer's native embedding language",
 "  [ WRITER    - frozen  ]  SDAR 1.7B diffusion language model, plus a thin",
 "    |                      TRAINED adjustment layer (LoRA)",
 "  text out"])
box("why","Why train so little of it",[
 "The frozen parts already know their jobs — the listener already hears, the writer already "
 "writes fluent English. What is missing is only the connection between them. Training just "
 "the connection is cheap, fast, and cannot damage what already works."])

h2("1.2  Blocks, width, and why width is speed")
h3("The topic: how a diffusion writer decodes")
body("An ordinary language model writes one word-piece at a time: 160 pieces cost 160 forward "
 "passes. Our writer instead grabs a <b>block</b> of empty slots, looks at all of them at "
 "once, and fills them over a few refinement passes — committing the slots it is most "
 "confident about first, then using those to work out the rest. Like a crossword: pencil in "
 "the letters you are sure of, and they help you solve the neighbours.")
body("The <b>width</b> of a block is how many slots it grabs at once. The <b>steps</b> dial "
 "is how many refinement passes each block gets. Width is decided at training time AND at "
 "decode time — and the two do not have to match, which becomes the key trick of §2.1.")
mathbox("Why wider = faster (a 160-piece transcript)",[
 "width  4:  40 blocks x 4 passes  = ~160 forward passes   (today: 7.0x real time)",
 "width 32:   5 blocks x 16 passes = ~80 passes, each doing far more work per pass",
 "                                                  (measured: up to 35x real time)"],
 "'7x real time' means seven seconds of audio transcribed in one second of compute. The "
 "whole reason block 32 is worth a campaign is this arithmetic — fewer, fatter steps.")

h2("1.3  How the translator is trained (the masking game)")
body("Training shows the model a transcript with some slots hidden (replaced by a special "
 "MASK token) and asks it to fill them from the audio and the visible neighbours. Which "
 "slots get hidden, how many, and when in training — that is the <b>recipe</b>. Every "
 "auditioning arm in Part 3 changes only this hiding recipe; nothing else.")
box("concept","The three training stages, in order",[
 "<b>Grounding (CTC):</b> a first cheap stage that forces the translator's output to actually "
 "track the audio, using a classic alignment loss. Measured earlier to be necessary "
 "(+0.266 WER when skipped, confidence interval excluding zero).",
 "<b>SFT:</b> the main stage — the masking game above, training the translator against the "
 "frozen writer.",
 "<b>LoRA:</b> a final thin adjustment layer on the writer itself, trained last."])

h2("1.4  Warm starts, and the one-way street of width")
body("A <b>warm start</b> means beginning training from an existing trained checkpoint "
 "instead of from random numbers. The campaign warm-starts every arm from the champion's "
 "SFT translator — so short auditions measure <i>improvement</i>, not <i>relearning from "
 "scratch</i>.")
box("concept","The width one-way street (measured, load-bearing)",[
 "A system TRAINED at width 32 decodes fine at every width from 4 to 64 (measured: 6.08 at "
 "width 4 up to 7.41 at width 64, no collapse anywhere).",
 "A system trained at width 4 COLLAPSES beyond width 4 — it starts returning empty output.",
 "So transfer runs wide→narrow, never narrow→wide. Two plan rules follow directly: any "
 "width curriculum must END at the deployment width, and the ship decision may shop across "
 "widths 8/16/32 because the one trained model serves them all."])

h2("1.5  Measurement — the part that decides everything else")
h3("The topic: why small test sets lie")
body("Our quick in-training check decodes 48 clips — about 960 words. At a ~13% error rate, "
 "pure chance moves that reading by about ±1 percentage point between checks. But the recipe "
 "differences we hunt are a few TENTHS of a point. Measuring tenths with a ±1-point "
 "instrument is measuring millimetres with a ruler marked in centimetres.")
mathbox("The wobble, computed by hand",[
 "48 clips  x ~20 words  = ~960 words scored",
 "binomial standard error at p=0.13:  sqrt(0.13 x 0.87 / 960) = 1.09 pp",
 "effects being hunted: 0.2 - 0.5 pp   ->  SMALLER than the instrument's own noise"],
 "This is not theory: four separate documented times, a small quick test ranked candidates "
 "one way and the full set reversed the order.")
box("concept","The three instruments, each with a permitted use",[
 "<b>48-clip probe</b> (noise ±1.09 pp): may only KILL disasters mid-training. Never ranks.",
 "<b>Paired-400</b> (noise ±0.2–0.3 pp): the ranking instrument. The SAME fixed 400 dev "
 "clips for every arm, chosen speaker-by-speaker with no randomness, decoded with the real "
 "production decoder. 'Paired' means arms are compared answer-by-answer on identical "
 "questions, which cancels most of the luck. Validated before first use: it read 8.38 on a "
 "known checkpoint documented at 8.13 on a different clip set — agreement within pairing noise.",
 "<b>Full dev-clean (2,703 clips):</b> final selection. <b>test-clean (2,620):</b> touched "
 "once, for the one shipped candidate."])
box("concept","Confidence intervals, and 'complete separation'",[
 "A <b>confidence interval</b> (CI) is the honest range around a measurement: 'the true "
 "difference is somewhere in here, 95% of the time'. Decisions in this plan are phrased as "
 "'is the CI's upper edge below the bar' — fixed BEFORE seeing any result, so a lucky "
 "reading cannot be promoted into a verdict.",
 "<b>Complete separation</b> is the adoption rule for recipes: train the challenger with 3 "
 "random seeds, the baseline with 3, and require ALL nine head-to-head comparisons to favour "
 "the challenger (exact probability of that by luck: 1 in 20). Anything softer has already "
 "fooled us — Part 4 has the receipts."])
pb()

# ══════════════════════════════════════════════════ PART 2
banner("PART 2","The evidence — five measurements the plan is built on")

h2("2.1  The gap decomposition: where the lost accuracy actually lives")
body("The width-32 system reads 6.99 against the champion's 4.78. The lazy explanation — "
 "'filling 32 slots at once is just harder' — was testable with one cheap trick before "
 "being believed.")
h3("The trick: decode the width-32 system at width 4")
body("If '32 at once is hard' explains everything, the width-32 system decoding in little "
 "width-4 steps should roughly match the champion. It did not:")
table(["What was decoded","WER"],
 [["Champion (trained for width 4, decoding width 4)","4.78"],
  ["Width-32 system, decoding width 4","6.08"],
  ["Width-32 system, decoding width 32","6.99"]],[100*mm,None])
mathbox("Reading the table like a detective",[
 "total gap:            6.99 - 4.78 = 2.21 points",
 "  borrowed-parts term: 6.08 - 4.78 = 1.30   <- survives even with the 'hard task' removed",
 "  width-is-hard term:  6.99 - 6.08 = 0.91"],
 "The bigger term is not the width. It is that the width-32 system still wears a translator "
 "trained for the width-4 writer and never retrained — a briefing written for one reader, "
 "handed to another.")
box("lesson","What this buys the plan",[
 "Retraining the translator against the width-32 writer attacks the BIG term (1.30) "
 "directly. All the clever recipe ideas in Part 3 only attack the small term (0.91). So the "
 "campaign works even if every clever idea fails — its core move is boring and evidenced."])

h2("2.2  What the model gets wrong: the multi-piece diagnosis")
body("Every wrong word in the champion's 2,620 test transcripts was examined. Words that are "
 "one piece in the writer's vocabulary (the, house) almost never fail. Words built from "
 "several pieces (hos-pit-ably) fail 13x more often and carry HALF of all errors.")
table(["Word type","Share of all words","Fail rate"],
 [["one-piece","92.5%","2.15%"],["two-piece","5.7%","24.1%"],["three-piece","1.5%","43.0%"]],
 [40*mm,45*mm,None])
h3("How they fail: two different diseases")
bullets([
 "<b>Coordination failures — 71%:</b> the model knows the word but assembles it wrong: "
 "'hospitably' → '<b>hospitablyably</b>' (a piece glued in twice), 'indiscreet' → "
 "'indisrecreet'. The pieces are right; the teamwork between slots failed.",
 "<b>Vocabulary failures — 25%:</b> the model never knew the word: 'sprague' → 'cynthea "
 "brag'. No amount of coordination fixes a word it cannot spell."])
box("senior","Why the split matters more than the total",[
 "The two diseases need different medicine. Coordination is about how slots in a block "
 "cooperate — exactly what hiding-recipe changes (Part 3's arms) can improve, so it belongs "
 "in this campaign. Vocabulary needs new knowledge — more data or vocabulary work, "
 "scheduled AFTER the recipe is frozen. Spending recipe money on a vocabulary disease "
 "would be waste; the diagnosis prevents it.",
 "A second measurement agrees with the coordination story: within a fully-masked block, "
 "per-slot accuracy falls steadily 96.0 → 91.7 → 89.2 → 86.2% from first slot to last. "
 "Teamwork genuinely weakens toward the back of every block — and width 32 has much more "
 "'back'."])

h2("2.3  The clipping discovery")
body("<b>Gradient clipping</b> is a safety brake: if a training step's update is larger than "
 "a threshold, it is scaled down. Ours was set long ago and never questioned. Telemetry on "
 "the champion runs showed the brake was ON for 70–97% of steps, discarding 67–80% of the "
 "learning signal.")
body("A careful test (raising the threshold while lowering the learning rate to compensate, "
 "so total update size stays fair) came out better: grounding loss 0.1278 vs the baseline's "
 "0.1315. A naive version of the same test — raising the threshold alone — pointed the "
 "WRONG way (+0.0018). Suggestive, not proven at the WER level; so it auditions as arm (b) "
 "rather than being adopted by argument.")

h2("2.4  A translator idea, auditioned and killed properly")
box("kill","The wider hearing window (convstack) — verdict NULL",[
 "Idea: give the translator a wider audio context (880 ms instead of 240 ms) so multi-piece "
 "words are seen whole. Tested against a fair control with IDENTICAL starting weights (an "
 "exact graft, so both arms began from the same function).",
 "Result on the paired-400: 6.49 (control) vs 6.64 (wide window); CI on the difference "
 "[-0.281, +0.568], p=0.56 — statistically indistinguishable. Verdict by the "
 "pre-registered rule: NULL. The translator design is now FROZEN for the campaign.",
 "A prediction had been written down before the run — 'the wide window pulls ahead by epoch "
 "12 if real'. It never did. Writing the prediction first is what makes the null "
 "trustworthy. Bonus discovery: BOTH arms improved ~1.9 points over their shared start — "
 "deep-projector training alone is valuable, recorded for later."])

h2("2.5  The 100-hour history — an honest failure with named causes")
body("More data should help. We tried 100 hours before and it came out WORSE: 7.29 → 7.66. "
 "That result is real, but the experiment was unfair in three specific, documented ways:")
bullets([
 "<b>A step-count error:</b> its grounding stage got 4 epochs where the 30-hour version got "
 "60 — apples to oranges before the comparison even started.",
 "<b>A broken selector:</b> checkpoints were picked using a 6-speaker dev subset that "
 "ANTI-tracked the real test — the picker preferred worse checkpoints.",
 "<b>A stale objective:</b> the run predates loss-function fixes that later gained 1.86 "
 "points on their own."])
body("One corpus fact keeps the question alive: 48% of the vocabulary the champion currently "
 "fails on simply does not occur in the 30-hour training set but does at 100 hours — the "
 "vocabulary disease of §2.2 is partly a data-coverage disease.")
pb()

# ══════════════════════════════════════════════════ PART 3
banner("PART 3","The plan — every step, its price, and its gate")
box("concept","What a gate is, and the plan's one law",[
 "A <b>gate</b> is a pass condition written down BEFORE the money is spent: the step after "
 "it runs only if the condition holds. The plan's one law: <b>never scale an unfrozen "
 "recipe</b> — every question that could change an ingredient is settled cheaply at 30 "
 "hours before the 100-hour run buys anything. (An earlier draft violated this — a "
 "translator experiment scheduled after the scale-up — and was restructured when the "
 "violation was caught in review.)"])

h2("3.1  Step 0 — make the code speak any width  ($0, DONE)")
body("The training code had width 4 written into it in nine places. Rewriting it for any "
 "width surfaced two traps that would have broken everything SILENTLY — training looks "
 "healthy while supervising misaligned blocks. Both are now impossible: the code refuses "
 "mismatched width/model configurations out loud, and 60 automated checks cover the new "
 "paths (part of a 46-check pre-commit suite that runs before every commit).")

h2("3.2  Step 0.5 — the $1 smoke test  (PASSED)")
body("Batched training had never touched the width-32 model. Before seven auditions trust "
 "it, one tiny job proved three things and measured two more:")
table(["Check","Pre-registered bar","Result"],
 [["Attention mask actually read","logit change > 1.0 when mask removed","43.5 — PASS"],
  ["Batch-of-1 equals the slow path","relative difference < 1e-3","0.0 — PASS"],
  ["Mixed-length batch healthy","all gradients finite, direction cosine > 0.99","finite, 0.9987 — PASS"],
  ["Batched speed (reported, no bar)","chooses Step 3's mode","5.5x; deterministic-pinned 5.65x — not slower, so Step 3 runs deterministic"],
  ["Memory at batch 8","reported","8.7 GB — fits everywhere"]],
 [48*mm,52*mm,None])
cav("Why 'no bar' on speed: asserting a threshold would presume the answer the measurement "
 "exists to find. The number chooses a mode; it cannot fail.")

h2("3.3  Steps 1a–1c — the audition  (~$10)")
body("Step 1a first spends two epochs measuring one shared dial (the balance between the "
 "audio-alignment loss and the masking loss shifts ~8x at width 32; one value is fixed "
 "from telemetry for ALL arms, so no arm gets a hidden advantage). Then seven short "
 "training runs, each warm-started from the champion's translator, each changing ONLY the "
 "hiding recipe of §1.3:")
table(["Arm","The recipe change","Where it earned its slot"],
 [["(a) baseline x2","none — run twice with different seeds","measures the wobble (§1.5); every verdict needs it"],
  ["(b) gentler clipping","raise brake threshold, compensate learning rate","the §2.3 discovery"],
  ["(c) bell-curve hiding","favour middling numbers of hidden slots","published recipe, claims faster learning"],
  ["(d) back-loaded hiding","hide the block's rear slots more often","our §2.2 finding: rear slots are the weak ones (96→86%)"],
  ["(e) all-hidden start","begin by hiding everything (pure audio reliance), ease off","schedule over a knob the recipe already has"],
  ["(f) width curriculum","train at width 8 first, then 32 — <b>the user's idea</b>","independently validated: DreamReasoner-8B (2026) reports 4→32 the most robust setup they found; must END at 32 (§1.4)"],
  ["(g) width mixing","random width each step","the control for (f): if (f) beats (g), ORDER matters; if they tie, variety alone was the value"]],
 [30*mm,62*mm,None])
body("During the runs the 48-clip probe may only kill a disaster (§1.5). Survivors are "
 "ranked on the paired-400 with the production decoder — Step 1c. The top recipe then "
 "faces Step 2: 3 seeds vs 3 baseline seeds, complete separation required (§1.5) or the "
 "baseline recipe stands.")

h2("3.4  Step 2.5 — THE KILL GATE  (~$8.50, the plan's most important step)")
box("why","What question it asks, and what each answer costs",[
 "Before the expensive half spends, decode two translators on the FULL dev set at widths 4 "
 "and 32: the freshly retrained one, and the old borrowed one. The campaign continues only "
 "if retraining genuinely beat borrowing (CI excluding zero at width 32).",
 "If YES: proceed, ~$35 more. If NO: the campaign ends at ~$30 total — having ANSWERED the "
 "mechanism question of §2.1, which is a real result, not a failure. Track M2 (a remaining "
 "encoder-tap probe on the translator's input) must also be closed before Step 3 spends."])

h2("3.5  Steps 3–6 — the real chain, selection, and the one exam")
bullets([
 "<b>Step 3 (~$14, on the cheap A100):</b> full translator training with the winning "
 "recipe, batched + deterministic (the §3.2 measurement made that free).",
 "<b>Step 3.5 ($2):</b> a mid-chain checkpoint — the SFT result must beat its own warm "
 "start before the LoRA stage spends.",
 "<b>Step 4 (~$6):</b> the LoRA stage on top of the winner.",
 "<b>Step 5 — staged selection:</b> candidates ranked on full dev-clean at width 32 ONLY; "
 "the single winner is then also decoded at widths 8 and 16. Ranking at one width and "
 "width-shopping only the winner prevents 'gate shopping' — trying combinations until one "
 "sneaks past.",
 "<b>Step 6 — the ship decision:</b> ship whichever width clears BOTH bars: ≥14x real "
 "time AND a paired, speaker-blocked CI whose upper edge is ≤ +0.50 WER vs the champion. "
 "Speed is measured on the serving engine, same session as a champion re-time, median of "
 "≥5 runs. test-clean is decoded ONCE, for that one candidate."])
mathbox("Why width 8 is the most likely door",[
 "width 8 already runs 18.2x  (bar: 14x)          -> speed bar already cleared",
 "width-8 accuracy today: 6.41; champion 4.78+0.50 -> needs a 1.13-point close",
 "largest single-lever close in this project so far: 1.24 (the objective fix)"],
 "Not a promise — a precedent. The retraining attacks a measured 1.30-point term (§2.1).")

h2("3.6  PHASE-100 — the scale-up, last and once  (~$15–20)")
body("Only after the recipe is frozen: train the winning configuration on 100 hours (3x the "
 "data, 28,239 clips), once. The design kills each §2.5 flaw by name — matched step "
 "counts (not epoch counts), checkpoint selection on the full paired instrument (never a "
 "6-speaker subset), and the current fixed objective. If it still loses to 30 hours, that "
 "is — for the first time — a clean, believable answer about data.")

# ══════════════════════════════════════════════════ PART 4
banner("PART 4","The failure log, and where things stand")
h2("4.1  Failures kept on the record — each one bought a rule")
table(["What happened","The rule it bought"],
 [["A quick 48-clip reading ranked candidates; the full set reversed the order (4 documented times)","instruments get permitted uses; ranking only on paired instruments"],
  ["An audition compared a 5,300-step arm against a 2,000-step arm and the automatic verdict said 'within noise' — while every arm was producing gibberish","validity gates: a verdict is refused unless both arms trained comparably and produce sane output"],
  ["A commit claimed tests existed that a silent editing mistake never added","every scripted edit must verify its own anchor matched; green lights prove nothing if the light was never wired"],
  ["An idle-GPU watchdog misread a network failure as idleness and paused a live machine, wiping 21 of 25 candidates","watchdogs must treat UNKNOWN as 'do nothing'; scratch disks hold nothing unique"],
  ["A checkpoint-copy leak filled the disk mid-run and corrupted the very checkpoint being written","deterministic cache paths with completion markers, not fresh temp copies"],
  ["An extrapolation from probe noise predicted ~5.0–5.5 for a bigger LoRA; reality: 6.7","never extrapolate from an instrument's own noise band"]],
 [88*mm,None])
box("live","Status right now",[
 "Step 0 DONE. Step 0.5 smoke PASSED (all three bars; deterministic batching chosen for "
 "Step 3). Track M1 (wider hearing window) CLOSED-NULL. Next up: Step 1a's dial "
 "measurement, then the seven-arm audition. No GPU is idle."])
box("lesson","The whole plan in one sentence",[
 "Settle every recipe question cheaply and honestly at 30 hours, let one kill gate protect "
 "the wallet, ship the width that clears both pre-registered bars — and only then train "
 "the final 100-hour model, once, on a recipe nothing can invalidate."])

build("The Block-32 Campaign & the 100-Hour Plan, Taught")
