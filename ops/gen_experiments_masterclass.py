#!/usr/bin/env python3
"""RESEARCH_MASTERCLASS.pdf — the research log and the master plan, taught.

Teaching contract for this document (differs from PIPELINE_MASTERCLASS):
  Nothing is discussed before its components have been taught as their own topic.
  Part 1 is pure foundations; no experiment appears there. Part 2 teaches each experiment
  with the reasoning that produced it. Part 3 teaches the plan as a structure, then its
  contents. Every number traces to RESEARCH_LOG.md, the master-plan memory, or a stored
  artifact; in-flight numbers are stamped as partial. Nothing is estimated silently.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak, KeepTogether, CondPageBreak)

OUT = "/Users/prita/diffusion-asr/EXPERIMENTS_MASTERCLASS.pdf"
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
         "live":(AMBER_BG,AMBER_BAR,"◷ IN FLIGHT"),"why":(BLUE_BG,BLUE_BAR,"? WHY THIS EXISTS"),
         "think":(PURP_BG,PURP_BAR,"◆ THE THINKING"),
         "verdict":(GREEN_BG,GREEN_BAR,"⚖ THE VERDICT"),
         "teach":(BLUE_BG,BLUE_BAR,"◈ TEACHING POINT")}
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
    canvas.drawString(20*mm, 12*mm, "Diffusion-ASR — Everything After the Champion, Taught")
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
story.append(Paragraph("Everything After the Champion",S["title"]))
story.append(Paragraph("Eight experiments. Four instruments. Three operational mistakes. One big "
 "discovery about how the system actually works. Taught in the order it happened. Each "
 "experiment gets the same treatment: what you need to know first, why we designed it that "
 "way, what we predicted before running it, what we measured, and what it means.",
 S["sub"]))
sp(4)
table(["Where this document starts","The champion, already built"],
 [["Recipe","grounding (CTC) → SFT (CTC+CE) → LoRA, three stages, 30 hours"],
  ["Result","<b>4.60 % WER</b>, full LibriSpeech test-clean (2,620 clips), block-2 decode"],
  ["Trained","22.7 M parameters — about 1 % of the stack"],
  ["What was unknown","whether any of that recipe was necessary, and how fast it could serve"]],
 [40*mm,None])
box("concept","How to read this document",[
 "This covers everything done <i>after</i> the champion already existed. It goes in the order "
 "things happened. Each experiment was designed using what the previous one taught us, so the "
 "order matters.",
 "<b>Every experiment has the same six parts.</b> First <b>CONCEPT</b>: what you need to know "
 "before the experiment makes sense. Then <b>◆ THE THINKING</b>: why we designed it this way "
 "and not some other way. Then the design itself. Then what we predicted would happen, written "
 "down before we ran it. Then the actual measurements. Then <b>⚖ THE VERDICT</b>.",
 "A few other boxes show up too. <b>◈ TEACHING POINT</b> is a lesson that applies beyond this "
 "project. <b>∑ THE NUMBERS</b> shows the arithmetic so you can check it yourself. "
 "<b>! CAUTION</b> is a mistake that actually happened here. <b>✗ KILLED BY DATA</b> is an idea "
 "we tested and dropped. <b>◷ IN FLIGHT</b> means the experiment isn't finished — the box says "
 "exactly what we know so far and what we don't.",
 "Every number comes with the data set and the decoder that produced it. If a number is an "
 "estimate, it's labelled as one. If an experiment is still running, that section says so "
 "clearly and only reports what has actually been measured."])
box("lesson","The short version of everything below",[
 "We tried three times to make the recipe <i>cheaper</i> — fewer stages, faster decoding. None "
 "of them beat the champion. But two of those failures taught us something important: the "
 "adapter can't just encode the words correctly. It has to encode them in a form the frozen "
 "decoder can actually <i>read</i>. Only one of the three stages teaches that skill.",
 "We measured how strong that one stage is by itself. The 5-million-parameter adapter, with no "
 "LoRA at all, transcribes at <b>8.13% WER</b> through a completely unmodified language model. "
 "That's the headline finding.",
 "The experiment running right now tests whether we can delete the <i>first</i> stage entirely. "
 "So far it's passing."])
pb()

# ══════════════════════════════════════════════════ PART 1 — THE STARTING POINT
banner("PART 1","The starting point — what existed, and what was still unknown")
h2("1.1  The system, in one page")
body("Everything after this depends on knowing what the four pieces are and which of them move. "
 "Two are frozen and downloaded; two are trained and are the entire contribution.")
diagram("The chain",[
 "  audio 16 kHz",
 "       |",
 "  [ Qwen3-ASR-0.6B ENCODER ]  FROZEN   1024-dim vectors, 12.5 per second",
 "       |                               (its own text decoder is thrown away)",
 "  [ ADAPTER    5,250,049 params ] TRAINED   -> 2048-dim, the decoder's input space",
 "       |",
 "  [ SDAR-1.7B DECODER ]        FROZEN   a block-diffusion TEXT model, never saw audio",
 "  [ + LoRA   17,432,576 params ] TRAINED   a small correction to the decoder",
 "       |",
 "     text"])
h3("What each piece is, and why it is shaped that way")
bullets([
 "<b>The encoder</b> is the listening half of a working speech recogniser. It is never trained "
 "here. That's what makes the whole project cheap: we encode the audio once, cache it, and "
 "every experiment just reads the cache instead of re-processing sound.",
 "<b>The adapter</b> is the entire bridge between hearing and language. It's a temporal "
 "convolution, a nonlinearity, a projection up to the decoder's width, a layer normalisation, "
 "and one learnable scalar called the <b>gain</b>. Five million parameters, standing between a "
 "600-million-parameter ear and a 1.7-billion-parameter mouth.",
 "<b>The decoder</b> is a <i>diffusion</i> language model. Instead of writing one token at a "
 "time left to right, it fills in a whole block of masked slots over a few passes. That's the "
 "speed idea behind the entire project.",
 "<b>LoRA</b> adjusts the frozen decoder cheaply. Instead of changing a 2048×2048 weight matrix "
 "directly, it learns two thin matrices and adds their product to it. That's only 1.6% of the "
 "parameters per matrix, and the original weights are never touched.",
])
box("teach","Why freezing is the interesting choice, not a shortcut",[
 "It would be easier to train everything end to end. Freezing the two big pieces is a "
 "deliberate choice, not a shortcut. It buys three things.",
 "<b>Cost.</b> Only 1% of the stack trains. A full experiment costs tens of dollars, not tens "
 "of thousands.",
 "<b>A clean question.</b> If a language model that has never heard audio can be made to "
 "transcribe through a thin learned interface, that tells us something specific about the "
 "interface. If you fine-tune everything, you can no longer tell which part did the work.",
 "<b>Portability.</b> The trained result is just two small files. The two big base models are "
 "downloaded once, pinned to a specific version, and shared across every experiment."])
h2("1.2  What 4.60 means, and how carefully it was measured")
table(["Measurement","Value","Set and decoder"],
 [["Headline","<b>4.60</b>","full test-clean, 2,620 clips, reference loop, block 2"],
  ["Same weights, block 4","5.23","full test-clean, reference loop"],
  ["Training data","8,550 clips","≈30 hours of LibriSpeech train-clean-100"],
  ["Total training","~32 GPU-hours","across all three stages"]],
 [34*mm,22*mm,None])
box("concept","Word error rate, and the one property that matters later",[
 "WER counts how many single-word edits it takes to turn the model's transcript into the true "
 "one. Then it divides that by the number of words in the truth. Wrong words, missing words, "
 "and extra invented words all count equally.",
 "<b>It has no upper bound.</b> The denominator is fixed at the length of the true transcript. "
 "So a model that invents lots of extra words can score above 100%. Keep this in mind: numbers "
 "like 112, 156, and 467 show up later in this document. They are not 'very bad accuracy'. "
 "They are a <i>signature</i> — a model producing fluent text that has nothing to do with the "
 "audio."])
box("pitfall","The baseline is best-of-three, which makes every later comparison asymmetric",[
 "4.60 is the best result out of three checkpoints that were decoded on test-clean over the "
 "project's history. Another one scored 4.97. So a challenger that only gets decoded on test "
 "<i>once</i> is not competing on equal footing. The champion's number carries roughly a "
 "0.05–0.08 advantage just from being picked as the best of three.",
 "We adopted a rule before any challenger ran: <b>a challenger that loses by less than about "
 "0.1 counts as INCONCLUSIVE, not defeated.</b> Writing this down in advance is what stops a "
 "close result from being argued either way after the fact."])
h2("1.3  The error analysis that set the agenda")
body("Before deciding what to try next, the sensible move is to ask what the system actually "
 "gets wrong today. Here is that breakdown, computed over every clip of the 4.60 decode — "
 "53,029 reference words in total:")
mathbox("Where the errors are",[
 "substitutions   3.75 %   of reference words   (a WRONG word)",
 "deletions       0.40 %                        (a MISSING word)",
 "insertions      0.45 %                        (an INVENTED word)",
 "",
 "-> four errors in five are a wrong word, not a missing one",
 "",
 "words the tokeniser splits into several pieces:",
 "     7.5 % of all words   ...but   52 % of all errors   =  13x the failure rate",
 "",
 "40 % of substitutions are within a small character edit of the truth",
 "     jailer -> jailor      holmes -> homes"],
 "Two things follow. The model commits to a plausible word from unclear evidence rather than "
 "failing to produce one — a confidence problem, not a coverage problem. And the dominant "
 "failure is concentrated in multi-piece words, which reads as blurred acoustic detail rather "
 "than a language failure. That single table is why the queue later contains a wider adapter "
 "receptive field and a tokenisation attack, rather than a bigger decoder.")
h2("1.4  The four questions that generated everything after")
table(["Question","Why it was open","Where it is answered"],
 [["Is the three-stage recipe necessary?","Built incrementally, never tested","Parts 3, 5, 8"],
  ["How much quality and speed are free at decode time?","Never swept","Part 2"],
  ["Can it serve materially faster?","No speed work had been done","Part 7"],
  ["Is the 4.60 even trustworthy?","LibriSpeech text is in LM pretraining corpora","Part 9"]],
 [52*mm,58*mm,None])
box("think","How this list was chosen — and it is a method, not a preference",[
 "With a working system in hand, there are always more ideas than budget to test them. We used "
 "one ordering principle throughout this whole project: <b>buy the cheapest evidence first, and "
 "prefer questions whose answer changes what you do next.</b>",
 "'How much is free at decode time' costs nothing to answer, and it bounds everything else. If "
 "serving choices alone are worth half a point, then a training result of half a point isn't "
 "obviously a training result at all. So this question went first.",
 "'Is the recipe necessary' is expensive to answer. But the answer changes the shape of every "
 "future run, so it was worth spending real money on.",
 "'Is the number trustworthy' costs nothing — it's just analysis of transcripts we already "
 "have. And it affects how we should read every other result. So it ran alongside the others."])
pb()

# ══════════════════════════════════ PART 2 — EXPERIMENT 1: THE DECODE SWEEP
banner("PART 2","Experiment 1 — the decode sweep: how much is free?")
h2("2.1  The concept you need first: what 'decoding' means here")
body("Training taught the model to restore hidden tokens. <b>Decoding</b> is the procedure "
 "that uses that skill to write a transcript starting from nothing but audio. It opens a block "
 "of masked slots, fills them in over a few passes, then moves to the next block. Four dials "
 "control how this happens, and none of them touch a single trained weight.")
table(["Dial","What it controls","Range available"],
 [["Block width","How many slots are opened at once","1 to 64"],
  ["Steps","Passes allowed per block before forcing a decision","1 to 8"],
  ["Threshold","Confidence needed to commit a token early","0.90 / 0.95 / 0.99"],
  ["Commit order","Which slot in a block is fixed first","3 strategies"]],
 [28*mm,None,34*mm])
box("concept","Commit order — the dial nobody thinks about",[
 "Inside a block, several slots get predicted at the same time. Which one do you lock in first?",
 "<b>Confidence-ordered</b> is the engine's default. Commit whichever slot the model is surest "
 "about first, and let the rest of the block benefit from that new context.",
 "<b>Sequential</b> commits strictly left to right, no matter how confident the model is. "
 "That's what an ordinary autoregressive model does anyway.",
 "This sounds like a minor implementation detail. It is worth 0.22 WER by itself. And later in "
 "this document, its effect flips sign depending on block width. Keep it in mind."])
box("concept","Two decoders exist in this project, and they disagree",[
 "The <b>reference loop</b> is a plain PyTorch implementation. It's slow and simple, and it "
 "produces the headline numbers. The <b>engine</b> is LMDeploy, a production inference server, "
 "roughly 7× faster.",
 "They do not produce identical text. Under confidence-ordered commits, the engine scored 0.40 "
 "worse than the reference loop on the same weights. So any comparison must hold the decoder "
 "fixed. Comparing a reference-loop number to an engine number measures two things at once, "
 "not one."])
h2("2.2  The thinking that designed this experiment")
box("think","Three decisions, and the reasoning behind each",[
 "<b>Why sweep everything instead of tuning around the default?</b> Because the default was "
 "inherited, not chosen. Nobody had ever measured the full range, so tweaking locally would "
 "just be optimising inside an untested assumption. So we swept the full range the engine "
 "exposes — widths 1 to 64 — even in cases where the outcome seemed obvious in advance.",
 "<b>Why screen on a small subset first, then confirm on the full set?</b> Fifty arms on all "
 "2,703 clips each would be expensive. A 300-clip screen costs a ninth as much and eliminates "
 "the clearly bad arms. But the screen is only allowed to <i>eliminate</i> options, never to "
 "<i>decide</i> the winner. A subset ranking is noisier than it looks — and this very "
 "experiment proved that.",
 "<b>Why touch test-clean only once, at the very end?</b> Every extra look at the test set "
 "turns it from a measurement into a search. So the winner is chosen entirely using "
 "development data. Test-clean gets exactly one decode of one final configuration."])
h2("2.3  What was measured")
table(["Arm","300-clip screen","FULL dev-clean","Real-time","Broken clips"],
 [["b4 · s4 · t0.95 · sequential","4.57","<b>4.62</b>","<b>7.0×</b>","0"],
  ["b2 · s2 · t0.95 · sequential","4.55","4.70","5.6×","0"],
  ["b1 (one token at a time)","4.43","4.75","4.2×","0"],
  ["b2 · s1 · t0.99","4.69","4.96","—","0"],
  ["b4 · s2 · t0.99","4.96","5.45","—","0"],
  ["b8 · s8 · t0.99","—","10.6","—","<b>114</b>"]],
 [46*mm,26*mm,26*mm,22*mm,None])
box("verdict","Shipped: block 4 · 4 steps · threshold 0.95 · sequential",[
 "<b>4.78% WER on full test-clean, at 7.0× real time, with zero pathological outputs.</b> The "
 "old default (block 2, confidence-ordered) scored 5.00 and lost on every measure.",
 "That's <b>0.22 WER improvement, completely free.</b> No weight changed, no training "
 "happened, no risk was taken. The whole sweep cost about $17."])
h2("2.4  Three lessons that outlived the experiment")
h3("Lesson 1 — commit order was carrying a result nobody had attributed")
body("Sequential commits beat confidence-ordered commits everywhere we compared them at these "
 "widths. They also <b>cut the long-standing gap between the engine and the reference loop in "
 "half</b> — from 0.40 down to 0.18. Half of a discrepancy that had sat 'unexplained' for weeks "
 "turned out to just be a commit-order choice. The remaining 0.18 is still unexplained, and we "
 "report it as such instead of quietly dropping it.")
h3("Lesson 2 — the 300-clip screen ranked the arms wrongly")
box("teach","Subset rankings reverse, and this was the third time",[
 "Block 1 led the 300-clip screen with a score of 4.43. On the full 2,703-clip set it dropped "
 "to <i>third place</i> at 4.75. Block-4-sequential won instead, at 4.62 — <b>while running "
 "67% faster.</b>",
 "This is a general trap. A subset is not a small version of the truth — it's a noisy sample "
 "of it, and the noise can be as large as the differences you're trying to measure. Screening "
 "to <i>eliminate</i> bad options is fine. Screening to <i>decide</i> the winner is how you "
 "ship the wrong thing.",
 "The rule that came out of this: <b>full sets only, for any real decision.</b>"])
h3("Lesson 3 — there is a wall at width 8, not a slope")
mathbox("The width cliff, measured",[
 "block  4  ->   4.62 WER      0 broken clips        (the trained width)",
 "block  8  ->  10.60 WER    114 broken clips  ... of which 112 were EMPTY",
 "block 16  ->  ~48 WER",
 "block 32  ->  ~80 WER",
 "block 64  ->  ~95 WER"],
 "Before this sweep, a prediction on record said width 16 would score 5.8–6.5. It actually "
 "measured about 48 — wrong by a factor of eight. We keep that in the record. A log that only "
 "reports its correct predictions isn't a real research log.")
box("teach","Why the wall exists — and it becomes the key to Part 7",[
 "During training, the model only ever sees up to four hidden slots per block, because the "
 "base model's block width is four. A canvas with five or more blank slots at once is a shape "
 "the model has <b>never seen during training</b>. It's not slightly outside its experience — "
 "it's completely outside it. And the model responds by producing nothing at all.",
 "The general rule: <b>decode width is bounded by training width.</b> Part 7 spends $15 acting "
 "directly on this rule — training a model at width 32 so it can legitimately decode at "
 "width 32."])
pb()

# ══════════════════════════════ PART 3 — EXPERIMENT 2: END-TO-END
banner("PART 3","Experiment 2 — is the three-stage recipe necessary?")
h2("3.1  The concept: what a 'stage' is, and what each was believed to do")
table(["Stage","What trains","Loss","Believed purpose (BEFORE this experiment)"],
 [["1 — Grounding","adapter only","CTC only, decoder not in the loop",
   "Teach the adapter to encode the words that were said"],
  ["2 — SFT","adapter only","CTC + diffusion CE, through the frozen decoder",
   "Adapt the adapter to the decoder while CTC keeps it honest"],
  ["3 — LoRA","LoRA only","diffusion CE, adapter frozen",
   "Let the decoder adjust to this new kind of prefix"]],
 [24*mm,24*mm,48*mm,None])
box("concept","CTC, taught properly, because two stages are built on it",[
 "Audio arrives as many frames per second. The transcript is a short sequence of words. Nobody "
 "has labelled which frame produced which letter. <b>CTC</b> trains without needing that "
 "alignment at all. It sums over every possible alignment that is consistent with the "
 "transcript.",
 "The trick is one extra symbol, the <b>blank</b>, meaning 'emit nothing here'. Each frame "
 "emits either a letter or a blank. Repeated letters collapse into one, and blanks drop out "
 "entirely."])
diagram("CTC by hand: 10 frames of audio, the word CAT",[
 "frame:     1    2    3    4    5    6    7    8    9   10",
 "emitted:   C    C    _    A    A    A    _    T    T    _      (_ = blank)",
 "                |   collapse repeats, then drop blanks",
 "                v",
 "output:    C         A              T          =  'CAT'",
 "",
 "another alignment of the same audio, equally valid:",
 "emitted:   _    C    _    _    A    _    T    _    _    _  ->  'CAT'",
 "",
 "CTC sums over ALL of them. Alignment is never supervised -- it is marginalised away."])
box("teach","The property of CTC that becomes this project's central discovery",[
 "Look closely at what CTC actually touches. The adapter's output is compared against the "
 "vocabulary <b>directly</b>, through a simple linear readout. The 1.7-billion-parameter "
 "decoder is not involved at all. That's what makes stage 1 roughly a hundred times cheaper "
 "per step than the other stages.",
 "But that's also a limitation. <b>CTC never checks whether the decoder can understand what "
 "the adapter produces.</b> It only checks whether the words can be recovered by a simple "
 "linear readout. Those are two different questions. Part 6 is the experiment that discovers "
 "how different they really are — and the whole mechanism in this document lives in that gap."])
h2("3.2  The thinking: why spend $32 on a question you can argue about for free")
box("think","The reasoning, in the order it actually went",[
 "<b>The prize.</b> If one stage is enough, the whole pipeline collapses from three stages to "
 "one. Simpler, cheaper, easier to scale up to more data. That's the single biggest "
 "simplification available anywhere in this project — which is what justifies spending real "
 "money to find out.",
 "<b>The evidence pointed toward failure.</b> A published system with a similar architecture "
 "reported that the audio gets ignored when you start cold. Our own analysis of the gain "
 "parameter explained why that happens. So we had two separate reasons to expect this to fail.",
 "<b>Why run it anyway.</b> Because 'two reasons to expect failure' is not the same thing as a "
 "measurement. The three-stage design was <i>inherited</i> from earlier work, not "
 "<i>proven</i> necessary. An untested recipe is an assumption sitting at the center of every "
 "future decision. Also, our setup had two defences the published system didn't have, so their "
 "failure didn't automatically apply to us.",
 "<b>What made it safe to be wrong.</b> A kill-gate — an automatic stop if the run is clearly "
 "failing. That instrument is covered in the next section. The fact that it didn't actually "
 "work is the most valuable thing in this whole document."])
h2("3.3  The design, and the two defences that were kept")
body("We matched the compute: 40 epochs against the chain's 41 decoder-loaded epochs. Same "
 "data, same seeds, same batch size, same clipping, same weight decay, and the same four "
 "objective fixes. The adapter and LoRA trained together from scratch under the diffusion loss "
 "alone — no CTC, no separate stages.")
diagram("Experiment 2 flow — what trains, what is frozen",[
 "  audio              text (target)",
 "    |                    |",
 "  [ENCODER] frozen   [ADAPTER] TRAINED FROM SCRATCH -- random init",
 "    |________________________|",
 "                |",
 "         [DECODER] frozen  +  [LoRA] TRAINED FROM SCRATCH -- random init",
 "                |",
 "         diffusion CE loss ONLY -- no CTC, no separate stages",
 "                |",
 "         both adapter AND LoRA updated together, one single stage"])
bullets([
 "<b>Defence 1 — the gain initialisation.</b> The decoder's token embeddings have a typical "
 "element size measured at RMS 0.0347. A fresh random projection emits vectors 10 to 50 times "
 "larger than that. Attention treats those oversized vectors as noise and learns to ignore "
 "them. So we initialise the adapter's gain to match the measured embedding scale, which makes "
 "the audio arrive at the size the decoder actually expects.",
 "<b>Defence 2 — force_full = 0.3.</b> In 30% of training samples, we hide the entire block. "
 "That way there's no neighbouring text left to lean on, and the only information left is the "
 "audio itself.",
])
box("concept","The text prior — the force this experiment was fighting",[
 "A language model assigns probabilities to text. Trained on billions of words, it knows that "
 "<i>the rest of the</i> is usually followed by <i>party</i>. That expectation is called its "
 "<b>prior</b>, and it's the whole reason attaching a frozen text model to an audio encoder is "
 "worth doing.",
 "But the prior doesn't switch off just because the audio is unreadable. The model still has "
 "to emit tokens somehow, so it emits whatever the prior likes best — fluent, confident text "
 "that has nothing to do with the audio.",
 "<b>Why the prior wins during training, unless you stop it:</b> say a block reads <i>he was "
 "in a</i> and only the word <i>a</i> is hidden. The model can restore it just from the "
 "surrounding text, with no audio needed at all. The loss goes down, but nothing was learned "
 "about listening. Gradient descent always takes the easiest path available, and 'read the "
 "neighbouring words' is far easier than 'learn to interpret a brand-new kind of input vector'. "
 "That's exactly what force_full and CTC exist to prevent."])

h2("3.4  The instrument built for this run — and why it was not enough")
box("concept","The audio-ablation tripwire",[
 "The central risk was that the model would just ignore the audio. So we built a check: at "
 "fixed epochs, decode dev clips <b>twice</b> — once with the real audio, once with the "
 "features <b>zeroed out</b> — and measure how different the two transcripts are, at the "
 "character level.",
 "The logic: if zeroing the audio changes nothing, the audio isn't being used. In that case the "
 "run should kill itself rather than keep burning money. We set the gate to fire if the "
 "difference stayed below 10% from epoch 5 onward.",
 "This instrument is the main character of the lesson that follows. Read it now as a sensible "
 "design, because it was one. Then watch what it turned out not to be able to see."])
h2("3.5  What the instruments said during the run")
table(["Epoch","Train loss","dev-CE","Gain","Ablation difference"],
 [["1","4.880","5.668","0.0445","0.373"],
  ["5","4.530","5.584","0.0266","0.193  (gate passed)"],
  ["10","—","—","—","0.180"],
  ["20","—","—","—","0.249"],
  ["40","3.670","~5.5","~0.105","<b>0.710</b>  (0 of 48 identical)"]],
 [18*mm,28*mm,24*mm,24*mm,None])
body("Read the way it was meant to be read, this is a success story. It was written up as "
 "one <i>before</i> any candidate was actually decoded: audio-dependence dips partway through "
 "as the text prior competes for control, then recovers and keeps growing — ending with 71% of "
 "characters changing when the audio is removed. We kept that write-up unedited in the "
 "research log, because it turned out to be wrong.")
h2("3.6  What decoding actually found")
mathbox("The first candidate decoded on the full development set",[
 "candidate: epoch 20     2,703 clips     reference loop b2/s4/t0.95",
 "",
 "                    corpus WER  =  112.0 %",
 "",
 "reference : 'he was in a fevered state of mind owing to the blight...'",
 "hypothesis: 'and the rest of the party followed them through the forest...'",
 "",
 "epoch 28 (partial, 696 clips)  =  111.0 %"],
 "A number above 100% means insertions are dominating: fluent, grammatical English, roughly "
 "the right length, but unrelated to the audio. This is exactly the signature Part 1 said to "
 "watch for — the text prior writing on its own, with no input from the audio at all.")
h2("3.7  The diagnosis — ruling out the boring explanations first")
box("think","When a number is catastrophic, suspect the measurement before the model",[
 "A 112% reading has two possible explanations: either the model is broken, or the measurement "
 "is. Jumping straight to the exciting explanation is how people waste days chasing ghosts. So "
 "we ruled out the boring explanations first, cheapest checks first.",
 "<b>1. Is the checkpoint intact?</b> LoRA tensor norms were healthy. The loading routine "
 "verified an exact byte match against the saved file. The adapter's gain loaded correctly.",
 "<b>2. Is it a decoder-configuration artifact?</b> The same babble showed up at both block 2 "
 "and block 4, so it isn't a width problem.",
 "<b>3. Is the screening script itself wrong?</b> This was the decisive test. We ran the "
 "<i>trainer's own</i> decode function on the reloaded final checkpoint. It reproduced the "
 "same training-time ablation statistics (0.587, close to the live 0.710) <b>and</b> it "
 "produced babble too. The live model and the saved model are the same model — and that model "
 "babbles.",
 "Only after all three checks failed to find a measurement bug did we accept the conclusion."])
box("kill","The verdict",[
 "The end-to-end run <b>never learned to transcribe</b>. All 40 epochs, roughly $32, and it "
 "produced no usable model at all. <b>The staged curriculum is necessary, at least at this "
 "budget.</b>",
 "One confound was flagged before the run even started, and it still stands: gradient clipping "
 "was active on 100% of steps, so the adapter effectively trained at only a fraction of its "
 "intended learning rate. That means the honest conclusion is 'end-to-end <i>as configured</i> "
 "failed', not 'end-to-end can never work'. Writing the confound down in advance is what keeps "
 "that distinction honest instead of convenient after the fact."])
h2("3.8  The instrument lesson — worth more than the verdict")
box("teach","A difference metric cannot certify a property",[
 "The ablation tripwire measures whether audio <b>changes</b> the output. It does not measure "
 "whether audio <b>determines</b> a correct output. Two <i>completely different</i> pieces of "
 "fluent babble naturally differ by 60–80% of their characters, with no meaning involved at "
 "all.",
 "So the arc we celebrated — 0.18 → 0.25 → 0.71 — was never grounding actually improving. It "
 "was the model shifting from <i>the same babble no matter what the audio says</i> to <i>the "
 "audio nudges which babble comes out</i>. The gate did the job it was designed for — catching "
 "total deafness — and we then misread it as certifying something it structurally cannot see.",
 "<b>The general lesson:</b> any instrument that measures <i>change</i> rather than "
 "<i>accuracy</i> has this exact blind spot. And the blind spot stays invisible for as long as "
 "the system happens to be working."])
box("teach","Distinguish what a metric RANKS from what a metric MEANS",[
 "Development cross-entropy sat flat near 5.5 for the whole run. That's a perplexity of "
 "roughly 250 per token — meaning the model was choosing among about 250 candidates at every "
 "single position. A model that's genuinely transcribing speech is choosing among a handful.",
 "This metric had already been judged untrustworthy, because it <i>ranks</i> checkpoints "
 "backwards elsewhere in this project (measured directly, Spearman −1.00). That judgement was "
 "correct. But it got wrongly extended to the metric's <i>level</i> as well. Being unreliable "
 "for ranking and being meaningless as a level are two separate faults.",
 "<b>When you stop trusting a metric, write down exactly which of its uses you distrust — not "
 "all of them by default.</b>"])
box("teach","The structural gap, and its price",[
 "Nothing during training ever actually decoded against the reference transcript. Every "
 "instrument we had running measured a proxy instead — a loss, a likelihood, a difference.",
 "A single periodic decode of two dozen clips, scored as WER, would have cost about ten cents "
 "per epoch. It would have read roughly 110 at epoch 5 and killed the run for $4 instead of "
 "$32.",
 "<b>If no metric during training measures the actual quantity you ship, the run is "
 "unsupervised — no matter how many numbers you're logging.</b>"])
pb()

# ══════════════════════════════ PART 4 — THE GATE
banner("PART 4","The instrument built from that failure — the decode-WER gate")
box("why","",[
 "The failure wasn't caused by a bad idea. It was caused by a blind instrument. Before "
 "spending any more training money, that blind spot had to be closed. Otherwise the next "
 "experiment would fail the exact same way and cost the exact same amount."])
h2("4.1  What it does")
body("At set epochs, the trainer pauses and greedily decodes 24 held-out, speaker-disjoint dev "
 "clips. It scores corpus WER against the true transcripts, using the same normalisation as "
 "every other scoring path in the project. That number gets printed, logged, and stamped into "
 "that epoch's checkpoint. If it stays above a threshold from a set epoch onward, the run "
 "kills itself automatically.")
h2("4.2  Every design decision, with its reason")
table(["Decision","Value","Why exactly this"],
 [["Metric","corpus WER vs reference",
   "The only in-training metric that measures the shipped quantity"],
  ["Clips","24","A health check, not a ranking. Selection still decodes the full dev set"],
  ["Cadence","1,2,3,5,8,12,16,20,25,30,35,40",
   "Dense early because that is where runs die; sparse later where they only drift"],
  ["Kill bar","95","Babble reads 100+; a merely bad transcriber reads far below. The gap is "
   "where the signal is unambiguous"],
  ["Kill epoch","5","Epochs 1–3 log only. Early decodes are rough for every recipe, and a gate "
   "that fires on a fair start is worse than no gate"],
  ["Ordering","kill AFTER checkpoints save",
   "A killed run must leave its evidence. The Part 3 post-mortem was only possible because "
   "checkpoints survived"]],
 [24*mm,36*mm,None])
box("think","Why the bar is 95 and not 20",[
 "The tempting design sets the bar close to the champion's quality and kills anything that "
 "isn't promising. That's the wrong instrument for this job.",
 "This gate answers exactly one question: <b>is this model transcribing at all?</b> The answer "
 "separates cleanly at around 100. Insertion-dominated babble cannot score below that, while "
 "even a genuinely poor transcriber scores far under it.",
 "A tighter bar would have to tell 'bad but learning' apart from 'not learning at all', and 24 "
 "clips just can't do that reliably. <b>Set a gate where the signal is unambiguous — not where "
 "your ambition happens to sit.</b>"])
body("This instrument is covered by 22 automated checks. Some are behavioural tests on the "
 "scoring function, including the above-100 insertion signature described earlier. Others are "
 "structural tests confirming the probe always compares against the true reference, and that "
 "the kill can never fire before checkpoints are actually written. These checks run before "
 "every commit, so the gate can never be silently removed by accident.")
pb()

# ══════════════════════════════ PART 5 — EXPERIMENT 3: HYBRID
banner("PART 5","Experiment 3 — keep grounding, drop SFT")
h2("5.1  The thinking: what the previous failure licensed")
box("think","Designing the next experiment from the last one's evidence",[
 "Experiment 2 showed that a cold start fails. It did <i>not</i> show which stage was doing "
 "the necessary work. Two hypotheses remained, and this next experiment can tell them apart:",
 "<b>(a) Grounding is the missing ingredient.</b> The adapter needs to learn the words first, "
 "before joint training can work at all. If this is true, starting from stage 1's output and "
 "then training jointly should succeed — and the chain collapses from three stages down to "
 "two.",
 "<b>(b) Something about SFT specifically is necessary.</b> In that case, hypothesis (a) fails "
 "too, no matter how it's initialised.",
 "This experiment is the cheapest way to tell them apart. That's the whole art of sequencing "
 "experiments: <b>pick the one whose outcome splits your remaining hypotheses, not the one "
 "you'd most like to see confirmed.</b>"])
h2("5.2  The design — single variable, enforced by a test")
body("The configuration file is the failed run's file with exactly two values changed: the "
 "run's name, and the adapter's initialisation path. That's not just a promise written in a "
 "comment — an automated test loads both configuration files, compares every value, and fails "
 "the build if any third value differs between them.")
diagram("Experiment 3 flow — reuse stage 1, then train jointly",[
 "  audio              text (target)",
 "    |                    |",
 "  [ENCODER] frozen   [ADAPTER] INIT FROM STAGE 1's OUTPUT (already CTC-grounded)",
 "    |________________________|",
 "                |",
 "         [DECODER] frozen  +  [LoRA] TRAINED FROM SCRATCH -- random init",
 "                |",
 "         diffusion CE loss ONLY -- stage 1 kept, stage 2 (SFT) SKIPPED",
 "                |",
 "         adapter (warm-started) AND LoRA updated together, jointly"])
box("pitfall","A near-miss caught in the pre-launch review",[
 "A different checkpoint on disk had a similar name and looked like a plausible grounding "
 "artifact to use. Loading it would have silently introduced a <b>second variable</b>: it was "
 "trained at stride 2, meaning a different audio frame rate. Conv1d parameter shapes look "
 "identical across strides, so it would have loaded without any error — and quietly trained "
 "the whole 12.5 Hz design at 6.25 Hz instead.",
 "During review, we printed each candidate's recorded metadata instead of trusting the "
 "filename, and rejected the wrong one before launch. <b>Verify that artifacts are what you "
 "think they are by reading their actual contents — never by trusting their names.</b>"])
h2("5.3  Pre-registered, written into the config before launch")
bullets([
 "<b>Confirm:</b> decode-WER sane (&lt; 95) from epoch 1 and falling → grounding transfers → "
 "run to completion and compare against 4.60.",
 "<b>Refute:</b> decode-WER above 95 at epoch 5 → the gate fires → grounding alone does not "
 "survive joint training, and SFT's role is the necessary one.",
])
h2("5.4  What happened")
table(["Epoch","Decode-WER probe","Train loss","Gain","Ablation difference"],
 [["1","467.5","4.852","0.3960","1.849"],
  ["2","156.0","4.644","0.4227","—"],
  ["3","173.7","4.574","0.4251","0.718"],
  ["4","—","4.575","0.4259","—"],
  ["5","<b>265.8 → KILL</b>","4.496","0.4229","1.699"]],
 [18*mm,32*mm,26*mm,22*mm,None])
box("verdict","The gate's first live firing",[
 "Killed at epoch 5. Five checkpoints saved for later inspection. <b>Roughly $4 spent</b> — "
 "the exact same failure shape that had cost $32 just three days earlier.",
 "<b>A CTC-grounded initialisation does not survive joint cross-entropy training.</b> Dropping "
 "the SFT stage doesn't work. Hypothesis (a) is dead. Hypothesis (b) is now the live one.",
 "Worth noting: the old ablation tripwire read 0.72–1.85 throughout this run — babble compared "
 "against babble, exactly as Part 3 predicted it would behave. Two instruments watched the "
 "same run, and only one of them saw anything true."])
box("teach","What a gate is actually worth",[
 "Same failure, happening twice, three days apart: <b>$32 without a working gate, $4 with "
 "one.</b>",
 "A gate's value isn't cleverness. Its value is that it fires <i>early</i>, "
 "<i>automatically</i>, and <i>saves the evidence</i> as it goes. That turns a failure into a "
 "cheap data point instead of an expensive post-mortem."])
pb()

# ══════════════════════════════ PART 6 — THE DISCOVERY
banner("PART 6","The discovery — grounding and legibility are different properties")
box("why","",[
 "Two experiments had now failed. The obvious summary was 'the recipe is fragile, keep all "
 "three stages'. But that summary explains nothing and predicts nothing — it just describes "
 "what happened, it doesn't help us understand why. The better question is: what "
 "<i>specifically</i> does the stage we keep failing to remove actually provide?"])
h2("6.1  The thinking: how to turn two failures into a mechanism")
box("think","Designing an experiment that isolates a property, not a performance",[
 "Both failures produced fluent, unrelated text. Both had an adapter that could, by CTC's own "
 "measure, correctly encode the words. So the missing thing isn't <i>information</i> — it's "
 "something about the <i>form</i> that information takes.",
 "To test that idea, we stripped everything else away. Take adapters from different training "
 "stages, feed each one into the <b>same frozen decoder with NO LoRA at all</b>, decode the "
 "same clips, and just read the output. No training, no tuning, no metric that could hide "
 "behind an average. Just look directly at the text.",
 "<b>The design principle here:</b> when you suspect a qualitative difference, build the "
 "comparison that makes it visible to the naked eye first, before you build one that reduces "
 "it to a single number. If the effect is real, you'll be able to see it. If you can only see "
 "it through a statistic, be suspicious of it."])
diagram("The three-way test flow — same decoder, same clips, different adapters",[
 "         SAME frozen decoder, SAME dev clips, NO LoRA in B or C",
 "",
 "  Arm A:  hybrid adapter (epoch 5)  -->  [DECODER frozen]  -->  babble loops",
 "  Arm B:  Stage-1 CTC-only adapter  -->  [DECODER frozen]  -->  'The The The...'",
 "  Arm C:  Stage-2 SFT adapter       -->  [DECODER frozen]  -->  near-perfect text",
 "",
 "  only the ADAPTER changes between rows -- everything else is held fixed"])
h2("6.2  The design and the result")
table(["Arm","Adapter from","LoRA","Output"],
 [["A","hybrid run, epoch 5","its own","repetitive babble loops"],
  ["B","Stage 1 (CTC grounding) only","<b>none</b>","<i>\"The The The The...\"</i> — degeneracy"],
  ["C","Stage 2 (SFT) only","<b>none</b>","<i>near-perfect transcripts</i>"]],
 [12*mm,50*mm,18*mm,None])
diagram("Arm C, verbatim — SFT adapter, ZERO LoRA, frozen decoder",[
 "REF: he was in a fevered state of mind owing to the blight his wife's action",
 "HYP: he was in a fever state state of mind owing to the blight his wife's act",
 "",
 "REF: he would have to pay her the money which she would now regularly demand",
 "HYP: he would have to pay her the money she would regularly demand",
 "",
 "REF: he also thought of his managerial position",
 "HYP: he also thought of his managerial position          <-- exact match"])
h2("6.3  The distinction, stated precisely")
box("lesson","Grounding is not legibility",[
 "<b>Grounding</b> means the adapter's output is actually determined by the audio. Stage 1 "
 "produces this. Its CTC dev-WER of 14% proves the words are recoverable from those vectors.",
 "<b>Legibility</b> means the decoder can <i>read</i> those vectors — they land where token "
 "embeddings land, in a form attention can actually use. Stage 2 produces this.",
 "Stage 1 is grounded but illegible. The information is present, but the reader can't parse "
 "it, so the decoder falls back on its own text prior instead. <b>That's why both failures "
 "produced fluent unrelated English instead of noise.</b> The failure was never 'the model "
 "learned nothing' — it was 'the model learned to ignore an input it couldn't read'.",
 "<b>Legibility is the scarce resource, and joint training cannot bootstrap it from "
 "scratch</b> — not from a random adapter (Experiment 2), and not from a grounded one "
 "(Experiment 3). In both cases, the decoder's prior offers an easier path downhill than "
 "learning to read a whole new language. It wins the race before legibility ever has a chance "
 "to form."])
box("concept","What 'legible' means geometrically — picture the space",[
 "The decoder's input lives in a 2048-dimensional space. Its 151,936 token embeddings don't "
 "fill that whole space — they occupy a thin, structured region inside it, called a "
 "<b>manifold</b>. Every input the decoder was ever trained on lives on that manifold.",
 "The adapter emits its own vectors into that same space. What matters is <b>exactly where "
 "they land</b>:",
 "<b>Wrong scale</b> — 10 to 50 times too large. Attention treats these as outlier noise and "
 "ignores them entirely. This is exactly what the gain initialisation prevents.",
 "<b>Right scale, wrong region</b> — correct size, but off the manifold. The decoder receives "
 "something unlike anything it has ever seen, extracts nothing useful from it, and falls back "
 "on its own prior instead. <b>This is the CTC-trained adapter.</b> It's perfectly informative "
 "to a simple linear readout, and completely meaningless to a transformer.",
 "<b>On the manifold</b> — vectors that land exactly where token embeddings sit, so attention "
 "processes them the same way it processes real words. <b>This is the SFT-trained "
 "adapter.</b>"])
box("teach","Why only ONE stage can produce legibility — follow the gradient",[
 "For each stage, ask where the error signal actually travels.",
 "<b>Stage 1 (CTC only):</b> adapter → linear readout → loss. The decoder is not in this path "
 "at all. No gradient ever tells the adapter anything about what the decoder can actually "
 "read.",
 "<b>Stage 2 (CTC + CE through the decoder):</b> adapter → <i>all 28 frozen layers</i> → loss. "
 "The gradient gets backpropagated <i>through</i> the decoder, so it carries real information "
 "about how the decoder responds to these specific vectors. The decoder's weights never move — "
 "but its structure still shapes the gradient the adapter receives. <b>A frozen model can "
 "still teach, because differentiating through it reveals what it's able to read.</b>",
 "<b>Stage 3 (LoRA):</b> here the adapter is frozen, and the decoder adjusts to it instead.",
 "So exactly one stage can create legibility — and it's the one both failed experiments tried "
 "to remove or replace. Both failures were predictable just from this diagram, which is "
 "exactly why we're drawing it here."])
h2("6.4  Quantifying it — what is each stage actually worth?")
mathbox("Full dev-clean, 2,703 clips, reference loop b2/s4/t0.95",[
 "SFT adapter alone, LoRA ZEROED    ->    8.13 % WER    (21 empty hypotheses)",
 "",
 "for scale, each on its own set and decoder:",
 "   champion, engine b4s4-seq, full dev-clean    ->   4.62 %",
 "   champion, reference loop, full test-clean    ->   4.60 %",
 "   this project's FIRST-generation champion     ->   9.00 %"],
 "A 5.25-million-parameter interface, driving a completely unmodified 1.7-billion-parameter "
 "text model, transcribes at 8.13 — better than this project's entire first-generation system. "
 "The 17.4-million-parameter LoRA is worth roughly three and a half points on top (an "
 "approximate comparison: the reference figures come from different sets and decoders, as "
 "labelled), plus the termination fix that removes the 21 empty outputs.")
box("teach","What this changes about how to think about the system",[
 "The intuitive picture — 'the adapter hears, the LoRA does the language work' — turns out to "
 "be wrong. After SFT, the adapter is already doing full speech recognition <i>through</i> a "
 "completely frozen text model. The LoRA is polish on top: real, worth real points, but still "
 "just polish.",
 "This had two immediate consequences. First, we retired the clip-relaxation retry idea, "
 "because the same clipping setting had already produced 4.60 when the adapter was legible, "
 "and no learning-rate change has a story for <i>creating</i> legibility in the first place. "
 "Second, every remaining simplification now has to target a stage where legibility already "
 "exists — which is exactly what Experiment 5 does.",
 "It also raises the value of anything that improves the adapter itself — more data, a bigger "
 "receptive field, denser supervision — because this small component is the one actually "
 "carrying the whole system."])
pb()

# ══════════════════════════════ PART 7 — THE SPEED TRACK
banner("PART 7","The speed track — training wide in order to decode wide")
h2("7.1  The concept: what speed means here, and which number matters")
box("concept","Real-time factor, single-stream",[
 "<b>Real-time factor</b> means seconds of audio transcribed per second of actual wall-clock "
 "time. A factor of 7.0× means a one-hour recording takes about eight and a half minutes to "
 "transcribe.",
 "It's measured <b>single-stream</b> — one request at a time, no batching. That's the honest "
 "number for latency, which is what a real user actually experiences. Batched throughput is a "
 "different and much larger figure, and we never mix the two up in this document."])
mathbox("Why block width is the lever",[
 "a 40-token transcript, autoregressive:      40 forward passes",
 "block diffusion at width 4, ~2 passes/block: 10 blocks x 2  =  ~20 passes",
 "block diffusion at width 32, ~8 passes/block: 2 blocks x 8  =  ~16 passes",
 "",
 "the forward pass is the unit of cost -- one traversal of 1.7B parameters --",
 "and it costs the same whether it decides 1 token or 32."],
 "This is the entire economic argument for a diffusion decoder. It also explains why the "
 "gains taper off: doubling the width doesn't halve the cost, because wider canvases need more "
 "passes to settle on an answer. Exactly where that trade-off lands is an empirical question — "
 "and that's what this part measures.")
h2("7.2  The thinking: a ladder, not a leap")
box("think","Never buy the experiment before buying the evidence that it is not doomed",[
 "The obvious move is to just retrain on a wide-block base and see what happens. That costs "
 "$15, and it could fail for a reason that's discoverable for $0 instead.",
 "So we gated that spend behind two cheap rungs first, each with a <b>pre-registered pass "
 "condition</b> written down before it ran. The general principle: break an expensive bet down "
 "into the cheapest questions that could kill it, and ask those first, cheapest to most "
 "expensive.",
 "There was one specific worry worth naming here: the adapter we planned to reuse was trained "
 "against a <i>different</i> base model. Rungs 1 and 2 exist purely to test whether that reuse "
 "is actually legitimate."])
table(["Rung","Cost","The question","Result"],
 [["L1","$0","Do the two bases share an input space? (embedding cosine)",
   "median <b>0.999799</b> — PASS"],
  ["L2","~$1","Is our adapter legible to the new base with NO LoRA at all?",
   "near-transcripts; zeroed audio collapses; 0/50 identical — <b>PASS</b>"],
  ["L3","~$15","Does a LoRA retrained at width 32 hold quality?","see below"]],
 [12*mm,14*mm,62*mm,None])
box("teach","Why reusing an adapter across two decoders is defensible — and how it was checked",[
 "A fair objection: that adapter was trained against the block-4 model, so why would it work "
 "on block-32 at all?",
 "First, the adapter's output contract is with the <b>input embedding space</b>, not with the "
 "decoder's internal workings. It only has to emit things that look like token embeddings. "
 "Second, L1 measured that this space barely moved between the two models — cosine similarity "
 "0.9998. Third, and most decisively, L2 tested the objection <i>empirically</i>: if the "
 "adapter really had been fitted to block-4's internals, feeding it into the block-32 model "
 "with no LoRA should produce garbage. Instead it produced real transcripts.",
 "The honest caveat: some part of any remaining quality gap could still be adapter-decoder "
 "mismatch. The planned response, if a candidate narrowly missed the bar, was to re-run SFT "
 "through the block-32 base for about $12. Buy the $15 transfer bet first, before the $27 "
 "full retrain."])
diagram("L3 flow — full recipe reused, only LoRA retrained for the new base",[
 "  audio              text (target)",
 "    |                    |",
 "  [ENCODER] frozen   [ADAPTER] REUSED from champion Stage 2 -- frozen, unchanged",
 "    |________________________|",
 "                |",
 "     [DECODER: block-32 base] frozen  +  [LoRA] TRAINED FRESH at width 32",
 "                |",
 "     CTC (stage 1) and SFT (stage 2) both reused as-is from the champion.",
 "     Only stage 3 (LoRA) is new training, targeting the new block-32 decoder."])
h2("7.3  L3 — the training run and its screen")
body("Only the LoRA was retrained. The champion's SFT adapter stayed exactly as it was, "
 "frozen, and just the base decoder and the supervision width both moved to 32. Everything "
 "else — the data, the seed, the learning rate, the objective flags, 25 epochs, keeping every "
 "epoch — matched the champion's stage 3 exactly.")
table(["Candidate (epoch)","Full dev-clean WER","Empty outputs","Severe"],
 [["8","<b>6.95</b>","0","2"],
  ["20","7.49","0","2"],
  ["16","7.69","0","0"],
  ["25 (best dev cross-entropy)","7.82","0","1"]],
 [50*mm,40*mm,26*mm,None])
box("lesson","The width cliff is gone — by construction",[
 "<b>Zero empty outputs at width 32</b>, where the block-4 model produced 112 empty "
 "transcripts once pushed to width 8. Training the model at the width you plan to decode at "
 "removes the cliff completely.",
 "This confirms the mechanism from Part 2 as an actual design rule, not just an observation: "
 "the model fails outside the canvas shape it was trained on, and the fix is simply to train "
 "on the shape you actually intend to serve."])
box("notebook","",[
 "The checkpoint the cheap metric preferred — epoch 25, with the best development cross-entropy "
 "— turned out to be the <b>worst</b> of the four decoders. The earliest candidate was the "
 "best. That's the fourth independent case where this metric ranks backwards, and the first "
 "time it was allowed to make no decision at all. Keeping every epoch cost some storage. "
 "Trusting the metric instead would have cost the whole experiment."])

h2("7.4  The fairness sweep — and a finding that reversed an earlier one")
box("think","When your challenger loses, first ask whether the fight was fair",[
 "The block-32 screen scored 6.95 against the shipped 4.78. Before treating that as a final "
 "verdict, we had to check one asymmetry: <b>every screen arm used confidence-ordered "
 "commits</b>, while the shipped 4.78 is itself the product of a fifty-arm sweep in which "
 "sequential commits scored 0.22 <i>better</i>.",
 "So the incumbent had been tuned, and the challenger had not. Comparing them like that just "
 "measures how much tuning is worth, which we already knew.",
 "<b>Where the line sits between a fair comparison and a moving goalpost:</b> a change that "
 "makes the two sides <i>comparable</i> is legitimate. A change that just gives the challenger "
 "extra attempts is not. So we pre-registered the sweep before running it: one small dial "
 "sweep, and if the best arm still misses the gate, L3 closes as a negative result. No further "
 "attempts after that.",
 "This sweep also supplied something the screen couldn't: <b>the speed measurement</b>. Every "
 "screen arm had been resumed after an operational incident (Part 11), and the engine "
 "deliberately nulls out timing on resumed runs, so it can never report a fabricated "
 "throughput. Fresh runs record timing properly."])
table(["Arm (all full dev-clean, 2,703 clips, engine)","WER","Severe","Real-time"],
 [["b32 · 16 steps · <b>dynamic</b>","<b>6.97</b>","1","21.4×"],
  ["b32 · 8 steps · dynamic","7.06","1","21.6×"],
  ["b32 · 16 steps · sequential","7.83","1","8.2×"],
  ["b32 · 8 steps · t0.99 · sequential","10.81","3","14.3×"],
  ["b32 · 8 steps · sequential","10.86","3","12.9×"],
  ["b4 champion, same GPU (control)","<b>4.69</b>","0","<b>4.0×</b>"]],
 [62*mm,20*mm,18*mm,None])
box("lesson","Commit order reverses sign with block width — a genuinely new result",[
 "At block 4, sequential commits BEAT confidence-ordered ones by 0.22. At block 32, sequential "
 "is <b>worse by about 2.5 points AND slower</b> — 12.9× against 21.6×. Our prediction going "
 "into this sweep, that sequential would help here too, was wrong in both directions at once.",
 "<b>The mechanism.</b> At width 4 with 4 steps, sequential is committing roughly one token per "
 "pass — it approximates autoregressive decoding, which is why it wins there. At width 32 with "
 "8 steps, sequential forces four tokens per pass <i>in fixed positional order</i>. It commits "
 "whatever sits in those positions regardless of how certain the model is, while "
 "confidence-ordering commits what the model actually knows and defers the rest.",
 "<b>The rule this gives us:</b> the best commit order depends on block width. It's not a "
 "global property of the model. Anyone who carried our block-4 finding straight over to a "
 "wider setting would have carried it in the wrong direction."])
h2("7.5  What kind of errors does block-32 actually make?")
body("A WER gap by itself doesn't say much about <i>why</i> a model is worse. So we compared "
 "the b4 champion and the best b32 arm on the exact same 1,787 clips, on the same GPU, and "
 "looked at where the extra errors actually came from.")
table(["","WER","substitutions","deletions","insertions"],
 [["b4 champion","4.67","3.77","0.43","0.46"],
  ["b32 best","6.92","5.00","0.88","1.04"]],
 [30*mm,20*mm,26*mm,22*mm])
box("lesson","Four things the error breakdown shows",[
 "<b>1. It's not a broken model — it's a blurrier one.</b> Zero empty outputs. The hypothesis "
 "length matches the reference length exactly as well as the champion's does. This looks "
 "nothing like the width-8 collapse from Part 2, where 112 clips came back completely empty.",
 "<b>2. The damage is concentrated, not spread evenly.</b> Of 1,787 clips, 989 were byte-for-"
 "byte identical between the two systems, and 169 were actually <i>better</i> under block-32. "
 "The worst 5% of clips carried 41% of all the extra errors.",
 "<b>3. It is NOT a long-sequence problem.</b> Our own prior guess was that wide blocks would "
 "degrade on long clips, since more of the transcript gets decided with less committed context "
 "around it. The gap turned out to be flat across clip-length quartiles: +2.42, +2.49, +2.19, "
 "+2.18 from shortest to longest. Whatever is going wrong happens <i>inside</i> a block, not "
 "across blocks.",
 "<b>4. The failure pattern is visible directly in the text</b> — word-boundary splits "
 "(<i>grandam</i> becomes <i>grand dame</i>) and local duplications (<i>his his</i>, "
 "<i>to to</i>). This is exactly what you'd expect when 32 slots get filled in "
 "semi-independently over a handful of passes: neighbouring positions don't fully coordinate "
 "on where one word ends and the next begins."])
box("verdict","L3 — closed on the gate, with a real operating point and a real mechanism recorded",[
 "<b>Pre-registered gate:</b> dominate the incumbent outright, or deliver at least 2× the speed "
 "at no more than +0.5 WER against 4.78 at 7.0×.",
 "<b>Speed: passes, clearly.</b> On the exact same GPU, block-4 measured 4.0× and block-32 "
 "measured 21.4× — a <b>5.35× speedup</b>, measured directly rather than estimated.",
 "<b>Quality: fails, decisively.</b> 6.97 against 4.69 (same-GPU control) is <b>+2.28</b>, more "
 "than four times the allowance. Speed can't rescue this, because the WER condition fails on "
 "its own, independent of speed.",
 "<b>So L3 does not ship, and block-4 remains the served configuration.</b> What it bought: "
 "the width cliff explained and removed by construction, the commit-order-versus-width "
 "relationship, confirmation the adapter transfers across base models, and — thanks to the "
 "error diagnosis — a specific hypothesis for a follow-up. The regression looks like a "
 "<i>within-block coordination</i> problem, not a fundamental limit. That points straight at "
 "re-running SFT through the block-32 base as the next thing to try, rather than a vague hope. "
 "Total cost across training, the dial sweep, and diagnosis: about $17."])
box("teach","This is a different KIND of failure from Parts 3 and 5",[
 "Experiments 2 and 3 failed <i>at the task itself</i>. They produced babble. The models "
 "simply didn't work.",
 "L3 <b>works</b>. It transcribes correctly, has zero empty outputs, and scores around 7 WER — "
 "a genuinely functioning wide-block recogniser. It just isn't good enough yet to replace a "
 "4.78 incumbent.",
 "That distinction matters for deciding what to do next. 'The approach is broken' and 'this "
 "particular build isn't competitive yet' point toward completely different follow-up "
 "experiments."])
pb()

# ══════════════════════════════ PART 8 — EXPERIMENT 5
banner("PART 8","Experiment 5 — is the GROUNDING stage redundant?  (running)")
h2("8.1  The thinking: the mirror image of Experiment 3")
box("think","Why this bet is different from the two that failed",[
 "Part 6 established that SFT is the stage that can't be removed, because it's the only one "
 "that can create legibility. The natural next question is the mirror image of that: "
 "<b>if SFT already contains both a CTC term AND a decoder-path term, does the separate "
 "grounding stage that comes before it add anything at all?</b>",
 "Experiments 2 and 3 both failed because they asked joint training to <i>create</i> "
 "legibility from nothing, while a competing text prior offered an easier path downhill. "
 "<b>This experiment does not remove the stage that creates legibility.</b> It keeps stage 2 "
 "exactly as it is, and only deletes the stage <i>before</i> it — whose objective stage 2 "
 "already contains anyway.",
 "So the failure mode that killed the previous two experiments doesn't obviously apply here. "
 "That's exactly what makes it worth running instead of just assuming the answer. And it's "
 "also why the caveat still holds: this is a reason to test the idea, not a reason to already "
 "believe it.",
 "It's also the exact recipe used by the closest published system, which has no separate "
 "grounding stage at all. If this works, the chain drops from three stages to two — saving "
 "roughly eight GPU-hours and one dependency, with zero architectural changes."])
diagram("Experiment 5 flow (running) -- delete stage 1, keep stage 2 as-is",[
 "  audio              text (target)",
 "    |                    |",
 "  [ENCODER] frozen   [ADAPTER] TRAINED FROM SCRATCH -- random init, NO stage 1 first",
 "    |________________________|",
 "                |",
 "         [DECODER] frozen  (no LoRA in this stage)",
 "                |",
 "         CTC  +  diffusion CE, BOTH terms, through the frozen decoder",
 "                |",
 "         compare this adapter's CTC-dev-WER curve against the WARM curve",
 "         (the warm curve's adapter DID go through stage 1 first)"])
h2("8.2  The design, and two gates instead of one")
body("Everything matches the champion's stage 2, except the initialisation: a random adapter "
 "instead of the already-grounded one. The comparison curve already exists on disk, because "
 "that stage kept every single epoch. So this is a full trajectory compared against another "
 "trajectory, not just one number compared against a memory.")
table(["Gate","What it measures","Setting","Why that setting"],
 [["CTC dev-WER","Whether the adapter encodes the words at all","kill at epoch 20 if > 0.90",
   "Late and loose on purpose: historically the from-scratch CTC 'click' arrived around epoch "
   "28, so an early gate would kill a healthy run"],
  ["Decode-WER","Whether the system transcribes (the Part 4 gate)","kill at epoch 12 if > 95",
   "Later than the 5 used elsewhere: this run has no LoRA and is expected to read high early"]],
 [26*mm,44*mm,32*mm,None])
h3("Pre-registered before launch")
bullets([
 "<b>Confirm:</b> the cold curve descends into the warm run's territory (warm epoch 21 = 0.139) "
 "by epoch 40 → grounding is redundant → the chain becomes two stages.",
 "<b>Refute:</b> the curve never grounds, or plateaus far above the warm curve → stage 1 stays.",
])
h2("8.3  What has been measured so far")
table(["Epoch","WARM CTC dev-WER","warm dev-CE","COLD CTC dev-WER","cold train loss"],
 [["1","0.156","4.83","0.979","18.75"],
  ["2","0.164","1.61","0.252","10.20"],
  ["3","0.150","1.02","0.170","3.20"],
  ["4","0.151","0.95","0.1625","1.65"],
  ["5","—","—","0.1427","1.40"],
  ["6","—","—","0.1493","1.26"],
  ["7","—","—","<b>0.1377</b>","1.14"],
  ["21 (warm, best ever)","<b>0.139</b>","—","<i>already passed, epoch 7</i>",""]],
 [26*mm,26*mm,22*mm,None])
body("The decode-WER gate on this same run: <b>99.5 at epoch 1, 37.2 at epoch 3, 18.3 at "
 "epoch 4, 19.6 at epoch 7.</b> For comparison, the end-to-end experiment never read below 111 "
 "in its entire 40 epochs, and the hybrid experiment read 467 at epoch 1 and 265 at epoch 5.")
box("lesson","What these seven epochs show — and what they do not",[
 "The warm run starts pre-grounded at 0.156, because it inherited that from stage 1, and it "
 "barely moves from there. The cold run starts at 0.979 — near-total failure, exactly what "
 "you'd expect from a random adapter — and grounds <b>itself in three epochs</b>, reaching "
 "0.170 by epoch 3 against the warm run's 0.150.",
 "<b>By epoch 7, the cold run's CTC dev-WER (0.1377) has already passed the warm run's "
 "best-ever value (0.139) — with 33 epochs still to go.</b> A random adapter with no separate "
 "grounding stage has matched, and slightly beaten, an adapter that received an entire "
 "dedicated stage of CTC pretraining.",
 "And it's not just grounding — by epoch 4 it was already <i>transcribing</i>, at 18.3 WER "
 "with no LoRA at all. That's legibility forming in real time, and it's exactly what Part 6's "
 "mechanism predicts: this is the one stage whose gradient passes through the decoder.",
 "<b>What this is not, yet:</b> a final verdict. Seven epochs of forty, on two proxy metrics. "
 "CTC dev-WER scores an intermediate readout, not the shipped decode, and cross-entropy is "
 "known to rank backwards. The real bar is matching the warm curve's territory through epoch "
 "40, and the real test is decoding the finished adapter. Trajectories that looked strong "
 "early have disappointed this project before, so this is being watched carefully, not "
 "declared."])
box("live","Status at the time of writing",[
 "Epoch 7 of 40 on the A100, about 15.3 minutes per epoch, roughly eight and a half hours "
 "remaining, ~$16 budgeted. Its verdict decides whether this pipeline needs three stages or "
 "just two."])
pb()

# ══════════════════════════════ PART 9 — SUPPORTING PROBES
banner("PART 9","The supporting probes — small measurements that steer large decisions")
body("Not every experiment here is a full training run. These cost anywhere from nothing to a "
 "few dollars, and each one either unlocked or prevented a much larger spend down the line.")
h2("9.1  Is the decoder's autoregressive head still alive?")
body("<b>The question:</b> the decoder was converted from an ordinary left-to-right model into "
 "a diffusion model. Did that conversion destroy its ability to do plain next-token "
 "prediction? <b>Why it matters:</b> if that ability still works, we can add an extra "
 "next-token loss during training for more supervision, at no extra compute cost. "
 "<b>Measurement:</b> perplexity of 128.6, compared against a known-healthy comparable model's "
 "151.5, on identical token transitions. <b>Verdict:</b> alive.")
box("pitfall","This probe was nearly misread — and the fix is a general one",[
 "Our original pass/fail threshold was 'below 100', taken from general familiarity with "
 "language-model perplexity numbers. At 128.6, the head would have been recorded as degraded, "
 "and the experiment it unlocks would have been dropped entirely.",
 "But running the known-healthy reference model on the <b>same texts, with the same "
 "tokenisation</b>, showed the correct baseline was actually 151.5. That makes 128.6 "
 "excellent, not poor.",
 "<b>An absolute threshold borrowed from outside your own setup is really just a guess. "
 "Measure the control condition on your own data instead.</b>"])
h2("9.2  Is the 4.60 even trustworthy? The contamination check")
body("<b>The worry:</b> LibriSpeech transcripts come from public-domain books, and those books "
 "appear in the pretraining data of large language models. If the decoder has simply "
 "memorised these sentences, the headline number would be inflated by recall, not real "
 "recognition.")
mathbox("WER by how surprising the reference text is to the model (n = 2,512)",[
 "quartile 1 (most familiar text)   ->  3.18 % WER",
 "quartile 2                        ->  4.52 %",
 "quartile 3                        ->  5.37 %",
 "quartile 4 (most surprising)      ->  6.98 %",
 "",
 "reference perplexity range: 14.7  ->  52,000",
 "MINIMUM perplexity observed: 14.7   (memorised text sits at ~1-3)"],
 "Read this in three honest layers. First, a familiarity gradient does exist — but that's "
 "expected of any language-model-coupled recogniser; the prior legitimately helps recognition. "
 "Second, it's confounded by our own measured effects: the mean quartile length falls from "
 "28.8 words down to 11.3, and short clips independently measured worse anyway. Third, and "
 "most decisively, there is NO verbatim-memorisation signature. Truly memorised text would "
 "cluster near perplexity 1-3, and the lowest value we actually observed is 14.7.")
box("verdict","No evidence of verbatim contamination",[
 "Subtle contamination can't be fully ruled out without corpus-membership data we don't have "
 "access to. So every LibriSpeech number in this project now carries a one-line caveat, rather "
 "than a claim of being completely clean. <b>Cost: $0</b> — this was pure analysis of "
 "transcripts we already had on disk."])
h2("9.3  Fixing how confidence intervals are computed")
box("concept","Why resampling clips independently is wrong here",[
 "A confidence interval answers this question: if we had drawn a different evaluation set, how "
 "different would this number look? The bootstrap simulates that by resampling from the data "
 "we already have.",
 "Resampling individual <i>clips</i> assumes each clip is independent of the others. They are "
 "not. Dev-clean and test-clean each have about 40 speakers, and one speaker's clips share an "
 "accent, a recording channel, and a reading style — so their errors move together. Treating "
 "them as independent <b>understates the true variance</b>. It makes intervals too narrow and "
 "significance too easy to claim.",
 "The fix is the blockwise bootstrap: resample <b>speakers</b> instead of clips, taking all of "
 "one speaker's clips together each time. That way the real correlation survives into every "
 "replicate."])
mathbox("Measured on real decodes: how much were the intervals understating?",[
 "near-tie   (6.97 vs 7.06)   iid width 0.195  ->  speaker-blocked 0.207   =  +6 %",
 "large gap  (6.97 vs 10.86)  iid width 0.611  ->  speaker-blocked 1.12    =  +83 %"],
 "The size of the correction depends on the comparison, and it's worth stating this carefully. "
 "For a near-tie between two settings of the same model, speaker effects largely cancel out, "
 "because both systems face the exact same speakers — so past significance calls on near-ties "
 "still stand, and that's where most of our selection decisions actually live. For a large "
 "difference, where the two systems handle particular speakers very differently, the interval "
 "nearly DOUBLES. No conclusion in this project flips as a result, but error bars on headline "
 "improvements should now be read as roughly twice what was previously printed.")
pb()

# ══════════════════════════════ PART 10 — INFRASTRUCTURE
banner("PART 10","The instruments built along the way")
body("Four pieces of infrastructure came out of these experiments. Each one exists because "
 "something went wrong without it, and each is covered by automated tests that run before "
 "every commit, so none of them can be silently removed later.")
h2("10.1  The decode-WER gate")
body("This is covered in Part 4. It was built after the $32 failure, and it paid for itself on "
 "its very first firing — turning an identical failure into a $4 data point instead.")
h2("10.2  Porting a whole training stage — and proving the port")
body("Stage 2 existed only as a cloud-platform function, which is exactly why training had "
 "drifted onto the wrong hardware. Moving it to the project's own A100 meant turning it into "
 "ordinary, portable code.")
box("teach","How a port is made trustworthy rather than merely plausible",[
 "Re-implementing a training objective is the most dangerous kind of change you can make. The "
 "failure mode is <b>silent</b>: a subtly different loss trains a subtly different model, "
 "every comparison against earlier runs quietly becomes meaningless, and no error is ever "
 "raised to warn you.",
 "So the port ships with 29 automated checks, where <b>each formula is re-derived "
 "independently</b> from the original's documented meaning and checked for exact numerical "
 "equality on random inputs. Any drift in either file fails the build immediately.",
 "One piece of test design mattered more than the rest. The stand-in decoder used in testing "
 "<b>mixes positions through the attention mask</b>, rather than treating each position "
 "separately. Without that, gradient couldn't reach the audio prefix at all, and the test "
 "would have happily passed a port that trained absolutely nothing. It also means a wrong mask "
 "changes the output, so a broken attention pattern gets caught instead of silently tolerated.",
 "<b>And then it was checked against real hardware</b>, which is the part unit tests can never "
 "do on their own."])
table(["Epoch 1–2","Original (cloud, A10G)","Ported (A100)"],
 [["CTC dev-WER, ep1 / ep2","0.988 / 0.403","0.979 / 0.252"],
  ["train loss, ep1 / ep2","17.87 / 10.88","18.75 / 10.20"],
  ["gradient norm, ep1 / ep2","218.7 / 24.0","235.3 / 23.7"],
  ["minutes per epoch","~35","<b>15.4</b> (2.3× faster)"]],
 [46*mm,42*mm,None])
body("Every quantity landed in the same regime. The random streams differ, so they aren't "
 "identical, but nothing is off by a whole factor. The gradient-norm collapse from about 220 "
 "down to about 24 reproduces almost exactly, which also settles what that spike actually is: "
 "a start-of-training transient in the CTC term, not a bug.")
h2("10.3  Batched training — the economic enabler")
body("The per-clip training loop leaves the GPU at roughly 39% utilisation, because every clip "
 "gets its own separate forward and backward pass. A batched path computes the same per-sample "
 "losses in one padded batch forward instead. That's where roughly 3× cheaper epochs come "
 "from — and that's exactly what turns 100-hour adapter pretraining from unaffordable into "
 "routine.")
box("think","One design decision worth explaining",[
 "<b>Only the cross-entropy term gets batched.</b> CTC never touches the decoder at all — it "
 "just reads the adapter's output against the frozen embedding table — so it's already nearly "
 "free and stays per-clip. The decoder forward pass is essentially all of the compute, and "
 "that's precisely what the sequential loop was leaving idle most of the time.",
 "The batched path is <b>not</b> byte-identical in its random stream to the sequential one. So "
 "it's recorded in the resume guard and defaults to off. A run can never silently switch "
 "streams partway through."])
body("It's tested for equality against the sequential path using <b>ragged batches</b> — "
 "clips of different lengths mixed in one batch, which is exactly where padding bugs actually "
 "live — plus a check that a sample's loss never changes depending on which other clips share "
 "its batch.")
h2("10.4  Denser supervision — and a planning error caught before it cost anything")
box("kill","The queued 'dense AR auxiliary loss, ~15× free' item is INVALID as written",[
 "The plan had an item on it: add a next-token loss over the whole transcript in the same "
 "forward pass, for roughly 15× the supervision at no extra compute cost.",
 "It cannot actually work here, and the reason is our own attention convention. Attention is "
 "<b>block-causal</b> — within a block, every position can see every other position, which is "
 "confirmed by a passing test in this repository. So a hidden state at position <i>i</i> has "
 "already seen token <i>i+1</i> whenever the two share a block. Training it to predict "
 "<i>i+1</i> is <b>label leakage</b>: the loss falls beautifully and nothing gets learned at "
 "all.",
 "That's exactly the same class of defect that caused the Part 3 failure — a signal that looks "
 "perfectly healthy while the model learns nothing underneath. This time we caught it in "
 "design, for $0.",
 "The 15× figure came from a paper with a different attention convention than ours, and it had "
 "never actually been checked against our own attention mask."])
mathbox("The corrected designs, with honest density arithmetic",[
 "baseline: diffusion CE supervises n~U{1..4} masked slots in ONE sampled block",
 "          = ~2.5 supervised tokens per clip",
 "",
 "1. BLOCK-BOUNDARY AR   -- FREE",
 "   the LAST position of block k predicts the FIRST token of block k+1.",
 "   that position saw all of block k and NONE of block k+1 -> leak-free by construction.",
 "   density ~ L / BL  =  ~11 tokens at median L~44   ->  ~4x     (not 15x)",
 "",
 "2. FULL CAUSAL AR      -- 2x COMPUTE",
 "   a second forward with a causal mask, ~L predictions (~17x),",
 "   but it must then beat simply training twice as long."],
 "Design 1 is implemented, and its leak-freeness is proven directly against the ACTUAL "
 "attention mask — including a check that the naive dense version really DOES leak, so the "
 "test can't pass by accident. Design 2 is gated on the cheap design showing real signal "
 "first.")
pb()

# ══════════════════════════════ PART 11 — OPERATIONS
banner("PART 11","Three operational failures, and why they are in a research document")
body("These mistakes cost real money and real time. We record each one at the same standard "
 "as the scientific results, because in every case the fix turned out to be <b>structural</b> "
 "rather than just 'be more careful next time' — and that distinction is the part worth "
 "carrying forward.")
h2("11.1  A launch flag that was not set")
body("Four full-set decode jobs were launched on the cloud platform without its detach flag "
 "set. When the local client exited, the platform tore the jobs down mid-decode. They were "
 "resumable, so the committed work survived and under a dollar was lost overall — but roughly "
 "two hours of wall clock were, and the resumed runs also lost their timing measurements. "
 "That's exactly why Part 7's speed number needed a second sweep to exist at all.")
box("teach","Rules that depend on memory are not controls",[
 "This same failure class had already been documented once, on a different compute host, with "
 "a rule written specifically to prevent it. Following the rule in one place and not the other "
 "is exactly how process failures come back.",
 "<b>Fix:</b> a launcher script that injects the flag automatically, every time. The mistake "
 "is now impossible, not just discouraged."])
h2("11.2  An idle GPU left billing")
body("A rented A100 sat idle for hours after its last job finished, simply because stopping it "
 "was treated as an action that required approval first.")
box("teach","Authorising spend and stopping spend are opposites",[
 "The standing rule 'no compute spend without explicit approval' is about <i>starting</i> new "
 "spend. It had been mistakenly applied to <i>stopping</i> spend too — even though stopping is "
 "reversible, loses nothing, and needs no permission at all.",
 "<b>Fix:</b> pause idle instances immediately, and just report it afterward. Only actual "
 "deletion requires a real decision. Idle compute is now checked in every status report, "
 "instead of only when someone happens to ask about it."])
h2("11.3  A pause that was not a snapshot")
body("Pausing that instance only preserved its mounted home volume. The working directory "
 "lived on the container's temporary layer, and it got wiped — roughly eleven gigabytes of "
 "cached audio features, plus every checkpoint on that machine. The resume also returned a "
 "<i>new</i> instance identity and address, so any address we had pinned was now stale.")
box("lesson","Why this was an inconvenience rather than a disaster",[
 "Nothing irreplaceable was actually destroyed, for one specific reason: <b>the scientific "
 "record had already been archived before the pause</b> — logs, result files, and per-clip "
 "transcripts, about two megabytes total, committed to version control. The cached features "
 "were re-downloadable. The checkpoints belonged to two runs already closed as failures "
 "anyway. And the code itself was already in version control.",
 "Re-provisioning the machine then surfaced three environment problems that a long-running "
 "machine had been quietly hiding: two missing packages, and a base image whose library "
 "versions completely broke the decoder's modelling code. Each one was caught by an actual "
 "failure, and each was fixed by pinning to the exact versions the original environment used.",
 "<b>Three rules worth carrying forward:</b> keep durable data on the volume that actually "
 "survives a pause. Archive the record before any teardown. And treat an environment as "
 "unproven until something has actually run successfully in it. <b>A machine that has worked "
 "fine for days is not proof that its environment is reproducible.</b>"])
pb()

# ══════════════════════════════ PART 12 — THE PLAN FORWARD
banner("PART 12","The plan from here — what runs next, and under what condition")
h2("12.1  The vocabulary of this plan")
table(["Term","What it means","Why it exists"],
 [["Phase","A group of work with ONE question and ONE exit condition",
   "A phase ends when its question is answered, not when ideas run out"],
  ["Rung","A cheap probe that gates a more expensive one",
   "Buy the cheapest evidence that an expensive experiment is not doomed, before buying the "
   "experiment (Part 7 is the worked example)"],
  ["Gate","A pre-registered pass/fail rule, ideally automated",
   "Turns a full-budget failure into a small one, and removes the temptation to argue with a "
   "bad result afterwards"],
  ["Queue","ONE ordered list of everything pending, with price and gate",
   "Fifteen scattered cheap probes can eat a month; a single order with a hard cap prevents it"]],
 [20*mm,54*mm,None])
box("think","The rule that keeps a queue from becoming a hobby",[
 "<b>At most five probes between champion-defining runs.</b> Anything that doesn't get run by "
 "then rolls forward to next time.",
 "This rule exists because a plan review once found fifteen-plus attractive cheap probes all "
 "queued up — each one individually justified, but collectively a whole month of not training "
 "anything. Cheap probes feel productive, because they always produce a number. The cap forces "
 "the real question instead: <i>which five of these would actually change what the next real "
 "run does?</i>"])
h2("12.2  The board")
table(["Phase","Question","Status"],
 [["1A","Is the staged recipe necessary?",
   "<b>CLOSED</b> — yes. End-to-end failed ($32); hybrid failed ($4)"],
  ["1B","How much is free at decode time?",
   "<b>CLOSED</b> — 4.78 at 7.0× shipped; commit order worth 0.22"],
  ["2","Which stages can be merged or removed?",
   "<b>ACTIVE</b> — grounding-redundancy test running, passing so far"],
  ["3","What training upgrades apply to the winning recipe?",
   "PARTIAL — instruments built; runs wait on the Phase-2 verdict"],
  ["3S","Can single-stream latency be materially improved?",
   "<b>CLOSED</b> — L3 misses on quality; 3×+ speed at +2.2 WER recorded"],
  ["4","Ship the winner","PENDING — fires when 2 settles"],
  ["5","Hygiene: rotate credentials, pin, archive, tear down",
   "OWED — deliberately blocked while jobs run"]],
 [14*mm,52*mm,None])
h2("12.3  The queue, in order, with prices and gates")
table(["#","Item","Cost","Gate / pass condition"],
 [["1","<b>Grounding-redundancy verdict</b> (running)","~$16",
   "Cold CTC dev-WER reaches the warm curve (0.139) by epoch 40 → two-stage chain"],
  ["2","Stages 2+3 merge — joint adapter+LoRA <i>from</i> the SFT adapter","~$25",
   "Decode-WER gate at epoch 5 caps real exposure at ~$4"],
  ["3","Batched-trainer GPU validation (equality + NaN on a real batch)","~$1",
   "Must reproduce sequential losses before any run uses it"],
  ["4","Block-boundary AR auxiliary loss","~$5",
   "~4× supervision; must beat the same budget spent on more epochs"],
  ["5","Consensus decoding (k-sample, uses decoder randomness)","~$3",
   "≥0.1 WER improvement or dropped"],
  ["6","Checkpoint-merging variants over existing checkpoints","~$1",
   "Near-free: the artifacts are already on disk"],
  ["7","Three design probes: gain rescale · late-layer LoRA zeroing · encoder-layer tap",
   "~$10","Each pre-gated; informs the next architecture decision"],
  ["8","Text-only adaptation — inject rare words as pure text through the masking loss",
   "~$5","Improvement on multi-token words specifically"],
  ["9","<b>The next champion-defining run</b>: winning recipe + batched trainer + curriculum",
   "~$25–35","Decode-WER gated throughout"],
  ["10","Ship (Phase 4), then hygiene and credential rotation (Phase 5)","—","Non-optional"]],
 [8*mm,64*mm,16*mm,None])
h2("12.4  The experiments not yet run, explained properly")
h3("Merging stages 2 and 3")
body("<b>Idea:</b> after SFT, train the adapter and LoRA <i>together</i>, instead of freezing "
 "the adapter for the LoRA stage as we do now. <b>Why it might work where the others "
 "failed:</b> legibility already exists by this point, so Part 6's failure mode doesn't apply "
 "here. The only real question is whether letting the adapter keep moving helps or hurts. "
 "<b>Why it might not:</b> an adapter that keeps drifting while the decoder tries to adapt to "
 "it is a moving-target problem, and freezing it might be doing useful stabilising work. This "
 "one is genuinely open, and cheap to settle either way.")
h3("Denser supervision")
body("<b>Idea:</b> the diffusion loss currently supervises only about 2.5 tokens per clip. "
 "Block-boundary AR raises that roughly 4× for free (Part 10.4). All-block supervision is a "
 "further published variant on top of that — and it must be checked against our attention "
 "mask before it enters the plan, exactly the check the AR item should have gotten in the "
 "first place.")
h3("A wider adapter receptive field")
body("<b>Idea:</b> the current adapter's convolution sees a very short window of audio. A "
 "stacked convolutional version would see roughly 880 milliseconds instead — phone-to-syllable "
 "scale. <b>This is motivated directly by the measured error signature</b> from Part 1: "
 "multi-piece words are 7.5% of all words but 52% of all errors, at 13× the failure rate. And "
 "40% of substitutions are within a small character edit of correct. That reads as blurred "
 "acoustic detail, not a language failure.")
h3("100-hour adapter pretraining")
body("<b>Idea:</b> every run so far uses only a 30-hour subset of the 100 hours we already "
 "have cached. Pretrain the <i>adapter</i> on all 100 hours, then run the shorter chain on top "
 "of that. <b>Why the adapter specifically:</b> it's learning a representation, and "
 "representation quality scales with data, whereas LoRA is just polish. <b>Why it waits:</b> "
 "it becomes roughly three times cheaper once the batched trainer is fully wired in, so it's "
 "ordered by economics, not by preference. <b>Why it got more attractive this week:</b> Part 6 "
 "showed the adapter is what's really carrying the whole system, so giving the data-hungry "
 "component more data looks like a stronger bet than it did before.")
h3("Curriculum for the next champion run")
body("<b>Idea:</b> three separate published ideas — a bell-shaped masking-rate schedule, a "
 "glancing curriculum that sets per-sample difficulty from the model's own errors, and "
 "iterative self-correction — all point the same direction: train under harder masking, so "
 "that fast, high-mask decoding is in-distribution once you're actually serving the model. "
 "<b>Decision recorded:</b> merge these into ONE specification, rather than running three "
 "separate overlapping experiments. <b>Motivated by a measured negative:</b> inference-side "
 "tricks for fast decoding were already tried and failed, and the conclusion was that "
 "fast-and-clean decoding requires a retrain, not a decode-time fix.")
h2("12.5  What was deliberately refused")
box("think","Spend prevented is spend earned",[
 "A plan is judged as much by what it says no to as by what it actually runs. Each refusal "
 "below came from a review that took the idea seriously first, and produced a real reason for "
 "saying no."])
table(["Refused","The reasoning"],
 [["A larger (4B) decoder",
   "The system is exposure-limited at 30 hours, not capacity-limited. More decoder capacity "
   "addresses a bottleneck that has not been demonstrated"],
  ["Swapping the audio encoder",
   "Not the measured failure point; the error signature points at the adapter's temporal "
   "resolution instead"],
  ["Rebuilding as cross-attention",
   "Breaks the 22.7 M budget and the project's thesis. The prefix is 81 % of the attention "
   "cache, but the engine caches it and 7× real time says it is not the bottleneck"],
  ["Rebalancing the adapter/LoRA parameter split",
   "Premature until 100-hour pretraining shows which side is starved"],
  ["Swapping to a different open diffusion base model",
   "Considered after reading its technical report; declined by project decision. Its sampler "
   "design remains a decode-side idea worth testing"],
  ["The clip-relaxation retry (was queued, now retired)",
   "Part 6 removed its rationale: the same clipping produced 4.60 when the adapter was legible, "
   "and no learning-rate change has a story for creating legibility"]],
 [44*mm,None])
pb()

# ══════════════════════════════ PART 13 — LESSONS
banner("PART 13","The lessons, stated so they transfer")
h3("1. Measure the shipped quantity during training, or you are flying blind")
body("Loss, likelihood, and difference metrics are all proxies. A run can improve every one of "
 "them while still producing completely unusable output. That's not hypothetical — it's "
 "exactly what happened in Part 3. The cheapest possible measurement of the real thing costs "
 "just cents per epoch, and it outranks every proxy you could use instead.")
h3("2. A difference metric cannot certify a property")
body("'Zeroing the input changes the output' proves the input is being used. It does not prove "
 "the output is correct. Any instrument that measures change rather than accuracy has this "
 "exact hole in it, and the hole stays invisible for as long as the system happens to be "
 "working.")
h3("3. Separate what a metric ranks from what a metric means")
body("Development cross-entropy was correctly distrusted for ranking checkpoints — but then "
 "wrongly ignored for its overall level, even though its level had been announcing the failure "
 "for forty straight epochs. When you stop trusting a metric, write down exactly which of its "
 "uses you distrust, not all of them by default.")
h3("4. Gates pay for themselves on their first firing")
body("The same failure cost $32 without a gate, and $4 with one. A gate's job isn't to be "
 "clever. Its job is to fire early, fire automatically, and save the evidence when it fires.")
h3("5. Buy the cheapest evidence first")
body("The $15 speed experiment was gated behind a free measurement and a one-dollar probe, "
 "each with a pass condition written down in advance. Two rungs of cheap evidence turned a "
 "speculative spend into a justified one — and either rung failing would have prevented the "
 "spend entirely.")
h3("6. Check a borrowed claim against your own system before it enters the plan")
body("The '15× supervision for free' item was invalid under our own attention convention, and "
 "it would have trained the model on its own labels. It came from a paper with different "
 "conventions, and nobody had checked it against our actual mask. The cost of catching this in "
 "design instead of in a training run: nothing.")
h3("7. Negative results are the deliverable when the question was real")
body("Three experiments failed to beat the champion. Between them, they produced: the shipped "
 "decode configuration, the width-cliff rule, the commit-order-versus-width relationship, and "
 "the grounding-versus-legibility mechanism that now predicts which future experiments are "
 "worth running at all. An assumption turned into evidence is a real result, even when the "
 "evidence itself is disappointing.")
h3("8. Make discipline structural, not remembered")
body("Every rule that depended on a person simply remembering it has been broken at least once "
 "in this project. The rules that actually hold are wired directly into code: the pre-commit "
 "verification, the config-diff test that enforces single-variable experiments, the launcher "
 "that injects the flag nobody remembers to set, and the gate that can't be deleted without "
 "failing a test.")
box("notebook","",[
 "If there's one habit worth taking from this whole document, it's this: <b>write down what "
 "would refute you, before you run the experiment.</b> Every experiment here that produced a "
 "clean answer had its pre-registration sitting in version control before launch. Every messy "
 "interpretation, by contrast, came from a metric whose meaning got decided only after seeing "
 "its value."])
pb()

# ══════════════════════════════ APPENDIX
banner("APPENDIX","Ledger and provenance")
h2("A.1  What everything cost, and what it bought")
table(["Experiment","Cost","Outcome"],
 [["Decode sweep, 50 arms + full-set confirmation","~$17","<b>Shipped:</b> 4.78 at 7.0×"],
  ["End-to-end, no CTC, 40 epochs","~$32","<b>Failed.</b> Curriculum necessary + the instrument lesson"],
  ["Hybrid: grounded init, joint training","~$4","<b>Failed at the gate, epoch 5.</b> SFT not removable"],
  ["Grounding-vs-legibility three-way decode","~$0","<b>Mechanism found</b>"],
  ["SFT adapter alone, LoRA zeroed, full dev","~$0","<b>8.13</b> — quantifies each stage"],
  ["Autoregressive head probe","~$1","<b>Alive</b> — 128.6 vs 151.5"],
  ["Contamination proxy","$0","<b>No verbatim memorisation</b>"],
  ["Speed ladder L1 / L2","$0 / ~$1","<b>Pass</b> — 0.999799 / transcripts with zero LoRA"],
  ["L3 block-32 retrain + dial sweep + diagnosis","~$17",
   "<b>Misses gate</b> (6.97 vs 4.78, 5.35x faster); coordination-failure mechanism found"],
  ["Grounding-redundancy test (running)","~$16","<i>Passing — cold curve beat warm's best at epoch 7</i>"]],
 [62*mm,20*mm,None])
mathbox("What the failures bought",[
 "end-to-end failure   $32  ->  'curriculum necessary' + the instrument lesson",
 "hybrid failure       $4   ->  'SFT not removable' + the gate's first firing",
 "                     ---",
 "                     $36  ->  the grounding/legibility mechanism (Part 6)",
 "",
 "the SAME failure, before and after the gate existed:   $32  ->  $4"],
 "Both experiments were negative. Both were worth running: they converted an inherited "
 "assumption into evidence, and the second cost an eighth of the first because the first paid "
 "for the instrument.")
h2("A.2  Where each number comes from")
table(["Numbers","Source"],
 [["4.60 / 5.23 test-clean; the error analysis",
   "PIPELINE.md results table and the stored per-clip decode files"],
  ["Sweep tables; 4.78 shipped; 4.62 full dev; 7.0×",
   "RESEARCH_LOG 2026-08-04 (later); engine result files"],
  ["End-to-end epoch table; ablation arc; 112.0 / 111.0",
   "RESEARCH_LOG 2026-08-05 + verdict addendum; screen result files"],
  ["Hybrid probe arc 467.5 → 265.8; the kill",
   "RESEARCH_LOG 2026-08-05 (night); training log, archived in artifacts/box_2026-08-05/"],
  ["Three-way legibility decode; 8.13 with zero LoRA",
   "diag_legibility.log and screen_cand0_result.json, both archived in the repository"],
  ["L3 training, screen and dial-sweep figures",
   "l3b32_lora30h_*_result.json and six l3d_*_result.json files, checksum-verified as distinct"],
  ["SFT-cold epochs 1–7 and its warm comparator",
   "sft_cold.log on the A100; the warm curve from the original run's retained per-epoch "
   "checkpoints"],
  ["L3 same-GPU control (4.69 @ 4.0x) and error diagnosis",
   "l3d_b4s4t95_seq_CONTROL_result.json; per-clip comparison of the control and best b32 arm"],
  ["AR probe 128.6 / 151.5; L1 0.999799; L2 1.31",
   "probe result files, archived"],
  ["Contamination quartiles; n = 2,512",
   "contam_proxy_result.json, archived"],
  ["Bootstrap widths (+6 % / +83 %)",
   "eval/paired_bootstrap.py run on two completed full-set decodes"],
  ["Parameter counts, gain values, base-model revisions",
   "checkpoint metadata, printed and verified during pre-run reviews"]],
 [58*mm,None])
box("lesson","The provenance rule",[
 "A number without a source is not a result. Where this document says 'approximately', the "
 "figure is an estimate and says so. Where it gives a set and a decoder, it was measured on that "
 "set with that decoder. Comparisons across different sets, decoders or hardware are flagged in "
 "place rather than quietly presented as like-for-like."])
sp(4)
body("<i>Generated 2026-08-05. Part 7 (the speed track) is fully closed, including the "
 "same-GPU control and the error diagnosis. Part 8 (the grounding-redundancy test) was still "
 "running at generation time, at epoch 7 of 40 — that section states exactly what is known so "
 "far and what is not.</i>")

build("Diffusion-ASR — Everything After the Champion, Taught")
