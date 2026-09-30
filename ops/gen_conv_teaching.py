#!/usr/bin/env python3
"""CONV_RUN_TEACHING.pdf — the convolution run, taught from zero.

TEACHING CONTRACT (same discipline as the other masterclass generators):
  Nothing is used before it has been taught as its own topic. Part 1 is pure
  foundations and mentions no result from this run. Part 2 teaches the machine
  the run modifies. Parts 3-7 teach the run itself, in the order the work
  actually happened, each finding paired with the reasoning that produced it.
  Every number traces to docs/CONV_RUN.md or a stored artifact.

TEACHING, NOT SUMMARISING: each concept opens with the question it answers,
builds from something the reader already knows, then states the definition, then
shows it working on a real example from this project. "Your turn" boxes ask the
reader to predict before being told.

Personal teaching material. *.pdf is gitignored; never commit the output.
"""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak, KeepTogether, CondPageBreak)

OUT = "/Users/prita/diffusion-asr/CONV_RUN_TEACHING.pdf"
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
         "turn":(ROSE_BG,ROSE_BAR,"✎ YOUR TURN"),"kill":(ROSE_BG,ROSE_BAR,"✗ KILLED BY DATA"),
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
    canvas.drawString(20*mm, 12*mm, "Diffusion-ASR — The Convolution Run, Taught From Zero")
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
story.append(Paragraph("The Convolution Run, Taught From Zero",S["title"]))
story.append(Paragraph("One experiment, taught completely: what was added to the model, how it "
 "was trained, what it achieved, what its errors look like from the inside, and why six attempts "
 "to fix those errors all failed. Every term is taught before it is used — no prior machine "
 "learning assumed.",S["sub"]))
sp(6)
table(["What this experiment was","In one line"],
 [["The change","Add a small <b>convolution</b> inside a frozen text decoder, and train it"],
  ["The budget","25 epochs, 100 hours of speech, ~12 hours on one A100 GPU"],
  ["The result","<b>5.040 WER</b> — and training had finished improving by epoch 8"],
  ["The interesting part","Its mistakes: the right answer was usually already in the model's own shortlist"],
  ["The negative result","Six correctors were built to exploit that. All six failed, and the reason is instructive"]],
 [46*mm,None])
box("why","Who this document is for",
 ["You have not necessarily trained a neural network. You may not know what a token, an epoch, "
  "or a convolution is. That is assumed, not held against you — every one of those is taught here, "
  "with the question it answers first and a real example from this project second.",
  "The reward for the long build-up is Part 6. That part reads the model's mistakes from the "
  "inside, and it is genuinely surprising: the model very often <i>knows</i> the right answer and "
  "says the wrong one anyway. Understanding why takes every concept from Parts 1 and 2, which is "
  "the reason they come first."])
box("senior","How to read this",
 ["Read Parts 1 and 2 slowly and once. They contain no results — only vocabulary and machinery. "
  "Everything after them is the actual experiment, and will make sense only if the vocabulary is solid.",
  "<b>YOUR TURN</b> boxes ask you to predict a number before it is shown. Predicting and being "
  "wrong is how the surprising parts of Part 6 land. Do not skip them.",
  "<b>COMMON MISREADING</b> boxes flag conclusions that look obvious and are wrong. Each one is a "
  "mistake that was actually made during this work."])
pb()

# ════════════════════════════════════════════════════════════ CONTENTS
banner("","What is taught, in order")
table(["Part","Topic","What you will be able to do afterwards"],
 [["1","Foundations","Read any sentence in this project: token, WER, epoch, LoRA, convolution"],
  ["2","The machine","Explain how this decoder writes a sentence — it does not write left to right"],
  ["3","The convolution","Say what was added, why that shape, and why it starts as a no-op"],
  ["4","The training run","Read a training recipe line by line and know which lines matter"],
  ["5","The results","Judge whether a WER difference is real or noise"],
  ["6","Inside the errors","Interpret the model's own shortlist — the heart of this document"],
  ["7","The failed fix","Understand pre-registered gates, and why six correctors all failed"],
  ["8","Summary","State what was learned and what it forecloses"],
  ["—","Glossary","Every term, one line each"]],
 [14*mm,42*mm,None])
pb()

# ═══════════════════════════════════════════════════════ PART 1 FOUNDATIONS
banner("1","Foundations — the vocabulary, taught from nothing")
body("This part contains no results. It teaches the words. Each topic opens with the question it "
     "answers, so you can always tell what a term is <i>for</i>.")

h2("1.1  What problem is being solved?")
q("Question: what does a speech recognition system actually do?")
body("It takes a recording of someone speaking and produces the text of what they said. That output "
     "is called a <b>transcript</b>, and the true text — what the person really said — is called the "
     "<b>reference</b>.")
diagram("The whole task, in one line",
 ["   audio waveform  ──▶   [ system ]   ──▶   \"a fevered state of mind\"",
  "                                              this output is the HYPOTHESIS",
  "",
  "   what was truly said:                       \"a fevered state of mind\"",
  "                                              this is the REFERENCE"])
body("Everything in this document is about making the hypothesis match the reference more often.")

h2("1.2  How is a transcript scored? — Word Error Rate")
q("Question: the system wrote a sentence. How wrong is it, as a number?")
body("You cannot just count wrong words, because a transcript can go wrong in three different ways. "
     "Line the hypothesis up against the reference and every mismatch is one of:")
table(["Error type","What happened","Example (reference → hypothesis)"],
 [["Substitution","A word was replaced by a different word","\"fevered\" → \"fever\""],
  ["Deletion","A word is missing entirely","\"fifty thousand dollars\" → \"fifty thousand\""],
  ["Insertion","A word appeared that was never said","\"the state\" → \"the a state\""]],
 [32*mm,58*mm,None])
body("<b>Word Error Rate (WER)</b> adds all three and divides by the number of words that were "
     "actually said:")
mathbox("The definition",
 ["            substitutions + deletions + insertions",
  "   WER  =  ───────────────────────────────────────  x 100",
  "                  words in the reference"],
 "It is a percentage, and <b>lower is better</b>. WER 5.0 means about one word in twenty is wrong.")
box("concept","Why divide by the reference, not the hypothesis",
 ["The denominator is the number of words truly spoken. This matters: if a system deletes half the "
  "sentence, the hypothesis gets shorter, and dividing by it would make the score look better the "
  "more the system gives up. Dividing by the reference removes that escape route.",
  "This is not a hypothetical. In Part 7 you will meet a real case where one decoder quietly dropped "
  "trailing words, and WER caught it precisely because deletions are counted against the reference."])
body("One more detail that matters for honesty. Before comparing, both sides are passed through a "
     "<b>text normalizer</b> — a fixed program that lowercases, strips punctuation, and standardises "
     "things like \"Mister\" versus \"Mr\". Without it, a system could be punished for writing "
     "\"$50\" instead of \"fifty dollars\", which is not a recognition error. This project uses "
     "Whisper's normalizer on <i>both</i> sides, always.")
box("pitfall","\"They got 5.0 and we got 5.1, so they are better\"",
 ["Not necessarily. WER is measured on a particular set of recordings with a particular normalizer. "
  "Change either and the number moves. Comparisons are only meaningful when the test set and the "
  "scoring are identical — which is why this project fixes both and says so on every table.",
  "You will also learn in Part 5 how to judge whether a gap of 0.07 is a real difference or noise. "
  "It is a question you must ask every time."])

h2("1.3  What is a token?")
q("Question: does the model work with words, letters, or something else?")
body("Something in between, called a <b>token</b>. A fixed vocabulary — here about 152,000 entries — "
     "holds common whole words plus word <i>fragments</i>. Any text is chopped into these pieces.")
diagram("The same sentence, in words and in tokens",
 ["   as words :   a | fevered | state | of | mind",
  "",
  "   as tokens:   a | fever | ed | state | of | mind",
  "                    ^^^^^^^^^^",
  "                    one WORD, two TOKENS"])
body("Common words are usually one token. Rarer words get split. This is not a detail — it drives one "
     "of the central findings of Part 6, so it is worth pausing on.")
box("concept","Why splitting matters later",
 ["If \"fevered\" is written as two tokens, then to produce it correctly the model must get "
  "<b>both</b> pieces right. Fixing only the first piece — turning \"fever\" into \"fevered\" "
  "requires adding \"ed\" too — repairs nothing on its own.",
  "Hold on to this. In Part 6 you will see that <b>54.8%</b> of the available corrections require "
  "changing several token positions together, and this is why."])

h2("1.4  What is a model, and what does \"training\" mean?")
q("Question: what is actually inside the box that turns audio into text?")
body("A large collection of numbers, called <b>parameters</b> or <b>weights</b>. The model applies "
     "arithmetic to its input using those numbers and produces an output. <b>Training</b> is the "
     "process of adjusting them so the output gets closer to the desired answer.")
body("The loop is simple to state:")
bullets(["Show the model an example where the correct answer is known.",
         "Measure how wrong it is — that measurement is called the <b>loss</b>.",
         "Nudge every parameter slightly in the direction that would have reduced the loss.",
         "Repeat, millions of times."])
table(["Term","Meaning","In this run"],
 [["Parameter","One adjustable number inside the model","0.92 M were added by the convolution"],
  ["Loss","A number saying how wrong the model was on an example","Lower is better; drives the nudges"],
  ["Step","One nudge, computed from a small group of examples","Groups of 8 utterances here"],
  ["Epoch","One full pass over all the training data","28,239 utterances = 1 epoch"],
  ["Checkpoint","A saved copy of all parameters at some moment","Saved once per epoch, 25 in total"]],
 [30*mm,72*mm,None])
box("concept","Frozen versus trained",
 ["A part of a model is <b>frozen</b> when its parameters are deliberately not nudged — it is used "
  "as-is. It is <b>trained</b> when they are.",
  "This system is mostly frozen. The speech encoder and the 2-billion-parameter text decoder are "
  "both left exactly as they came. Only a small adapter, a LoRA (Section 1.8), and — new in this "
  "run — a convolution are trained. That is the whole design philosophy: reuse two large pretrained "
  "models, and train something tiny to connect them."])

h2("1.5  What is a hidden state?")
q("Question: what is the model passing around internally?")
body("The model processes text as a stack of <b>layers</b>. Each layer receives, for every position "
     "in the sentence, a long list of numbers — here 2,048 of them — that represents what the model "
     "currently understands about that position. That list is the position's <b>hidden state</b>.")
diagram("Hidden states flowing up the stack",
 ["   position:        1        2        3        4",
  "                    a      fever     ed     state",
  "",
  "   layer 1     [2048 nums][2048   ][2048  ][2048   ]",
  "                    │        │        │        │",
  "   layer 2     [........][.......][......][.......]",
  "                    │        │        │        │",
  "      ...          ...      ...      ...      ...",
  "                    │        │        │        │",
  "   layer 28    [........][.......][......][.......]",
  "                              ──▶ final layer decides the next token"])
body("The important idea: a hidden state is not the word itself. It is the model's working "
     "representation of that position, and it changes at every layer. <b>The convolution this "
     "document is about operates on exactly these hidden states.</b>")

h2("1.6  What is attention, and what does \"causal\" mean?")
q("Question: how does a position find out about the other positions?")
body("Through a mechanism called <b>attention</b>. At each layer, every position looks at other "
     "positions and pulls in information from the ones it finds relevant. That is how the model at "
     "position 4 can know that position 2 said \"fever\".")
body("The crucial variable is <i>which</i> positions it is allowed to look at:")
table(["Pattern","Rule","Consequence"],
 [["Causal","A position may look only at itself and earlier positions","Required if text is written strictly left to right"],
  ["Bidirectional","A position may look at earlier and later positions","Only possible if later positions already exist"]],
 [30*mm,72*mm,None])
box("concept","Why this distinction is about to matter a lot",
 ["Most language models you have heard of are causal: they write one word, then the next, each "
  "conditioned only on what came before.",
  "The decoder in this project is not like that. It writes text in small blocks, and inside a block "
  "positions can see each other in both directions. That single difference shapes the entire design "
  "— including the convolution's window. Part 2 teaches it properly."])

h2("1.7  What is a convolution?")
q("Question: what is the actual new thing added in this run?")
body("A <b>convolution</b> is a small, fixed-size pattern detector that is slid across a sequence. "
     "Instead of looking at everything, it looks only at a small neighbourhood around each position "
     "and mixes those neighbours together with learned weights.")
diagram("A convolution with a window of 3, sliding across positions",
 ["   positions:   p1   p2   p3   p4   p5   p6",
  "",
  "   at p2:      [p1   p2   p3]                  → new value for p2",
  "   at p3:           [p2   p3   p4]             → new value for p3",
  "   at p4:                [p3   p4   p5]        → new value for p4",
  "",
  "   the same learned weights are reused at every position"])
table(["Term","Meaning"],
 [["Window (kernel size)","How many positions the convolution sees at once. Here: <b>8</b>"],
  ["Receptive field","The span of input one output can depend on — for one layer, the window"],
  ["Weight sharing","The same weights are reused at every position, so it is cheap"],
  ["Depthwise","Each of the 2,048 channels is filtered separately, not mixed with the others. Far fewer parameters than a full convolution"],
  ["Static","The weights do not change based on the input — unlike attention, which recomputes what to look at every time"]],
 [40*mm,None])
box("why","Why add a convolution to a model that already has attention?",
 ["Attention is powerful but has no built-in sense of <i>nearness</i> — every position is, in "
  "principle, equally reachable, and any preference for neighbours has to be learned. A convolution "
  "hard-codes that preference: it looks at close neighbours and nothing else.",
  "The bet behind this run: speech transcripts have strong local structure — the pieces of a word "
  "sit next to each other — so an explicit local operator might help the decoder assemble words "
  "correctly. Part 5 reports whether that bet paid.",
  "This is a real architectural idea, not a trick. The same reasoning drives the Conformer family "
  "in speech recognition, which adds convolutions to an attention model for exactly this reason."])

h2("1.8  What is LoRA?")
q("Question: how do you adapt a 2-billion-parameter model you refuse to modify?")
body("You leave it alone and train a small <b>correction</b> alongside it. LoRA — Low-Rank "
     "Adaptation — is the standard way to do this.")
body("Inside the model are large weight matrices. LoRA freezes each one and adds a small detour "
     "beside it: instead of a full matrix of the same size, it learns two thin matrices whose product "
     "has the same shape. The number that controls how thin they are is the <b>rank</b>.")
diagram("LoRA, in shape terms",
 ["   frozen weight  W        :  2048 x 2048   = 4,194,304 numbers  (NOT trained)",
  "",
  "   LoRA detour    A        :    16 x 2048   =    32,768 numbers  (trained)",
  "                  B        :  2048 x   16   =    32,768 numbers  (trained)",
  "",
  "   the model uses            W  +  (B x A)",
  "                             ^         ^",
  "                         untouched   small, learned"])
table(["Term","Meaning","This run"],
 [["Rank","Thickness of the detour; higher = more capacity, more parameters","16"],
  ["Alpha","A scaling factor on the detour's contribution","32"],
  ["Target modules","Which weight matrices get a detour","All seven projections, every layer"]],
 [30*mm,72*mm,None])
box("concept","Why anyone bothers",
 ["Training the full decoder would mean updating billions of numbers, needing far more memory and "
  "far more data, and would risk destroying the general language ability the decoder already has.",
  "LoRA trains a fraction of a percent of that and leaves the original weights untouched. It is the "
  "difference between rewriting a book and adding margin notes."])

h2("1.9  The dials of a training run")
q("Question: a recipe lists learning rate, warmup, cooldown. What do those do?")
table(["Dial","What it controls","Why it matters"],
 [["Learning rate","How big each nudge is","Too high and training destabilises; too low and it crawls"],
  ["Warmup","Starting with tiny nudges and growing them","Early parameters are random-ish; big early nudges can wreck them"],
  ["Cooldown","Shrinking the nudges near the end","Lets the model settle into a good solution rather than bouncing around it"],
  ["Batch size","How many examples per nudge","Bigger batches give steadier but more expensive steps"]],
 [30*mm,58*mm,None])
box("concept","Checkpoint averaging — a free trick you should know",
 ["At the end of training you have one saved copy of the parameters per epoch. <b>Checkpoint "
  "averaging</b> takes several of the last ones and averages the numbers together, position by "
  "position, producing a new model that was never actually trained.",
  "Why it helps: late in training the parameters wobble around a good region rather than sitting "
  "still. Averaging cancels part of that wobble and lands nearer the centre.",
  "It costs no training time at all. In Part 5 you will see it outperform seventeen entire epochs."])

h2("1.10  How this project evaluates — and why it is strict")
body("Every number in this document is measured the same way. This is worth stating because looseness "
     "here is the most common way results become meaningless.")
table(["Rule","This project's choice","Why"],
 [["Which recordings","LibriSpeech dev-clean, <b>all 2,703</b> utterances, 54,798 words","Subsets can be lucky; full sets cannot"],
  ["Scoring","Whisper normalizer on both sides, then jiwer WER","Fixed and public, so comparisons hold"],
  ["No cherry-picking","Never evaluate on a subset to save time","A rule adopted after a subset once flattered a result"]],
 [30*mm,58*mm,None])
box("concept","Development set versus test set",
 ["<b>dev-clean</b> is the set you are allowed to look at repeatedly while making decisions. "
  "<b>test-clean</b> is kept for final reporting only.",
  "The reason is subtle but critical: if you tune choices against a set, your score on it stops "
  "being an honest prediction of new data — you have partly fitted to it. Everything in this "
  "document is dev-clean, because this whole run is a development experiment.",
  "So the numbers here are <i>not</i> comparable to this project's headline test-clean results. "
  "Different set, different difficulty."])
pb()

# ═══════════════════════════════════════════════════ PART 2 THE MACHINE
banner("2","The machine — how this decoder writes a sentence")
body("Part 1 gave you the words. This part gives you the machine the convolution was inserted into. "
     "There are still no results here.")

h2("2.1  The three pieces")
diagram("The full pipeline",
 ["   ┌──────────────────┐",
  "   │  speech encoder  │   FROZEN — turns audio into feature frames",
  "   └────────┬─────────┘",
  "            ▼",
  "   ┌──────────────────┐",
  "   │     adapter      │   TRAINED, small — translates those features into",
  "   └────────┬─────────┘   something the text decoder can read",
  "            ▼",
  "   ┌──────────────────┐",
  "   │  block-diffusion │   FROZEN base + TRAINED LoRA",
  "   │     decoder      │   + TRAINED CONVOLUTION  ← what this run adds",
  "   └────────┬─────────┘",
  "            ▼",
  "        transcript"])
body("The decoder was never trained on speech. It is a text model. The adapter's job is to present "
     "audio features in a form the text model will accept, and the LoRA's job is to teach it to "
     "expect them.")

h2("2.2  Block diffusion — the part that is genuinely unusual")
q("Question: in what order does this model write the words?")
body("Not left to right. It writes in <b>blocks</b>. A block here is 4 consecutive positions, and all "
     "four are worked on at the same time.")
body("Start: every position in the block is blank — held by a special <b>mask</b> token meaning "
     "\"nothing decided yet\". Then the model makes several passes over the block, and on each pass "
     "it may fill in any position it has become confident about. Filled positions stay filled.")
diagram("One block of 4 positions being filled over passes",
 ["   pass 1:   [MASK] [MASK] [MASK] [MASK]",
  "             model looks at all four, is confident about 1 and 3",
  "                ▼             ▼",
  "   pass 2:   [ a  ] [MASK] [state] [MASK]",
  "             now positions 2 and 4 can see 'a' and 'state' as context",
  "                       ▼             ",
  "   pass 3:   [ a  ] [fever] [state] [MASK]",
  "                                       ▼",
  "   pass 4:   [ a  ] [fever] [state] [ of ]      block complete",
  "",
  "   then the next block of 4 begins, and can see this one"])
box("concept","Why this is a good idea",
 ["Positions decided early become context for positions decided later — but unlike left-to-right "
  "writing, the model chooses <i>which</i> ones to decide first. It commits the easy positions "
  "immediately and gives the hard ones more context before it has to choose.",
  "It is also faster: several positions can be filled in one pass, where a left-to-right model must "
  "spend one pass per word."])

h2("2.3  The rules that govern filling — four dials")
body("Four settings control this, and all four are fixed for every number in this document. Each is "
     "worth understanding individually, because Part 6 reads the model's behaviour through them.")
table(["Dial","Value","What it does"],
 [["Block length","4","How many positions are worked on together"],
  ["Refinement passes","4","How many times the model may revisit the block"],
  ["Commit threshold","0.99","How sure the model must be to fill a position"],
  ["EOS threshold","0.90","How sure it must be to decide the sentence has ended"]],
 [32*mm,16*mm,None])
h3("The commit threshold, taught properly")
body("At every pass, for every unfilled position, the model produces a probability for its favourite "
     "token — a number between 0 and 1 saying how sure it is. If that number is above <b>0.99</b>, "
     "the position is filled. Otherwise it is left blank for another pass.")
body("Two consequences follow, and both matter later:")
bullets(["A filled position is one the model was <b>at least 99% sure</b> about.",
         "Positions that never reach 0.99 must still be filled eventually — the sentence cannot have "
         "holes in it."])
h3("What happens to positions that never get sure — the fallback")
body("Two mechanisms guarantee the block finishes:")
table(["Mechanism","When it fires","What it does"],
 [["Progress guarantee","A pass ends with nothing committed","Fills the single most confident position anyway, regardless of the threshold"],
  ["Force-fill","Passes run out with positions still blank","Fills each remaining position with its best guess, no threshold applied"]],
 [40*mm,44*mm,None])
box("concept","\"Committed\" versus \"fallback\" — remember these two words",
 ["A position is <b>committed</b> if it was filled because it cleared the 0.99 bar — the model was "
  "sure. It is <b>fallback</b> if it was filled by one of the two mechanisms above — the model was "
  "never sure, but a token was required.",
  "This distinction is free information: the decoder is telling you, position by position, where it "
  "was confident and where it was guessing. Part 6 asks whether that signal is useful for finding "
  "errors. The answer is more interesting than a simple yes or no."])
box("turn","Predict before Part 6",
 ["Across a full decode, what fraction of positions do you think were <b>fallback</b> — filled "
  "without the model ever being 99% sure? Write down a guess.",
  "Then: of the errors that could be repaired, what fraction do you expect to sit at those fallback "
  "positions? Guess that too. Both answers are measured in Part 6."])
pb()

# ══════════════════════════════════════════════ PART 3 THE CONVOLUTION MODULE
banner("3","The convolution module — what exactly was added")
body("You now have every concept needed to state the change precisely.")
table(["Property","Value","Meaning in plain terms"],
 [["Type","Static depthwise convolution over hidden states","A fixed local mixer; each of the 2,048 channels filtered separately"],
  ["Placement","Before self-attention and before the MLP, every layer","Applied twice per layer, throughout the whole decoder"],
  ["Window","8 positions: 4 left, current, 3 right","Each position mixes in its close neighbours on both sides"],
  ["Geometry","Bidirectional within a block, causal across blocks","It obeys the same visibility rule the decoder does"],
  ["Initialization","Identity — a no-op","At step 0 it changes nothing at all"],
  ["Added parameters","0.92 M","Tiny beside the 2.03 B decoder it sits inside"]],
 [30*mm,44*mm,None])

h3("Why that particular window?")
body("The window is not arbitrary — it mirrors the block geometry from Part 2. A block is 4 "
     "positions wide, and inside a block, positions may see each other in both directions; across "
     "blocks, only backwards. The window <b>4 left, current, 3 right</b> reaches exactly one block's "
     "worth of context in each direction.")
box("senior","The real reason this matters",
 ["If the convolution could see further ahead than the decoder can, training and decoding would "
  "disagree. During training the whole sentence is present, so a wider window would let the "
  "convolution peek at text that, at decoding time, has not been written yet.",
  "The model would then learn to depend on information that will be missing when it matters — and "
  "would fail at decode time in a way that is very hard to diagnose. Matching the window to the "
  "block geometry closes that trap by construction.",
  "This is a general principle worth carrying: <b>any module you add must obey the same information "
  "constraints as the model it is added to.</b>"])

h3("Why start it as a no-op?")
body("The convolution is initialised to the <b>identity</b>: at the first training step it passes "
     "hidden states through completely unchanged. The model at step 0 behaves exactly as it did "
     "before the convolution existed.")
box("concept","Identity initialization",
 ["A frozen decoder is a delicately balanced object. Injecting a randomly-initialised module into "
  "every layer would scramble its hidden states immediately, and training would begin by repairing "
  "self-inflicted damage.",
  "Starting from a no-op means the convolution can only earn its way in. Any deviation from identity "
  "is a change training actively chose to make.",
  "There is a second benefit: it makes the experiment interpretable. If the kernels stay near "
  "identity, the model did not want the convolution. If they grow, it did — and Part 5 reports "
  "exactly what they did."])
box("turn","A prediction to write down",
 ["The convolution is free to remain a no-op forever if it is not useful. Over 25 epochs, do you "
  "expect its weights to (a) stay near identity, (b) grow steadily, or (c) grow then shrink back?",
  "And separately: whichever happens, do you expect the transcripts to get better? Note that these "
  "are two different questions — that is the point of asking both."])
pb()

# ═══════════════════════════════════════════════════ PART 4 TRAINING RUN
banner("4","The training run — reading a recipe line by line")
body("Here is the complete recipe. Every line uses a term from Part 1.")
table(["Setting","Value","Why it is this"],
 [["Data","LibriSpeech train-clean-100, all 28,239 utterances","100 hours of read speech; the whole set, no sampling"],
  ["Epochs","25","A full budget — deliberately more than expected to be needed"],
  ["LoRA","Rank 16, alpha 32, all seven projections","The standard adaptation from earlier runs, unchanged"],
  ["LoRA learning rate","1e-4","Established by previous work"],
  ["Convolution learning rate","3e-4, frozen for the first 100 steps","Three times faster than the LoRA — see below"],
  ["Schedule","Warmup → constant → cooldown over the final 15%","Standard shape from Part 1.9"],
  ["Batch","8 utterances","Fits comfortably in 40 GB"],
  ["Hardware","One A100 40 GB GPU","~29 min per epoch, ~12 h total"]],
 [34*mm,40*mm,None])
box("senior","Two lines a reviewer would stop on",
 ["<b>The convolution is frozen for the first 100 steps.</b> The LoRA trains from step 0; the "
  "convolution only starts after. This lets the LoRA take the first, largest corrections while the "
  "new module sits still as an identity. Introducing two new trainable things at once, into a frozen "
  "model, is a good way to get instability you cannot attribute.",
  "<b>The convolution learns three times faster than the LoRA (3e-4 vs 1e-4).</b> It starts from a "
  "no-op and has to travel further to become useful, while the LoRA is refining a known-good "
  "configuration. Different distances warrant different speeds."])
box("concept","What \"12 hours on one A100\" tells you",
 ["This is a cheap experiment. That is a deliberate property, not an accident: the whole design "
  "trains ~1% of the stack, so a full 25-epoch run over 100 hours of speech fits in an overnight "
  "slot on a single GPU.",
  "Keep this in mind when Part 5 reports that most of that time bought nothing. Being able to "
  "discover that for 12 GPU-hours is itself a result about the design."])
pb()

# ═══════════════════════════════════════════════════════ PART 5 RESULTS
banner("5","Results — and how to judge whether a number means anything")
body("Three checkpoints were decoded on the full dev-clean set, with the decoding dials from "
     "Part 2.3 fixed throughout.")
table(["Checkpoint","WER","Word errors (of 54,798)"],
 [["Epoch 8","5.112","2,801"],
  ["Epoch 25","5.110","2,800"],
  ["<b>Average of epochs 22–25</b>","<b>5.040</b>","<b>2,762</b>"]],
 [52*mm,26*mm,None])

h3("Finding 1 — training had finished by epoch 8")
body("Epoch 8 and epoch 25 differ by <b>one word error in 54,798</b>. Seventeen further epochs — "
     "including the entire learning-rate cooldown, the part of training that is supposed to "
     "consolidate the result — changed essentially nothing.")
box("pitfall","\"One error better means epoch 25 is better\"",
 ["No. A difference of one error out of 54,798 is indistinguishable from noise. Decode the same "
  "model on a slightly different set of recordings and the sign could flip.",
  "The correct reading is: <b>these two checkpoints are the same</b>, as far as this measurement "
  "can tell. Learning to say \"these are tied\" instead of ranking every pair of numbers is one of "
  "the most valuable habits in this work.",
  "A useful rule of thumb for this set size: differences below roughly 0.1 WER (about 50 word "
  "errors) should be treated as ties unless a confidence interval says otherwise."])
box("senior","But the kernels kept growing",
 ["Throughout all 25 epochs the convolution's weights kept moving away from identity — the largest "
  "weight in the upper layers rose from about 0.4 to about 2.0.",
  "So the model was still changing while the transcripts were not. That is worth sitting with: "
  "<b>parameters continuing to move is not evidence that anything is improving.</b> If the only "
  "monitor had been \"is the model still learning?\", this run would have looked healthy for "
  "seventeen useless epochs.",
  "The lesson generalises: monitor the thing you actually care about — here, decoded WER — not a "
  "proxy that merely correlates with activity."])

h3("Finding 2 — averaging beat seventeen epochs")
body("Averaging the checkpoints from epochs 22–25 gave <b>5.040</b>: 38 fewer errors than any single "
     "checkpoint, a gain of −0.070 WER, at <b>zero</b> additional training cost.")
mathbox("The comparison that matters",
 ["   17 more epochs of training  (about 8 GPU-hours)  :   -1 error",
  "   averaging 4 saved files     (about 8 GPU-seconds):  -38 errors"],
 "The cheap operation beat the expensive one by a factor of 38 in effect, and by orders of "
 "magnitude in cost.")
box("lesson","What to take from Part 5",
 ["Train long enough to be sure you have plateaued — then <b>average, do not extend</b>. "
  "Checkpoint averaging is close to free and, in this run, was the only thing after epoch 8 that "
  "produced a measurable gain.",
  "And answer the question you actually asked: the convolution trained stably and did no harm, but "
  "nothing here shows it <i>helped</i>. The honest verdict is that this run establishes the module "
  "is safe and cheap, not that it is beneficial."])
pb()

# ═════════════════════════════════════════ PART 6 INSIDE THE ERRORS
banner("6","Inside the errors — what the decoder almost said")
body("This is the most valuable part of the document. Instead of asking <i>how many</i> errors the "
     "model made, it asks <i>what the model was thinking</i> when it made them.")

h2("6.1  The setup — recording the shortlist")
body("At every position, the decoder does not pick a token outright; it scores the entire vocabulary "
     "and emits the highest scorer. During one full decode, the <b>8 highest-scoring tokens at every "
     "position</b> were written down along with their probabilities.")
diagram("One real position, from a clip whose reference says \"a fevered state of mind\"",
 ["   the decoder's shortlist here:",
  "",
  "        1.  fever      ← emitted, and WRONG",
  "        2.  fevered    ← the correct token, sitting at rank 2",
  "        3.  feather",
  "        ...",
  "        8.  further"])
body("The model had the right answer. It ranked it second and said the first. That single picture is "
     "what the rest of this part investigates at scale.")
box("concept","Three terms, all readable off that picture",
 ["<b>Candidate list</b> — the saved shortlist at a position (here, 8 tokens).",
  "<b>Rank</b> — a token's place in that list. The emitted token is always rank 1.",
  "<b>Oracle</b> — the best transcript reachable by swapping emitted tokens for other candidates in "
  "their lists. It answers: <i>how good could this output be if every choice from the shortlist were "
  "made perfectly?</i>"])
box("pitfall","What an oracle is not",
 ["An oracle is <b>not an achievable score</b>. It is computed with knowledge of the correct answer, "
  "which a real system does not have.",
  "It is a <b>ceiling</b>: it says how much error could in principle be removed without the model "
  "ever needing a better shortlist — only better selection from the shortlist it already produced. "
  "If the ceiling is low, no amount of clever re-selection can help. If it is high, re-selection is "
  "worth attempting. That is the only question an oracle answers."])
cav("A hygiene note that matters: recording is passive. The decode with recording produced exactly "
    "the same transcript as the decode without it — 2,800 errors either way. Had recording changed "
    "the output, every number in this part would describe a different system than the one measured "
    "in Part 5.")

h2("6.2  Q1 — How much error could perfect selection remove?")
body("Compute the oracle while allowing deeper and deeper shortlists:")
table(["List depth","1","2","4","8","16","32"],
 [["Oracle WER","5.088","3.445","2.777","2.378","2.095","<b>1.918</b>"]],
 [26*mm,None,None,None,None,None,None])
body("The decode itself scores 5.110. Perfect selection from the top-8 lists would reach <b>2.378</b>; "
     "from the top-32, <b>1.918</b>.")
mathbox("The headroom",
 ["   what the decoder actually achieved      :  5.110 WER",
  "   what perfect choosing would achieve     :  1.918 WER   (depth 32)",
  "   ────────────────────────────────────────────────────",
  "   error sitting inside the shortlists     :  3.2 WER points"],
 "Roughly <b>five-eighths</b> of all remaining error is not a knowledge problem. The right token "
 "is already in the model's own shortlist — it just is not the one being emitted.")
body("The curve is still falling at depth 32 (−0.28 going 8→16, −0.18 going 16→32). It is "
     "decelerating, but there is no plateau within the recorded depth.")
box("senior","Why this reframes the whole project",
 ["Before this measurement, the natural improvement plan is \"make the model better\" — more data, "
  "more parameters, longer training. Part 5 shows how that goes: seventeen epochs, one error.",
  "Q1 says the ceiling is not where the effort was going. The model's knowledge is already far "
  "better than its output. That points at a completely different kind of fix — improve the "
  "<i>selection</i>, not the model — which is exactly what Part 7 attempts.",
  "This is the value of looking inside errors instead of counting them. Counting tells you how far "
  "you are from perfect; looking inside tells you which direction to walk."])

h2("6.3  Q2 — Do the fixable errors sit where the model was unsure?")
body("Recall <b>committed</b> versus <b>fallback</b> from Part 2.3. Every position carries that "
     "label for free. Do the repairable errors concentrate at the unsure ones?")
table(["Position type","Share of positions","Share of fixes","Chance a position holds a fix"],
 [["Committed (sure)","89.4%","27.5%","0.8%"],
  ["<b>Fallback (unsure)</b>","<b>10.6%</b>","<b>72.5%</b>","<b>17.6%</b>"]],
 [40*mm,32*mm,28*mm,None])
body("A fallback position is <b>22× more likely</b> to hold a fix than a committed one. As an error "
     "detector, \"was the decoder unsure here?\" is extraordinarily cheap and genuinely informative.")
box("turn","Compare against your Part 2.3 guess",
 ["You predicted the fallback share and the share of fixes there. The answers: about 1 position in "
  "10 was a guess, and those guesses hold nearly three-quarters of the repairable errors.",
  "If that matches your intuition, good. Now read the next paragraph, which is where the intuition "
  "breaks."])

h3("The limit — and this is the crux of the entire document")
body("The other 27.5% of fixes — 441 of them — sit at positions the decoder committed with high "
     "confidence. Not marginally confident: on average its top choice was about <b>5,000× more "
     "probable</b> than its second (a median margin of 8.6 nats).")
box("concept","What a \"nat\" is, and why 8.6 is enormous",
 ["A <b>nat</b> is a unit for comparing probabilities on a logarithmic scale. A margin of 8.6 nats "
  "means the top choice was e<super>8.6</super> ≈ 5,000 times more probable than the runner-up.",
  "So at these positions the model was not hesitating between two options. It was overwhelmingly "
  "certain — and overwhelmingly certain <i>and wrong</i>.",
  "The consequence is the important part: <b>a wrong token and a correct token look identical from "
  "the inside at these positions.</b> No threshold on the model's own confidence can separate them, "
  "because by that measure they are not different."])
box("lesson","The shape of the problem, stated once",
 ["The errors that are <b>easy to find</b> (low confidence) are mostly cheap ones.",
  "The errors that are <b>valuable to fix</b> (high confidence) are invisible to any confidence-based "
  "detector.",
  "Hold this. It is the reason Part 7 fails, and Part 7 was designed and run before anyone had "
  "stated it this plainly."])

h2("6.4  Q3 — Is the correct token usually the runner-up?")
body("If the correct token were almost always at rank 2, a corrector could be very simple: whenever "
     "you suspect an error, try the second choice. Is it?")
table(["Correct token's rank","2","3","4","5–8"],
 [["Cumulative share of fixes","58.7%","75.5%","85.2%","100%"]],
 [46*mm,None,None,None,None])
body("Only <b>59%</b> of the time. A corrector that only ever tries the runner-up is capped at 59% of "
     "the available fixes <i>by construction</i> — not by being poorly trained, but by never looking "
     "at where the remaining 41% live.")
box("senior","How to use a number like this",
 ["This is a design constraint discovered before building anything. It says: any corrector must "
  "consider the deeper list, so the extra cost of carrying 8 candidates instead of 2 is not "
  "optional.",
  "Measuring this first is cheap. Discovering it after building a rank-2-only corrector, and "
  "wondering why it plateaus at 59% of the ceiling, is expensive. Prefer the cheap order."])

h2("6.5  Q4 — Can fixes be made one position at a time?")
body("Recall Part 1.3: a word may be several tokens. \"fevered\" is \"fever\" + \"ed\". To repair "
     "that word you must change both pieces — fixing one and leaving the other still gives a wrong "
     "word, and WER scores whole words.")
table(["Shape of the fix","Share of the 1,601 oracle corrections"],
 [["A single position, the whole word","45.2%"],
  ["<b>Several positions changing together</b>","<b>54.8%</b>"]],
 [72*mm,None])
body("More than half the available fixes only count if made <b>jointly</b>. A corrector that decides "
     "position by position, independently, cannot claim them.")
box("lesson","The four findings as a requirements list",
 ["<b>Q1</b> — the headroom is large (3.2 WER points), so a corrector is worth building.",
  "<b>Q2</b> — it concentrates at unsure positions (22× enrichment), so those are where to look "
  "first — but the valuable remainder hides at confident positions.",
  "<b>Q3</b> — it needs the deep list, not just rank 2 (59% cap).",
  "<b>Q4</b> — it needs coordinated whole-word edits (54.8% of fixes).",
  "Part 7 builds correctors against exactly this specification."])
pb()

# ══════════════════════════════════════════════ PART 7 THE SELECTOR
banner("7","The second stage — six correctors, and why all six failed")
body("Q1 said the right token is usually somewhere in the shortlist. So: build a <b>selector</b> — a "
     "small model that reads each position's candidates and decides when to overrule the decoder.")

h2("7.1  The two designs")
table(["","Pairwise path selector","Word-level rescorer"],
 [["Decision unit","One token position","One whole word"],
  ["What it scores","The candidate's probability plus a learned transition against the neighbouring choice","Every candidate rewrite of the word"],
  ["Trained on","The lattice of candidate paths","The <b>measured</b> change in word errors each rewrite causes"],
  ["How the answer is chosen","Exact best path through the lattice","Highest-scoring rewrite"]],
 [30*mm,None,None])
body("Note how each design answers a finding from Part 6. The pairwise selector's \"transition against "
     "the neighbour\" is an attempt at Q4's coordination problem. The word-level rescorer attacks Q4 "
     "head-on by making the whole word the unit of decision. Both consider the full 8-deep list, "
     "per Q3.")
box("concept","What \"trained on measured word errors\" means",
 ["The word rescorer is not trained to guess which token is correct. It is trained on the <b>actual "
  "change in word-error count</b> that each rewrite produces — computed by applying the rewrite and "
  "scoring it.",
  "That is a much more direct target: it optimises the thing being measured rather than a proxy for "
  "it. Worth noting, because it means the failure that follows cannot be blamed on a mismatched "
  "training objective."])
body("Both designs are trained and evaluated purely on this model's own decoded output, with labels "
     "derived from it. No external model or data enters the loop.")
body("Each design was tried with two <b>candidate pools</b>:")
bullets(["<b>All columns</b> — every decoded position is eligible for correction.",
         "<b>Low-confidence</b> — only fallback positions, where the decoder was demonstrably unsure "
         "(the 22×-enriched region from Q2)."])

h2("7.2  The gate — fixed in writing before any run")
body("Before a single evaluation, a pass condition was written down. This is called <b>"
     "pre-registration</b>, and it is the single most important methodological device in this "
     "document.")
table(["#","Criterion","Threshold"],
 [["1","Pooled out-of-fold Δ dev WER","<b>≤ −0.15</b> at a single threshold fixed on the training folds"],
  ["2","Clip-level bootstrap 95% CI, upper bound","<b>≤ −0.05</b> (10,000 resamples)"],
  ["3","Fire volume","<b>≥ 300 columns</b>, so no result rides on a handful of clips"]],
 [8*mm,52*mm,None])
box("concept","The three terms in that table, taught",
 ["<b>Out-of-fold</b> — the data is split into folds; the selector is trained on some and scored on "
  "the ones it never saw. Scoring on data you trained on measures memorisation, not ability.",
  "<b>Bootstrap 95% CI</b> — resample the clips at random 10,000 times, recomputing the result each "
  "time, to see how much the number moves. If it can plausibly be zero, you have not shown an "
  "effect. Requiring the <i>upper bound</i> to sit below −0.05 demands the improvement be real, not "
  "merely likely.",
  "<b>Fire volume</b> — how many corrections were actually applied. A selector that fires twice and "
  "gets both right has proved nothing; the requirement forces the result to rest on volume."])
box("senior","Why writing the gate first is non-negotiable",
 ["If you run six configurations and then decide what counts as success, you will find success. "
  "With enough configurations something always looks good, and the story explaining why <i>that</i> "
  "one was the right one to trust writes itself effortlessly.",
  "Fixing the bar in advance removes that freedom. It is what makes the negative result that follows "
  "trustworthy — and a trustworthy negative result is a real asset, because it closes a direction "
  "permanently instead of leaving it to be re-attempted every few months.",
  "The thresholds here were also chosen by nested cross-validation grouped by utterance, so no "
  "threshold was ever picked after seeing the score it produced."])

h2("7.3  The results")
body("All six evaluations, full 2,703 clips. <b>\"Errors removed\" is signed:</b> positive means the "
     "selector fixed errors, negative means it introduced them.")
table(["Design","Model","Pool","Fired","Errors removed","Δ WER","Gate"],
 [["Pairwise path","Epoch 25","All","47","<b>0</b>","−0.000","<b>FAIL</b>"],
  ["Pairwise path","Avg 22–25","All","61","<b>−5</b>","+0.009","<b>FAIL</b>"],
  ["Word rescorer","Epoch 25","Low-conf","13","<b>−3</b>","+0.005","<b>FAIL</b>"],
  ["Word rescorer","Epoch 25","All","18","<b>−1</b>","+0.002","<b>FAIL</b>"],
  ["Word rescorer","Avg 22–25","Low-conf","44","<b>−1</b>","+0.002","<b>FAIL</b>"],
  ["Word rescorer","Avg 22–25","All","25","<b>−3</b>","+0.005","<b>FAIL</b>"]],
 [26*mm,20*mm,17*mm,13*mm,24*mm,17*mm,None])
body("<b>No configuration removed a single net error.</b> The best row fired 47 corrections and broke "
     "exactly as many words as it fixed. The other five made the transcript <i>worse</i>.")
body("The failure is not marginal on any axis:")
table(["Criterion","Required","Best observed"],
 [["Δ WER","≤ −0.15","−0.000"],
  ["CI upper bound","≤ −0.05","Never below zero"],
  ["Corrections fired","≥ 300","61"]],
 [42*mm,32*mm,None])
body("Fire volume alone falls short by a factor of five, and the effect it was meant to establish "
     "points the wrong way.")

h2("7.4  Why the headroom is real but unreachable from the inside")
body("Two facts from this document have to be held together:")
bullets(["<b>Q1</b> — 3.2 WER points sit inside the candidate lists. The right token is usually there.",
         "<b>Part 7</b> — six independent, cross-validated attempts to reach it removed zero net errors."])
body("The resolution is Q2's flip side. It is a statement about <i>where</i> the recoverable errors "
     "live, not about whether they exist:")
table(["Where a selector can look","What is actually there"],
 [["Low-confidence positions — the only places its own signals flag","Mostly cheap ties, worth little WER"],
  ["High-confidence positions — committed with ~5,000× margins","The valuable fixes, invisible to any confidence-derived feature"]],
 [72*mm,None])
box("lesson","The conclusion, stated plainly",
 ["A selector built from the decoder's own signals is searching the one region where the payoff is "
  "smallest. The headroom is real, but it is <b>not addressable from inside the model</b>: nothing "
  "in the decoder's confidences distinguishes the errors worth fixing from the ones it got right.",
  "Reaching it requires a judge <b>outside</b> the decoder — an independent model scoring whole "
  "hypotheses, which brings in information the decoder never had. That is a different line of work "
  "from any per-position selector.",
  "This is consistent with the one approach that has shown a measurable gain on this system: "
  "rescoring complete hypotheses with a separate language model."])
box("senior","Why this counts as a good outcome",
 ["Six failures, and the work is stronger for them. The gates were fixed in advance, the evaluation "
  "used the full set, no threshold was shopped after the fact — so the result is a <b>measured "
  "negative</b>, not an inconclusive one.",
  "It closes the entire per-position-selector family on this system, with a mechanism explaining "
  "why. Anyone who proposes one in future can be pointed here.",
  "The failure mode worth avoiding is the opposite: six attempts, one of which looked promising on a "
  "subset, promoted into the pipeline, and quietly costing accuracy for months."])
pb()

# ═══════════════════════════════════════════════════════ PART 8 SUMMARY
banner("8","Summary — what this run established")
table(["Question","Answer"],
 [["Does the convolution train stably at full budget?","Yes — 25 epochs, no divergence, kernels grow smoothly"],
  ["Does more training help after epoch 8?","No — one word error in seventeen epochs"],
  ["Does checkpoint averaging help?","Yes — −0.070 WER for free"],
  ["Best number from this run","<b>5.040</b> (average of epochs 22–25), full dev-clean"],
  ["Headroom inside the candidates (oracle)","2.378 at depth 8; <b>1.918</b> at depth 32"],
  ["Where fixable errors concentrate","Low-confidence positions: 10.6% of positions, 72.5% of fixes"],
  ["Main obstacle to a per-position fixer","54.8% of fixes need coordinated multi-position edits"],
  ["Does any selector reach the headroom?","<b>No — six configurations, all FAIL</b>"]],
 [72*mm,None])
box("lesson","The five ideas worth keeping",
 ["<b>1.</b> Monitor what you care about. Kernels grew for seventeen epochs while WER did not move. "
  "Activity is not progress.",
  "<b>2.</b> Average, do not extend. Averaging four checkpoints beat seventeen epochs by 38 errors "
  "at essentially zero cost.",
  "<b>3.</b> Look inside errors, not just at their count. Counting says how far you are from "
  "perfect; the shortlist says which direction to walk.",
  "<b>4.</b> A model can be certain and wrong, and from the inside those are indistinguishable. Any "
  "method built on the model's own confidence inherits that blindness.",
  "<b>5.</b> Write the pass condition before the run. It is what turns six failures into a result "
  "instead of an anecdote."])
box("why","What this forecloses, and what it opens",
 ["<b>Closed:</b> per-position selectors built from the decoder's own signals. Six configurations, "
  "pre-registered gates, full-set evaluation, all failed, with a mechanism explaining why.",
  "<b>Open:</b> judges external to the decoder — models that score complete hypotheses using "
  "knowledge the decoder never had. The headroom measured in Q1 is real; it simply cannot be reached "
  "from inside."])
pb()

# ══════════════════════════════════════════════════════ GLOSSARY
banner("","Glossary — every term, one line")
table(["Term","Meaning"],
 [["Alpha (LoRA)","Scaling factor applied to the LoRA detour's contribution"],
  ["Attention","Mechanism by which a position gathers information from other positions"],
  ["Batch","The group of examples used to compute one training step"],
  ["Bidirectional","A position may look both backwards and forwards"],
  ["Block","A group of positions decoded together; 4 here"],
  ["Bootstrap CI","Resampling the data many times to see how much a result would move"],
  ["Candidate list","The saved shortlist of top tokens at a position"],
  ["Causal","A position may look only at itself and earlier positions"],
  ["Checkpoint","A saved copy of all parameters at one moment in training"],
  ["Checkpoint averaging","Averaging several saved checkpoints into a new model"],
  ["Commit threshold","Confidence required to fill a position; 0.99 here"],
  ["Committed","A position filled because it cleared the threshold"],
  ["Convolution","A small fixed-size local mixer slid across positions"],
  ["Cooldown","Shrinking the learning rate near the end of training"],
  ["Deletion","An error where a spoken word is missing from the transcript"],
  ["Depthwise","Each channel filtered separately, not mixed with others"],
  ["dev-clean","The development set: may be looked at repeatedly while deciding"],
  ["Epoch","One full pass over the training data"],
  ["EOS threshold","Confidence required to declare the sentence finished; 0.90 here"],
  ["Fallback","A position filled without ever clearing the threshold"],
  ["Force-fill","Filling remaining blanks with best guesses when passes run out"],
  ["Frozen","Parameters deliberately not updated during training"],
  ["Hidden state","A position's internal representation; 2,048 numbers per layer"],
  ["Hypothesis","The transcript the system produced"],
  ["Identity init","Starting a new module as a no-op so it must earn its way in"],
  ["Insertion","An error where a word appears that was never spoken"],
  ["jiwer","The library used to compute word error rate"],
  ["Learning rate","How large each parameter nudge is"],
  ["LoRA","Low-Rank Adaptation: training a small detour beside a frozen weight"],
  ["Loss","A number measuring how wrong the model was on an example"],
  ["Mask token","A placeholder meaning \"nothing decided here yet\""],
  ["Nat","Log-scale unit for probability ratios; 8.6 nats ≈ 5,000×"],
  ["Normalizer","Fixed program standardising text before scoring"],
  ["Oracle","The best score reachable by perfect selection from the shortlist"],
  ["Out-of-fold","Scored on data the model was not trained on"],
  ["Parameter","One adjustable number inside a model"],
  ["Pre-registration","Fixing the pass condition in writing before running"],
  ["Progress guarantee","Rule forcing at least one position to be filled per pass"],
  ["Rank (candidate)","A token's place in the shortlist; the emitted one is rank 1"],
  ["Rank (LoRA)","Thickness of the LoRA detour; 16 here"],
  ["Receptive field","The span of input one output can depend on"],
  ["Reference","What was actually said — the ground truth"],
  ["Refinement pass","One sweep over a block during which positions may be filled"],
  ["Selector","A second-stage model that may overrule the decoder's choice"],
  ["Static (conv)","Weights fixed regardless of input, unlike attention"],
  ["Substitution","An error where one word replaced another"],
  ["test-clean","The held-out set, reserved for final reporting only"],
  ["Token","A vocabulary unit: a word or a word fragment"],
  ["Warmup","Starting with small nudges and growing them"],
  ["WER","Word Error Rate: (S + D + I) / reference words, as a percentage"]],
 [42*mm,None])
sp(4)
cav("Source: docs/CONV_RUN.md and the artifacts it cites. Every number in this document traces to "
    "that record. Personal teaching material — not for distribution.")

build("The Convolution Run, Taught From Zero")
