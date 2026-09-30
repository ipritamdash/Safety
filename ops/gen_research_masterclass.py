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

OUT = "/Users/prita/diffusion-asr/RESEARCH_MASTERCLASS.pdf"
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
    canvas.drawString(20*mm, 12*mm, "Diffusion-ASR — The Research Log & Master Plan, Taught")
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
story.append(Paragraph("The Research Log &amp; Master Plan, Taught",S["title"]))
story.append(Paragraph("Every experiment run after the 4.60 champion — what question it asked, "
 "what was predicted before it ran, what it measured, and what was learned. Then the plan: what "
 "is running now, what runs next, under which condition, and what was deliberately refused.",
 S["sub"]))
sp(4)
table(["Status as of 2026-08-05","Result"],
 [["Champion (unbeaten)","<b>4.60</b> WER, full LibriSpeech test-clean, 2,620 clips"],
  ["Shipped serving config","4.78 WER at 7.0x real time (engine, block 4, sequential)"],
  ["Experiments completed since","2 major failures, 1 mechanism discovery, 3 probes"],
  ["Experiments in flight","1 (stage-1 redundancy test, on the A100); block-32 rung screened, verdict pending one dial sweep"]],
 [58*mm,None])
box("concept","How this document teaches, and why it is ordered this way",[
 "<b>Part 1 teaches components before anything uses them.</b> No experiment is mentioned there. "
 "If you have never met word error rate, a diffusion language model, an adapter, LoRA, or a "
 "masked-token loss, Part 1 introduces each as its own topic — what it is, why it exists, what "
 "shape it has in this system — and only then does Part 2 start reasoning with them.",
 "<b>Part 2 is the research log as a taught sequence.</b> Each experiment gets the same anatomy: "
 "the question, the prediction written down before the run, the instrument, the measurement, the "
 "verdict, and the cost. Failures are taught at the same depth as successes, because in this "
 "project the failures produced the mechanism.",
 "<b>Part 3 is the master plan.</b> First what a phase, a rung and a gate actually mean — then "
 "the board itself: what is done, what is running, what is queued with its price and its "
 "pass condition, and what was refused with the reasoning that refused it.",
 "<b>Box legend.</b> <b>CONCEPT</b> teaches an idea needed for the next paragraph. "
 "<b>? WHY THIS EXISTS</b> gives the motivation before the mechanism. "
 "<b>◆ SENIOR THINKING</b> is the judgement call — the part that distinguishes running a recipe "
 "from deciding what the recipe should be. <b>∑ THE NUMBERS</b> does arithmetic in the open. "
 "<b>! CAUTION</b> is a trap that actually caught someone here. <b>✗ KILLED BY DATA</b> is an "
 "idea that was tested and did not survive. <b>◷ IN FLIGHT</b> is unfinished and marked partial. "
 "<b>✎ NOTEBOOK</b> is what to write down."])
box("lesson","The single sentence this document exists to support",[
 "A frozen text diffusion model that has never processed audio can be taught to transcribe "
 "speech through roughly 5 million trained parameters — and the property that makes it work is "
 "not that the adapter <i>hears</i>, but that the adapter learns to <i>speak the decoder's "
 "language</i>. Two expensive failures were required to separate those two ideas."])
pb()

# ══════════════════════════════════════════════════════════════ PART 1 FOUNDATIONS
banner("PART 1","Foundations — every component, taught as its own topic")
body("This part contains no experiments and no results. It builds the vocabulary. A reader who "
 "already knows automatic speech recognition, diffusion language models, adapters and LoRA can "
 "skim to Part 2 — but §1.7 and §1.8, on what the three training stages were <i>believed</i> to "
 "do and on measurement discipline, are where Part 2's reasoning actually starts.")

h2("1.1  The task, and the ruler")
h3("The topic: what automatic speech recognition is")
body("Automatic speech recognition (ASR) converts a recording of speech into the text that was "
 "spoken. Input: a waveform, here sampled 16,000 times per second. Output: a string of words. "
 "That is the whole task statement — the difficulty is entirely in the middle.")
h3("The ruler: word error rate")
body("Systems are compared by <b>word error rate</b> (WER): how many single-word edits turn the "
 "model's transcript into the true one, divided by the number of words in the true one. It is an "
 "error measure, so lower is better, and it has no upper bound — a model that invents words can "
 "score above 100 %. That fact becomes load-bearing in Part 2.")
mathbox("Word error rate, computed by hand",[
 "reference :  THE CAT SAT ON THE MAT          (6 words)",
 "hypothesis:  THE CAT SAT ON A   MAT",
 "                              ^ substitution",
 "",
 "WER = (substitutions + deletions + insertions) / reference_words",
 "    = (1 + 0 + 0) / 6 = 0.1667 = 16.67 %",
 "",
 "hypothesis:  THE CAT SAT ON THE MAT AND THE DOG RAN OFF TODAY",
 "                                    ^^^^^^^^^^^^^^^^^^^^^^^^ 6 insertions",
 "WER = (0 + 0 + 6) / 6 = 100 %   <- with MORE insertions it exceeds 100 %"],
 "Three error types, weighted equally: a word omitted costs the same as a word invented costs "
 "the same as a word misheard. Because insertions are counted but the denominator stays fixed at "
 "the reference length, a model that produces fluent unrelated text scores far above 100 %. "
 "In Part 2, readings of 112, 156 and 467 appear — each is that signature.")
box("concept","Corpus WER versus macro WER — not the same number",[
 "Two ways exist to turn thousands of clips into one score. <b>Macro</b> averages the per-clip "
 "WERs, so a three-word clip counts as much as a ninety-word clip. <b>Corpus</b> pools all "
 "errors over all reference words, so long clips carry more weight.",
 "This project reports <b>corpus WER after standard English normalisation</b> — the field's "
 "convention, which makes the number comparable to published results. Normalisation removes "
 "casing and punctuation differences so <i>don't</i> and <i>do not</i> are not scored as errors.",
 "The distinction matters when resampling for confidence intervals: a bootstrap must resample "
 "clips and <i>re-form the ratio</i> inside each replicate. Averaging per-clip WERs would "
 "silently compute a different statistic."])
h3("The corpus: what LibriSpeech is")
body("Every number in this project is measured on <b>LibriSpeech</b>, the standard public "
 "benchmark for English read speech: about a thousand hours of volunteers reading public-domain "
 "audiobooks, split into training, development and test portions. The <i>clean</i> portions used "
 "here contain the recordings with the least background noise and the most intelligible speakers. "
 "It is read speech, not conversation — a deliberately easy setting that makes results comparable "
 "across the literature rather than realistic.")
h3("The three sets, and why they are never mixed")
table(["Set","Clips","Role"],
 [["Training subset","8,550","≈30 hours drawn from LibriSpeech train-clean-100"],
  ["dev-clean","2,703","Held out. Every selection decision is made here"],
  ["test-clean","2,620","Touched once per shipped candidate. The reported number"]],
 [42*mm,22*mm,None])
box("senior","Why the discipline of not moving the ruler comes first",[
 "Every machine-learning number is a claim about unseen data. The moment an evaluation set "
 "influences a choice, it stops measuring generalisation and starts measuring how hard you "
 "searched. Choosing the best of five checkpoints <i>on test</i> does not report the model's "
 "quality; it reports the luckiest of five noisy draws.",
 "So the rule here is structural: candidates are ranked on dev-clean, and exactly one candidate "
 "is ever decoded on test-clean. LibriSpeech helps by separating speakers between splits, so a "
 "model that memorises a voice cannot profit from it."])

h2("1.2  Two ways a language model can write")
h3("The topic: autoregressive generation, the familiar kind")
body("A standard language model writes strictly left to right: it predicts one token, appends it, "
 "and conditions on it to predict the next. Every token costs one full forward pass through the "
 "network. Quality is high because each prediction sees all committed history — but the cost is "
 "one network evaluation per token, and that is the speed ceiling.")
h3("The topic: diffusion generation, the kind this project uses")
body("A diffusion language model starts from a canvas of <b>masked</b> positions — placeholders "
 "meaning \"a token belongs here, not yet decided\" — and fills them in over a few passes. Every "
 "position is predicted in <i>every</i> pass, so several tokens can be committed per forward. "
 "The model is trained by taking real text, hiding a random subset of tokens, and learning to "
 "restore them: the same skill, applied at generation time to a canvas that starts fully hidden.")
diagram("Autoregressive versus diffusion, one sentence each",[
 "AUTOREGRESSIVE  (one forward per token)",
 "  pass 1:  THE _ _ _ _ _        -> commit 'CAT'",
 "  pass 2:  THE CAT _ _ _ _      -> commit 'SAT'",
 "  pass 3:  THE CAT SAT _ _ _    -> commit 'ON'      ... 6 passes for 6 tokens",
 "",
 "DIFFUSION  (several tokens per forward)",
 "  pass 1:  [M] [M] [M] [M]      -> predict all four, commit the confident ones",
 "  pass 2:  THE [M] SAT [M]      -> predict the rest, commit                    ",
 "  pass 3:  THE CAT SAT ON       ... 4 tokens in 2-3 passes"])
mathbox("Why writing several tokens per pass is the whole point",[
 "a 40-token transcript, autoregressive:",
 "    40 tokens x 1 forward pass each            =  40 forward passes",
 "",
 "the same transcript, block diffusion at width 4, ~2 passes per block:",
 "    40 tokens / 4 per block = 10 blocks",
 "    10 blocks x ~2 passes                      =  ~20 forward passes",
 "",
 "at width 32 (a model TRAINED for it), ~8 passes per block:",
 "    40 tokens / 32 = 2 blocks  ->  2 x 8       =  ~16 forward passes",
 "",
 "the forward pass is the unit of cost -- it is one traversal of 1.7B parameters,",
 "and it costs the same whether it decides 1 token or 32."],
 "This is the entire economic case for a diffusion decoder, and it explains why Part 2 spends "
 "money on block width. It also shows why the gains taper: doubling the width does not halve the "
 "cost, because wider canvases need more passes to resolve. The measured frontier in §2.2 and "
 "§2.7 is where that trade-off actually lands.")
h3("The topic: block diffusion, and why the canvas is chopped up")
body("Filling an entire long transcript at once is hard: the model must decide distant words "
 "with no committed context between them. <b>Block diffusion</b> is the compromise this project's "
 "decoder uses — the text is divided into fixed-size blocks (four tokens for the base model "
 "here), and blocks are written left to right, but the tokens <i>inside</i> a block are filled "
 "in parallel. Earlier blocks are frozen once written and serve as context for later ones.")
box("concept","Block-causal attention — the rule that makes training equal serving",[
 "Attention is the mechanism by which a position looks at other positions. <b>Block-causal</b> "
 "attention means: a position may look at the audio, at every earlier block, and at its own "
 "block — but never at later blocks. That is exactly the information available at generation "
 "time when blocks are written in order.",
 "Enforcing this <i>during training</i> as well means the model is never trained under conditions "
 "it will not have at serving time. It also means the trained model runs on a standard diffusion "
 "inference engine without modification — a property that becomes worth 7x speed in Part 2."])

h2("1.2b  The text prior — the force every experiment in Part 2 fights")
h3("The topic: what a language model does when it cannot read its input")
body("A language model assigns probabilities to text. Trained on billions of words, it has "
 "learned that <i>the rest of the</i> is very often followed by <i>party</i>, <i>world</i> or "
 "<i>day</i>. That knowledge is called its <b>prior</b> — what it expects before any evidence "
 "arrives. It is the reason a frozen text model is worth attaching to an audio encoder at all: "
 "the prior is what turns a blurry acoustic guess into a real word.")
body("But the prior does not switch off when the evidence is missing. If the audio prefix is "
 "unreadable — vectors the decoder cannot interpret — the model still has to emit tokens, and it "
 "will emit the ones its prior likes. The output is fluent, grammatical, and completely "
 "unrelated to the recording. Every failure in Part 2 has exactly this signature.")
diagram("The same model, two situations",[
 "PREFIX READABLE        audio says 'he was in a fevered state'",
 "  -> the prior narrows the choice among words the audio supports",
 "  -> 'he was in a fever state of mind'            (a real transcript, small errors)",
 "",
 "PREFIX UNREADABLE      audio says the same thing, decoder cannot parse the prefix",
 "  -> the prior is the ONLY signal left",
 "  -> 'and the rest of the party followed them'    (fluent, confident, unrelated)"])
box("concept","Why the prior WINS during training, unless you stop it",[
 "This is the part that decides three experiments, so it is worth following slowly.",
 "Training hides some tokens and asks the model to restore them. Suppose the block is "
 "<i>he was in a</i> and only <i>a</i> is hidden. The model can recover it from the surrounding "
 "<b>text alone</b> — no audio required. The loss goes down, and nothing has been learned about "
 "listening.",
 "Gradient descent takes the easiest available path. 'Read the neighbouring words' is easy and "
 "immediately rewarding. 'Learn to interpret a novel kind of vector arriving in the prefix' is "
 "hard and pays nothing until it partly works. So the text path improves first, the loss falls, "
 "and the audio path is never forced to develop.",
 "<b>force_full = 0.3</b> is the counter-measure: in 30 % of samples the <i>entire</i> block is "
 "hidden, so there is no neighbouring text to lean on and the only remaining source of "
 "information is the audio. It makes the audio path the cheapest path, some of the time.",
 "<b>CTC</b> is the other counter-measure, and a stronger one: it scores the adapter's output "
 "directly against the transcript without the decoder in the loop at all, so the text prior "
 "cannot participate in that term even in principle."])
box("senior","The prediction this concept licenses — and it was tested twice",[
 "If the above is right, then removing both counter-measures should produce fluent unrelated "
 "text rather than noise or silence. Not 'worse output' — <i>confident, well-formed, wrong</i> "
 "output.",
 "That is precisely what §2.3 and §2.5 measured: word error rates of 112 %, 156 %, 467 % — all "
 "far above 100 %, which as §1.1 showed can only happen when the model is producing plenty of "
 "words that simply are not in the reference. The theory predicted the shape of the failure, not "
 "just its existence."])

h2("1.3  The four components of this system")
body("The system is a chain of four parts, of which two are frozen and two are trained. Each is "
 "introduced here on its own before any experiment refers to it.")
diagram("The chain, with what moves and what does not",[
 "  audio 16 kHz",
 "       |",
 "  [ Qwen3-ASR-0.6B ENCODER ]   FROZEN   -> 1024-dim vectors at 12.5 per second",
 "       |",
 "  [ ADAPTER  5.25 M params ]   TRAINED  -> 2048-dim vectors, decoder's input space",
 "       |",
 "  [ SDAR-1.7B DECODER      ]   FROZEN   -> block-diffusion text model",
 "  [ + LoRA  17.4 M params  ]   TRAINED  -> small correction to the decoder's weights",
 "       |",
 "     text"])
h3("Component 1 — the encoder (frozen)")
body("The encoder is the audio front end of a working speech recogniser, Qwen3-ASR-0.6B. It "
 "converts a waveform into a sequence of 1024-dimensional vectors at 12.5 per second, each "
 "summarising a slice of sound. Its own text decoder is discarded — only the listening half is "
 "kept. It never trains here, which is what makes the whole project cheap: audio features are "
 "computed once and cached, and every experiment reads the cache.")
h3("Component 2 — the adapter (trained)")
body("The adapter is the entire interface between hearing and language: a 1-D convolution over "
 "time, a GELU nonlinearity, a linear projection to the decoder's 2048-dimensional width, a layer "
 "normalisation, and one learnable scalar called the <b>gain</b>. About 5.25 million parameters. "
 "Its job is to emit vectors that the decoder will accept in place of word embeddings.")
box("concept","The gain — one number that decides whether the system works at all",[
 "The decoder normally consumes token embeddings whose typical element size is small — measured "
 "here at RMS <b>0.0347</b>. A freshly initialised projection emits vectors 10 to 50 times that "
 "size. Attention treats such out-of-scale inputs as noise and learns to ignore them, which is "
 "fatal: the prefix is the only place the audio lives.",
 "So the gain is initialised to the <i>measured</i> embedding RMS, making the audio prefix arrive "
 "at the scale the decoder expects. Part 2 shows this scalar being tracked epoch by epoch as a "
 "diagnostic — and shows what a different training stage does to it (drives it to 0.4336, more "
 "than twelve times the natural scale)."])
h3("Component 3 — the decoder (frozen)")
body("SDAR-1.7B-Chat is a block-diffusion language model, itself converted from an ordinary "
 "autoregressive Qwen model. It has never seen audio and is never trained here. It receives the "
 "adapter's vectors as a prefix — as if someone had spoken to it in a language made of audio "
 "vectors — and writes the transcript as the continuation.")
h3("Component 4 — LoRA (trained)")
body("LoRA (Low-Rank Adaptation) is the standard way to adjust a large frozen model cheaply. "
 "Rather than updating a weight matrix W directly, it learns two thin matrices A and B and adds "
 "their product: W becomes W + (alpha/r)·B·A. With rank r = 16 and alpha = 32 on all seven "
 "projection matrices across all 28 layers, that is 17.4 million trained parameters instead of "
 "1.7 billion — and the base weights are untouched, so the adaptation is a small file.")
mathbox("LoRA, worked on one real matrix from this model",[
 "a decoder projection matrix W is 2048 x 2048  =  4,194,304 numbers",
 "",
 "full fine-tuning would train all 4,194,304 of them, per matrix, x 7 x 28 layers",
 "",
 "LoRA instead learns two thin matrices at rank r = 16:",
 "    A : 16 x 2048    =  32,768 numbers",
 "    B : 2048 x 16    =  32,768 numbers",
 "                        --------------",
 "                        65,536  =  1.6 % of the matrix",
 "",
 "and uses  W_effective = W + (alpha / r) * B @ A ,   alpha/r = 32/16 = 2",
 "",
 "B is initialised to ZERO, so B@A = 0 and the model starts EXACTLY unchanged."],
 "Two consequences used later. The alpha/r = 2 factor doubles the effective step size on those "
 "weights, so the nominal learning rate understates what LoRA actually does. And because B starts "
 "at zero, training begins from the untouched model rather than a perturbed one — which is why a "
 "LoRA checkpoint can be zeroed to recover the base model exactly, the manoeuvre that made the "
 "measurement in §2.6 possible.")
mathbox("What fraction of the system actually trains",[
 "encoder  (frozen)                    ~  600,000,000 params",
 "decoder  (frozen)                    ~1,700,000,000 params",
 "adapter  (trained)                        5,250,049 params",
 "LoRA     (trained)                       17,432,576 params",
 "                                     ------------------------",
 "trained / total  =  22,682,625 / 2,322,682,625  ~=  1.0 %"],
 "Roughly one percent of the stack is trained, on thirty hours of audio. Every claim in this "
 "document should be read against that budget — comparisons to end-to-end systems trained on "
 "thousands of hours are not the intended reference point.")
box("pitfall","LoRA factors are not individually meaningful",[
 "Because B·A is what matters, the pair (B, A) can be rescaled as (B·c, A/c) with no change to "
 "the model. The factors are <i>non-identifiable</i>. This is why averaging several checkpoints' "
 "A matrices and B matrices separately is mathematically unsound — mean(B)·mean(A) is not "
 "mean(B·A), and the difference is the cross-covariance of the training trajectories.",
 "This project hit exactly that bug in a checkpoint-averaging routine; it was caught in review "
 "and rewritten to average the <i>effective</i> products before any result depended on it."])

h2("1.4  The vocabulary of a training run")
body("These six terms appear throughout Parts 2 and 3. Each is defined here as its own topic so "
 "that no later paragraph depends on a word the reader has not been handed.")
h3("Epoch")
body("One complete pass over the training set. With 8,550 clips and a batch of 8, an epoch here "
 "is about 1,068 optimiser steps and takes roughly 35 minutes on the hardware used. Epochs are "
 "the unit in which runs are budgeted, checkpointed and killed — when this document says a gate "
 "fired at epoch 5, it means after five passes over the data, about three hours in.")
h3("Cross-entropy, and its readable cousin perplexity")
body("<b>Cross-entropy</b> is the standard loss for predicting a token: it is the negative "
 "logarithm of the probability the model assigned to the correct answer. Guess it with certainty "
 "and the loss is 0; spread probability thinly and the loss grows. It is measured in nats.")
mathbox("From cross-entropy to perplexity, and why perplexity is the intuitive one",[
 "cross-entropy  CE  =  -log( probability assigned to the true token )",
 "perplexity     PP  =  exp( CE )",
 "",
 "CE = 0.00  ->  PP =   1     the model was certain and right",
 "CE = 2.30  ->  PP =  10     'as unsure as choosing among 10 equally likely words'",
 "CE = 5.50  ->  PP = 245     'as unsure as choosing among ~245 words'",
 "",
 "observed in the failed end-to-end run:  dev CE ~ 5.5  ->  PP ~ 250"],
 "Perplexity is the effective number of options the model is choosing between. This conversion is "
 "why a flat dev cross-entropy of 5.5 should have been alarming: a model genuinely transcribing "
 "speech is choosing between a handful of candidates, not 250. The number was visible for forty "
 "epochs and its meaning was not read — §2.3.")
h3("Teacher forcing")
body("A way of evaluating a sequence model cheaply: at every position, feed it the <i>true</i> "
 "previous tokens rather than its own predictions, and score only its next guess. It is fast and "
 "stable — but it measures the model in a situation it never faces at generation time, where its "
 "own earlier mistakes are what it must condition on. That single property is why the "
 "teacher-forced metric in §1.8 cannot see termination failures or error compounding.")
h3("Gradient clipping")
body("A stability guard. After computing the gradient, its overall magnitude (the <i>norm</i>) is "
 "capped at a threshold; anything larger is scaled down to fit. It prevents rare huge updates "
 "from destroying a run. The cost, when it triggers constantly, is that the <i>direction</i> of "
 "the update survives but its <i>size</i> no longer reflects how wrong the model was — the "
 "effective learning rate silently drops. Both failed experiments in Part 2 ran with clipping "
 "active on 100 % of steps, which is why that fact is recorded as a pre-registered confound "
 "rather than discovered afterwards.")
h3("Checkpoint, candidate, and checkpoint averaging")
body("A <b>checkpoint</b> is the saved state of the trainable parameters at the end of an epoch. "
 "A <b>candidate</b> is a checkpoint deliberately retained for later comparison — in this project "
 "every epoch is retained, because the cheap metric that would prune them is measured to rank "
 "backwards (§1.8). <b>Checkpoint averaging</b> — informally a <i>soup</i> — takes several "
 "checkpoints from near the end of a run and averages them into one model; when adjacent "
 "checkpoints differ only by noise, the average is usually at least as good as any single one, "
 "and it makes no selection decision. The correct way to average LoRA checkpoints specifically is "
 "the caution in §1.3.")
h3("Real-time factor")
body("The speed measure used for serving: how many seconds of audio the system transcribes per "
 "second of wall clock. A real-time factor of 7.0x means a one-hour recording is transcribed in "
 "about eight and a half minutes, measured single-stream — one request at a time, no batching. "
 "Single-stream is the honest number for latency; batched throughput is a different and much "
 "larger figure, and the two are never quoted interchangeably here.")

h2("1.5  What training means here")
h3("The topic: the masked-token objective")
body("Training presents the model with an audio prefix and the true transcript, hides a random "
 "subset of the transcript's tokens behind the mask symbol, and asks the model to restore them. "
 "The loss is cross-entropy on the hidden positions only. Nothing else is scored — the visible "
 "tokens are context, not targets.")
diagram("One training example",[
 "prefix (from audio):  [a1][a2][a3] ... [a37]",
 "target text       :   he  was  in  a  fevered  state  of  mind",
 "sampled block     :               ^^^^^^^^^^^^^^^^^^^^^  (block of 4)",
 "masked            :   he  was  in [M] [M]     state    [M] mind",
 "                                   ^   ^                ^",
 "                          loss is computed on these three positions only"])
box("concept","The four objective fixes, and why they exist",[
 "<b>discrete_mask</b> — the number of hidden slots is drawn uniformly from 1 to the block width, "
 "and each sample is weighted by width/n. The earlier scheme drew a continuous rate and put 66 % "
 "of loss weight on the easiest case (one hidden token) and 11 % on the fully-hidden case that "
 "generation actually starts from.",
 "<b>block_norm</b> — divide by the sampled block width, not by the transcript length. Without "
 "it, long clips are scored 4–8x more weakly, a pure length bias.",
 "<b>eos_pad</b> — pad targets with end-of-sequence tokens to a whole block, so the positions "
 "after the sentence ends are trained. Generation always materialises a full block; training "
 "previously never did, so termination behaviour was untrained.",
 "<b>force_full = 0.3</b> — 30 % of samples hide the <i>entire</i> block, leaving no partial text "
 "to lean on. This is the defence against the model quietly learning to predict text from text "
 "and ignoring the audio.",
 "Together these four took a training stage from 7.29 to 6.05 WER — the single largest measured "
 "improvement in the project, from the loss function alone."])
box("senior","Why 'the loss function alone' is the most important sentence in §1.4",[
 "No architecture changed. No data was added. No hyperparameter was swept. Four corrections to "
 "<i>how the objective samples and normalises</i> produced a bigger gain than anything else "
 "attempted. The lesson is directional: when a system underperforms, audit what the loss is "
 "actually measuring before reaching for capacity or data.",
 "It is also a warning about comparability. Any A/B against a run from before those fixes is "
 "confounded, which is why the objective is stamped into every checkpoint file and asserted on "
 "resume — a run may not silently mix objectives."])

h2("1.6  What decoding means here")
body("Decoding is the generation procedure, and it has four dials. They are introduced here "
 "because Part 2 sweeps all of them and one of them turns out to be worth 0.22 WER for free.")
table(["Dial","Meaning","Shipped value"],
 [["Block width","How many token slots are opened at once","4"],
  ["Steps","Passes allowed per block before forcing a decision","4"],
  ["Threshold","Confidence needed to commit a token early","0.95"],
  ["Commit order","Which slot in the block is committed first","sequential (left to right)"]],
 [30*mm,None,38*mm])
box("concept","Commit order — the dial nobody thinks about",[
 "Within a block, several slots are predicted at once. Which one do you fix first? The obvious "
 "answer is <i>the most confident</i> — the engine's original default. The alternative is "
 "<i>leftmost first</i>, regardless of confidence, which is what an autoregressive model would do.",
 "This sounds like a minor implementation detail. Part 2 §2.2 shows it is worth 0.22 WER on the "
 "test set with no weight change whatsoever, and that it explains half of a long-standing "
 "discrepancy between two decoding implementations."])
box("concept","Two decoders exist in this project, and they disagree slightly",[
 "The <b>reference loop</b> is a plain PyTorch implementation, slow and used for the headline "
 "measurements. The <b>engine</b> is LMDeploy, a production inference server, roughly 7x faster.",
 "They do not produce identical text. Under confidence-ordered commits the engine read 0.40 WER "
 "worse than the reference loop; switching to sequential commits halved the gap to 0.18, which is "
 "still unexplained and is reported rather than hidden. Any A/B must therefore hold the decoder "
 "fixed — comparing a reference-loop number to an engine number is comparing two things at once."])

h2("1.7  The three training stages — and what each was believed to do")
body("The champion is trained in three stages, never jointly. This section states what each stage "
 "was <i>believed</i> to contribute before this week's experiments. Part 2 revises the belief; "
 "it must be stated first for the revision to mean anything.")
table(["Stage","What trains","Loss","Believed purpose (before)"],
 [["1 — Grounding","adapter only","CTC only, decoder not in the loop",
   "Teach the adapter to encode the words that were said"],
  ["2 — SFT","adapter only","CTC + diffusion cross-entropy, through the frozen decoder",
   "Adapt the adapter to the decoder while CTC keeps it honest"],
  ["3 — LoRA","LoRA only","diffusion cross-entropy, adapter frozen",
   "Let the decoder adjust to this new kind of prefix"]],
 [26*mm,26*mm,52*mm,None])
h3("CTC, taught properly, because two stages are built on it")
body("<b>The problem it solves.</b> Audio arrives as many frames per second; the transcript is a "
 "short sequence of words. Nobody has labelled which frame produced which letter — and hand-"
 "aligning speech is expensive. Connectionist Temporal Classification (CTC) trains without that "
 "alignment by considering <i>every</i> alignment consistent with the transcript and summing "
 "their probabilities.")
body("<b>The trick that makes it work</b> is an extra symbol, the <b>blank</b>, meaning \"emit "
 "nothing here\". A frame may emit a letter or a blank; then repeated symbols collapse and blanks "
 "are dropped. That single rule lets one short transcript be explained by frames of any length.")
diagram("CTC by hand: 10 frames of audio, the word CAT",[
 "frame:      1    2    3    4    5    6    7    8    9   10",
 "emitted:    C    C    _    A    A    A    _    T    T    _        (_ = blank)",
 "                 |         collapse repeats, then drop blanks",
 "                 v",
 "output:     C         A              T                =  'CAT'",
 "",
 "a DIFFERENT alignment of the same 10 frames, equally valid:",
 "emitted:    _    C    _    _    A    _    T    _    _    _   ->  'CAT'",
 "",
 "CTC does not pick one. It sums the probability of ALL alignments that collapse to CAT,",
 "and trains that sum upward. Alignment is never supervised -- it is marginalised away."])
box("concept","Why the blank is not a technicality — two consequences this project measured",[
 "<b>1. Repeated letters need a blank between them.</b> To write <i>LETTER</i>, the two T's must "
 "be separated by a blank, or they would collapse into one. So the minimum number of frames is "
 "<i>length + number of adjacent repeats</i>, not just length. Testing only length lets "
 "impossible clips through, where the loss silently returns zero — indistinguishable from a "
 "perfect fit. This project's feasibility check counts the repeats, and the port's test suite "
 "asserts it (§2.9).",
 "<b>2. The blank absorbs uncertainty.</b> A frame that is genuinely ambiguous should emit blank "
 "rather than guess. In this project the blank was originally bound to a frozen, badly-scaled "
 "row of the embedding table, and was measured to win on <b>0.00 % of frames</b> — the blank "
 "could never fire, so every frame was forced to commit to some real token, and the uncertainty "
 "surfaced as inserted words instead. Giving the blank its own trainable direction fixed it."])
box("senior","The property of CTC that becomes this project's central discovery",[
 "Look at what CTC touches: the adapter's output is compared against the vocabulary "
 "<i>directly</i>. The 1.7-billion-parameter decoder is not in the loop at all — which is what "
 "makes grounding cheap, roughly a hundred times less compute per step.",
 "But read that again as a limitation. <b>CTC never once asks whether the decoder can understand "
 "what the adapter produces.</b> It only asks whether the words are recoverable from it by a "
 "simple linear readout. Those are different questions, and §2.6 is the experiment that "
 "discovers how different — the entire grounding-versus-legibility distinction lives in this gap."])
box("senior","Why three stages at all — the honest answer before this week",[
 "Nobody had tested whether all three were necessary. The chain was built incrementally, each "
 "stage added because the previous one plateaued, and it produced 4.60. The staged design was "
 "<i>inherited</i>, not <i>proven</i>.",
 "Two prior data points argued a cold single-stage start would fail: a published system with the "
 "same architecture reported the audio being ignored, and this project's own gain analysis "
 "explained the mechanism. But 'two reasons to expect failure' is not a measurement. Part 2 "
 "spends real money converting that assumption into evidence — and the evidence does not land "
 "where the assumption said it would."])

h2("1.8  Measurement discipline — the instruments and their rules")
h3("The topic: what makes a metric trustworthy")
body("A metric is trustworthy for a decision if it can <i>see</i> the property that decision "
 "depends on. This sounds trivial; violating it is the most expensive mistake in this document. "
 "Three metrics are used here and they are not interchangeable.")
table(["Metric","What it measures","What it cannot see"],
 [["Training loss","Fit to the masked-token objective",
   "Whether the text is related to the audio at all"],
  ["dev cross-entropy","Teacher-forced likelihood of the true transcript",
   "Termination, error compounding — it fills every other slot with truth"],
  ["Decode WER","The shipped quantity, end to end","Nothing relevant. It is the ground truth"]],
 [34*mm,62*mm,None])
box("pitfall","dev cross-entropy ranks checkpoints backwards here — measured, not suspected",[
 "Across three candidates from the same run, dev-CE ordered them exactly inversely to their real "
 "WER (Spearman −1.00: CE 0.5667 / 0.5581 / 0.5573 against WER 5.60 / 5.81 / 5.87). A fourth "
 "independent point agreed. The reason is structural: teacher forcing fills every non-scored "
 "position with the true token, so the metric never sees the model's own mistakes compound.",
 "The governing rule adopted from this: <b>a metric you do not trust may RANK. It must never "
 "DELETE.</b> Early stopping and top-K checkpoint pruning both let dev-CE make irreversible "
 "decisions — and in one documented case the eventual best model sat in the last retained slot, "
 "one position from deletion. Every stage now keeps every epoch."])
box("concept","Paired bootstrap — how two systems are compared honestly",[
 "Two WER numbers differing by 0.1 may be a real improvement or may be noise. The paired "
 "bootstrap answers this: resample the <i>same</i> clips for both systems thousands of times, "
 "recompute the corpus WER difference in each replicate, and report the interval containing 95 % "
 "of those differences. If that interval includes zero, the systems are tied.",
 "Pairing matters — both systems see identical clip draws, so per-clip difficulty cancels. This "
 "project's implementation additionally asserts the two files contain the same clips in the same "
 "order before computing anything."])
diagram("The paired bootstrap, step by step",[
 "you have 2,703 clips, decoded by system A and system B. A reads 4.60, B reads 4.70.",
 "is B worse, or is 0.10 just which clips happened to be in the set?",
 "",
 "repeat 10,000 times:",
 "   1. draw 2,703 clip indices AT RANDOM, with replacement      <- e.g. [17, 17, 903, 12, ...]",
 "   2. score A on exactly those clips        -> total edits / total ref words",
 "   3. score B on exactly THE SAME clips     -> total edits / total ref words",
 "   4. record  (B - A)",
 "",
 "sort the 10,000 differences; report the 2.5th and 97.5th percentiles",
 "",
 "   CI excludes 0  ->  a real difference",
 "   CI includes 0  ->  a tie; do not claim a winner"],
 "Two details carry the method. The SAME clip draw is used for both systems in each replicate — "
 "that is the 'paired' part, and it cancels out per-clip difficulty, which is the dominant source "
 "of variation. And the corpus ratio is re-formed inside each replicate rather than averaging "
 "per-clip rates, because those are different statistics (§1.1).")
box("concept","Pre-registration and gates — deciding before you can be biased",[
 "<b>Pre-registration</b> means writing down, before the run, what result would confirm the "
 "hypothesis and what result would refute it. An experiment you would call a success either way "
 "is not an experiment. In this project the readings live in the run's configuration file, so "
 "they are committed to version control with a timestamp before launch.",
 "A <b>gate</b> is a pre-registered rule that stops a run automatically. Its value is not "
 "cleverness but timing: a gate that fires at epoch 5 converts a full-budget failure into a "
 "small one. Part 2 shows the same failure costing $32 without a working gate and $4 with one."])
pb()

# ══════════════════════════════════════════════════════ PART 2 THE EXPERIMENTS
h2("1.9  Check your understanding before Part 2")
body("Everything in Part 2 is reasoning built from the pieces above. If these five questions "
 "have obvious answers, the rest of the document will read as consequences rather than claims.")
bullets([
 "<b>Why can word error rate exceed 100 %?</b> Because insertions are counted while the "
 "denominator stays fixed at the reference length. A model writing fluent unrelated text scores "
 "far above 100 — so a reading of 112 or 467 is not 'very bad accuracy', it is a <i>signature</i> "
 "(§1.1).",
 "<b>Why is a frozen decoder useful at all?</b> Because its text prior turns a blurry acoustic "
 "guess into a real word — and because differentiating <i>through</i> it tells the adapter what "
 "it can read, even though its weights never move (§1.2b).",
 "<b>Why does the adapter's gain matter more than its size?</b> Because attention ignores "
 "out-of-scale inputs. A perfectly informative prefix at 30x the embedding scale is discarded "
 "before it can help (§1.3).",
 "<b>Why does force_full exist?</b> Because with most of a block visible, the model can restore "
 "the hidden token from neighbouring text alone, so gradient descent improves the text path and "
 "never develops the audio path (§1.2b, §1.5).",
 "<b>Why can dev cross-entropy be trusted for its level but not its ranking?</b> Because "
 "teacher forcing feeds it the true tokens at every other position, so it cannot see error "
 "compounding or termination — enough to reveal a model that is not transcribing at all, not "
 "enough to order two models that both are (§1.4, §1.8).",
])
pb()

banner("PART 2","The experiments — the research log, taught")
h2("2.0  How to read an experiment in this project")
body("Every experiment below is presented in the same six-part anatomy. The order is deliberate: "
 "the prediction comes before the result, so a reader can decide for themselves whether the "
 "result was surprising.")
diagram("The anatomy",[
 "1. QUESTION      what is genuinely unknown, stated so it can be answered",
 "2. WHY IT MATTERS  what changes downstream depending on the answer",
 "3. DESIGN        what is held fixed, what varies, what would confound it",
 "4. PRE-REGISTERED  what confirms / what refutes, written before launch",
 "5. MEASUREMENT   the numbers, with the set and the decoder they came from",
 "6. VERDICT + COST  what was learned, what it cost, what it changes in the plan"])

h2("2.0b  How to read a training curve in this project")
body("Part 2 is full of tables of per-epoch numbers. They are only useful if you know which one "
 "to believe, and the answer is not obvious — this project spent $32 learning it. Read them in "
 "this order.")
table(["Read this","It tells you","It CANNOT tell you"],
 [["Decode WER vs reference","Whether the model does the task, end to end",
   "— (this is the shipped quantity; when it exists, it decides)"],
  ["CTC dev-WER","Whether the audio path carries the words",
   "Whether the decoder can read the adapter's output"],
  ["dev cross-entropy — the LEVEL","Roughly how confused the model is (via perplexity, §1.4)",
   "Which of two similar checkpoints is better — it ranks backwards here"],
  ["dev cross-entropy — the RANK","(nothing you should act on)",
   "Measured inverted four independent times"],
  ["Train loss","That optimisation is progressing",
   "Whether progress is on the audio path or the text prior"],
  ["Audio-ablation difference","Whether audio changes the output at all",
   "Whether audio DRIVES the output — babble differs from babble"],
  ["Gain","How loud the adapter's output is relative to word embeddings",
   "Whether that output is meaningful"]],
 [40*mm,52*mm,None])
box("lesson","The two-line summary",[
 "<b>Any metric that measures a difference, a likelihood, or a loss is a proxy.</b> Proxies can "
 "all improve while the model produces unusable output — that is not a hypothetical, it is the "
 "documented history of §2.3.",
 "<b>When a direct measurement of the shipped quantity is available, it overrides every proxy.</b> "
 "It costs about ten cents per epoch. There is no budget argument for not having it."])
h2("2.1  The baseline everything is measured against")
body("The champion is the three-stage chain of §1.6 trained on 30 hours, decoded with the "
 "reference loop at block 2. Every experiment in this part is an attempt either to beat it, to "
 "simplify it, or to serve it faster.")
table(["Measurement","Value","Set / decoder"],
 [["Headline WER","<b>4.60</b>","full test-clean, 2,620 clips, reference loop, block 2"],
  ["Same weights, block 4","5.23","full test-clean, reference loop"],
  ["Shipped engine config","4.78","full test-clean, engine b4·s4·t0.95·sequential"],
  ["Training cost","~32 GPU-hours","three stages, 8,550 clips"]],
 [40*mm,24*mm,None])
box("pitfall","The baseline is best-of-three, and the comparison is therefore asymmetric",[
 "4.60 is the best of three checkpoints that were decoded on test-clean over the project's "
 "history (another read 4.97). A challenger decoded on test <i>once</i> is not competing against "
 "a like-for-like number — the champion's figure carries roughly 0.05–0.08 of selection "
 "inflation in its favour.",
 "The rule adopted: a challenger losing by less than about 0.1 is declared <b>inconclusive</b>, "
 "not defeated. Stating this before running the challenger is what keeps it honest."])

# ─────────────────────────────────────────────── 2.2 decode sweep
h2("2.2  Experiment 1 — the decode sweep: how much is free?")
h3("Question")
body("The weights are fixed. How much WER, and how much speed, is available purely by changing "
 "how the model is asked to write — block width, steps, threshold, commit order?")
h3("Why it matters")
body("Free improvements are the best kind: no training, no risk, immediate. And the answer bounds "
 "what any future training run must beat, because if serving choices are worth half a point, "
 "then a training result of half a point is not obviously a training result.")
h3("Design")
body("Fifty arms covering the full grid the engine exposes: widths 1, 2, 4, 8, 16, 32, 64 crossed "
 "with steps, thresholds 0.90 / 0.95 / 0.99, and all three commit orders. Screened on a "
 "300-clip stratified dev subset, then every survivor re-measured on the full 2,703-clip dev set "
 "before anything touched test.")
h3("Measurement")
table(["Arm","300-clip screen","Full dev-clean","Real-time factor","Broken clips"],
 [["b4 · s4 · t0.95 · sequential","4.57","<b>4.62</b>","<b>7.0x</b>","0"],
  ["b2 · s2 · t0.95 · sequential","4.55","4.70","5.6x","0"],
  ["b1 (one token at a time)","4.43","4.75","4.2x","0"],
  ["b2 · s1 · t0.99","4.69","4.96","—","0"],
  ["b4 · s2 · t0.99","4.96","5.45","—","0"],
  ["b8 · s8 · t0.99","—","10.6","—","114"]],
 [46*mm,26*mm,26*mm,26*mm,None])
box("lesson","Three findings, one of them free money",[
 "<b>1. Commit order is worth 0.22 WER at zero cost.</b> Sequential (leftmost-first) commits beat "
 "confidence-ordered commits everywhere they were compared. Shipped test-clean improved 5.00 → "
 "4.78 with no weight change. It also halved the long-standing engine-versus-reference gap from "
 "0.40 to 0.18, identifying commit policy as the cause of half of it.",
 "<b>2. The 300-clip screen ranked the arms wrongly.</b> Block 1 led the screen and lost on the "
 "full set; block 4 sequential won the full set while running 67 % faster. This is the third "
 "documented subset-reversal in the project, and it is why full sets are now mandatory.",
 "<b>3. There is a wall, not a slope, at width 8.</b> Beyond the trained block width the model "
 "does not degrade gracefully — it collapses. At width 8 on full dev, 114 clips broke and 112 of "
 "those were <i>empty</i>."])
box("concept","Why the wall exists — and why it is the key to a later experiment",[
 "Training samples at most four hidden slots per block, because the base model's block width is "
 "four. A canvas with five or more simultaneous blanks is a shape the model has never been "
 "trained on. It is not slightly out of distribution; it is entirely outside it.",
 "This is a general principle for block-diffusion serving: <b>decode width is bounded by training "
 "width</b>. §2.8 spends $15 acting on exactly this — training at width 32 to legitimately decode "
 "at width 32."])
box("notebook","",[
 "A prediction was recorded before this sweep that width 16 would read 5.8–6.5. It measured about "
 "48 — wrong by a factor of eight. Recorded here because a document that only reports its correct "
 "predictions is not a research log."])
h3("Verdict and cost")
body("<b>Shipped.</b> Block 4 · 4 steps · threshold 0.95 · sequential — 4.78 test-clean at 7.0x "
 "real time, zero pathological outputs. Cost ≈ $17 including the confirmation round.")

# ─────────────────────────────────────────────── 2.3 e2e
pb()
h2("2.3  Experiment 2 — is the three-stage curriculum necessary?")
h3("Question")
body("Train the same 22.7 million parameters — adapter and LoRA together, from scratch — in one "
 "stage under the diffusion loss only. No CTC, no separate stages. Does the staged curriculum "
 "buy anything, or is it inherited complexity?")
h3("Why it matters")
body("If one stage suffices, the pipeline collapses from three stages to one: simpler to explain, "
 "cheaper to run, easier to scale to more data. This is the highest-value simplification "
 "available, which is why it was worth $32 to test rather than to assume.")
h3("Design")
body("Matched compute: 40 epochs against the chain's 41 decoder-loaded epochs. Identical data "
 "(the same 8,550 clips, same seeds), identical batch size, clipping, weight decay, and the same "
 "four objective fixes. Two defences against the audio being ignored were retained deliberately — "
 "the gain initialised to embedding RMS, and force_full at 0.3.")
box("concept","The audio-ablation tripwire — the instrument built for this run",[
 "The central risk was that the model would ignore the audio and become a fluent text generator. "
 "To catch that early, an instrument was built: at fixed epochs, decode a set of dev clips twice "
 "— once with the real audio features, once with the features <i>zeroed</i> — and measure how "
 "much the two transcripts differ, as a character-level difference.",
 "The reasoning: if zeroing the audio changes nothing, the audio is not being used, and the run "
 "should kill itself rather than burn its budget. The gate was set to fire below 10 % difference "
 "from epoch 5 onward. This instrument is the protagonist of the lesson that follows."])
h3("Measurement — what the instruments said during the run")
table(["Epoch","Train loss","dev-CE","Gain","Ablation difference"],
 [["1","4.880","5.668","0.0445","0.373"],
  ["5","4.530","5.584","0.0266","0.193  (gate passed)"],
  ["10","—","—","—","0.180"],
  ["20","—","—","—","0.249"],
  ["40","3.670","~5.5","~0.105","<b>0.710</b>  (0/48 identical)"]],
 [20*mm,28*mm,26*mm,26*mm,None])
body("Read as intended, this is a success story, and it was written up as one before the "
 "candidates were decoded: audio-dependence dips mid-run as the text prior competes, then "
 "recovers and compounds, ending with 71 % of characters changing when the audio is removed. "
 "The write-up was preserved unedited in the research log, because it is wrong.")
h3("Measurement — what decoding actually found")
mathbox("The first candidate decoded on the full dev set",[
 "candidate: epoch 20      2,703 clips      reference loop b2/s4/t0.95",
 "",
 "                    corpus WER  =  112.0 %",
 "",
 "reference : 'he was in a fevered state of mind owing to the blight...'",
 "hypothesis: 'and the rest of the party followed them through the forest...'",
 "",
 "epoch 28 (partial, 696 clips)  =  111.0 %"],
 "Above 100 % means insertions dominate: fluent, grammatical English, unrelated to the audio, "
 "roughly the right length. Exactly the signature §1.1 predicted for a model writing from its "
 "text prior alone.")
h3("The diagnosis — ruling out the boring explanations first")
body("A 112 % reading has two possible causes: the model is broken, or the measurement is. The "
 "measurement was eliminated first, in this order:")
bullets([
 "<b>Checkpoint integrity</b> — LoRA tensor norms healthy; the loading routine verified "
 "byte-exact against the saved file with an equality assertion; adapter gain loads correctly.",
 "<b>Decoder configuration</b> — the same babble appears at block 2 and block 4, so it is not a "
 "width artefact.",
 "<b>The screen itself</b> — the <i>trainer's own</i> decode function was run on the reloaded "
 "final checkpoint. It reproduced the training-time ablation statistics (0.587 against 0.710 "
 "live) <i>and</i> produced babble. The live model and the saved model are the same model.",
])
box("kill","The verdict",[
 "The end-to-end run never learned to transcribe. All 40 epochs, roughly $32, produced no usable "
 "model. The staged curriculum is necessary at this budget — an answer, but an expensive one.",
 "Pre-registered confound, stated before the run and still standing: gradient clipping was active "
 "on 100 % of steps, so the adapter effectively trained at a fraction of its nominal learning "
 "rate. This licenses 'end-to-end as configured failed', not 'end-to-end cannot work'."])
box("lesson","The instrument lesson — the part worth more than the verdict",[
 "The ablation tripwire measures whether audio <i>changes</i> the output. It does not measure "
 "whether audio <i>determines</i> the output. Two <i>different</i> fluent babbles differ by 60–80 % "
 "of their characters naturally.",
 "So the celebrated arc 0.18 → 0.25 → 0.71 was never grounding improving. It was the model moving "
 "from <i>same babble regardless of audio</i> to <i>audio perturbs which babble appears</i>. The "
 "gate did its designed job — detecting total deafness — and was then read as certifying "
 "something it structurally cannot see.",
 "<b>dev-CE was telling the truth the whole time and was explained away.</b> It sat flat near 5.5, "
 "a perplexity of roughly 250 per token; a transcribing model sits far below that. It had been "
 "pre-judged untrustworthy because it <i>ranks</i> backwards — and that judgement was wrongly "
 "extended to its <i>level</i>. Ranking-unreliable and level-meaningless are different faults."])
box("senior","The structural gap, and its price",[
 "Nothing in training ever decoded against the reference transcript. Every in-training instrument "
 "measured a proxy: loss, likelihood, difference. One periodic decode of two dozen clips scored "
 "as WER — costing roughly ten cents per epoch — would have read ~110 at epoch 5 and killed the "
 "run for $4 instead of $32.",
 "This is the general form: <b>if no in-training metric measures the shipped quantity, the run is "
 "unsupervised no matter how many numbers are logged.</b>"])

# ─────────────────────────────────────────────── 2.4 the gate
pb()
h2("2.4  The instrument built from that failure — the decode-WER gate")
box("why","",[
 "The failure above was not caused by a bad idea; it was caused by a blind instrument. Before any "
 "further training money was spent, the blind spot had to be closed — otherwise the next "
 "experiment would fail the same way and cost the same amount."])
h3("What it does")
body("At configured epochs, the trainer stops, greedily decodes 24 held-out speaker-disjoint dev "
 "clips, and scores corpus WER against the true transcripts using the same normalisation as every "
 "other scoring path in the project. The number is printed, logged to the experiment tracker, and "
 "stamped into that epoch's checkpoint. From epoch 5 onward, a reading above 95 kills the run.")
h3("The design decisions, each with its reason")
table(["Decision","Value","Reasoning"],
 [["Metric","corpus WER vs reference",
   "The only in-training metric that measures the shipped quantity"],
  ["Clip count","24","A health check, not a ranking. Selection still decodes full dev"],
  ["Cadence","1,2,3,5,8,12,16,20,25,30,35,40",
   "Dense early because that is where runs die; sparse later"],
  ["Kill threshold","95","Babble reads 100+; a merely bad model reads far below"],
  ["Kill epoch","5","Epochs 1–3 log only — early decodes are rough for every recipe"],
  ["Kill ordering","after checkpoint saves",
   "A killed run must leave its evidence — the post-mortem above was only possible because "
   "checkpoints survived"]],
 [30*mm,34*mm,None])
box("senior","Why 95 and not 20",[
 "A tempting design sets the bar near the champion's quality, killing anything unpromising. That "
 "is the wrong instrument for this job. This gate answers one question — <i>is this model "
 "transcribing at all?</i> — and the answer separates cleanly at 100, because insertion-dominated "
 "babble cannot score below it while even a poor transcriber scores far under.",
 "A tighter bar would have to distinguish 'bad but learning' from 'not learning', which 24 clips "
 "cannot do reliably. A gate should be set where the signal is unambiguous, not where the "
 "ambition is."])
body("The instrument is covered by 22 automated checks — behavioural tests on the scoring "
 "function including the above-100 insertion signature, and structural tests asserting the probe "
 "compares against the reference and that the kill cannot fire before checkpoints are written. "
 "These run in the pre-commit verification, so the gate cannot be silently removed.")

# ─────────────────────────────────────────────── 2.5 hybrid
h2("2.5  Experiment 3 — keep the grounding stage, drop SFT")
h3("Question")
body("The previous experiment showed a cold start fails. Is <i>grounding</i> the missing "
 "ingredient? Initialise the adapter from the champion's own Stage-1 output, then train adapter "
 "and LoRA jointly. If this works, three stages collapse to two.")
h3("Design — single variable, enforced by a test")
body("The configuration file is the failed run's file with exactly two values changed: the run's "
 "name, and the initialisation path. That claim is not a promise in a comment — an automated test "
 "loads both files, diffs them, and fails the build if any third value differs. The "
 "initialisation is the artifact the champion's own SFT stage started from: epoch 40, "
 "convolutional adapter, stride 1, CTC dev-WER 14.2 %, gain 0.4336.")
box("pitfall","A near-miss caught in the pre-launch review",[
 "A different checkpoint on disk had a similar name and looked like a plausible grounding "
 "artifact. Loading it would have silently introduced a second variable: it was trained at "
 "<b>stride 2</b>, a different frame rate. The review printed each candidate's recorded metadata "
 "rather than trusting filenames, and the wrong one was rejected before launch.",
 "This is checklist item two in this project's pre-run review — <i>verify the artifacts are what "
 "you think they are</i> — and it exists because an earlier comparison was confounded exactly "
 "this way."])
h3("Pre-registered readings, written into the config before launch")
bullets([
 "<b>Confirm:</b> decode-WER sane (&lt; 95) from epoch 1 and falling → grounding transfers → run "
 "to completion and compare against 4.60.",
 "<b>Refute:</b> decode-WER above 95 at epoch 5 → gate fires → grounding alone does not survive "
 "joint training; SFT's role is the necessary one.",
])
h3("Measurement")
table(["Epoch","Decode-WER probe","Train loss","Gain","Ablation difference"],
 [["1","467.5","4.852","0.3960","1.849"],
  ["2","156.0","4.644","0.4227","—"],
  ["3","173.7","4.574","0.4251","0.718"],
  ["4","—","4.575","0.4259","—"],
  ["5","<b>265.8 → KILL</b>","4.496","0.4229","1.699"]],
 [20*mm,34*mm,26*mm,24*mm,None])
box("kill","The gate's first live firing",[
 "Killed at epoch 5. Five checkpoints retained. <b>Roughly $4 spent</b> — the same failure shape "
 "that cost $32 three days earlier.",
 "Verdict: a CTC-grounded initialisation does <i>not</i> survive joint cross-entropy training. "
 "Dropping the SFT stage does not work. Note also the ablation tripwire reading 0.72–1.85 "
 "throughout — babble against babble, exactly as §2.3 predicted it would behave. Two instruments "
 "watched the same run and only one of them saw anything true."])

# ─────────────────────────────────────────────── 2.6 mechanism
pb()
h2("2.6  The mechanism — grounding and legibility are different properties")
box("why","",[
 "Two experiments had now failed, and the obvious summary was 'the recipe is fragile, keep all "
 "three stages'. That summary explains nothing and predicts nothing. The better question: what "
 "<i>specifically</i> does the stage we keep failing to remove provide?"])
box("concept","What 'legible' means geometrically — picture the space",[
 "The decoder's input is a 2048-dimensional space. Its 151,936 token embeddings do not fill that "
 "space; they occupy a thin, structured region of it — a <i>manifold</i>. Every input the "
 "decoder has ever been trained on lives there.",
 "The adapter emits vectors into that same space. Whether the decoder can use them depends on "
 "<b>where they land</b>:",
 "<b>Wrong scale</b> — 10-50x too large. Attention treats them as outliers and learns to ignore "
 "them. This is what the gain initialisation prevents (§1.3).",
 "<b>Right scale, wrong region</b> — the correct magnitude, but off the manifold. The decoder "
 "receives something that is not like any input it knows, extracts nothing, and falls back on "
 "its text prior (§1.2b). <b>This is the CTC-trained adapter.</b> Its output is perfectly "
 "informative to a linear readout, and meaningless to a transformer.",
 "<b>On the manifold</b> — vectors that sit where token embeddings sit, so attention processes "
 "them as it processes words. <b>This is the SFT-trained adapter</b>, and it is why that adapter "
 "alone transcribes through a decoder it never modified.",
 "The distinction is invisible to CTC's loss, because a linear readout only asks whether the "
 "information is <i>present</i>, never whether it is <i>in a form the reader can consume</i>."])
box("senior","Why only ONE stage can produce legibility — follow the gradient",[
 "Ask, for each stage, where the error signal travels.",
 "<b>Stage 1 (CTC only):</b> adapter output → linear readout → loss. The decoder is not in the "
 "path. No gradient ever tells the adapter anything about what the decoder finds readable.",
 "<b>Stage 2 (CTC + CE through the decoder):</b> adapter output → <i>all 28 frozen layers</i> → "
 "loss. The gradient is backpropagated through the decoder, so it carries information about how "
 "the decoder actually responds to those vectors. The decoder's weights do not move — but its "
 "structure shapes the gradient the adapter receives. <b>This is the mechanism.</b> A frozen "
 "model still teaches, because differentiating through it reveals what it can read.",
 "<b>Stage 3 (LoRA):</b> the adapter is frozen; the decoder adjusts to it instead.",
 "So exactly one stage can produce legibility, and it is the one both failed experiments tried "
 "to remove or replace. The failures were predictable from this diagram alone — which is the "
 "point of drawing it, and the reason the surviving simplification (§2.8) targets a stage where "
 "legibility already exists."])
h3("The design — one decode, three arms, same everything else")
body("Take three adapters, decode the same clips through the same frozen decoder with the same "
 "settings, and look at the text. The arms were chosen so that the only difference between B and "
 "C is which training stage produced the adapter.")
table(["Arm","Adapter from","LoRA","Output"],
 [["A","hybrid run, epoch 5","its own","repetitive babble loops"],
  ["B","Stage 1 (CTC grounding) only","<b>none</b>","<i>\"The The The The...\"</i> — total degeneracy"],
  ["C","Stage 2 (SFT) only","<b>none</b>","<i>near-perfect transcripts</i>"]],
 [14*mm,52*mm,20*mm,None])
diagram("Arm C, verbatim — SFT adapter, zero LoRA, frozen decoder",[
 "REF: he was in a fevered state of mind owing to the blight his wife's action",
 "HYP: he was in a fever state state of mind owing to the blight his wife's act",
 "",
 "REF: he would have to pay her the money which she would now regularly demand",
 "HYP: he would have to pay her the money she would regularly demand",
 "",
 "REF: he also thought of his managerial position",
 "HYP: he also thought of his managerial position          <- exact match"])
box("lesson","The distinction, stated precisely",[
 "<b>Grounding</b> is the property that the adapter's output is determined by the audio. Stage 1 "
 "produces it — its CTC dev-WER of 14 % proves the words are in there.",
 "<b>Legibility</b> is the property that the decoder can <i>read</i> those vectors — that they "
 "land where token embeddings land, in a form attention can consume. Stage 2 produces it, because "
 "Stage 2 is the only stage whose gradient passes <i>through</i> the decoder.",
 "Stage 1 is grounded but illegible: the information is present and the reader cannot parse it, "
 "so the decoder falls back on its own text prior. That is why both failed experiments produced "
 "fluent unrelated English rather than noise.",
 "<b>Legibility is the scarce resource, and it cannot be bootstrapped by joint training</b> — not "
 "from a random adapter (Experiment 2) and not from a grounded one (Experiment 3). In both cases "
 "the decoder's prior offers an easier descent direction than learning to read a new language, "
 "and it wins before legibility ever forms."])
h3("Quantifying it — what is each stage actually worth?")
mathbox("Full dev-clean, 2,703 clips, reference loop b2/s4/t0.95",[
 "SFT adapter alone, LoRA zeroed   ->   8.13 % WER   (21 empty hypotheses)",
 "",
 "for scale, on their own sets:",
 "  champion, engine b4s4-seq, full dev-clean   ->  4.62 %",
 "  champion, reference loop, full test-clean   ->  4.60 %",
 "  project's first-generation champion         ->  9.00 %"],
 "A 5.25-million-parameter interface, driving a completely unmodified 1.7-billion-parameter text "
 "model, transcribes at 8.13 — better than this project's entire first-generation system. The "
 "17.4-million-parameter LoRA is worth roughly three and a half points on top (an approximate "
 "comparison: the reference figures come from different sets and decoders, as labelled) plus the "
 "termination fix that removes the 21 empty outputs.")
box("senior","What this changes about how to think about the system",[
 "The mental model 'the adapter hears and the LoRA does the language work' is wrong. The adapter, "
 "after SFT, is already doing the speech recognition <i>through</i> a frozen text model. The LoRA "
 "is polish — real, worth points, but polish.",
 "Consequences that follow immediately, and are now in the plan: the clip-relaxation retry is "
 "materially weakened (the same clipping setting produced 4.60 when the adapter was legible, and "
 "no learning-rate change has a story for <i>creating</i> legibility); and the remaining "
 "stage-collapse candidates must target stages where legibility already exists, not where it "
 "must be created."])

# ─────────────────────────────────────────────── 2.7 L3
pb()
h2("2.7  Experiment 4 — the speed rung: training wide to decode wide")
box("why","",[
 "Latency is a product requirement, not a nicety. §2.2 established that the trained block width "
 "is a hard ceiling on decode width — so the only legitimate route to writing more tokens per "
 "step is to <i>train</i> at the wider width."])
h3("The idea")
body("The decoder's publisher provides a block-32 conversion of the same 1.7B model. Retrain only "
 "the LoRA against that base, with the loss supervised at width 32, and keep everything else — "
 "including the champion's SFT adapter, frozen. If it holds quality, each decode step commits up "
 "to 32 tokens instead of 4.")
h3("The ladder — why this was allowed to cost $15")
body("The expensive step was gated behind two cheap ones, each with a pre-registered pass "
 "condition. This is the project's standard pattern: never buy the experiment before buying the "
 "cheapest evidence that the experiment is not doomed.")
table(["Rung","Cost","Question","Result"],
 [["L1","$0","Do the two bases share an input space? (embedding cosine)",
   "median 0.999799 — <b>PASS</b>"],
  ["L2","~$1","Is our adapter legible to the new base with no LoRA at all?",
   "near-transcripts; zeroed audio collapses; 0/50 identical — <b>PASS</b>"],
  ["L3","~$15","Does a LoRA retrained at width 32 hold quality?","<i>measuring</i>"]],
 [14*mm,16*mm,62*mm,None])
box("concept","Why reusing an adapter across two different decoders is defensible here",[
 "A fair objection: that adapter was trained against the block-4 model. Three things answer it. "
 "First, the adapter's output contract is with the <i>input embedding space</i>, not with the "
 "decoder's internals — it emits things that must look like token embeddings. Second, L1 measured "
 "that this space barely moved between the two models (cosine 0.9998). Third, L2 tested the "
 "objection directly and empirically: if the adapter had been fitted to block-4 internals, "
 "feeding it to the block-32 model with no LoRA would produce garbage — it produced transcripts.",
 "The honest residual: some part of any quality gap may still be adapter–decoder mismatch. The "
 "planned response if a candidate narrowly misses the ship gate is to re-run SFT <i>through</i> "
 "the block-32 base (~$12) — but one buys the $15 transfer bet before the $27 re-chain."])
h3("Measurement — completed")
table(["Candidate (epoch)","Full dev-clean WER","Empty","Severe pathologies"],
 [["8","<b>6.95</b>","0","2"],
  ["20","7.49","0","2"],
  ["16","7.69","0","0"],
  ["25 (best dev cross-entropy)","7.82","0","1"]],
 [50*mm,40*mm,22*mm,None])
body("All four decoded the complete 2,703-clip development set on the engine at block 32. "
 "Training at the wider width did exactly what §2.2's mechanism predicted: <b>zero empty "
 "outputs</b>, where the block-4 model produced 112 empty transcripts when pushed to width 8. "
 "The cliff is a training-width artefact, and training wide removes it.")
box("concept","The ship gate, and the arithmetic against it",[
 "Pre-registered condition: dominate the existing wide-block operating point, or deliver at least "
 "<b>2x single-stream speed</b> at no more than <b>+0.5 WER</b> against the shipped 4.78.",
 "The best candidate reads <b>6.95</b>. That is <b>+2.17</b> over the shipped configuration — "
 "more than four times the allowance, and no speed measurement can rescue it, because the WER "
 "condition fails independently of speed. <b>On the numbers as they stand, L3 does not ship.</b>"])
box("live","Two honest gaps before this is called a negative result",[
 "<b>1. Speed was never measured.</b> Every arm was resumed after the launch incident of §2.10, "
 "and this project's engine deliberately <i>nulls timing on resumed runs</i> — a guard built so "
 "that a partially-resumed decode can never report a fabricated throughput. It worked as "
 "designed, and the consequence is that the entire speed half of this experiment is still "
 "unmeasured. Any speed claim for block 32 would be an invention.",
 "<b>2. The decode dials were never swept on this base.</b> All four arms ran with "
 "confidence-ordered commits — the very dial that §2.2 measured as <i>worse by 0.22</i> on the "
 "block-4 model, and the shipped 4.78 is itself the product of a fifty-arm sweep. Comparing an "
 "unswept configuration against a swept one is not a fair test of the base model; it is a test of "
 "how much sweeping is worth, which is already known."])
box("senior","Where the line is between a fair comparison and a moving goalpost",[
 "There is an obvious temptation after a failed gate: keep changing things until it passes. The "
 "distinction that keeps this honest is whether the change makes the two sides <i>comparable</i>, "
 "or merely gives the challenger extra attempts.",
 "Sweeping the new base's decode dials makes the sides comparable — the incumbent was swept, the "
 "challenger was not, and commit order alone is worth 0.22 on the other base. That is a fair "
 "correction, and it also produces the missing timing measurement in the same run.",
 "So it is pre-registered here, before the numbers exist: <b>one small dial sweep on the winning "
 "candidate, and if the best swept arm still misses the gate, L3 is a negative result and the "
 "block-4 configuration stays shipped.</b> No further attempts. The gap is 2.17 and the dial is "
 "worth about 0.2 on the other base, so the honest expectation is that this confirms the "
 "negative rather than overturning it."])
box("notebook","",[
 "Worth noticing regardless of the outcome: the checkpoint the cheap metric preferred — epoch 25, "
 "the best development cross-entropy of the run — is the <b>worst</b> of the four decoders, and "
 "the earliest candidate is the best. This is now the fourth independent dataset on which that "
 "metric ranks backwards (§1.8), and the first one where it was allowed to make no decision at "
 "all. Keeping every epoch cost storage; trusting the metric would have cost the experiment."])

# ─────────────────────────────────────────────── 2.8 sft-cold
h2("2.8  Experiment 5 — is the grounding stage redundant?")
box("why","",[
 "§2.6 showed SFT is the stage that cannot be removed. The natural next question is the mirror "
 "image: if SFT already contains a CTC term <i>and</i> a decoder-path term, does the separate "
 "grounding stage before it add anything at all?"])
h3("The question, and why it is well-motivated now")
body("Stage 2 trains with CTC and diffusion cross-entropy together — both ingredients, applied "
 "jointly. That is also precisely the recipe of the closest published system, which has no "
 "separate grounding stage. If a random adapter can be taken straight into Stage 2, the chain "
 "collapses from three stages to two, saving Stage 1's roughly eight GPU-hours and one "
 "dependency in the chain, with no architectural change whatsoever.")
box("senior","Why this is a different bet from the two failures",[
 "Experiments 2 and 3 failed because they asked joint training to <i>create legibility</i> while "
 "a competing text prior offered an easier path. This experiment does not remove the stage that "
 "creates legibility — it keeps Stage 2 exactly as it is and removes the stage <i>before</i> it, "
 "whose CTC objective Stage 2 also contains.",
 "So the failure mode that killed the previous two does not obviously apply. That is what makes "
 "it worth running rather than assuming — and equally, why the standing caveat holds: the "
 "argument is a reason to test, not a reason to believe."])
h3("Design and gates")
body("Everything matches the champion's Stage 2 except the initialisation: a random adapter "
 "instead of the grounded one. The comparator curve already exists on disk, because that stage "
 "retains every epoch. Two gates run: this stage's native <b>CTC dev-WER</b> — a direct accuracy "
 "measure on speaker-disjoint clips — and the decode-WER probe of §2.4.")
bullets([
 "<b>Confirm:</b> the cold curve descends into the warm run's territory (warm epoch 21 = 0.139) "
 "by epoch 40 → grounding is redundant → the chain becomes two stages.",
 "<b>Refute:</b> the curve never grounds, or plateaus far above the warm curve → Stage 1 stays.",
 "<b>Known risk, recorded:</b> in the project's history the from-scratch CTC 'click' arrived "
 "late, around epoch 28. So the CTC gate is deliberately loose and late — epoch 20, and only if "
 "the reading is still above 0.90, i.e. no grounding whatsoever.",
])
h3("First evidence — the like-for-like curve")
body("A first attempt ran four epochs before being moved to different hardware (§2.10). Those "
 "four epochs are the first direct comparison the project has of a cold versus warm Stage 2, "
 "and they are reported here because they are informative, not because they are conclusive.")
table(["Epoch","Warm CTC dev-WER","Warm dev-CE","Cold CTC dev-WER","Cold dev-CE"],
 [["1","0.156","4.83","0.988","6.64"],
  ["2","0.164","1.61","0.404","6.05"],
  ["3","0.150","1.02","0.218","5.24"],
  ["4","0.151","0.95","<b>0.197</b>","<b>1.82</b>"]],
 [18*mm,34*mm,26*mm,34*mm,None])
box("lesson","What those four epochs suggest, and what they do not",[
 "The warm arm begins pre-grounded at 0.156 — inherited from Stage 1 — and holds there. The "
 "cold arm begins at 0.988, near-total failure as expected from a random adapter, and grounds "
 "<b>itself in three epochs</b>, reaching 0.197 by epoch 4 against the warm arm's 0.151. Two to "
 "three epochs behind, and closing.",
 "The cross-entropy column is the more telling one. In <i>both</i> failed experiments of §2.3 "
 "and §2.5 this number sat flat near 5.5 for the entire run — that flatline was the failure, "
 "unread at the time. Here it falls off a cliff, 6.64 → 1.82 in four epochs. That is legibility "
 "forming in real time, and it is exactly what §2.6's mechanism predicts: this is the one stage "
 "whose gradient passes <i>through</i> the decoder, so this is the one place that number can move.",
 "<b>What this is not:</b> a verdict. Four epochs of forty, on two proxy metrics — CTC dev-WER "
 "scores an intermediate readout rather than the shipped decode, and cross-entropy is the metric "
 "measured to rank backwards. The pre-registered bar is 0.139 by epoch 40, and the real test is "
 "decoding the resulting adapter. Trajectories that looked good early have disappointed this "
 "project before."])
box("live","Status",[
 "Restarted from scratch on the A100 after the platform move of §2.10, with the same "
 "configuration and the same pre-registered readings. Epoch 1 of 40 at the time of writing. Its "
 "verdict decides whether the pipeline this document describes has three stages or two."])

h2("2.9  The instrument built for this experiment — porting a training stage")
box("why","",[
 "Stage 2 existed only as a cloud-platform function. Running it on the project's own GPU meant "
 "turning it into ordinary code — and a re-implementation of a training objective is exactly the "
 "kind of change that silently invalidates every comparison built on it."])
body("The objective was extracted into an importable module: the CTC readout with its trainable "
 "blank, the repeat-aware feasibility bound, the block-causal attention mask, the prefix "
 "padding, the block sampling, and the cross-entropy term. The trainer around it is standalone — "
 "configuration-driven, atomic checkpoints carrying every random-number stream, a resume guard "
 "that asserts the configuration matches the original launch, every epoch retained, and both "
 "gates wired in.")
box("senior","How a port is made trustworthy rather than merely plausible",[
 "A port that <i>looks</i> right is worthless, because the failure mode is silent: a subtly "
 "different loss trains a subtly different model and every comparison against earlier runs "
 "becomes meaningless without any error appearing.",
 "So the port ships with 29 automated checks in which <b>each formula is re-derived "
 "independently</b> from the original's documented semantics and asserted numerically equal on "
 "random inputs. Drift in either file fails the build.",
 "Two of those checks required a specific piece of test design. The stand-in decoder used for "
 "testing <b>mixes positions through the attention mask</b> rather than acting position by "
 "position. Without that, gradient cannot reach the audio prefix at all — the text positions "
 "would not depend on it — and the test would have passed a port that silently trained nothing. "
 "It also means a wrong attention mask changes the output, so a broken staircase is caught "
 "rather than tolerated.",
 "The measured fixes are asserted as properties too, so a future cleanup cannot quietly undo "
 "them: that the blank can win the argmax (a blank bound to a frozen embedding row was measured "
 "to win on 0.00 % of frames), that the feasibility bound accounts for repeated labels, and that "
 "normalisation divides by the block width rather than the transcript length."])

h2("2.10  Operations — the failures that were not scientific")
body("Three operational faults occurred during this work. Each is recorded at the same standard "
 "as the scientific results, because each cost real money or time, and because the fix in every "
 "case was structural rather than a resolution to be more careful.")
h3("A launch flag that was not set")
body("Four full-set decode jobs were launched on the cloud platform without its detach flag. When "
 "the local client exited, the platform tore the jobs down mid-decode. They were resumable, so "
 "committed work survived and under a dollar was lost — but roughly two hours of wall clock "
 "were, and the resumed runs lost their timing measurements (§2.7). The same failure class had "
 "already been documented on the other compute host, with a rule written for it; following the "
 "rule in one place and not the other is exactly how process failures recur. <b>Fix:</b> a "
 "launcher script that injects the flag unconditionally, so it cannot be forgotten.")
h3("An idle GPU left billing")
body("A rented A100 sat idle for hours after its last job finished, because stopping it was "
 "treated as an action requiring approval. That conflated two opposite things: authorising "
 "<i>spend</i> genuinely needs approval, whereas <i>stopping</i> spend is reversible and needs "
 "none. <b>Fix:</b> pause idle instances immediately and report it; only deletion requires a "
 "decision. Idle compute is now part of every status check.")
h3("A pause that was not a snapshot")
body("Pausing that instance preserved only its mounted home volume. The working directory lived "
 "on the container's ephemeral layer and was wiped — roughly eleven gigabytes of cached audio "
 "features and every checkpoint on that machine. The resume also returned a <i>new</i> instance "
 "identity and address, so any pinned host was stale.")
box("lesson","Why this was an inconvenience rather than a loss",[
 "Nothing irreplaceable was destroyed, for one reason: the <b>scientific record had been "
 "archived before the pause</b> — logs, result files and per-clip transcripts, about two "
 "megabytes, committed to version control. The cached features were re-downloadable, the "
 "checkpoints belonged to two runs already closed as failures, and the code was in version "
 "control.",
 "The re-provision then surfaced three environment faults that a working machine had been "
 "hiding: two missing packages, and a base image whose library versions broke the decoder's "
 "modelling code entirely. Each was caught by an actual failure and fixed by pinning to the "
 "exact versions the original environment used.",
 "<b>The transferable rule:</b> keep durable data on the volume that actually persists, archive "
 "the record before any teardown, and treat an environment as unproven until something has "
 "successfully run in it. A machine that has worked for days is not evidence that its "
 "environment is reproducible."])

# ─────────────────────────────────────────────── 2.9 probes
pb()
h2("2.11  The supporting probes — small measurements that steer large decisions")
body("Not every experiment is a training run. These cost between nothing and a few dollars each, "
 "and each one either unlocked or prevented a much larger spend.")
h3("Is the decoder's autoregressive head still alive?")
body("<b>Question:</b> the decoder was converted from an ordinary left-to-right model. Did the "
 "conversion destroy its ability to do plain next-token prediction? <b>Why it matters:</b> if the "
 "head works, a dense autoregressive auxiliary loss can be added to training — roughly fifteen "
 "times more supervision signal per forward pass, at no extra compute. <b>Measurement:</b> "
 "perplexity 128.6 against a known-healthy comparable model's 151.5 on identical token "
 "transitions. <b>Verdict:</b> alive — the experiment it unlocks is now queued.")
box("pitfall","This probe was nearly misread",[
 "The original pass/fail threshold was set at 'below 100' from general familiarity with language "
 "model perplexities — and 128.6 would have been recorded as degraded. Running the healthy "
 "reference model on the <i>same texts with the same tokenisation</i> showed the correct baseline "
 "was 151.5, making 128.6 excellent.",
 "The lesson generalises: an absolute threshold imported from outside the setup is a guess. "
 "Measure the control on your own data."])
h3("Is the test set contaminated?")
body("<b>Question:</b> LibriSpeech transcripts come from public-domain books, which appear in the "
 "pretraining corpora of large language models. If the decoder has memorised these sentences, the "
 "4.60 is inflated. <b>Measurement:</b> WER by reference-perplexity quartile — 3.18 / 4.52 / 5.37 "
 "/ 6.98. <b>Interpretation, in three honest layers:</b> a familiarity gradient exists, but that "
 "is expected of any language-model-coupled recogniser (the prior legitimately helps); it is "
 "confounded by this project's own measured effects, since quartile mean length falls from 28.8 "
 "to 11.3 words and short clips measured worse; and critically, <b>no verbatim-memorisation "
 "signature exists</b> — the minimum perplexity is 14.7, whereas memorised text sits near 1–3, "
 "and no such cluster is present. <b>Verdict:</b> no evidence of verbatim contamination; subtle "
 "contamination cannot be excluded without corpus-membership data, so every LibriSpeech number "
 "now carries a one-line caveat.")
h3("Tooling built to standard")
bullets([
 "<b>A permanent confidence-interval tool.</b> Every interval previously reported was computed in "
 "throwaway scripts — the statistical claims could not be recomputed from the repository. The "
 "implementation now lives in the repo and was validated by reproducing two stored decodes' "
 "numbers exactly.",
 "<b>A corrected checkpoint-averaging routine</b> (see §1.3's caution) — fixed before any result "
 "depended on it.",
 "<b>A batched training path</b> with a fifteen-case equality test against the sequential "
 "implementation, wired off by default until it is validated on a dedicated GPU.",
 "<b>Provenance stamps</b> — git commit and metric-library versions recorded inside every result "
 "file, and metric libraries pinned to exact versions across all environments.",
])

# ══════════════════════════════════════════════════════════ PART 3 THE PLAN
banner("PART 3","The master plan — structure first, then the board")
h2("3.0  What the words in this plan mean")
body("The plan is not a to-do list. It is a decision structure, and its vocabulary is precise. "
 "This section defines the terms before §3.1 uses them, because the terms carry the discipline.")
table(["Term","Definition","Why it exists"],
 [["Phase","A group of work with one question and one exit condition",
   "Prevents work from sprawling — a phase ends when its question is answered, not when ideas "
   "run out"],
  ["Rung","A cheap probe on a ladder where each rung gates the next",
   "Buys the cheapest evidence that an expensive experiment is not doomed, before buying the "
   "experiment"],
  ["Gate","A pre-registered pass/fail rule, ideally automated",
   "Converts a full-budget failure into a small one, and removes the temptation to argue with "
   "a bad result"],
  ["Queue","One ordered list of everything pending, with price and gate",
   "Fifteen scattered 'cheap probes' can eat weeks; a single order with a hard cap prevents "
   "probe-sprawl"],
  ["Standing rule","A constraint that overrides local convenience",
   "The rules encode losses already paid — full sets only, no spend without approval, every "
   "result logged"]],
 [26*mm,58*mm,None])
box("senior","The hard rule that keeps the queue from becoming a hobby",[
 "<b>At most five probes between champion-defining runs.</b> Anything not run by then rolls "
 "forward. This exists because a plan review found fifteen-plus attractive cheap probes queued — "
 "each individually justified, collectively a month of not training anything.",
 "Cheap probes feel productive because they always produce a number. The cap forces the question: "
 "which five of these actually change what the next real run does?"])

h2("3.1  The board — every phase and its status")
table(["Phase","Question it answers","Status"],
 [["1A","Is the staged curriculum necessary?",
   "<b>CLOSED</b> — yes. End-to-end failed ($32); hybrid failed ($4)"],
  ["1B","How much quality and speed are free at decode time?",
   "<b>CLOSED</b> — 4.78 at 7.0x shipped; commit order worth 0.22"],
  ["2","Which parts of the chain can be merged or removed?",
   "<b>ACTIVE</b> — SFT proven necessary twice; grounding-redundancy test now running (§2.8)"],
  ["3","What training upgrades apply to the winning recipe?",
   "PARTIAL — three items done; five queued behind Phase 2"],
  ["3S","Can single-stream latency be materially improved?",
   "<b>ACTIVE</b> — L1/L2 passed; L3 screened at 6.95, misses gate pending one "
   "dial sweep (§2.7)"],
  ["4","Ship the winner","PENDING — fires when 2 and 3S settle"],
  ["5","Hygiene: rotate credentials, pin, archive, tear down",
   "OWED — non-optional, runs when the queue quiets"]],
 [16*mm,64*mm,None])
box("concept","Why Phase 3 deliberately waits",[
 "The Phase-3 items — a batched trainer, a dense auxiliary loss, denser supervision, a wider "
 "adapter receptive field, large-scale adapter pretraining — all modify <i>how a recipe trains</i>.",
 "Wiring them into a recipe that Phase 2 might be about to change would mean rebuilding them, or "
 "worse, confounding Phase 2's answer with a simultaneous training change. Sequencing here is not "
 "caution; it is the only way either answer stays interpretable."])

h2("3.2  Experiments completed — the ledger")
table(["Experiment","Cost","Outcome"],
 [["Decode sweep, 50 arms + full-set confirmation","~$17","<b>Shipped:</b> 4.78 at 7.0x"],
  ["End-to-end, no CTC, 40 epochs","~$32","<b>Failed:</b> never transcribed. Curriculum necessary"],
  ["Hybrid: grounded init, joint training","~$4","<b>Failed at gate, epoch 5.</b> SFT not removable"],
  ["Grounding-vs-legibility three-way decode","~$0","<b>Mechanism found</b> (§2.6)"],
  ["SFT adapter alone, LoRA zeroed, full dev","~$0","<b>8.13</b> — quantifies each stage's worth"],
  ["Autoregressive head probe","~$1","<b>Alive</b> — unlocks dense auxiliary loss"],
  ["Contamination proxy","$0","<b>No verbatim memorisation</b> signature"],
  ["Speed ladder L1 (embedding cosine)","$0","<b>Pass</b> — 0.999799"],
  ["Speed ladder L2 (adapter transfer)","~$1","<b>Pass</b> — transcripts with zero LoRA"],
  ["Speed ladder L3 (block-32 LoRA retrain)","~$15","Screened: best <b>6.95</b> vs shipped 4.78 — <b>misses gate on WER</b> (§2.7)"],
  ["Grounding-redundancy test (SFT cold start)","~$16","<i>Running.</i> First 4 epochs: grounds itself 0.99 → 0.20 (§2.8)"]],
 [66*mm,18*mm,None])
mathbox("What the failures bought",[
 "end-to-end failure      $32   ->  'curriculum necessary' + the instrument lesson",
 "hybrid failure          $4    ->  'SFT not removable' + first gate firing",
 "                        ----",
 "                        $36   ->  the grounding/legibility distinction (Sec 2.6)",
 "",
 "the same failure, before and after the gate existed:   $32  ->  $4"],
 "Both experiments were negative. Both were worth running: they converted an inherited assumption "
 "into evidence, and the second one cost an eighth of the first because the first one paid for "
 "the instrument.")

h2("3.3  The execution queue — what runs next, in order")
body("One ordered list. Order changes only with a measured reason written beside it. Every item "
 "carries its price and its pass condition; nothing launches without explicit approval.")
table(["#","Item","Cost","Gate / pass condition"],
 [["1","<b>Grounding-redundancy verdict</b> (running on the A100)","~$16",
   "CTC dev-WER reaches the warm curve (0.139) by epoch 40 → two-stage chain"],
  ["2","<b>L3 dial sweep on candidate 8</b> — commit order and steps, plus the "
   "missing timing measurement","~$2–4",
   "Best swept arm must reach the gate, else L3 is closed as a negative result"],
  ["3","Stages 2+3 merge — joint adapter+LoRA <i>from</i> the SFT adapter","~$25",
   "Decode-WER gate at epoch 5 caps exposure at ~$4"],
  ["4","Speaker-blocked bootstrap in the interval tool","$0 (code)",
   "Current intervals assume independent clips; 40 speakers means they are likely too narrow"],
  ["5","Consensus-decoding probe (k-sample, uses decoder randomness)","~$3",
   "≥0.1 WER improvement or dropped"],
  ["6","Checkpoint-merging variants over existing checkpoints","~$1",
   "Extends the corrected soup; near-free on artifacts already on disk"],
  ["7","Batch of three design probes: gain rescale · late-layer LoRA zeroing · encoder-layer tap",
   "~$10","Each pre-gated; informs the next architecture decision"],
  ["8","Text-only adaptation pilot — inject rare words as pure text through the masking loss",
   "~$5","Improvement on multi-token words specifically"],
  ["9","<b>The next champion-defining run</b>: winning recipe + batched trainer + curriculum",
   "~$25–35","Decode-WER gated throughout"],
  ["10","Ship (Phase 4), then hygiene and credential rotation (Phase 5)","—","Non-optional"]],
 [8*mm,68*mm,16*mm,None])

h2("3.4  The experiments not yet run, taught properly")
body("Queue lines are terse by design. Each item below gets the reasoning that put it there.")
h3("Merging stages 2 and 3")
body("<b>Idea:</b> after SFT, train the adapter and LoRA <i>together</i> rather than freezing the "
 "adapter for the LoRA stage. <b>Why it might work where the others failed:</b> legibility already "
 "exists at that point, so the failure mode of §2.6 does not apply — the question is only whether "
 "letting the adapter keep moving during LoRA training helps or hurts. <b>Why it might not:</b> "
 "the adapter drifting while the decoder adapts to it is a moving-target problem, and freezing "
 "may be doing useful stabilisation work. Genuinely open, cheap to settle.")
h3("The dense autoregressive auxiliary loss")
body("<b>Idea:</b> the diffusion loss supervises only the hidden slots of one sampled block per "
 "clip — a handful of tokens per forward pass. The probe in §2.9 showed the decoder's "
 "next-token head still functions, so an ordinary language-modelling loss can be added over the "
 "whole transcript in the same forward pass. <b>Why it matters:</b> roughly fifteen times the "
 "supervision for approximately the same compute — the cheapest available multiplier on 30 hours "
 "of data. <b>Why it waits:</b> it changes the recipe, so it belongs to the next champion run.")
h3("All-block supervision")
body("<b>Idea:</b> supervise every block of the transcript per step instead of one sampled block "
 "— a published technique for this model family, roughly eleven times denser. <b>Composes</b> "
 "with the item above. <b>Gate:</b> unit-tested for correctness before any spend, because a "
 "subtly wrong loss produces plausible numbers.")
h3("A wider adapter receptive field")
body("<b>Idea:</b> the current adapter's convolution sees a very short window of audio. A stacked "
 "convolutional variant would see roughly 880 milliseconds — phone-to-syllable scale. <b>Motivated "
 "by the measured error signature:</b> words the tokeniser splits into several pieces are 7.5 % of "
 "words but carry 52 % of errors, at thirteen times the failure rate of single-piece words, and "
 "40 % of substitutions are within a small character edit of the truth. That reads as blurred "
 "acoustic detail rather than a language failure.")
h3("Large-scale adapter pretraining")
body("<b>Idea:</b> pretrain the adapter on 100 hours before the 30-hour chain, on published "
 "evidence that projectors transfer across data scales. <b>Why it waits:</b> it is roughly three "
 "times cheaper once the batched trainer lands, so the order is set by economics, not preference.")
h3("Curriculum for the next run")
body("<b>Idea:</b> three separate published ideas — a bell-shaped masking-rate schedule, a "
 "glancing curriculum that sets per-sample difficulty from the model's own errors, and iterative "
 "self-correction training — all point the same direction: train under harder masking conditions "
 "so that fast, high-mask decoding is in-distribution at serving time. <b>Decision recorded:</b> "
 "merge them into <i>one</i> curriculum specification rather than running three overlapping "
 "experiments. <b>Motivated by a measured negative:</b> inference-side tricks for fast decoding "
 "were tested at a smaller scale and failed; the conclusion was that fast-and-clean requires a "
 "high-mask retrain, not a decode-time fix.")

h2("3.5  What was deliberately refused — and why that is a result")
box("senior","Spend prevented is spend earned",[
 "A plan is judged as much by what it declines as by what it runs. Each refusal below was reached "
 "by a review that considered the idea seriously and produced a reason, not a shrug."])
table(["Refused","Reasoning"],
 [["A larger (4B) decoder",
   "The system is exposure-limited at 30 hours, not capacity-limited. More decoder capacity "
   "addresses a bottleneck that has not been demonstrated"],
  ["Swapping the audio encoder",
   "The current encoder is not the measured failure point; the error signature points at the "
   "adapter's temporal resolution"],
  ["Rebuilding as cross-attention",
   "Breaks the ~22.7M parameter budget and the project's thesis (a thin interface into an "
   "unmodified LM). The prefix is 81 % of the attention cache, but the engine caches it and 7x "
   "real time says it is not the bottleneck"],
  ["Changing the adapter/LoRA parameter split",
   "Premature before large-scale adapter pretraining tells us which side is starved"],
  ["Swapping to a different open diffusion base model",
   "Considered after reading its technical report; declined by project decision. Its sampler "
   "design remains a decode-side idea worth testing"],
  ["Out-of-distribution evaluation expansion",
   "Dropped by project decision; the existing out-of-domain number stays on the model card"],
  ["Statistical protocols that reserve test-set budget",
   "Rejected with receipts: they destroy resolution at this project's standard error. "
   "Conventional dev/test discipline was upheld by two independent methodology reviews"]],
 [46*mm,None])

h2("3.6  The selection protocol — how a winner is chosen")
body("This exists because choosing well is a measurable skill and choosing badly is invisible. "
 "The rules were locked after two independent reviews of the methodology itself.")
bullets([
 "<b>Rank by paired bootstrap, never by raw minimum.</b> The expected maximum of five near-tied "
 "candidates flatters the winner by roughly 0.07 — real-looking, entirely artefactual.",
 "<b>Never quote the winning candidate's development score as its performance.</b> It is a "
 "selection statistic, not a measurement.",
 "<b>Under a tie, prefer the average.</b> If a checkpoint average ties the best single candidate "
 "within the interval, the average ships — averaging dominates selecting under near-ties.",
 "<b>Disclose ties.</b> If two candidates tie, pick one and say so with the interval. Never decode "
 "both on test.",
 "<b>Respect the asymmetry</b> of §2.1: the champion is best-of-three; a challenger losing by "
 "less than about 0.1 is inconclusive, not defeated.",
 "<b>Plan for ruler wear.</b> Development-set wear after a lifetime of adaptive queries is "
 "estimated at 0.05–0.15 — the same order as the observed development-to-test gap. Future "
 "campaigns hold out a fresh slice as tiebreaker.",
])

h2("3.7  Standing rules")
table(["Rule","The loss that wrote it"],
 [["No compute spend without explicit approval","Ownership of the budget stays with the owner"],
  ["Full evaluation sets only — never a subset to save money",
   "Three documented subset-ranking reversals, one of which nearly shipped the wrong "
   "decode configuration"],
  ["test-clean once per shipped candidate","Every extra look converts the ruler into a search"],
  ["Long jobs launch from a stable host, detached, and are liveness-checked",
   "Two decodes killed by a laptop-side cancellation; four more by a missing detach flag (§2.9)"],
  ["Every result lands in the research log or it did not happen",
   "Results held only in a terminal scrollback have been lost to context and to crashes"],
  ["Verify before and after every change; the pre-commit gate blocks on failure",
   "Thirty-seven automated checks; every past error traced to an unverified assumption"],
  ["Credentials get rotated at the end (Phase 5)",
   "Keys were pasted into working sessions to move fast; that debt is tracked, not forgotten"]],
 [62*mm,None])
pb()

# ══════════════════════════════════════════════════════════ PART 4 LESSONS
banner("PART 4","The transferable lessons")
body("These are stated as general principles because they are the part of this work that "
 "transfers to a different model, a different task, and a different team.")
h3("1. Measure the shipped quantity during training, or you are flying blind")
body("Loss, likelihood and difference metrics are proxies. A run can improve all three while "
 "producing unusable output. The cheapest possible measurement of the real thing — two dozen "
 "clips, decoded and scored — is worth more than any number of proxies, and it costs cents.")
h3("2. Distinguish what a metric ranks from what a metric means")
body("Development cross-entropy was correctly distrusted for <i>ranking</i> and then wrongly "
 "ignored for its <i>level</i>. Its flat line at a perplexity of 250 was announcing the failure "
 "for forty epochs. When you distrust a metric, write down precisely which of its uses you "
 "distrust.")
h3("3. A difference metric cannot certify a property")
body("'Zeroing the input changes the output' proves the input is used. It does not prove the "
 "output is <i>correct</i>. Any instrument that measures change rather than accuracy has this "
 "hole, and the hole is invisible while the system happens to be working.")
h3("4. Gates pay for themselves on their first firing")
body("The same failure cost $32 without a gate and $4 with one. A gate's job is not to be clever "
 "— it is to be automatic, to fire early, and to save the evidence when it fires.")
h3("5. Buy the cheapest evidence first")
body("The $15 speed experiment was gated behind a free measurement and a one-dollar probe, each "
 "with a pre-registered pass condition. Two rungs of cheap evidence turned a speculative spend "
 "into a justified one — and would have prevented it entirely had either failed.")
h3("6. Negative results are the deliverable when the question was real")
body("Two failed experiments, $36, and what they produced was the distinction between grounding "
 "and legibility — which now predicts which future experiments are worth running. An assumption "
 "converted into evidence is a result, even when the evidence disappoints.")
h3("7. A ported objective is untrusted until it is proven equal")
body("Moving a training stage between platforms is a re-implementation, and a re-implemented "
 "loss fails silently: it trains a slightly different model and quietly invalidates every "
 "comparison against earlier runs. The only real defence is to re-derive each formula "
 "independently and assert numerical equality — and to make the test harness rich enough to "
 "expose the failure, which here meant a stand-in decoder that mixes positions so that a "
 "gradient which never reaches the audio would be caught.")
h3("8. Keep durable things on the durable disk, and archive before any teardown")
body("A pause preserved only the mounted volume, and the working directory was wiped. That was "
 "an inconvenience purely because the two-megabyte scientific record had already been committed "
 "to version control. Large artifacts are usually replaceable; the record of what was measured "
 "is not.")
h3("9. Make discipline structural, not remembered")
body("Every rule that depended on a person remembering it has been broken at least once here. "
 "The rules that hold are the ones wired into code: the pre-commit verification, the "
 "configuration-diff test that enforces single-variable experiments, the launcher that injects "
 "the flag it is impossible to remember every time.")
box("notebook","",[
 "The single most useful habit in this document: <b>write down what would refute you, before you "
 "run</b>. Every experiment here that produced a clean answer had its pre-registration in version "
 "control before launch. Every messy interpretation came from a metric whose meaning was decided "
 "after seeing its value."])

# ══════════════════════════════════════════════════════════ APPENDIX
pb()
banner("APPENDIX","Provenance — where each number comes from")
body("Every figure in this document traces to one of these sources. Numbers labelled <i>partial</i> "
 "were in flight at the time of writing and will move; they are marked wherever they appear.")
table(["Number(s)","Source"],
 [["4.60 / 5.23 test-clean; error analysis; 8.13-context figures",
   "PIPELINE.md results table and the stored per-clip decode files"],
  ["4.78 shipped; 4.62 full dev; 7.0x; sweep and confirmation tables",
   "RESEARCH_LOG.md entry 2026-08-04 (later); engine result files"],
  ["End-to-end epoch table; ablation arc; 112.0 / 111.0 screen",
   "RESEARCH_LOG.md entries 2026-08-05 and its verdict addendum; screen result files"],
  ["Hybrid probe arc 467.5 → 265.8; epoch lines; kill",
   "RESEARCH_LOG.md entry 2026-08-05 (night); training log on the compute host"],
  ["Three-way legibility decode; 8.13 with zero LoRA",
   "Diagnostic artifact on the compute host; full dev screen result file"],
  ["L3 training and screen figures",
   "Block-32 run result file; four completed screen result files, checksum-verified as distinct"],
  ["Autoregressive probe 128.6 / 151.5; L1 0.999799; L2 1.31",
   "Probe result files on the compute host"],
  ["Contamination quartiles 3.18 / 4.52 / 5.37 / 6.98",
   "Contamination proxy result file, n = 2,512"],
  ["Parameter counts; gain values; base-model revisions",
   "Checkpoint metadata, printed and verified during the pre-run reviews"],
  ["Phases, queue, costs, refusals, protocol",
   "The master-plan memory, single source of truth for planning state"]],
 [66*mm,None])
box("lesson","The provenance rule",[
 "A number without a source is not a result. Where this document says 'approximately', the figure "
 "is an estimate and is labelled as one; where it gives a set and a decoder, the figure was "
 "measured on that set with that decoder. Comparisons across different sets or decoders are "
 "flagged in place rather than quietly presented as like-for-like."])
sp(4)
body("<i>Document generated 2026-08-05. The block-32 screen completed during writing and its "
 "final numbers are included; its speed measurement and dial sweep remain outstanding. The "
 "grounding-redundancy test was still training. Every entry states what is known and what is not.</i>")

build("Diffusion-ASR — The Research Log & Master Plan, Taught")
