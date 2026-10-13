# Reader redesign, 13 October 2026

The owner authorized reorganizing and recolouring the entire existing artifact without deleting important material. Four fresh-context reviews covered language, structure, visual/accessibility design, and final preservation. This was an editorial and presentation task, not a new literature search or empirical validation.

Codex authored both artifact-report.md and artifact-readable.html. build_readable_artifact.py renders the Markdown and adds the reviewed navigation, method-access notes, experiment summaries, disclosures and styles. Claude is instructed only to publish that HTML verbatim to the existing artifact.

## Design decisions

- Continuous report with nine anchored sections; desktop navigation and a mobile section menu.
- Light reading surface by default; optional dark theme. Blue distinguishes methods, teal proposed experiments, amber verification discussions. Labels also convey those distinctions.
- One method per card. Attacker access, an important interpretation point and the opening explanation remain visible. Full method text and controls are in keyboard-operable details.
- Five experiment cards show the change, comparison and measurement. Complete step tables remain available in details.
- Other-study tables and paper-resource tables can be expanded individually. Section 3 verification qualifications, Section 6 protocol and Section 9 limitations remain open.
- A Show all details checkbox; source text remains in the document even when its detail panel is closed. All 22 tables and four diagrams retained.
- At phone width, table rows become labeled records; real DOM labels accompany semantic table headings. Body type remains 17px.
- Print CSS displays all detail bodies. Implementation inspected; native print-dialog behavior not tested.

## Wording corrections

Clarified single-attempt versus repeated-request controls; specified that a transfer protocol must name the exact reused text; separated prohibited response content from log-confirmed executed actions; shortened repeated table headings; removed a redundant sentence and an unsupported claim that a simple comparison identifies the responsible component.

Made the already-required matched-training control explicit in the draft-poisoning proposal: retain the original draft, train a clean-data copy, and train a poisoned-data copy with matched retained tokens and updates. This is a clarification of a proposed protocol, not a newly executed experiment or a claim of observed poisoning.

All original source URLs and numeric strings remain. No scoring records, GPU jobs, production code, historical results or sharing permissions were changed.

## Verification

See redesign-publication-verification.json and redesign-expected.json. Source IDs support complete normalized text matching, separately from added UI labels. Fresh final reviewer independently matched all 584 source blocks and 96 links before publication. Live-publication verification remains a separate step.

## Script-free publication revision

Claude automatic approval review rejected the initial publication because inline JavaScript and external Mermaid were classified as a code-execution surface. Root removed that surface: the final HTML has no scripts, event handlers or external resources. Native checkbox controls and CSS implement panels, Show all details and the theme. Four linear diagrams are HTML steps and arrows with the same original labels and edges. The new file is submitted for normal review, not a bypass of the denied version. Controls, all 24 visible detail bodies, diagrams and absence of horizontal overflow were tested at 320px before submission.
