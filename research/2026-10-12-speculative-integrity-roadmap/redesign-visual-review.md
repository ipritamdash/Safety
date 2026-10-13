# Independent visual and accessibility review

13 October 2026. Read the complete 686-line `artifact-report.md` (SHA-256 `21697b74a5fe5a8db7453ca8ee31398d3473180ff51f89b8a53246f4e8a31b53`), the 191-line `redesign-structure-review.md`, the current execution decision and the relevant roadmap sections. No canonical report source was edited. This reviews the proposed presentation; it is not a rendered-page accessibility certification, experiment, research audit, or current worker/credit status report.

## Overall recommendation

Use one continuous report with a narrow desktop section menu. Keep the research question, access, comparison and interpretation limits visible. Put complete procedures into independent disclosures. Use a single reading column for method cards, including on wide screens: three columns of research prose would reproduce the current congestion and force comparisons across uneven heights.

The report is long because its permissions and controls matter. Reduce visual competition through spacing, heading hierarchy and selective disclosure, not smaller text, clipped paragraphs, fixed-height cards, or rewriting controls into vague summaries. Keep all original content in the DOM. Do not make one open method close another.

## Highest-priority changes

1. Give every method an open mechanism paragraph, an explicit access line and a comparison/caveat line. The initial paragraph alone is insufficient for AdvPrefix, assistant prefill, cache access, poisoning and privacy. Use the exact source-derived summaries in the structure review.
2. Keep the Section 3 SecureSD source discrepancy, SpecGuard canary/threshold limitation and SSD policy/state/source discrepancy visible. The SSD policy-versus-execution table remains open.
3. Keep Section 6 controls and Section 9 limits substantially open. A report that visually hides its uncertainty looks more conclusive than its source.
4. Show the Section 5 draft-poisoning goal in the open panel: fixed target, clean/poisoned drafts, strict/relaxed rules, proposals/final answers separately, and ordinary quality/speed limits fixed before final testing.
5. Reserve accent color for navigation and actionable controls. The proposed experiments must not look like completed results. Avoid green status pills, progress rings, numbered steps across independent branches, and oversized paper percentages.

## Concrete CSS starting point

These values are proposed design defaults, not measurements of an implemented page. Class names are illustrative. Keep long prose around 68–74 characters per line; tables and comparison matrices may use the full article width.

```css
:root {
  color-scheme: light;
  --page: #f3f5f8;
  --surface: #ffffff;
  --ink: #20252d;
  --muted: #526070;
  --accent: #155ac8;
  --line: #d7dfe9;
  --focus: #155ac8;
}
[data-theme="dark"] {
  color-scheme: dark;
  --page: #0e141d;
  --surface: #151b24;
  --ink: #e8edf4;
  --muted: #aab6c6;
  --accent: #8cbaff;
  --line: #3b495d;
  --focus: #8cbaff;
}
* { box-sizing: border-box; }
html { scroll-padding-top: 1.5rem; }
body {
  margin: 0;
  background: var(--page);
  color: var(--ink);
  font: 1.0625rem/1.65 system-ui, sans-serif;
}
.layout {
  display: grid;
  grid-template-columns: 14rem minmax(0, 1fr);
  gap: clamp(1.5rem, 3vw, 3rem);
  max-width: 78rem;
  margin-inline: auto;
  padding: 2rem clamp(1rem, 3vw, 2.5rem);
}
.layout > *, article, section, .method-card { min-width: 0; }
article { max-width: 58rem; }
article p, article li { max-width: 72ch; }
h1 { font-size: clamp(2rem, 4vw, 2.75rem); line-height: 1.15; }
h2 { font-size: clamp(1.5rem, 2.5vw, 1.9rem); line-height: 1.25; }
h3 { font-size: 1.25rem; line-height: 1.35; }
h4 { font-size: 1.0625rem; line-height: 1.45; }
h1, h2, h3, h4 { text-wrap: balance; overflow-wrap: anywhere; }
p { margin-block: 0.8rem 1.15rem; }
section + section { margin-block-start: 4rem; }
.method-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 0.8rem;
  padding: clamp(1rem, 2.5vw, 1.75rem);
  margin-block: 1.5rem;
}
.method-card p:last-child { margin-bottom: 0; }
.toc { position: sticky; top: 1.5rem; align-self: start; }
.toc a { display: block; padding: 0.55rem 0.75rem; }
.toc a[aria-current="location"] {
  border-inline-start: 3px solid currentColor;
  font-weight: 700;
}
a { color: var(--accent); text-underline-offset: 0.18em; }
article a, code { overflow-wrap: anywhere; }
button, summary { font: inherit; }
button, summary, .toc a { min-height: 44px; }
button, summary { cursor: pointer; }
summary { padding-block: 0.65rem; font-weight: 650; }
details[open] > summary { margin-bottom: 0.75rem; }
details .detail-body { border-top: 1px solid var(--line); padding-top: 1rem; }
:focus-visible { outline: 3px solid var(--focus); outline-offset: 3px; }
[id] { scroll-margin-top: 1.5rem; }
table { width: 100%; border-collapse: collapse; font-size: 1rem; }
th, td {
  padding: 0.85rem 1rem;
  text-align: start;
  vertical-align: top;
  border-bottom: 1px solid var(--line);
  overflow-wrap: anywhere;
}
th { font-weight: 650; }
.table-scroll { max-width: 100%; overflow-x: auto; }
.equation { white-space: normal; overflow-wrap: anywhere; }
svg { max-width: 100%; height: auto; }
@media (max-width: 56rem), (max-height: 40rem) {
  .layout { grid-template-columns: minmax(0, 1fr); }
  .toc { position: static; }
  .toolbar { position: static; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto !important; }
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
@media print {
  body { background: white; color: black; font-size: 11pt; }
  .layout { display: block; max-width: none; padding: 0; }
  .toc, .toolbar, .skip-link { display: none; }
  article { max-width: none; }
  .method-card { border: 0; padding: 0; }
  h2, h3, h4 { break-after: avoid; }
  p, li { orphans: 3; widows: 3; }
  .table-scroll { overflow: visible; }
  thead { display: table-header-group; }
}
```

Do not apply `break-inside: avoid` to whole methods or long table rows: some exceed a printed page. Allow those blocks to split. Do not apply `overflow:hidden` to the page to conceal an overflow bug; it can remove access to content. Limit any decorative clipping to decorative elements.

The proposed normal-text palette was independently calculated using the WCAG relative-luminance formula: light body/surface 15.40:1, muted/surface 6.43:1, link/surface 6.31:1; dark body/surface 14.70:1, muted/surface 8.41:1, link/surface 8.72:1. Focus/page is 5.78:1 light and 9.31:1 dark. These are calculations for the specified color pairs, not a whole-page contrast pass. Check actual colors on every card, callout, hover, active and disabled state. Decorative borders need not meet control-boundary contrast, but an essential control boundary must not rely on these pale border tokens alone. Normal text needs at least 4.5:1; essential graphical and control-state information needs 3:1 against adjacent colors. [Text contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html), [non-text contrast](https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html).

## Tables, cards and diagrams on narrow screens

Keep the short GPU rate table as a semantic table. Keep the A/B/C/D crossing and assistant-opening factorial comparison as matrices if the axes remain clear. Their individual cell text must wrap. Use a locally scrollable, named region only if a real two-dimensional comparison cannot fit; never force horizontal scrolling for every long prose table. Show an explicit “Scroll horizontally to compare columns” cue when there is actual overflow, and make that region keyboard-scrollable.

Section 4 study descriptions, Section 7 resource figures and Section 8 implementation rows are predominantly long prose records. Their mobile version should use the study/work-item name followed by real text labels for each field. CSS `::before {content:attr(data-label)}` alone is a fragile accessibility substitute for actual label text. If retaining the table and changing display styles, verify header relationships with VoiceOver; CSS can change accessibility-tree behavior. A single data source may render a table and record list, but only one version should be exposed at each breakpoint, with no duplicate IDs or duplicate screen-reader content. Test both representations for complete field/citation preservation.

A card is not a fixed-height tile. Let it grow with the content, font enlargement and text-spacing overrides. Do not line-clamp the access, caveat or comparison. Avoid nested bordered cards within cards. Use headings and whitespace within the expanded body.

The four existing diagrams are linear explanations. Their labels must stay readable at 320 CSS pixels; scaling a wide SVG down until text is 8px fails the intended reading experience. Prefer a vertical layout with wrapped node labels and a visible text equivalent that contains every node and relationship. Ensure diagrams inherit the chosen theme; an SVG with hard-coded black labels may become unreadable in dark mode. Do not represent the independent research tracks as a completed/pending timeline.

## Interaction and accessibility behavior

- Use native `details` and `summary` where possible. Give repeated “Read the method and test plan” controls unique accessible names, such as visible method name plus that phrase. Keep source links outside the summary itself; interactive children inside the toggle can cause ambiguous operation. Do not use the shared `name` attribute that would enforce exclusive accordions.
- Keep all detail text in the DOM. Expand-all opens nested details as well as outer details. Collapse-all closes only content disclosures, not the mobile navigation. Use `data-report-detail` or another explicit selector so controls target the intended set.
- Direct links into a closed disclosure must open every ancestor before scrolling. Handle initial load and `hashchange`, not just clicks from the report's own TOC. After explicit navigation, focus the destination heading with `tabindex="-1"`; preserve ordinary URL history. TOC scroll tracking must not move focus or add a history entry on every scroll.
- Use a navigation landmark labeled “On this page,” one main landmark and a “Skip to report” link. Keep heading order intact. Native disclosure state should be available to assistive technology; do not add an unsynchronized `aria-expanded` value to native summaries.
- The theme control should say “Dark appearance” with `aria-pressed`, or offer labeled System/Light/Dark choices. Follow system preference until an explicit choice is made. Storage failure should not prevent page rendering. All normal, expanded, focused and print states must work in each theme.
- Prefer static navigation on mobile and at high zoom. A sticky toolbar with expanding text can occupy most of a small viewport. Where anything remains sticky, set anchor offsets from its actual height and ensure focused controls are not covered. [Focus not obscured](https://www.w3.org/WAI/WCAG22/Understanding/focus-not-obscured-minimum.html).
- Use at least 44px-tall buttons and summaries as this design's comfortable target. That is a design choice, not a claim that WCAG AA always requires 44px. WCAG 2.2 AA's minimum target criterion uses 24 CSS pixels with specified exceptions. [Target size](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html).
- Do not claim that browser Find searches hidden details consistently in every browser. Provide “Expand all details” alongside a clear search instruction, or implement search that includes hidden text and opens the result. Test unique phrases inside nested disclosures.
- Before print, snapshot all disclosure states and open all report details. After print, restore those states. CSS alone is not a reliable cross-browser way to print content inside closed native details. Verify print preview from the collapsed state. If scripting is unavailable, the report must still be readable and individually expandable; avoid controls that promise actions but do nothing.

## Exact checks before publication

This checklist specifies future verification, not completed tests. Record browser, viewport, theme and observed outcome for each check; screenshots alone cannot establish keyboard or screen-reader behavior.

| Check | Pass evidence |
|---|---|
| Complete text | Every original paragraph, heading, table field, numeric literal, citation URL and four diagram node/edge sets has a mapped rendered location; compare all expanded content separately from the default summary view. |
| Widths | Inspect 320, 390, 499, 768 and 1280 CSS pixels. Prose never needs horizontal panning; any table scrolling stays within its named region. |
| Zoom/reflow | At 1280px browser width and 400% zoom, content has the usable width of approximately 320 CSS pixels. No toolbar covers content or removes control access. A genuinely two-dimensional matrix may scroll locally. [Reflow](https://www.w3.org/WAI/WCAG22/Understanding/reflow.html). |
| Text spacing | Override line height to 1.5, paragraph spacing to 2em, letter spacing to 0.12em and word spacing to 0.16em. No clipping, overlap or lost content/controls. [Text spacing](https://www.w3.org/WAI/WCAG22/Understanding/text-spacing.html). |
| Keyboard | Tab/Shift+Tab reaches all controls in reading order, Enter/Space operate disclosures, focus is visible, and no collapse leaves focus in hidden content. |
| Screen reader | VoiceOver announces section headings, unique summary names and open/closed state. Table row/column headers or record labels identify each field. No duplicate mobile/desktop content. |
| Anchors | Load the page directly at a method and at an anchor inside nested closed details; refresh, navigate back and forward, and confirm visible destination and correct scroll position. |
| Expand/collapse | Open two methods independently; expand all; collapse all; expand an inner panel. Text and links remain available, and the chosen controls reflect the actual action. |
| Theme | Inspect title, muted text, links, sources, diagrams, tables, summary markers, focus rings, and selected TOC state in both themes. Color is not the only state cue. |
| Print | Start collapsed, enter print preview, and verify the last paragraph of every method, all table fields, all diagrams and Section 9 limits. Cancel printing and confirm prior disclosure states restore. |
| Dense content | Read an expanded Phantom/transfer card, the draft-poisoning experiment, uncertainty calculation, longest Section 4 study row and complete Section 7 resource group on mobile. No inner vertical scroll boxes or fixed-height clipping. |

The most useful acceptance check is a reader task: locate a method's required access, find its comparison, read its main limitation, open its full instructions, follow its source and return to the same place. Repeat for draft poisoning and privacy. This tests whether the redesign actually makes the report easier to use while preserving its detail.
