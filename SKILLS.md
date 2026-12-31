# SKILLS.md — Authoring & Verification Contracts

## Skill 1: Zero-Dependency Standalone Lab Authoring
- Use pure HTML5 `<canvas>` with `window.devicePixelRatio` scaling and `resize` listeners.
- Use `font-variant-numeric: tabular-nums` for all live numerical readouts to eliminate horizontal jitter during slider drags.
- Support both Dark (`[data-theme="dark"]`) and Light (`[data-theme="light"]`) `grandchallenge.ai` design tokens, persisted in URL hash and `localStorage`.
- Guard `history.replaceState` and `navigator.clipboard.writeText` with `try/catch` fallbacks so `file:///` execution on Windows never throws.
- Never leak raw LaTeX `$...$` markers into standalone HTML prose where no MathJax/KaTeX runtime is bundled.

## Skill 2: Dual-Track MyST Manuscript Authoring
- Every chapter lives in `manuscript/` as standard MyST Markdown with LaTeX math (`$...$` and `$$...$$`).
- Main narrative column: practitioner mechanics, failure diagnostics, and embedded interactive labs (`iframe` for web target, crisp static summary table for PDF target).
- Proof drawers: collapsible MyST `dropdown` admonitions containing rigorous derivations and explicit assumption audits.

## Skill 3: Empirical Parity Testing (`tests/` & `opt_autopsy/`)
- Every analytical formula implemented in JavaScript MUST have a mirrored Python reference assertion in `tests/` verifying floating-point agreement and monotonicity/invariance laws.
