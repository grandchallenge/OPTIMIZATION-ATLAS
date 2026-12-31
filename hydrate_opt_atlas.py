#!/usr/bin/env python3
"""
hydrate_opt_atlas.py — Windows-native, zero-dependency workspace hydrator
for Grand Challenge Labs (GCL) Estate Artifact: GCL-OPT-2026 ("The Post-Rate Optimization Atlas").

Usage (Windows PowerShell):
    python hydrate_opt_atlas.py
    python hydrate_opt_atlas.py --target D:\Downloads\gcl-opt-atlas --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# =============================================================================
# 1. ESTATE GOVERNANCE & SPECIFICATION ARTIFACTS
# =============================================================================

GEMINI_MD = r"""# GEMINI.md — Grand Challenge Labs (GCL) Estate Governance
**Artifact ID:** `GCL-OPT-2026` (`SPEC-GCL-OPT-2026-01`)
**Title:** *The Post-Rate Optimization Atlas* (Executable Open-Source Monograph)
**Engineering Philosophy:** Elegant pragmatism infused with creative innovation; core clarity; zero hand-waving.

## 1. Non-Negotiable Epistemic & Engineering Laws
1. **Exact-Mechanics Kernels Only:** Every browser visualization MUST execute a closed-form recursion or deterministic numerical integrator live in client-side JavaScript. Hand-drawn illustrative Bezier curves, mocked noise, and static fake trajectories are strictly forbidden.
2. **Zero-Runtime-Dependency Portability:** Standalone labs in `widgets/standalone/` MUST load cleanly over `file:///` on Windows and over `https://` on GitHub Pages with **zero external CDN dependencies** (no unpkg, jsdelivr, Google Fonts, or external scripts).
3. **Deep-Linkable State Serialization:** Every interactive parameter (sliders, toggles, theme, start coordinates) MUST bidirectionally serialize to `window.location.hash` with safe `file:///` fallbacks.
4. **Epistemic Honesty on Assumptions:** Every theoretical statement in `manuscript/` MUST explicitly separate (a) assumptions that hold empirically in deep networks from (b) mathematical scaffolding, and pair every assumption with a falsification switch.
5. **Windows-Native Execution:** All Python tooling, hydrators, and verification tests MUST run cleanly in native Windows PowerShell (`utf-8`, LF line endings, `pathlib.Path`) without requiring WSL.

## 2. AntiGravity Autonomous Agent Workflow
- Read `SPECIFICATIONS.md` and `SKILLS.md` before modifying any file.
- Verify every kernel change against `tests/test_hydration_invariants.py` (and Gate 2 JAX golden tests in `opt_autopsy/`) before marking a milestone complete.
- Never alter the `grandchallenge.ai` CSS custom property tokens without verifying WCAG AA contrast in both Light and Dark themes.
"""

SPECIFICATIONS_MD = r"""# SPECIFICATIONS.md — SPEC-GCL-OPT-2026-01
**Project:** `gcl-opt-atlas` — *The Post-Rate Optimization Atlas*
**Pedagogical Anchor:** Mark Schmidt (ICML 2026), *"Is numerical optimization theory irrelevant to machine learning practice in 2026?"*

## 1. Unifying 2D Phase-Plane Coordinate System
All chapters and interactive labs map modern deep learning heuristics onto two orthogonal axes:
1. **Signal-to-Noise Axis:** Gradient-Dominated (curvature limited, deterministic rules apply) vs. Noise-Dominated (mini-batch variance limited, schedule decay / averaging required).
2. **Geometry & Basis Axis:** Global $L$-smoothness $\to$ Local $(L_0, L_1)$ smoothness $\to$ Diagonal Preconditioning (Adam/SignGD) $\to$ Spectral Orthogonalization (Muon) vs. Inverse-Hessian (Newton).

## 2. Verified Mathematical Kernels (Gate 1 — Shipped)

### 2.1 Lab 03: Rotated Geometry & Preconditioning (`lab_03_rotated_geometry.html`)
- **Objective:** $f(w) = \frac{1}{2} w^\top H(\theta) w$, where $H(\theta) = R(\theta)^\top \mathrm{diag}(\lambda_{\max}, \lambda_{\min}) R(\theta)$, $\lambda_{\max} = 10.0$, $\lambda_{\min} = 0.5$ ($\kappa = 20$).
- **Exact $O(2)$-Equivariant Anchoring:** Initial point $w_0(\theta) = R(\theta)^\top u_0$ ($u_0 = (-2.2, 1.8)$ default) and seeded standard normal noise $\xi_k(\theta) = R(\theta)^\top \zeta_k$ (deterministic Mulberry32 + Box-Muller). Ensures $f(w_0)$ is strictly constant across $\theta \in [0^\circ, 45^\circ]$, cleanly isolating basis-alignment failure in diagonal preconditioners.
- **Noisy Gradient:** $\tilde{g}_k = H(\theta) w_k + \sigma \xi_k(\theta)$.
- **Methods ($K = 40$ steps):**
  1. **GD / SGD:** $w_{k+1} = w_k - (\alpha_L / \lambda_{\max}) \tilde{g}_k$.
  2. **Axis-Aligned Adam:** $\beta_1 = 0.7, \beta_2 = 0.9, \epsilon = 10^{-6}$, bias-corrected update scaled by $0.18\,\alpha_L$. Includes live Rotation Penalty comparison against $\theta = 0^\circ$.
  3. **Spectral / Muon-Style Normalized Momentum:** $m_k = 0.7 m_{k-1} + 0.3 \tilde{g}_k$, $w_{k+1} = w_k - (0.22\,\alpha_L) \frac{m_k}{\|m_k\|_2 + 10^{-6}}$ (strictly $O(2)$-equivariant).
  4. **Stochastic Newton:** $w_{k+1} = w_k - 0.5 \min(\alpha_L, 1.8)\, H(\theta)^{-1} \tilde{g}_k$.
- **URL Hash Schema:** `#alphaL=1.00&theta=0&sigma=0.00&u0x=-2.20&u0y=1.80&vis=1111&theme=dark`

### 2.2 Lab 02: Critical Batch Size & WSD Phase Transitions (`lab_02_phase_wsd.html`)
- **Exact Two-Mode Variance Recursion:** $\lambda_1 = 1.0, \lambda_2 = 0.05$ ($\kappa = 20$), $v_{1,0} = 4.0, v_{2,0} = 36.0$ ($F_0 = 2.9$).
  $$v_{j,k+1} = (1 - \alpha_k \lambda_j)^2 v_{j,k} + \alpha_k^2 \frac{\sigma^2}{B}, \qquad F_k = \frac{1}{2}\sum_{j=1}^2 \lambda_j v_{j,k}$$
- **Analytical Constant-LR Noise Floor ($\alpha\lambda_1 < 2$):**
  $$F_\infty = \frac{\alpha \sigma^2}{2B}\left(\frac{1}{2 - \alpha\lambda_1} + \frac{1}{2 - \alpha\lambda_2}\right)$$
- **Schedules ($K = 200$):** Constant, Cosine Annealing ($0.02\alpha$ floor), WSD (5% linear warmup $\to$ stable plateau $\to$ $1-\sqrt{\cdot}$ cooldown over final $f_{\text{cool}}$), and Full-Batch Reference ($B=\infty, \sigma=0$).
- **Exact $B_{\text{crit}}$ Frontier:** For $B \in \{2^0, \dots, 2^{10}\}$, integrates the exact single-step variance-optimal step size:
  $$\alpha_k^*(B) = \min\!\left(\alpha,\; \frac{\sum_j \lambda_j^2 v_{j,k}}{\sum_j \lambda_j^3 v_{j,k} + (\sigma^2 / B)\sum_j \lambda_j}\right)$$
  until $F_k \le F_{\text{target}} = 0.03$ (max 4000 steps), yielding exact $T(B)$, normalized compute $E(B)/E_{\min}$, and interpolated knee $B_{\text{crit}}$ where $E(B_{\text{crit}}) = 2 E_{\min}$.
- **URL Hash Schema:** `#B=16&alpha=1.20&sigma=1.00&cool=20&vis=1111&theme=dark`

## 3. Six-Lab Release Roadmap
| Gate | Labs & Deliverables | Status |
| :--- | :--- | :--- |
| **Gate 1 (`v0.1`)** | Hydrator, Governance Bundle, MyST Config, `lab_02_phase_wsd`, `lab_03_rotated_geometry`, Portal | **SHIPPED** |
| **Gate 2 (`v0.2`)** | `opt_autopsy/` JAX/Flax NNX HVP Lanczos & $B_{\text{crit}}$ telemetry + `lab_01_cliff`, `lab_04_arch` | Planned |
| **Gate 3 (`v1.0`)** | `lab_05_stream`, `lab_06_autopsy`, full 7-chapter MyST Web Book + arXiv PDF export | Planned |
"""

SKILLS_MD = r"""# SKILLS.md — Authoring & Verification Contracts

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
"""

MYST_YML = r"""version: 1
project:
  id: gcl-opt-atlas-2026
  title: "The Post-Rate Optimization Atlas"
  subtitle: "Mechanistic Laws, Phase Transitions, and Geometry in Modern Deep Learning"
  description: >-
    An interactive open-source monograph bridging numerical optimization theory
    and deep learning practice, inspired by Mark Schmidt's ICML 2026 tutorial.
  keywords:
    - numerical optimization
    - deep learning
    - AdamW
    - Muon
    - critical batch size
    - WSD schedule
  authors:
    - name: Grand Challenge Labs
      affiliation: Grand Challenge Technologies Ltd.
  license: CC-BY-4.0
  toc:
    - file: manuscript/00_two_cultures.md
  exports:
    - format: pdf
      template: plain_latex_book
      output: exports/gcl_opt_atlas.pdf
site:
  template: book-theme
  options:
    logo_text: "GCL-OPT-2026"
    folders: true
"""

PYPROJECT_TOML = r"""[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "gcl-opt-atlas"
version = "0.1.0"
description = "The Post-Rate Optimization Atlas — Executable Monograph & Interactive Lab Estate (GCL-OPT-2026)"
readme = "README.md"
requires-python = ">=3.10"
license = { text = "MIT" }
dependencies = []

[project.optional-dependencies]
dev = [
  "pytest>=8.0",
]
autopsy = [
  "jax>=0.4.30",
  "flax>=0.10.0",
  "optax>=0.2.3",
  "numpy>=1.26.0",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
"""

README_MD = r"""# GCL-OPT-2026: The Post-Rate Optimization Atlas

An interactive, open-source executable monograph from **Grand Challenge Labs (GCL)** bridging numerical optimization theory and modern deep learning practice—anchored on the mechanistic themes of Mark Schmidt's ICML 2026 tutorial (*"Is numerical optimization theory irrelevant to machine learning practice in 2026?"*).

## Immediate Zero-Install Preview (Windows Native)
No build step or server is required to run the interactive labs:
1. Open `widgets\standalone\index.html` directly in Edge, Chrome, or Firefox.
2. Or launch directly into either instrument:
   - `widgets\standalone\lab_03_rotated_geometry.html` — **$2/L$ Cliff, Hessian Rotation Trap & Stochastic Newton Explosion**
   - `widgets\standalone\lab_02_phase_wsd.html` — **Exact Two-Mode SGD Regimes, WSD Cooldown & Critical Batch Size ($B_{\text{crit}}$) Frontier**

Every slider state, theme preference, and starting point serializes live into the URL hash for one-click deep linking.

## Run Verification Invariants
```powershell
python -m unittest discover -s tests -v
```

## Build MyST Web Book & PDF (Optional)
```powershell
npm install -g mystmd
myst start
```
"""

MANUSCRIPT_CH00 = r"""# Chapter 0: The Two Cultures & The Phase Plane

Modern optimization sits across the schism Dimitri Bertsekas diagnosed a decade ago: a **theoretical culture** prizing worst-case global convergence rates, and a **practical culture** shipping "proof-is-missing" primitives—Adam, Cosine Annealing, AdamW, Warmup-Stable-Decay (WSD), and Muon—that reshape frontier training.

Rather than organizing this monograph by convexity classes, every chapter pins deep learning heuristics onto two physical coordinates:

1. **Signal-to-Noise Regime:** *Gradient-Dominated* (curvature-bound) vs. *Noise-Dominated* (variance-bound).
2. **Preconditioning Geometry:** *Scalar* ($1/L$) $\to$ *Diagonal* (Adam/SignGD) $\to$ *Spectral Orthogonal* (Muon) vs. *Inverse Curvature* (Newton).

## Interactive Instruments (Gate 1)

- **Lab 02 — Critical Batch Size & WSD Phase Transitions:** Open `../widgets/standalone/lab_02_phase_wsd.html` to inspect exact closed-form two-mode variance dynamics and the $B_{\text{crit}}$ compute frontier.
- **Lab 03 — Rotated Geometry & Preconditioning:** Open `../widgets/standalone/lab_03_rotated_geometry.html` to trigger the $2/L$ stability cliff, rotate the Hessian away from the coordinate axes to break diagonal Adam, and inject mini-batch noise to expose inverse-Hessian amplification.

```{admonition} Epistemic Audit (Dual-Track Contract)
:class: dropdown
Every widget in this atlas runs exact discrete recursions live in the browser. Where toy quadratics diverge from deep neural landscapes (e.g., non-stationary $(L_0, L_1)$ curvature, feature learning, progressive sharpening), subsequent chapters explicitly mark the breakdown boundary and overlay real JAX `opt_autopsy` traces.
```
"""


# =============================================================================
# 2. SHARED GRANDCHALLENGE.AI DESIGN TOKENS (INLINED FOR ZERO-DEPENDENCY HTML)
# =============================================================================

SHARED_CSS = r"""
:root,
[data-theme="dark"] {
  --bg: #0b0f17;
  --bg-elev: #111827;
  --bg-panel: #151e2e;
  --bg-control: #0e1420;
  --border: #233046;
  --border-strong: #334666;
  --ink: #e8eef8;
  --ink-muted: #93a4be;
  --ink-dim: #667896;
  --accent: #38bdf8;
  --accent-soft: rgba(56, 189, 248, 0.14);
  --accent-border: rgba(56, 189, 248, 0.45);
  --c-gd: #38bdf8;
  --c-adam: #fbbf24;
  --c-muon: #34d399;
  --c-newton: #f87171;
  --c-ref: #94a3b8;
  --grid: rgba(148, 163, 184, 0.12);
  --contour: rgba(148, 163, 184, 0.22);
  --axis: rgba(148, 163, 184, 0.35);
  --cooldown-fill: rgba(52, 211, 153, 0.09);
  --warn-bg: rgba(248, 113, 113, 0.14);
  --warn-ink: #fca5a5;
  --ok-bg: rgba(52, 211, 153, 0.14);
  --ok-ink: #6ee7b7;
  --mid-bg: rgba(251, 191, 36, 0.14);
  --mid-ink: #fcd34d;
  --shadow: 0 10px 30px rgba(0, 0, 0, 0.38);
}

[data-theme="light"] {
  --bg: #f6f8fb;
  --bg-elev: #ffffff;
  --bg-panel: #ffffff;
  --bg-control: #f1f5f9;
  --border: #d8e1ee;
  --border-strong: #b6c4d9;
  --ink: #0f172a;
  --ink-muted: #475569;
  --ink-dim: #64748b;
  --accent: #0284c7;
  --accent-soft: rgba(2, 132, 199, 0.10);
  --accent-border: rgba(2, 132, 199, 0.42);
  --c-gd: #0284c7;
  --c-adam: #d97706;
  --c-muon: #059669;
  --c-newton: #dc2626;
  --c-ref: #64748b;
  --grid: rgba(15, 23, 42, 0.08);
  --contour: rgba(15, 23, 42, 0.16);
  --axis: rgba(15, 23, 42, 0.28);
  --cooldown-fill: rgba(5, 150, 105, 0.08);
  --warn-bg: rgba(220, 38, 38, 0.10);
  --warn-ink: #b91c1c;
  --ok-bg: rgba(5, 150, 105, 0.10);
  --ok-ink: #047857;
  --mid-bg: rgba(217, 119, 6, 0.10);
  --mid-ink: #b45309;
  --shadow: 0 6px 22px rgba(15, 23, 42, 0.07);
}

*, *::before, *::after { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}
.mono {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  font-variant-numeric: tabular-nums;
}
.shell {
  max-width: 1360px;
  margin: 0 auto;
  padding: 20px 22px 36px;
}
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding-bottom: 14px;
  margin-bottom: 16px;
  border-bottom: 1px solid var(--border);
}
.brand {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.brand-kicker {
  font-size: 11px;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent);
  font-weight: 700;
}
.brand-title {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.015em;
}
.brand-sub {
  font-size: 13px;
  color: var(--ink-muted);
}
.top-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}
.btn {
  appearance: none;
  border: 1px solid var(--border-strong);
  background: var(--bg-elev);
  color: var(--ink);
  padding: 6px 12px;
  border-radius: 7px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.14s, border-color 0.14s, transform 0.08s;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.btn:hover {
  border-color: var(--accent);
  background: var(--accent-soft);
}
.btn:active { transform: translateY(1px); }
.btn.active {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent);
}
.controls-card {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
  margin-bottom: 14px;
  box-shadow: var(--shadow);
}
.presets-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px;
  margin-bottom: 12px;
  padding-bottom: 11px;
  border-bottom: 1px solid var(--border);
}
.presets-label {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-dim);
  margin-right: 4px;
}
.sliders-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px 20px;
}
.control-item {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.control-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 12.5px;
  font-weight: 600;
}
.control-val {
  color: var(--accent);
  font-weight: 700;
}
input[type="range"] {
  width: 100%;
  accent-color: var(--accent);
  cursor: pointer;
  margin: 0;
}
.control-hint {
  font-size: 11.5px;
  color: var(--ink-dim);
}
.status-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 14px;
}
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 10px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-panel);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  user-select: none;
  transition: opacity 0.15s, border-color 0.15s;
}
.legend-item.off { opacity: 0.38; }
.swatch {
  width: 10px;
  height: 10px;
  border-radius: 999px;
  display: inline-block;
}
.badges {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.badge {
  font-size: 12px;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 6px;
  border: 1px solid transparent;
}
.badge-ok { background: var(--ok-bg); color: var(--ok-ink); }
.badge-mid { background: var(--mid-bg); color: var(--mid-ink); }
.badge-warn { background: var(--warn-bg); color: var(--warn-ink); }
.panels {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
}
@media (max-width: 960px) {
  .panels { grid-template-columns: 1fr; }
}
.panel {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px 10px;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
}
.panel-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
  margin-bottom: 8px;
}
.panel-title {
  font-size: 13.5px;
  font-weight: 700;
  margin: 0;
}
.panel-sub {
  font-size: 11.5px;
  color: var(--ink-dim);
}
.canvas-wrap {
  position: relative;
  width: 100%;
  height: 410px;
}
canvas {
  width: 100%;
  height: 100%;
  display: block;
  border-radius: 8px;
  background: var(--bg-control);
}
.readout-strip {
  margin-top: 12px;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 10px;
}
.metric-box {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
}
.metric-label {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-dim);
  font-weight: 700;
}
.metric-value {
  font-size: 16px;
  font-weight: 700;
  margin-top: 2px;
}
.metric-note {
  font-size: 11.5px;
  color: var(--ink-muted);
  margin-top: 2px;
}
.footer-note {
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid var(--border);
  font-size: 12px;
  color: var(--ink-muted);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}
"""


# =============================================================================
# 3. STANDALONE LAB 03: ROTATED GEOMETRY & PRECONDITIONING
# =============================================================================

LAB_03_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GCL-OPT-2026 | Lab 03: Rotated Geometry &amp; Preconditioning</title>
<style>
__SHARED_CSS__
#contourCanvas { cursor: crosshair; }
#lossCanvas { cursor: ew-resize; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <span class="brand-kicker">Grand Challenge Labs &middot; GCL-OPT-2026 &middot; Lab 03</span>
      <h1 class="brand-title">Rotated Geometry, the 2/L Cliff &amp; Stochastic Preconditioning</h1>
      <span class="brand-sub">Exact O(2)-equivariant eigenbasis testbed: f(w) = &frac12; w&#7488; R(&theta;)&#7488; diag(10, 0.5) R(&theta;) w (&kappa; = 20)</span>
    </div>
    <div class="top-actions">
      <a class="btn" href="index.html">&larr; Atlas Portal</a>
      <a class="btn" href="lab_02_phase_wsd.html">Lab 02: WSD &amp; B_crit &rarr;</a>
      <button class="btn" id="playBtn" type="button">&#9654; Play 40 Steps</button>
      <button class="btn" id="copyBtn" type="button">Copy Deep Link</button>
      <button class="btn" id="themeBtn" type="button">Light Mode</button>
    </div>
  </header>

  <section class="controls-card">
    <div class="presets-row">
      <span class="presets-label">Regime Presets</span>
      <button class="btn preset-btn" data-preset="safe" type="button">1/L Safe</button>
      <button class="btn preset-btn" data-preset="oscillate" type="button">1.9/L Oscillate</button>
      <button class="btn preset-btn" data-preset="diverge" type="button">2.1/L Diverge</button>
      <button class="btn preset-btn" data-preset="rot45" type="button">Rotated 45&deg; Trap</button>
      <button class="btn preset-btn" data-preset="noisy" type="button">Noise-Dominated</button>
    </div>
    <div class="sliders-grid">
      <div class="control-item">
        <div class="control-head">
          <label for="alphaL">Step Size Ratio (&alpha; &middot; L)</label>
          <span class="control-val mono" id="alphaLVal">1.00</span>
        </div>
        <input id="alphaL" type="range" min="0.20" max="2.30" step="0.05" value="1.00" />
        <span class="control-hint">Stability threshold at &alpha;L = 2.00 (L = &lambda;_max = 10)</span>
      </div>
      <div class="control-item">
        <div class="control-head">
          <label for="theta">Hessian Rotation (&theta;)</label>
          <span class="control-val mono" id="thetaVal">0&deg;</span>
        </div>
        <input id="theta" type="range" min="0" max="45" step="1" value="0" />
        <span class="control-hint">Co-rotates w&#8320; &amp; noise so only coordinate-wise Adam breaks invariance</span>
      </div>
      <div class="control-item">
        <div class="control-head">
          <label for="sigma">Mini-Batch Noise (&sigma;)</label>
          <span class="control-val mono" id="sigmaVal">0.00</span>
        </div>
        <input id="sigma" type="range" min="0.00" max="1.20" step="0.05" value="0.00" />
        <span class="control-hint">Raises stochastic noise floor &amp; triggers inverse-Hessian blowup</span>
      </div>
    </div>
  </section>

  <div class="status-bar">
    <div class="legend" id="legend">
      <span class="legend-item" data-key="gd"><span class="swatch" style="background:var(--c-gd)"></span>GD / SGD</span>
      <span class="legend-item" data-key="adam"><span class="swatch" style="background:var(--c-adam)"></span>Axis-Aligned Adam</span>
      <span class="legend-item" data-key="muon"><span class="swatch" style="background:var(--c-muon)"></span>Spectral / Muon-Style</span>
      <span class="legend-item" data-key="newton"><span class="swatch" style="background:var(--c-newton)"></span>Stochastic Newton (H&#8315;&sup1;)</span>
    </div>
    <div class="badges">
      <span class="badge badge-ok mono" id="stabilityBadge">STABLE: &alpha;L = 1.00 &lt; 2</span>
      <span class="badge badge-ok mono" id="regimeBadge">DETERMINISTIC (&sigma; = 0)</span>
    </div>
  </div>

  <section class="panels">
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">2D Rotated Anisotropic Landscape (w&#8321;, w&#8322;)</h2>
        <span class="panel-sub">Click anywhere to reposition start point w&#8320;</span>
      </div>
      <div class="canvas-wrap"><canvas id="contourCanvas"></canvas></div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Log&#8321;&#8320; Loss Trajectory vs. Iteration k</h2>
        <span class="panel-sub" id="hoverInfo">Hover to inspect iteration k = 0..40</span>
      </div>
      <div class="canvas-wrap"><canvas id="lossCanvas"></canvas></div>
    </div>
  </section>

  <section class="readout-strip" id="readouts"></section>

  <footer class="footer-note">
    <span>Kernel: Exact discrete recursion (K = 40), seeded Mulberry32 + Box-Muller, eigenbasis-anchored w&#8320;(&theta;) = R(&theta;)&#7488; u&#8320;.</span>
    <span class="mono" id="hashEcho"></span>
  </footer>
</div>

<script>
(() => {
  const LAMBDA_MAX = 10.0;
  const LAMBDA_MIN = 0.5;
  const STEPS = 40;
  const VIEW = 3.2;

  const state = {
    alphaL: 1.0,
    theta: 0,
    sigma: 0.0,
    u0x: -2.2,
    u0y: 1.8,
    vis: { gd: true, adam: true, muon: true, newton: true },
    theme: "dark",
    hoverK: null,
    animK: STEPS,
    playing: false,
    rafId: null,
  };

  // Deterministic PRNG (Mulberry32) + Box-Muller Gaussian table
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function() {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const rng = mulberry32(20260706);
  const ZETA = [];
  for (let i = 0; i < STEPS; i++) {
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    const r = Math.sqrt(-2.0 * Math.log(u1));
    ZETA.push([r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2)]);
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function rot(thetaDeg) {
    const rad = (thetaDeg * Math.PI) / 180;
    return { c: Math.cos(rad), s: Math.sin(rad) };
  }
  function eigenToWorld(ux, uy, c, s) {
    return [c * ux - s * uy, s * ux + c * uy];
  }
  function worldToEigen(wx, wy, c, s) {
    return [c * wx + s * wy, -s * wx + c * wy];
  }
  function lossAt(wx, wy, c, s) {
    const [ux, uy] = worldToEigen(wx, wy, c, s);
    return 0.5 * (LAMBDA_MAX * ux * ux + LAMBDA_MIN * uy * uy);
  }
  function gradAt(wx, wy, c, s) {
    const [ux, uy] = worldToEigen(wx, wy, c, s);
    return eigenToWorld(LAMBDA_MAX * ux, LAMBDA_MIN * uy, c, s);
  }
  function invHessApply(gx, gy, c, s) {
    const [gux, guy] = worldToEigen(gx, gy, c, s);
    return eigenToWorld(gux / LAMBDA_MAX, guy / LAMBDA_MIN, c, s);
  }

  function simulateForAngle(thetaDeg) {
    const { c, s } = rot(thetaDeg);
    const alpha = state.alphaL / LAMBDA_MAX;
    const [w0x, w0y] = eigenToWorld(state.u0x, state.u0y, c, s);
    const f0 = lossAt(w0x, w0y, c, s);

    const makeTraj = () => ({ pts: [[w0x, w0y]], losses: [f0], diverged: false });
    const res = { gd: makeTraj(), adam: makeTraj(), muon: makeTraj(), newton: makeTraj() };

    let gd = [w0x, w0y];
    let ad = [w0x, w0y], adM = [0, 0], adV = [0, 0];
    let mu = [w0x, w0y], muM = [0, 0];
    let nw = [w0x, w0y];

    const beta1 = 0.7, beta2 = 0.9, eps = 1e-6;
    const muBeta = 0.7;
    const etaAdam = 0.18 * state.alphaL;
    const etaMuon = 0.22 * state.alphaL;
    const etaNewton = 0.5 * Math.min(state.alphaL, 1.8);

    for (let k = 0; k < STEPS; k++) {
      const [zx, zy] = eigenToWorld(ZETA[k][0], ZETA[k][1], c, s);
      const nx = state.sigma * zx;
      const ny = state.sigma * zy;

      // 1. GD / SGD
      {
        const [gx, gy] = gradAt(gd[0], gd[1], c, s);
        gd = [gd[0] - alpha * (gx + nx), gd[1] - alpha * (gy + ny)];
        const l = lossAt(gd[0], gd[1], c, s);
        if (!Number.isFinite(l) || Math.hypot(gd[0], gd[1]) > 50) res.gd.diverged = true;
        res.gd.pts.push(gd);
        res.gd.losses.push(Math.min(l, 1e6));
      }

      // 2. Axis-Aligned Adam (breaks invariance when theta != 0)
      {
        const [gx, gy] = gradAt(ad[0], ad[1], c, s);
        const tx = gx + nx, ty = gy + ny;
        adM[0] = beta1 * adM[0] + (1 - beta1) * tx;
        adM[1] = beta1 * adM[1] + (1 - beta1) * ty;
        adV[0] = beta2 * adV[0] + (1 - beta2) * tx * tx;
        adV[1] = beta2 * adV[1] + (1 - beta2) * ty * ty;
        const mhx = adM[0] / (1 - Math.pow(beta1, k + 1));
        const mhy = adM[1] / (1 - Math.pow(beta1, k + 1));
        const vhx = adV[0] / (1 - Math.pow(beta2, k + 1));
        const vhy = adV[1] / (1 - Math.pow(beta2, k + 1));
        ad = [
          ad[0] - etaAdam * mhx / (Math.sqrt(vhx) + eps),
          ad[1] - etaAdam * mhy / (Math.sqrt(vhy) + eps),
        ];
        const l = lossAt(ad[0], ad[1], c, s);
        if (!Number.isFinite(l) || Math.hypot(ad[0], ad[1]) > 50) res.adam.diverged = true;
        res.adam.pts.push(ad);
        res.adam.losses.push(Math.min(l, 1e6));
      }

      // 3. Spectral / Normalized-Momentum (O(2)-equivariant Muon analogue)
      {
        const [gx, gy] = gradAt(mu[0], mu[1], c, s);
        const tx = gx + nx, ty = gy + ny;
        muM[0] = muBeta * muM[0] + (1 - muBeta) * tx;
        muM[1] = muBeta * muM[1] + (1 - muBeta) * ty;
        const nrm = Math.hypot(muM[0], muM[1]) + eps;
        mu = [mu[0] - etaMuon * (muM[0] / nrm), mu[1] - etaMuon * (muM[1] / nrm)];
        const l = lossAt(mu[0], mu[1], c, s);
        if (!Number.isFinite(l) || Math.hypot(mu[0], mu[1]) > 50) res.muon.diverged = true;
        res.muon.pts.push(mu);
        res.muon.losses.push(Math.min(l, 1e6));
      }

      // 4. Stochastic Newton (H^-1 g_tilde)
      {
        const [gx, gy] = gradAt(nw[0], nw[1], c, s);
        const [dx, dy] = invHessApply(gx + nx, gy + ny, c, s);
        nw = [nw[0] - etaNewton * dx, nw[1] - etaNewton * dy];
        const l = lossAt(nw[0], nw[1], c, s);
        if (!Number.isFinite(l) || Math.hypot(nw[0], nw[1]) > 50) res.newton.diverged = true;
        res.newton.pts.push(nw);
        res.newton.losses.push(Math.min(l, 1e6));
      }
    }
    return res;
  }

  function simulate() {
    const sim = simulateForAngle(state.theta);
    const ref0 = state.theta === 0 ? sim : simulateForAngle(0);
    sim.adamZeroRef = ref0.adam.losses;
    return sim;
  }

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(200, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  const contourCanvas = document.getElementById("contourCanvas");
  const lossCanvas = document.getElementById("lossCanvas");
  let lastSim = null;

  function drawContour(sim) {
    const { ctx, w, h } = setupCanvas(contourCanvas);
    ctx.clearRect(0, 0, w, h);

    const pad = 28;
    const size = Math.min(w, h) - pad * 2;
    const cx = w / 2, cy = h / 2;
    const scale = size / (2 * VIEW);
    const toX = (x) => cx + x * scale;
    const toY = (y) => cy - y * scale;

    ctx.strokeStyle = cssVar("--axis");
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad, cy); ctx.lineTo(w - pad, cy);
    ctx.moveTo(cx, pad); ctx.lineTo(cx, h - pad);
    ctx.stroke();
    ctx.setLineDash([]);

    const { c, s } = rot(state.theta);
    const levels = [0.05, 0.25, 1.0, 3.0, 8.0, 18.0, 36.0];
    ctx.strokeStyle = cssVar("--contour");
    ctx.lineWidth = 1;
    const rad = (state.theta * Math.PI) / 180;
    for (const lvl of levels) {
      const rx = Math.sqrt((2 * lvl) / LAMBDA_MAX) * scale;
      const ry = Math.sqrt((2 * lvl) / LAMBDA_MIN) * scale;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-rad);
      ctx.beginPath();
      ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = cssVar("--accent-border");
    ctx.lineWidth = 1;
    const [e1x, e1y] = eigenToWorld(VIEW * 0.9, 0, c, s);
    const [e2x, e2y] = eigenToWorld(0, VIEW * 0.9, c, s);
    ctx.beginPath();
    ctx.moveTo(toX(-e1x), toY(-e1y)); ctx.lineTo(toX(e1x), toY(e1y));
    ctx.moveTo(toX(-e2x), toY(-e2y)); ctx.lineTo(toX(e2x), toY(e2y));
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = cssVar("--ink");
    ctx.beginPath();
    ctx.arc(cx, cy, 4, 0, Math.PI * 2);
    ctx.fill();

    const series = [
      ["gd", cssVar("--c-gd")],
      ["adam", cssVar("--c-adam")],
      ["muon", cssVar("--c-muon")],
      ["newton", cssVar("--c-newton")],
    ];
    const maxStep = Math.min(STEPS, state.animK);
    ctx.save();
    ctx.beginPath();
    ctx.rect(8, 8, w - 16, h - 16);
    ctx.clip();

    for (const [key, color] of series) {
      if (!state.vis[key]) continue;
      const pts = sim[key].pts;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.1;
      ctx.beginPath();
      for (let k = 0; k <= maxStep; k++) {
        const px = toX(Math.max(-VIEW * 1.4, Math.min(VIEW * 1.4, pts[k][0])));
        const py = toY(Math.max(-VIEW * 1.4, Math.min(VIEW * 1.4, pts[k][1])));
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.fillStyle = color;
      for (let k = 1; k <= maxStep; k += 2) {
        const px = toX(pts[k][0]), py = toY(pts[k][1]);
        if (px >= 8 && px <= w - 8 && py >= 8 && py <= h - 8) {
          ctx.beginPath();
          ctx.arc(px, py, 2.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      const idx = state.hoverK !== null ? Math.min(state.hoverK, maxStep) : maxStep;
      const hx = toX(pts[idx][0]), hy = toY(pts[idx][1]);
      if (hx >= 8 && hx <= w - 8 && hy >= 8 && hy <= h - 8) {
        ctx.beginPath();
        ctx.arc(hx, hy, 5.2, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = cssVar("--bg-control");
        ctx.stroke();
      }
    }
    ctx.restore();

    const [sx, sy] = sim.gd.pts[0];
    ctx.fillStyle = cssVar("--ink");
    ctx.beginPath();
    ctx.arc(toX(sx), toY(sy), 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = "600 11px ui-monospace, monospace";
    ctx.fillStyle = cssVar("--ink-muted");
    ctx.fillText("w0", toX(sx) + 7, toY(sy) - 5);
    ctx.fillText("w* (0,0)", cx + 7, cy + 13);
  }

  function drawLoss(sim) {
    const { ctx, w, h } = setupCanvas(lossCanvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 52, padR = 18, padT = 18, padB = 34;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const yMin = -5, yMax = 3;

    const toX = (k) => padL + (k / STEPS) * pw;
    const toY = (logVal) => {
      const clamped = Math.max(yMin, Math.min(yMax, logVal));
      return padT + ((yMax - clamped) / (yMax - yMin)) * ph;
    };

    ctx.strokeStyle = cssVar("--grid");
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = cssVar("--ink-dim");
    for (let y = yMin; y <= yMax; y++) {
      const py = toY(y);
      ctx.beginPath();
      ctx.moveTo(padL, py); ctx.lineTo(w - padR, py);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText("1e" + y, padL - 7, py + 4);
    }
    ctx.textAlign = "center";
    for (let k = 0; k <= STEPS; k += 10) {
      const px = toX(k);
      ctx.beginPath();
      ctx.moveTo(px, padT); ctx.lineTo(px, h - padB);
      ctx.stroke();
      ctx.fillText(String(k), px, h - 14);
    }
    ctx.fillStyle = cssVar("--ink-muted");
    ctx.fillText("Iteration k", padL + pw / 2, h - 2);

    if (state.sigma > 0 && state.alphaL < 1.98) {
      const alpha = state.alphaL / LAMBDA_MAX;
      const fInf = 0.5 * alpha * state.sigma * state.sigma * (
        1 / (2 - alpha * LAMBDA_MAX) + 1 / (2 - alpha * LAMBDA_MIN)
      );
      const fy = toY(Math.log10(fInf + 1e-8));
      ctx.strokeStyle = cssVar("--c-gd");
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(padL, fy); ctx.lineTo(w - padR, fy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.textAlign = "right";
      ctx.fillStyle = cssVar("--c-gd");
      ctx.fillText("SGD exact floor F_inf", w - padR - 4, fy - 5);
    }

    const series = [
      ["gd", cssVar("--c-gd")],
      ["adam", cssVar("--c-adam")],
      ["muon", cssVar("--c-muon")],
      ["newton", cssVar("--c-newton")],
    ];
    const maxStep = Math.min(STEPS, state.animK);
    for (const [key, color] of series) {
      if (!state.vis[key]) continue;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let k = 0; k <= maxStep; k++) {
        const px = toX(k);
        const py = toY(Math.log10(sim[key].losses[k] + 1e-8));
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    if (state.hoverK !== null) {
      const k = Math.min(state.hoverK, maxStep);
      const px = toX(k);
      ctx.strokeStyle = cssVar("--axis");
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, padT); ctx.lineTo(px, h - padB);
      ctx.stroke();
      ctx.setLineDash([]);

      for (const [key, color] of series) {
        if (!state.vis[key]) continue;
        const py = toY(Math.log10(sim[key].losses[k] + 1e-8));
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(px, py, 4.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  function fmtLoss(v, diverged) {
    if (diverged && v > 1e4) return "DIVERGED";
    if (v < 1e-4) return v.toExponential(2);
    if (v < 10) return v.toFixed(4);
    return v.toFixed(1);
  }

  function updateUI(sim) {
    document.getElementById("alphaLVal").textContent = state.alphaL.toFixed(2);
    document.getElementById("thetaVal").textContent = state.theta + "\u00B0";
    document.getElementById("sigmaVal").textContent = state.sigma.toFixed(2);

    const sb = document.getElementById("stabilityBadge");
    if (state.alphaL < 1.5) {
      sb.className = "badge badge-ok mono";
      sb.textContent = "STABLE DESCENT: \u03B1L = " + state.alphaL.toFixed(2);
    } else if (state.alphaL < 2.0) {
      sb.className = "badge badge-mid mono";
      sb.textContent = "DAMPED OSCILLATION: \u03B1L = " + state.alphaL.toFixed(2);
    } else if (Math.abs(state.alphaL - 2.0) < 0.001) {
      sb.className = "badge badge-mid mono";
      sb.textContent = "LIMIT CYCLE: \u03B1L = 2.00";
    } else {
      sb.className = "badge badge-warn mono";
      sb.textContent = "DIVERGENT CLIFF: \u03B1L = " + state.alphaL.toFixed(2) + " > 2";
    }

    const rb = document.getElementById("regimeBadge");
    if (state.sigma === 0) {
      rb.className = "badge badge-ok mono";
      rb.textContent = "GRADIENT-DOMINATED (\u03C3 = 0)";
    } else if (state.sigma < 0.45) {
      rb.className = "badge badge-mid mono";
      rb.textContent = "MIXED REGIME (\u03C3 = " + state.sigma.toFixed(2) + ")";
    } else {
      rb.className = "badge badge-warn mono";
      rb.textContent = "NOISE-DOMINATED (\u03C3 = " + state.sigma.toFixed(2) + ")";
    }

    const k = state.hoverK !== null ? Math.min(state.hoverK, state.animK) : state.animK;
    document.getElementById("hoverInfo").textContent = "Inspecting step k = " + k + " / " + STEPS;

    const adamRatio = sim.adam.losses[k] / Math.max(1e-10, sim.adamZeroRef[k]);
    const adamNote = state.theta === 0
      ? "Aligned diagonal frame (\u03B8 = 0\u00B0)"
      : "Rotation drift vs \u03B8=0\u00B0: " + (adamRatio > 99 ? ">99x" : adamRatio.toFixed(2) + "x");

    const labels = [
      ["gd", "GD / SGD", "var(--c-gd)", "O(2)-invariant; hits 2/L cliff"],
      ["adam", "Axis-Aligned Adam", "var(--c-adam)", adamNote],
      ["muon", "Spectral / Muon-Style", "var(--c-muon)", "Exact O(2)-invariant unit-norm step"],
      ["newton", "Stochastic Newton", "var(--c-newton)", state.sigma > 0 ? "Amplifies noise 1/\u03BB_min = 2.0x" : "Direct straight-line contraction"],
    ];
    document.getElementById("readouts").innerHTML = labels.map(([key, name, color, note]) => `
      <div class="metric-box">
        <div class="metric-label" style="color:${color}">${name}</div>
        <div class="metric-value mono">f(w_${k}) = ${fmtLoss(sim[key].losses[k], sim[key].diverged)}</div>
        <div class="metric-note">${note}</div>
      </div>
    `).join("");
  }

  function serializeHash() {
    const vis = ["gd", "adam", "muon", "newton"].map(k => state.vis[k] ? "1" : "0").join("");
    const hash = "#alphaL=" + state.alphaL.toFixed(2)
      + "&theta=" + state.theta
      + "&sigma=" + state.sigma.toFixed(2)
      + "&u0x=" + state.u0x.toFixed(2)
      + "&u0y=" + state.u0y.toFixed(2)
      + "&vis=" + vis
      + "&theme=" + state.theme;
    document.getElementById("hashEcho").textContent = hash;
    try {
      history.replaceState(null, "", hash);
    } catch (_) {
      try { window.location.hash = hash; } catch (__) {}
    }
  }

  function parseHash() {
    const raw = (window.location.hash || "").replace(/^#/, "");
    if (!raw) {
      try {
        const savedTheme = localStorage.getItem("gcl_opt_theme");
        if (savedTheme === "light" || savedTheme === "dark") state.theme = savedTheme;
      } catch (_) {}
      return;
    }
    const params = new URLSearchParams(raw);
    const num = (k, lo, hi, cur) => {
      if (!params.has(k)) return cur;
      const v = parseFloat(params.get(k));
      return Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : cur;
    };
    state.alphaL = num("alphaL", 0.2, 2.3, state.alphaL);
    state.theta = Math.round(num("theta", 0, 45, state.theta));
    state.sigma = num("sigma", 0, 1.2, state.sigma);
    state.u0x = num("u0x", -2.9, 2.9, state.u0x);
    state.u0y = num("u0y", -2.9, 2.9, state.u0y);
    if (params.has("vis") && params.get("vis").length === 4) {
      const v = params.get("vis");
      ["gd", "adam", "muon", "newton"].forEach((k, i) => { state.vis[k] = v[i] === "1"; });
    }
    if (params.get("theme") === "light" || params.get("theme") === "dark") {
      state.theme = params.get("theme");
    }
  }

  function syncControlsFromState() {
    document.getElementById("alphaL").value = state.alphaL.toFixed(2);
    document.getElementById("theta").value = String(state.theta);
    document.getElementById("sigma").value = state.sigma.toFixed(2);
    document.documentElement.setAttribute("data-theme", state.theme);
    document.getElementById("themeBtn").textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
    document.querySelectorAll(".legend-item").forEach(el => {
      el.classList.toggle("off", !state.vis[el.dataset.key]);
    });
  }

  function render(writeHash = true) {
    lastSim = simulate();
    drawContour(lastSim);
    drawLoss(lastSim);
    updateUI(lastSim);
    if (writeHash) serializeHash();
  }

  document.getElementById("alphaL").addEventListener("input", e => {
    state.alphaL = parseFloat(e.target.value);
    state.animK = STEPS; stopAnim(); render();
  });
  document.getElementById("theta").addEventListener("input", e => {
    state.theta = parseInt(e.target.value, 10);
    state.animK = STEPS; stopAnim(); render();
  });
  document.getElementById("sigma").addEventListener("input", e => {
    state.sigma = parseFloat(e.target.value);
    state.animK = STEPS; stopAnim(); render();
  });

  const PRESETS = {
    safe: { alphaL: 1.0, theta: 0, sigma: 0.0 },
    oscillate: { alphaL: 1.9, theta: 0, sigma: 0.0 },
    diverge: { alphaL: 2.1, theta: 0, sigma: 0.0 },
    rot45: { alphaL: 1.0, theta: 45, sigma: 0.0 },
    noisy: { alphaL: 1.0, theta: 30, sigma: 0.85 },
  };
  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      state.alphaL = p.alphaL; state.theta = p.theta; state.sigma = p.sigma;
      state.animK = STEPS; stopAnim();
      syncControlsFromState(); render();
    });
  });

  document.querySelectorAll(".legend-item").forEach(el => {
    el.addEventListener("click", () => {
      const k = el.dataset.key;
      state.vis[k] = !state.vis[k];
      el.classList.toggle("off", !state.vis[k]);
      render();
    });
  });

  contourCanvas.addEventListener("click", e => {
    const rect = contourCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const size = Math.min(rect.width, rect.height) - 56;
    const scale = size / (2 * VIEW);
    const wx = (x - rect.width / 2) / scale;
    const wy = -(y - rect.height / 2) / scale;
    const { c, s } = rot(state.theta);
    const [ux, uy] = worldToEigen(wx, wy, c, s);
    state.u0x = Math.max(-2.9, Math.min(2.9, ux));
    state.u0y = Math.max(-2.9, Math.min(2.9, uy));
    state.animK = STEPS; stopAnim(); render();
  });

  lossCanvas.addEventListener("mousemove", e => {
    const rect = lossCanvas.getBoundingClientRect();
    const padL = 52, padR = 18;
    const frac = (e.clientX - rect.left - padL) / (rect.width - padL - padR);
    state.hoverK = Math.max(0, Math.min(STEPS, Math.round(frac * STEPS)));
    if (lastSim) { drawContour(lastSim); drawLoss(lastSim); updateUI(lastSim); }
  });
  lossCanvas.addEventListener("mouseleave", () => {
    state.hoverK = null;
    if (lastSim) { drawContour(lastSim); drawLoss(lastSim); updateUI(lastSim); }
  });

  const playBtn = document.getElementById("playBtn");
  function stopAnim() {
    state.playing = false;
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = null;
    playBtn.textContent = "\u25B6 Play 40 Steps";
  }
  playBtn.addEventListener("click", () => {
    if (state.playing) { stopAnim(); state.animK = STEPS; render(false); return; }
    state.playing = true;
    state.animK = 0;
    playBtn.textContent = "\u23F8 Stop";
    let lastTs = 0;
    function tick(ts) {
      if (!state.playing) return;
      if (ts - lastTs >= 65) {
        lastTs = ts;
        state.animK++;
        if (lastSim) { drawContour(lastSim); drawLoss(lastSim); updateUI(lastSim); }
        if (state.animK >= STEPS) { stopAnim(); return; }
      }
      state.rafId = requestAnimationFrame(tick);
    }
    state.rafId = requestAnimationFrame(tick);
  });

  document.getElementById("themeBtn").addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("gcl_opt_theme", state.theme); } catch (_) {}
    syncControlsFromState(); render();
  });

  document.getElementById("copyBtn").addEventListener("click", () => {
    serializeHash();
    const url = window.location.href;
    const btn = document.getElementById("copyBtn");
    const done = () => { btn.textContent = "Copied Link!"; setTimeout(() => { btn.textContent = "Copy Deep Link"; }, 1400); };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(url).then(done).catch(() => fallbackCopy(url, done));
    } else {
      fallbackCopy(url, done);
    }
  });
  function fallbackCopy(text, cb) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); cb(); } catch (_) {}
    document.body.removeChild(ta);
  }

  window.addEventListener("hashchange", () => { parseHash(); syncControlsFromState(); render(false); });
  window.addEventListener("resize", () => { if (lastSim) { drawContour(lastSim); drawLoss(lastSim); } });

  parseHash();
  syncControlsFromState();
  render(true);
})();
</script>
</body>
</html>
"""

LAB_03_HTML = LAB_03_TEMPLATE.replace("__SHARED_CSS__", SHARED_CSS)


# =============================================================================
# 4. STANDALONE LAB 02: CRITICAL BATCH SIZE & WSD PHASE TRANSITIONS
# =============================================================================

LAB_02_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GCL-OPT-2026 | Lab 02: Critical Batch Size &amp; WSD Phase Transitions</title>
<style>
__SHARED_CSS__
#schedCanvas { cursor: ew-resize; }
#bcritCanvas { cursor: pointer; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <span class="brand-kicker">Grand Challenge Labs &middot; GCL-OPT-2026 &middot; Lab 02</span>
      <h1 class="brand-title">Critical Batch Size (B_crit) &amp; WSD Schedule Phase Transitions</h1>
      <span class="brand-sub">Exact closed-form two-mode SGD variance recursion (&lambda;&#8321; = 1.0, &lambda;&#8322; = 0.05, &kappa; = 20, F&#8320; = 2.90)</span>
    </div>
    <div class="top-actions">
      <a class="btn" href="index.html">&larr; Atlas Portal</a>
      <a class="btn" href="lab_03_rotated_geometry.html">&larr; Lab 03: Rotated Geometry</a>
      <button class="btn" id="copyBtn" type="button">Copy Deep Link</button>
      <button class="btn" id="themeBtn" type="button">Light Mode</button>
    </div>
  </header>

  <section class="controls-card">
    <div class="presets-row">
      <span class="presets-label">Batch Regimes</span>
      <button class="btn preset-btn" data-preset="small" type="button">Small Batch (B = 4)</button>
      <button class="btn preset-btn" data-preset="sweet" type="button">Sweet Spot (B &approx; B_crit)</button>
      <button class="btn preset-btn" data-preset="waste" type="button">Wasted Compute (B = 512)</button>
      <button class="btn preset-btn" data-preset="det" type="button">Near-Deterministic</button>
    </div>
    <div class="sliders-grid">
      <div class="control-item">
        <div class="control-head">
          <label for="batchExp">Batch Size (B)</label>
          <span class="control-val mono" id="batchVal">16</span>
        </div>
        <input id="batchExp" type="range" min="0" max="10" step="0.05" value="4" />
        <span class="control-hint">Log-scaled B &isin; [1, 1024] &mdash; click Panel B to snap B directly</span>
      </div>
      <div class="control-item">
        <div class="control-head">
          <label for="alpha">Peak Step Size (&alpha;)</label>
          <span class="control-val mono" id="alphaVal">1.20</span>
        </div>
        <input id="alpha" type="range" min="0.10" max="1.85" step="0.05" value="1.20" />
        <span class="control-hint">Controls flat-mode drain rate &amp; Constant-LR noise floor F_&infin;</span>
      </div>
      <div class="control-item">
        <div class="control-head">
          <label for="sigma">Per-Example Noise (&sigma;)</label>
          <span class="control-val mono" id="sigmaVal">1.00</span>
        </div>
        <input id="sigma" type="range" min="0.05" max="2.50" step="0.05" value="1.00" />
        <span class="control-hint">Higher &sigma; pushes B_crit upward quadratically</span>
      </div>
      <div class="control-item">
        <div class="control-head">
          <label for="cool">WSD Cooldown Fraction</label>
          <span class="control-val mono" id="coolVal">20%</span>
        </div>
        <input id="cool" type="range" min="5" max="50" step="1" value="20" />
        <span class="control-hint">Final 1 &minus; &radic;t decay window collapsing the stochastic noise ball</span>
      </div>
    </div>
  </section>

  <div class="status-bar">
    <div class="legend">
      <span class="legend-item" data-key="const"><span class="swatch" style="background:var(--c-gd)"></span>Constant LR</span>
      <span class="legend-item" data-key="cos"><span class="swatch" style="background:var(--c-adam)"></span>Cosine Annealing</span>
      <span class="legend-item" data-key="wsd"><span class="swatch" style="background:var(--c-muon)"></span>WSD (Warmup-Stable-Decay)</span>
      <span class="legend-item" data-key="full"><span class="swatch" style="background:var(--c-ref)"></span>Full-Batch Envelope (B=&infin;)</span>
    </div>
    <div class="badges">
      <span class="badge badge-ok mono" id="bcritBadge">B_crit = --</span>
      <span class="badge badge-ok mono" id="regimeBadge">REGIME: --</span>
    </div>
  </div>

  <section class="panels">
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Panel A: Exact Expected Excess Risk log&#8321;&#8320;(F_k)</h2>
        <span class="panel-sub" id="hoverA">Hover across k = 0..200 to inspect schedules</span>
      </div>
      <div class="canvas-wrap"><canvas id="schedCanvas"></canvas></div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Panel B: Critical Batch Size Frontier (Target F = 0.03)</h2>
        <span class="panel-sub" id="hoverB">Hover to inspect, click any batch column to snap B</span>
      </div>
      <div class="canvas-wrap"><canvas id="bcritCanvas"></canvas></div>
    </div>
  </section>

  <section class="readout-strip" id="readouts"></section>

  <footer class="footer-note">
    <span>Kernel: Exact v_{j,k+1} = (1 &minus; &alpha;_k &lambda;_j)&sup2; v_{j,k} + &alpha;_k&sup2; &sigma;&sup2;/B; Panel B uses exact single-step optimal &alpha;_k*(B).</span>
    <span class="mono" id="hashEcho"></span>
  </footer>
</div>

<script>
(() => {
  const L1 = 1.0, L2 = 0.05;
  const V1_0 = 4.0, V2_0 = 36.0;
  const K = 200;
  const F_TARGET = 0.03;
  const BATCH_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

  const state = {
    B: 16,
    alpha: 1.20,
    sigma: 1.00,
    cool: 20,
    vis: { const: true, cos: true, wsd: true, full: true },
    theme: "dark",
    hoverK: null,
    hoverB: null,
  };

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function scheduleLR(kind, k) {
    const a = state.alpha;
    if (kind === "const" || kind === "full") return a;
    if (kind === "cos") {
      return a * (0.02 + 0.98 * 0.5 * (1 + Math.cos((Math.PI * k) / (K - 1))));
    }
    const warmSteps = Math.max(1, Math.round(0.05 * K));
    const coolSteps = Math.max(1, Math.round((state.cool / 100) * K));
    const decayStart = K - coolSteps;
    if (k < warmSteps) return a * (0.1 + 0.9 * (k / warmSteps));
    if (k < decayStart) return a;
    const prog = (k - decayStart) / Math.max(1, coolSteps - 1);
    const mult = 1.0 - Math.sqrt(Math.min(1, Math.max(0, prog)));
    return a * (0.02 + 0.98 * mult);
  }

  function runSchedule(kind) {
    let v1 = V1_0, v2 = V2_0;
    const F = [0.5 * (L1 * v1 + L2 * v2)];
    const lrs = [];
    const noiseVar = kind === "full" ? 0.0 : (state.sigma * state.sigma) / state.B;
    for (let k = 0; k < K; k++) {
      const lr = scheduleLR(kind, k);
      lrs.push(lr);
      v1 = Math.pow(1 - lr * L1, 2) * v1 + lr * lr * noiseVar;
      v2 = Math.pow(1 - lr * L2, 2) * v2 + lr * lr * noiseVar;
      F.push(0.5 * (L1 * v1 + L2 * v2));
    }
    return { F, lrs };
  }

  function stepsToTarget(B) {
    let v1 = V1_0, v2 = V2_0;
    const maxSteps = 4000;
    const noiseTerm = ((state.sigma * state.sigma) / B) * (L1 + L2);
    for (let t = 0; t < maxSteps; t++) {
      const F = 0.5 * (L1 * v1 + L2 * v2);
      if (F <= F_TARGET) return t;
      const num = L1 * L1 * v1 + L2 * L2 * v2;
      const den = L1 * L1 * L1 * v1 + L2 * L2 * L2 * v2 + noiseTerm;
      const lr = Math.min(state.alpha, num / Math.max(1e-12, den));
      v1 = Math.pow(1 - lr * L1, 2) * v1 + (lr * lr * state.sigma * state.sigma) / B;
      v2 = Math.pow(1 - lr * L2, 2) * v2 + (lr * lr * state.sigma * state.sigma) / B;
    }
    return maxSteps;
  }

  function computeAll() {
    const schedules = {
      const: runSchedule("const"),
      cos: runSchedule("cos"),
      wsd: runSchedule("wsd"),
      full: runSchedule("full"),
    };
    const fInf = 0.5 * ((state.alpha * state.sigma * state.sigma) / state.B) * (
      1 / (2 - state.alpha * L1) + 1 / (2 - state.alpha * L2)
    );

    const frontier = BATCH_GRID.map(B => {
      const T = stepsToTarget(B);
      return { B, T, E: B * T };
    });
    const eMin = Math.min(...frontier.map(p => p.E));
    frontier.forEach(p => { p.relE = p.E / eMin; });

    let bCrit = 1024;
    let bCritStatus = "exact";
    if (frontier[0].relE >= 2.0) {
      bCrit = 1; bCritStatus = "low";
    } else if (frontier[frontier.length - 1].relE < 2.0) {
      bCrit = 1024; bCritStatus = "high";
    } else {
      for (let i = 1; i < frontier.length; i++) {
        if (frontier[i].relE >= 2.0 && frontier[i - 1].relE < 2.0) {
          const frac = (2.0 - frontier[i - 1].relE) / Math.max(1e-9, frontier[i].relE - frontier[i - 1].relE);
          const logB = Math.log2(frontier[i - 1].B) + frac * (Math.log2(frontier[i].B) - Math.log2(frontier[i - 1].B));
          bCrit = Math.pow(2, logB);
          break;
        }
      }
    }

    const activeT = stepsToTarget(state.B);
    const activeRelE = (state.B * activeT) / eMin;

    return { schedules, fInf, frontier, eMin, bCrit, bCritStatus, activeT, activeRelE };
  }

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(200, Math.round(rect.width));
    const h = Math.max(200, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  const schedCanvas = document.getElementById("schedCanvas");
  const bcritCanvas = document.getElementById("bcritCanvas");
  let lastData = null;

  function drawPanelA(data) {
    const { ctx, w, h } = setupCanvas(schedCanvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 52, padR = 18, padT = 18, padB = 34;
    const pw = w - padL - padR;
    const ph = h - padT - padB;
    const yMin = -4, yMax = 1;

    const toX = (k) => padL + (k / K) * pw;
    const toY = (lv) => padT + ((yMax - Math.max(yMin, Math.min(yMax, lv))) / (yMax - yMin)) * ph;

    const coolSteps = Math.max(1, Math.round((state.cool / 100) * K));
    const decayStart = K - coolSteps;
    ctx.fillStyle = cssVar("--cooldown-fill");
    ctx.fillRect(toX(decayStart), padT, toX(K) - toX(decayStart), ph);
    ctx.font = "600 10.5px ui-monospace, monospace";
    ctx.fillStyle = cssVar("--c-muon");
    ctx.textAlign = "right";
    ctx.fillText("WSD cooldown (" + state.cool + "%)", toX(K) - 4, padT + 13);

    ctx.strokeStyle = cssVar("--grid");
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = cssVar("--ink-dim");
    for (let y = yMin; y <= yMax; y++) {
      const py = toY(y);
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(w - padR, py); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText("1e" + y, padL - 7, py + 4);
    }
    ctx.textAlign = "center";
    for (let k = 0; k <= K; k += 40) {
      const px = toX(k);
      ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, h - padB); ctx.stroke();
      ctx.fillText(String(k), px, h - 14);
    }
    ctx.fillStyle = cssVar("--ink-muted");
    ctx.fillText("Optimizer Step k", padL + pw / 2, h - 2);

    const fy = toY(Math.log10(data.fInf + 1e-10));
    ctx.strokeStyle = cssVar("--c-gd");
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.25;
    ctx.beginPath(); ctx.moveTo(padL, fy); ctx.lineTo(w - padR, fy); ctx.stroke();
    ctx.setLineDash([]);
    ctx.textAlign = "left";
    ctx.fillStyle = cssVar("--c-gd");
    ctx.fillText("Constant noise floor F_inf = " + data.fInf.toExponential(1), padL + 6, Math.max(padT + 12, fy - 5));

    const ty = toY(Math.log10(F_TARGET));
    ctx.strokeStyle = cssVar("--axis");
    ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(padL, ty); ctx.lineTo(w - padR, ty); ctx.stroke();
    ctx.setLineDash([]);

    const lines = [
      ["full", cssVar("--c-ref"), [4, 3], 1.6],
      ["const", cssVar("--c-gd"), [], 2.2],
      ["cos", cssVar("--c-adam"), [], 2.2],
      ["wsd", cssVar("--c-muon"), [], 2.5],
    ];
    for (const [key, color, dash, lw] of lines) {
      if (!state.vis[key]) continue;
      const arr = data.schedules[key].F;
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash(dash);
      ctx.beginPath();
      for (let k = 0; k <= K; k++) {
        const px = toX(k), py = toY(Math.log10(arr[k] + 1e-10));
        if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (state.hoverK !== null) {
      const px = toX(state.hoverK);
      ctx.strokeStyle = cssVar("--axis");
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, h - padB); ctx.stroke();
      ctx.setLineDash([]);
      for (const [key, color] of lines) {
        if (!state.vis[key]) continue;
        const py = toY(Math.log10(data.schedules[key].F[state.hoverK] + 1e-10));
        ctx.fillStyle = color;
        ctx.beginPath(); ctx.arc(px, py, 4, 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  function drawPanelB(data) {
    const { ctx, w, h } = setupCanvas(bcritCanvas);
    ctx.clearRect(0, 0, w, h);

    const padL = 54, padR = 52, padT = 22, padB = 34;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    const toX = (B) => padL + (Math.log2(Math.max(1, B)) / 10) * pw;
    const maxLogT = Math.max(2.5, Math.ceil(Math.log10(Math.max(...data.frontier.map(p => p.T)) + 1)));
    const minLogT = 1.0;
    const toYT = (T) => padT + ((maxLogT - Math.max(minLogT, Math.min(maxLogT, Math.log10(Math.max(1, T))))) / (maxLogT - minLogT)) * ph;

    const maxLogE = Math.max(1.5, Math.ceil(Math.log10(Math.max(...data.frontier.map(p => p.relE)) + 0.5)));
    const minLogE = 0.0;
    const toYE = (relE) => padT + ((maxLogE - Math.max(minLogE, Math.min(maxLogE, Math.log10(Math.max(1, relE))))) / (maxLogE - minLogE)) * ph;

    ctx.strokeStyle = cssVar("--grid");
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = cssVar("--ink-dim");
    ctx.textAlign = "center";
    for (const B of [1, 4, 16, 64, 256, 1024]) {
      const px = toX(B);
      ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, h - padB); ctx.stroke();
      ctx.fillText(String(B), px, h - 14);
    }
    ctx.fillStyle = cssVar("--ink-muted");
    ctx.fillText("Batch Size B (log2 scale)", padL + pw / 2, h - 2);

    ctx.textAlign = "right";
    ctx.fillStyle = cssVar("--c-gd");
    for (let lt = 1; lt <= maxLogT; lt += 0.5) {
      const py = toYT(Math.pow(10, lt));
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(w - padR, py); ctx.stroke();
      if (Number.isInteger(lt)) ctx.fillText("10^" + lt, padL - 7, py + 4);
    }
    ctx.fillText("Steps T", padL - 6, padT - 7);

    ctx.textAlign = "left";
    ctx.fillStyle = cssVar("--c-newton");
    for (const mult of [1, 2, 5, 10, 20]) {
      if (Math.log10(mult) > maxLogE) continue;
      const py = toYE(mult);
      ctx.fillText(mult + "x", w - padR + 7, py + 4);
    }
    ctx.fillText("Compute", w - padR + 4, padT - 7);

    const bxCrit = toX(data.bCrit);
    ctx.strokeStyle = cssVar("--c-muon");
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(bxCrit, padT); ctx.lineTo(bxCrit, h - padB); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = cssVar("--c-muon");
    ctx.textAlign = bxCrit > padL + pw * 0.65 ? "right" : "left";
    const bLabel = data.bCritStatus === "high" ? "B_crit > 1024" : (data.bCritStatus === "low" ? "B_crit \u2264 1" : "B_crit \u2248 " + Math.round(data.bCrit));
    ctx.fillText(bLabel, bxCrit + (bxCrit > padL + pw * 0.65 ? -6 : 6), padT + 14);

    ctx.strokeStyle = cssVar("--c-gd");
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    data.frontier.forEach((p, i) => {
      const px = toX(p.B), py = toYT(p.T);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    ctx.strokeStyle = cssVar("--c-newton");
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    data.frontier.forEach((p, i) => {
      const px = toX(p.B), py = toYE(p.relE);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    if (state.hoverB !== null) {
      const hx = toX(state.hoverB);
      ctx.strokeStyle = cssVar("--axis");
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, h - padB); ctx.stroke();
      ctx.setLineDash([]);
    }

    const ax = toX(state.B);
    ctx.strokeStyle = cssVar("--accent");
    ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(ax, padT); ctx.lineTo(ax, h - padB); ctx.stroke();

    ctx.fillStyle = cssVar("--c-gd");
    ctx.beginPath(); ctx.arc(ax, toYT(data.activeT), 5.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = cssVar("--c-newton");
    ctx.beginPath(); ctx.arc(ax, toYE(data.activeRelE), 5.2, 0, Math.PI * 2); ctx.fill();

    ctx.font = "600 11px -apple-system, sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = cssVar("--c-gd");
    ctx.fillText("\u25CF Steps to Target T(B)", padL + 8, h - padB - 22);
    ctx.fillStyle = cssVar("--c-newton");
    ctx.fillText("\u25CF Relative Compute E(B)/E_min", padL + 8, h - padB - 7);
  }

  function fmt(v) {
    if (v < 1e-3) return v.toExponential(2);
    return v.toFixed(4);
  }

  function updateUI(data) {
    document.getElementById("batchVal").textContent = String(state.B);
    document.getElementById("alphaVal").textContent = state.alpha.toFixed(2);
    document.getElementById("sigmaVal").textContent = state.sigma.toFixed(2);
    document.getElementById("coolVal").textContent = state.cool + "%";

    const bCritR = Math.max(1, Math.round(data.bCrit));
    document.getElementById("bcritBadge").textContent =
      data.bCritStatus === "high" ? "B_crit > 1024" : (data.bCritStatus === "low" ? "B_crit \u2264 1" : "B_crit \u2248 " + bCritR);

    const rb = document.getElementById("regimeBadge");
    if (state.B < bCritR * 0.65) {
      rb.className = "badge badge-mid mono";
      rb.textContent = "NOISE-DOMINATED (Compute Efficient, Slow Wall-Clock)";
    } else if (state.B <= bCritR * 1.8) {
      rb.className = "badge badge-ok mono";
      rb.textContent = "CRITICAL KNEE (Optimal Speed / Compute Balance)";
    } else {
      rb.className = "badge badge-warn mono";
      rb.textContent = "GRADIENT-DOMINATED (" + data.activeRelE.toFixed(1) + "x Wasted Compute)";
    }

    const k = state.hoverK !== null ? state.hoverK : K;
    document.getElementById("hoverA").textContent = "Inspecting step k = " + k + " / " + K;

    if (state.hoverB !== null) {
      const hT = stepsToTarget(state.hoverB);
      const hE = ((state.hoverB * hT) / data.eMin).toFixed(2);
      document.getElementById("hoverB").textContent = "Preview B=" + state.hoverB + " -> T=" + hT + " steps, " + hE + "x compute";
    } else {
      document.getElementById("hoverB").textContent = "Hover to inspect, click any batch column to snap B";
    }

    const cards = [
      ["Constant LR", "var(--c-gd)", fmt(data.schedules.const.F[k]), "Asymptotic floor F_inf = " + data.fInf.toExponential(2)],
      ["Cosine Annealing", "var(--c-adam)", fmt(data.schedules.cos.F[k]), "Decays early; slows flat-mode drain"],
      ["WSD Schedule", "var(--c-muon)", fmt(data.schedules.wsd.F[k]), "Holds peak \u03B1, then drops noise ball"],
      ["Active Batch B=" + state.B, "var(--c-newton)", data.activeT + " steps", "Compute overhead: " + data.activeRelE.toFixed(2) + "x E_min"],
    ];
    document.getElementById("readouts").innerHTML = cards.map(([title, col, val, note]) => `
      <div class="metric-box">
        <div class="metric-label" style="color:${col}">${title}</div>
        <div class="metric-value mono">${val}</div>
        <div class="metric-note">${note}</div>
      </div>
    `).join("");
  }

  function serializeHash() {
    const vis = ["const", "cos", "wsd", "full"].map(k => state.vis[k] ? "1" : "0").join("");
    const hash = "#B=" + state.B
      + "&alpha=" + state.alpha.toFixed(2)
      + "&sigma=" + state.sigma.toFixed(2)
      + "&cool=" + state.cool
      + "&vis=" + vis
      + "&theme=" + state.theme;
    document.getElementById("hashEcho").textContent = hash;
    try { history.replaceState(null, "", hash); }
    catch (_) { try { window.location.hash = hash; } catch (__) {} }
  }

  function parseHash() {
    const raw = (window.location.hash || "").replace(/^#/, "");
    if (!raw) {
      try {
        const t = localStorage.getItem("gcl_opt_theme");
        if (t === "light" || t === "dark") state.theme = t;
      } catch (_) {}
      return;
    }
    const p = new URLSearchParams(raw);
    const num = (k, lo, hi, cur) => {
      if (!p.has(k)) return cur;
      const v = parseFloat(p.get(k));
      return Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : cur;
    };
    state.B = Math.round(num("B", 1, 1024, state.B));
    state.alpha = num("alpha", 0.1, 1.85, state.alpha);
    state.sigma = num("sigma", 0.05, 2.5, state.sigma);
    state.cool = Math.round(num("cool", 5, 50, state.cool));
    if (p.has("vis") && p.get("vis").length === 4) {
      const v = p.get("vis");
      ["const", "cos", "wsd", "full"].forEach((k, i) => { state.vis[k] = v[i] === "1"; });
    }
    if (p.get("theme") === "light" || p.get("theme") === "dark") state.theme = p.get("theme");
  }

  function syncControlsFromState() {
    document.getElementById("batchExp").value = Math.log2(Math.max(1, state.B)).toFixed(2);
    document.getElementById("alpha").value = state.alpha.toFixed(2);
    document.getElementById("sigma").value = state.sigma.toFixed(2);
    document.getElementById("cool").value = String(state.cool);
    document.documentElement.setAttribute("data-theme", state.theme);
    document.getElementById("themeBtn").textContent = state.theme === "dark" ? "Light Mode" : "Dark Mode";
    document.querySelectorAll(".legend-item").forEach(el => {
      el.classList.toggle("off", !state.vis[el.dataset.key]);
    });
  }

  function render(writeHash = true) {
    lastData = computeAll();
    drawPanelA(lastData);
    drawPanelB(lastData);
    updateUI(lastData);
    if (writeHash) serializeHash();
  }

  document.getElementById("batchExp").addEventListener("input", e => {
    state.B = Math.max(1, Math.min(1024, Math.round(Math.pow(2, parseFloat(e.target.value)))));
    render();
  });
  document.getElementById("alpha").addEventListener("input", e => {
    state.alpha = parseFloat(e.target.value); render();
  });
  document.getElementById("sigma").addEventListener("input", e => {
    state.sigma = parseFloat(e.target.value); render();
  });
  document.getElementById("cool").addEventListener("input", e => {
    state.cool = parseInt(e.target.value, 10); render();
  });

  document.querySelectorAll(".preset-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.preset;
      if (p === "small") { state.B = 4; state.sigma = 1.0; state.alpha = 1.2; }
      else if (p === "sweet") {
        const cur = lastData || computeAll();
        state.B = Math.max(1, Math.min(1024, Math.round(cur.bCrit)));
      }
      else if (p === "waste") { state.B = 512; state.sigma = 1.0; state.alpha = 1.2; }
      else if (p === "det") { state.B = 1024; state.sigma = 0.1; state.alpha = 1.4; }
      syncControlsFromState(); render();
    });
  });

  document.querySelectorAll(".legend-item").forEach(el => {
    el.addEventListener("click", () => {
      const k = el.dataset.key;
      state.vis[k] = !state.vis[k];
      el.classList.toggle("off", !state.vis[k]);
      render();
    });
  });

  schedCanvas.addEventListener("mousemove", e => {
    const rect = schedCanvas.getBoundingClientRect();
    const padL = 52, padR = 18;
    const frac = (e.clientX - rect.left - padL) / (rect.width - padL - padR);
    state.hoverK = Math.max(0, Math.min(K, Math.round(frac * K)));
    if (lastData) { drawPanelA(lastData); updateUI(lastData); }
  });
  schedCanvas.addEventListener("mouseleave", () => {
    state.hoverK = null;
    if (lastData) { drawPanelA(lastData); updateUI(lastData); }
  });

  bcritCanvas.addEventListener("mousemove", e => {
    const rect = bcritCanvas.getBoundingClientRect();
    const padL = 54, padR = 52;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
    state.hoverB = Math.max(1, Math.min(1024, Math.round(Math.pow(2, frac * 10))));
    if (lastData) { drawPanelB(lastData); updateUI(lastData); }
  });
  bcritCanvas.addEventListener("mouseleave", () => {
    state.hoverB = null;
    if (lastData) { drawPanelB(lastData); updateUI(lastData); }
  });
  bcritCanvas.addEventListener("click", e => {
    const rect = bcritCanvas.getBoundingClientRect();
    const padL = 54, padR = 52;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - padL) / (rect.width - padL - padR)));
    state.B = Math.max(1, Math.min(1024, Math.round(Math.pow(2, frac * 10))));
    syncControlsFromState(); render();
  });

  document.getElementById("themeBtn").addEventListener("click", () => {
    state.theme = state.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("gcl_opt_theme", state.theme); } catch (_) {}
    syncControlsFromState(); render();
  });

  document.getElementById("copyBtn").addEventListener("click", () => {
    serializeHash();
    const url = window.location.href;
    const btn = document.getElementById("copyBtn");
    const done = () => { btn.textContent = "Copied Link!"; setTimeout(() => { btn.textContent = "Copy Deep Link"; }, 1400); };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(url).then(done).catch(() => fallbackCopy(url, done));
    } else {
      fallbackCopy(url, done);
    }
  });
  function fallbackCopy(text, cb) {
    const ta = document.createElement("textarea");
    ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    try { document.execCommand("copy"); cb(); } catch (_) {}
    document.body.removeChild(ta);
  }

  window.addEventListener("hashchange", () => { parseHash(); syncControlsFromState(); render(false); });
  window.addEventListener("resize", () => { if (lastData) { drawPanelA(lastData); drawPanelB(lastData); } });

  parseHash();
  syncControlsFromState();
  render(true);
})();
</script>
</body>
</html>
"""

LAB_02_HTML = LAB_02_TEMPLATE.replace("__SHARED_CSS__", SHARED_CSS)


# =============================================================================
# 5. STANDALONE ATLAS PORTAL (index.html)
# =============================================================================

PORTAL_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>GCL-OPT-2026 | The Post-Rate Optimization Atlas</title>
<style>
__SHARED_CSS__
.hero {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 24px 26px;
  margin-bottom: 18px;
  box-shadow: var(--shadow);
}
.hero h2 { margin: 0 0 8px; font-size: 24px; letter-spacing: -0.02em; }
.hero p { margin: 0; color: var(--ink-muted); max-width: 78ch; font-size: 14.5px; }
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 16px;
}
.lab-card {
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 14px;
  box-shadow: var(--shadow);
}
.lab-tag {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--accent);
}
.lab-card h3 { margin: 4px 0 6px; font-size: 17px; }
.lab-card p { margin: 0; font-size: 13.5px; color: var(--ink-muted); }
.deep-links { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">
      <span class="brand-kicker">Grand Challenge Labs &middot; SPEC-GCL-OPT-2026-01</span>
      <h1 class="brand-title">The Post-Rate Optimization Atlas</h1>
      <span class="brand-sub">Zero-Dependency Interactive Mathematical Instruments &middot; Gate 1 Preview</span>
    </div>
    <div class="top-actions">
      <button class="btn" id="themeBtn" type="button">Light Mode</button>
    </div>
  </header>

  <section class="hero">
    <h2>Two Axes Explain Modern Deep Learning Optimization</h2>
    <p>
      Every interactive instrument below executes exact closed-form recursions or deterministic discrete dynamics
      directly in your browser&mdash;no mocked curves, no external CDNs. Deep-link any instability cliff, rotation trap,
      or critical batch size knee via the URL hash.
    </p>
  </section>

  <section class="cards">
    <article class="lab-card">
      <div>
        <span class="lab-tag">Lab 02 &middot; Chapters 2 &amp; 6</span>
        <h3>Critical Batch Size (B_crit) &amp; WSD Phase Transitions</h3>
        <p>
          Exact closed-form two-mode SGD variance recursion contrasting Constant LR, Cosine Annealing, and
          Warmup-Stable-Decay alongside the exact single-step optimal compute frontier T(B) and E(B)/E_min.
        </p>
        <div class="deep-links">
          <a class="btn" href="lab_02_phase_wsd.html#B=16&alpha=1.20&sigma=1.00&cool=20">Default Sweet Spot</a>
          <a class="btn" href="lab_02_phase_wsd.html#B=512&alpha=1.20&sigma=1.00&cool=20">Wasted Compute (B=512)</a>
        </div>
      </div>
      <div><a class="btn active" href="lab_02_phase_wsd.html">Launch Lab 02 &rarr;</a></div>
    </article>

    <article class="lab-card">
      <div>
        <span class="lab-tag">Lab 03 &middot; Chapters 1, 3 &amp; 4</span>
        <h3>Rotated Geometry, 2/L Cliff &amp; Stochastic Preconditioning</h3>
        <p>
          Eigenbasis-anchored anisotropic valley comparing GD/SGD, Axis-Aligned Adam, O(2)-equivariant
          Spectral/Muon-style momentum, and Stochastic Newton across step size, rotation angle &theta;, and noise &sigma;.
        </p>
        <div class="deep-links">
          <a class="btn" href="lab_03_rotated_geometry.html#alphaL=2.10&theta=0&sigma=0.00">2.1/L Divergence Cliff</a>
          <a class="btn" href="lab_03_rotated_geometry.html#alphaL=1.00&theta=45&sigma=0.00">45&deg; Rotation Trap</a>
          <a class="btn" href="lab_03_rotated_geometry.html#alphaL=1.00&theta=30&sigma=0.85">Newton Noise Blowup</a>
        </div>
      </div>
      <div><a class="btn active" href="lab_03_rotated_geometry.html">Launch Lab 03 &rarr;</a></div>
    </article>
  </section>
</div>
<script>
(() => {
  let theme = "dark";
  try { const s = localStorage.getItem("gcl_opt_theme"); if (s === "light" || s === "dark") theme = s; } catch (_) {}
  const btn = document.getElementById("themeBtn");
  function apply() {
    document.documentElement.setAttribute("data-theme", theme);
    btn.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
  }
  btn.addEventListener("click", () => {
    theme = theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("gcl_opt_theme", theme); } catch (_) {}
    apply();
  });
  apply();
})();
</script>
</body>
</html>
"""

PORTAL_INDEX_HTML = PORTAL_TEMPLATE.replace("__SHARED_CSS__", SHARED_CSS)


# =============================================================================
# 6. GOLDEN VERIFICATION TEST SUITE (STDLIB UNITTEST — ZERO DEPENDENCIES)
# =============================================================================

TEST_INVARIANTS_PY = r"""import math
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestOptAtlasInvariants(unittest.TestCase):
    def test_required_estate_files_exist(self) -> None:
        required = [
            "GEMINI.md",
            "SPECIFICATIONS.md",
            "SKILLS.md",
            "myst.yml",
            "pyproject.toml",
            "README.md",
            "manuscript/00_two_cultures.md",
            "widgets/standalone/index.html",
            "widgets/standalone/lab_02_phase_wsd.html",
            "widgets/standalone/lab_03_rotated_geometry.html",
        ]
        for rel in required:
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing hydrated artifact: {rel}")

    def test_widgets_have_zero_external_cdn_links_and_no_raw_latex(self) -> None:
        for html_path in (ROOT / "widgets" / "standalone").glob("*.html"):
            text = html_path.read_text(encoding="utf-8")
            self.assertNotIn("http://", text, f"External HTTP link found in {html_path.name}")
            self.assertNotIn("https://", text, f"External HTTPS link found in {html_path.name}")
            body_only = text.split("<script>")[0]
            self.assertIsNone(
                re.search(r"\$[^$\n]+\$", body_only),
                f"Raw LaTeX dollar-math leak found in {html_path.name}",
            )

    def test_two_mode_variance_floor_matches_recursion(self) -> None:
        l1, l2 = 1.0, 0.05
        alpha, sigma, B = 1.2, 1.0, 16.0
        v1, v2 = 4.0, 36.0
        for _ in range(800):
            v1 = ((1.0 - alpha * l1) ** 2) * v1 + (alpha ** 2) * (sigma ** 2) / B
            v2 = ((1.0 - alpha * l2) ** 2) * v2 + (alpha ** 2) * (sigma ** 2) / B
        f_num = 0.5 * (l1 * v1 + l2 * v2)
        f_inf = 0.5 * (alpha * sigma * sigma / B) * (
            1.0 / (2.0 - alpha * l1) + 1.0 / (2.0 - alpha * l2)
        )
        self.assertAlmostEqual(f_num, f_inf, places=6)

    def test_rotation_invariance_and_adam_symmetry_breaking(self) -> None:
        lmax, lmin = 10.0, 0.5
        alpha_l = 1.0
        alpha = alpha_l / lmax
        u0 = (-2.2, 1.8)

        def run_methods(theta_deg: float) -> tuple[float, float, float]:
            rad = math.radians(theta_deg)
            c, s = math.cos(rad), math.sin(rad)

            def e2w(ux: float, uy: float) -> tuple[float, float]:
                return (c * ux - s * uy, s * ux + c * uy)

            def w2e(wx: float, wy: float) -> tuple[float, float]:
                return (c * wx + s * wy, -s * wx + c * wy)

            def loss(wx: float, wy: float) -> float:
                ux, uy = w2e(wx, wy)
                return 0.5 * (lmax * ux * ux + lmin * uy * uy)

            def grad(wx: float, wy: float) -> tuple[float, float]:
                ux, uy = w2e(wx, wy)
                return e2w(lmax * ux, lmin * uy)

            gd = list(e2w(*u0))
            mu = list(e2w(*u0))
            mu_m = [0.0, 0.0]
            ad = list(e2w(*u0))
            ad_m, ad_v = [0.0, 0.0], [0.0, 0.0]

            for k in range(40):
                gx, gy = grad(gd[0], gd[1])
                gd = [gd[0] - alpha * gx, gd[1] - alpha * gy]

                mgx, mgy = grad(mu[0], mu[1])
                mu_m = [0.7 * mu_m[0] + 0.3 * mgx, 0.7 * mu_m[1] + 0.3 * mgy]
                nrm = math.hypot(mu_m[0], mu_m[1]) + 1e-6
                mu = [mu[0] - 0.22 * alpha_l * mu_m[0] / nrm, mu[1] - 0.22 * alpha_l * mu_m[1] / nrm]

                agx, agy = grad(ad[0], ad[1])
                ad_m = [0.7 * ad_m[0] + 0.3 * agx, 0.7 * ad_m[1] + 0.3 * agy]
                ad_v = [0.9 * ad_v[0] + 0.1 * agx * agx, 0.9 * ad_v[1] + 0.1 * agy * agy]
                mhx, mhy = ad_m[0] / (1 - 0.7 ** (k + 1)), ad_m[1] / (1 - 0.7 ** (k + 1))
                vhx, vhy = ad_v[0] / (1 - 0.9 ** (k + 1)), ad_v[1] / (1 - 0.9 ** (k + 1))
                ad = [
                    ad[0] - 0.18 * alpha_l * mhx / (math.sqrt(vhx) + 1e-6),
                    ad[1] - 0.18 * alpha_l * mhy / (math.sqrt(vhy) + 1e-6),
                ]
            return loss(*gd), loss(*mu), loss(*ad)

        gd0, mu0, ad0 = run_methods(0.0)
        gd45, mu45, ad45 = run_methods(45.0)
        self.assertAlmostEqual(gd0, gd45, places=11)
        self.assertAlmostEqual(mu0, mu45, places=11)
        self.assertNotAlmostEqual(ad0, ad45, places=3)

    def test_bcrit_steps_monotone_nonincreasing(self) -> None:
        l1, l2, alpha, sigma, f_target = 1.0, 0.05, 1.2, 1.0, 0.03

        def steps_to_target(B: int) -> int:
            v1, v2 = 4.0, 36.0
            noise_term = ((sigma * sigma) / B) * (l1 + l2)
            for t in range(4000):
                if 0.5 * (l1 * v1 + l2 * v2) <= f_target:
                    return t
                num = l1 * l1 * v1 + l2 * l2 * v2
                den = l1 ** 3 * v1 + l2 ** 3 * v2 + noise_term
                lr = min(alpha, num / max(1e-12, den))
                v1 = (1.0 - lr * l1) ** 2 * v1 + (lr * lr * sigma * sigma) / B
                v2 = (1.0 - lr * l2) ** 2 * v2 + (lr * lr * sigma * sigma) / B
            return 4000

        steps = [steps_to_target(2 ** p) for p in range(11)]
        for a, b in zip(steps, steps[1:]):
            self.assertGreaterEqual(a, b)
        self.assertLess(steps[-1], steps[0])


if __name__ == "__main__":
    unittest.main()
"""


# =============================================================================
# 7. HYDRATION ENGINE
# =============================================================================

MANIFEST: dict[str, str] = {
    "GEMINI.md": GEMINI_MD,
    "SPECIFICATIONS.md": SPECIFICATIONS_MD,
    "SKILLS.md": SKILLS_MD,
    "myst.yml": MYST_YML,
    "pyproject.toml": PYPROJECT_TOML,
    "README.md": README_MD,
    "manuscript/00_two_cultures.md": MANUSCRIPT_CH00,
    "widgets/standalone/index.html": PORTAL_INDEX_HTML,
    "widgets/standalone/lab_03_rotated_geometry.html": LAB_03_HTML,
    "widgets/standalone/lab_02_phase_wsd.html": LAB_02_HTML,
    "tests/test_hydration_invariants.py": TEST_INVARIANTS_PY,
}


def hydrate(target: Path, force: bool = False) -> None:
    target = target.resolve()
    if target.exists() and any(target.iterdir()) and not force:
        print(f"[ABORT] Target directory is non-empty: {target}")
        print("        Re-run with --force to overwrite existing files.")
        sys.exit(1)

    target.mkdir(parents=True, exist_ok=True)
    for rel_path, content in MANIFEST.items():
        out_path = target / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Normalize to LF on Windows so Git diffs and MyST builds stay clean
        out_path.write_text(content.lstrip("\n"), encoding="utf-8", newline="\n")
        print(f"  [OK] {out_path.relative_to(target)}")

    print("\nHydration complete ->", target)
    print("Next steps (PowerShell):")
    print(f'  cd "{target}"')
    print("  python -m unittest discover -s tests -v")
    print(r"  start .\widgets\standalone\index.html")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hydrate the GCL-OPT-2026 Post-Rate Optimization Atlas workspace."
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=Path.cwd() / "gcl-opt-atlas",
        help="Destination directory (default: ./gcl-opt-atlas)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite files if target directory already exists.",
    )
    args = parser.parse_args()
    hydrate(args.target, force=args.force)


if __name__ == "__main__":
    main()
