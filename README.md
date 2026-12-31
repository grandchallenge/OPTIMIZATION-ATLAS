# GCL-OPT-2026: The Post-Rate Optimization Atlas

An interactive, open-source executable monograph from **Grand Challenge Labs (GCL)** bridging numerical optimization theory and modern deep learning practice—anchored on the mechanistic themes of Mark Schmidt's ICML 2026 tutorial (*"Is numerical optimization theory irrelevant to machine learning practice in 2026?"*).

## Immediate Zero-Install Preview (Windows Native)
No build step or server is required to run any of the six interactive labs:
1. Open `widgets\standalone\index.html` directly in Edge, Chrome, or Firefox.
2. Or launch any standalone instrument directly:
   - `widgets\standalone\lab_01_cliff.html` — **The $2/L$ Cliff, $(L_0, L_1)$ Non-Uniform Smoothness, Clipping & Warmup**
   - `widgets\standalone\lab_02_phase_wsd.html` — **Exact Two-Mode SGD Regimes, WSD Cooldown & Critical Batch Size ($B_{\text{crit}}$)**
   - `widgets\standalone\lab_03_rotated_geometry.html` — **Rotated Geometry, Diagonal Adam Penalty & Spectral Muon**
   - `widgets\standalone\lab_04_arch.html` — **Architecture as Preconditioning (Skip, Pre-RMSNorm, SwiGLU & $\mu$P)**
   - `widgets\standalone\lab_05_stream.html` — **Finite-Sum Variance Reduction (SVRG/SAG) vs. Infinite-Stream SGD**
   - `widgets\standalone\lab_06_autopsy.html` — **Empirical Telemetry Autopsy Viewer (JAX / Flax NNX Traces + Local JSON Drop)**

Every slider state, toggle, theme preference, and starting point serializes live into the URL hash for one-click deep linking.

## Regenerate JAX / Flax NNX Telemetry Traces
```powershell
python -m opt_autopsy.export_telemetry
```

## Run Full Verification Suite (Gate 1–3 Parity & JAX Golden Tests)
```powershell
python -m unittest discover -s tests -v
pytest -v
```

## Build 7-Chapter MyST Web Book & PDF (Optional)
```powershell
npm install -g mystmd
myst start
```
