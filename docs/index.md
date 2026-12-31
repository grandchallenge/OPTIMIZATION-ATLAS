<div class="gcl-kicker">Grand Challenge Labs &middot; SPEC-GCL-OPT-2026-01 &middot; Executable Monograph</div>

# The Post-Rate Optimization Atlas

**Mechanistic Laws, Phase Transitions, and Geometry in Modern Deep Learning**

Anchored on Mark Schmidt's ICML 2026 challenge (*"Is numerical optimization theory irrelevant to machine learning practice in 2026?"*), this open-source executable monograph replaces worst-case asymptotic rate tables with two physical coordinates—**Signal-to-Noise Regime ($B / B_{\text{crit}}$)** and **Preconditioning Geometry**—paired with six exact, zero-dependency interactive browser instruments and real JAX / Flax NNX Hessian telemetry.

<p>
  <a class="gcl-lab-embed__cta" href="labs/index.html" target="_blank" rel="noopener">Launch Full 6-Lab Interactive Portal &rarr;</a>
  &nbsp;
  <a class="gcl-lab-embed__cta" href="chapters/00_two_cultures/">Read Chapter 0: The Two Cultures &rarr;</a>
</p>

## Interactive Mathematical Instruments (Zero-CDN Standalone HTML)

Every instrument below executes exact closed-form recursions, analytical Hessian eigensolvers, cyclic Jacobi diagonalization, or real JAX / Flax NNX empirical telemetry live in your browser with bidirectional URL-hash state serialization.

<div class="gcl-card-grid">
  <div class="gcl-card">
    <div class="gcl-kicker">Lab 01 &middot; Chapter 1</div>
    <h3><a href="labs/lab_01_cliff.html">The 2/L Cliff, (L₀, L₁) Smoothness &amp; Clipping</a></h3>
    <p>Exact 2D coupled quartic landscape contrasting unclipped GD, gradient clipping, LR warmup, and the local 1/L(w_k) oracle across the 2/L frontier.</p>
  </div>
  <div class="gcl-card">
    <div class="gcl-kicker">Lab 02 &middot; Chapters 2 &amp; 6</div>
    <h3><a href="labs/lab_02_phase_wsd.html">Critical Batch Size (B_crit) &amp; WSD Transitions</a></h3>
    <p>Exact two-mode SGD variance recursion contrasting Constant LR, Cosine Annealing, and Warmup-Stable-Decay alongside the exact compute frontier.</p>
  </div>
  <div class="gcl-card">
    <div class="gcl-kicker">Lab 03 &middot; Chapters 1, 3 &amp; 4</div>
    <h3><a href="labs/lab_03_rotated_geometry.html">Rotated Geometry, Adam Trap &amp; Spectral Muon</a></h3>
    <p>O(2)-equivariant anisotropic valley isolating diagonal Adam rotation penalties, the 2/L cliff, and stochastic Newton noise amplification.</p>
  </div>
  <div class="gcl-card">
    <div class="gcl-kicker">Lab 04 &middot; Chapter 4</div>
    <h3><a href="labs/lab_04_arch.html">Architecture as Preconditioning (κ Collapse)</a></h3>
    <p>Depth-D Linear &amp; SwiGLU chain spectral eigensolver toggling Skip Connections, Pre-RMSNorm, and μP width scaling.</p>
  </div>
  <div class="gcl-card">
    <div class="gcl-kicker">Lab 05 &middot; Chapter 5</div>
    <h3><a href="labs/lab_05_stream.html">Finite-Sum vs. Infinite-Stream Data</a></h3>
    <p>Exact Gauss-Markov ERM floor and variance recursions comparing SVRG and SAG/SAGA against single-pass streaming SGD as n &rarr; &infin;.</p>
  </div>
  <div class="gcl-card">
    <div class="gcl-kicker">Lab 06 &middot; Chapters 0 &amp; 6</div>
    <h3><a href="labs/lab_06_autopsy.html">Empirical Telemetry Autopsy Viewer (JAX / NNX)</a></h3>
    <p>Client-side JSON viewer overlaying real JAX HVP Lanczos sharpness, B_simple noise scales, and optimizer alignment onto the phase plane.</p>
  </div>
</div>

## Monograph Table of Contents

| Chapter | Title | Core Mechanistic Law | Companion Lab |
| :--- | :--- | :--- | :--- |
| **Chapter 0** | [The Two Cultures & The Phase Plane](chapters/00_two_cultures.md) | Signal-to-Noise $\times$ Preconditioning Geometry | [Atlas Portal](labs/index.html) |
| **Chapter 1** | [Beyond Global $L$-Smoothness](chapters/01_local_smoothness_and_clipping.md) | $2/L$ Cliff, $(L_0, L_1)$ Walls, Clipping & Warmup | [Lab 01](labs/lab_01_cliff.html) |
| **Chapter 2** | [Noise Scales, $B_{\text{crit}}$ & WSD](chapters/02_batch_size_and_wsd.md) | Two-Mode Variance Floor $F_\infty$ & Cooldown | [Lab 02](labs/lab_02_phase_wsd.html) |
| **Chapter 3** | [Preconditioning Geometry](chapters/03_geometry_adam_muon.md) | Diagonal Rotation Penalty vs. Newton-Schulz Muon | [Lab 03](labs/lab_03_rotated_geometry.html) |
| **Chapter 4** | [Architecture as Preconditioning](chapters/04_architecture_as_preconditioning.md) | Residual $1/\sqrt{D}$, Pre-RMSNorm & $\mu$P Invariance | [Lab 04](labs/lab_04_arch.html) |
| **Chapter 5** | [Finite-Sum vs. Infinite-Stream](chapters/05_finite_sum_vs_streaming.md) | SVRG Snapshot Tax & Gauss-Markov ERM Floor | [Lab 05](labs/lab_05_stream.html) |
| **Chapter 6** | [The Post-Rate Manifesto](chapters/06_post_rate_manifesto.md) | 4-Diagnostic Live JAX Autopsy Protocol | [Lab 06](labs/lab_06_autopsy.html) |
