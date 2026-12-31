# Chapter 6: The Post-Rate Manifesto & Empirical Telemetry Protocol

We began in Chapter 0 with Mark Schmidt's ICML 2026 provocation: *is numerical optimization theory irrelevant to machine learning practice in 2026?*

If "optimization theory" means proving ever-tighter worst-case asymptotic rates under global $L$-smoothness, bounded gradients, and static finite-sum assumptions, then practice has indeed outrun it. Every defining primitive of modern training—gradient clipping, WSD cooldowns, Muon spectral orthogonalization, Pre-RMSNorm, $\mu$P, and single-pass streaming—emerged precisely where classical rate assumptions broke down.

**Post-Rate Optimization Theory** replaces rate tables with **falsifiable mechanistic laws paired with live empirical telemetry**. Instead of asking *"what is the worst-case $O(1/T^p)$ rate of Optimizer X?"*, a post-rate engineer instruments four exact physical quantities on the actual neural network under training.

## The Four-Diagnostic Empirical Autopsy Protocol (`opt_autopsy/`)

The companion JAX / Flax NNX package `opt_autopsy/` implements four lightweight, matrix-free diagnostics that locate any real model directly on the GCL-OPT-2026 Phase Plane:

1. **Matrix-Free HVP Lanczos Sharpness (`opt_autopsy/spectral_lanczos.py`):**
   Computes the top-$k$ Hessian eigenvalues ($\lambda_{\max}$ / local sharpness $L_k$, top-$k$ spectrum, and effective condition spread $\kappa_{\text{eff}}$) using forward-over-reverse automatic differentiation (`jax.jvp(jax.grad(...))`) and Parlett-Scott double-pass full reorthogonalization. Tracking the dimensionless product $\eta_k \lambda_{\max}$ reveals immediately whether a run is safe ($< 1.5$), riding the Edge of Stability ($\approx 2.0$), or about to diverge ($> 2.0$).
2. **Unbiased Gradient Noise Scale & $B_{\text{crit}}$ (`opt_autopsy/noise_scale.py`):**
   Computes the unbiased McCandlish et al. (2018) covariance trace $\widehat{\mathrm{tr}(\Sigma)}$ and signal norm $\widehat{\|\nabla f\|_2^2}$ across microbatches to track $B_{\text{simple}}$, optional curvature-weighted $B_{\text{noise}} = \mathrm{tr}(H\Sigma)/(g^\top H g)$, and the phase coordinate $\log_{10}(B / B_{\text{crit}})$.
3. **Optimizer Step Alignment & Update Geometry (`opt_autopsy/export_telemetry.py`):**
   Records cosine step alignment $\cos(\Delta w_k, -\nabla f(w_k))$ and update norm $\|\Delta w_k\|_2$, diagnosing basis-rotation drift (where diagonal AdamW loses alignment on mixed eigenbases) versus spectral orthogonalization (Muon).
4. **Zero-Network Phase-Plane Autopsy Overlay (`widgets/standalone/lab_06_autopsy.html`):**
   Projects measured JSON telemetry traces (Schema `v1.0.0`) directly onto the analytic Phase Plane ($B / B_{\text{crit}}$ vs. $\eta \lambda_{\max}$, step alignment, or $\kappa_{\text{eff}}$), supporting both bundled JAX traces and client-side drag-and-drop inspection of custom training logs.

## Verified JAX / Flax NNX Empirical Autopsy Summary

All three canonical benchmarks exported deterministically via `python -m opt_autopsy.export_telemetry` (seed `2026`, verified in `tests/test_opt_autopsy_golden.py`) confirm the phase-plane predictions end-to-end:

| Experiment (`opt_autopsy/traces/`) | Params | Optimizer | Eval Loss ($0 \to T$) | HVP $\lambda_{\max}$ ($0 \to T$) | $B_{\text{simple}}$ ($0 \to T$) | Final Align $\cos(\Delta w, -g)$ | Key Mechanistic Takeaway |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`rotated_quadratic_45deg`** | 2 | **SGD** | `25.010 -> 0.0091` | `10.00 -> 10.00` | `0.001 -> 3.42` | `1.000` | Exact $O(2)$ invariance; matches Lanczos $\lambda_{\max}=10.0$ |
| *(45° rotated $\kappa=20, \sigma=0.65$)* | 2 | **AdamW** | `25.010 -> 0.1138` | `10.00 -> 10.00` | `0.001 -> 1.10` | `0.561` | **Rotation trap:** $12\times$ higher loss than SGD/Muon |
| | 2 | **Muon** | `25.010 -> 0.0100` | `10.00 -> 10.00` | `0.001 -> 1.89` | `0.660` | Restores basis equivariance; escapes 45° trap |
| **`micro_swiglu_mlp`** | 928 | **SGD** | `1.741 -> 0.1148` | `3.41 -> 3.26` | `8.96 -> 6.13` | `0.322` | Slow on anisotropic input covariance |
| *(Pre-RMSNorm SwiGLU MLP)* | 928 | **AdamW** | `1.741 -> 0.0200` | `3.41 -> 3.54` | `8.96 -> 14.35` | `0.202` | Lowest regression loss; $B_{\text{simple}}$ rises as signal drops |
| | 928 | **Muon** | `1.741 -> 0.0325` | `3.41 -> 3.21` | `8.96 -> 12.52` | `0.178` | Strong competitive conditioning via 5-step Newton-Schulz |
| **`micro_swiglu_transformer`** | 1,548 | **SGD** | `2.888 -> 1.4354` | `4.28 -> 1.66` | `14.78 -> 16.32` | `0.381` | Trails preconditioned optimizers on next-token cross-entropy |
| *(1-Layer Causal SwiGLU)* | 1,548 | **AdamW** | `2.888 -> 1.3200` | `4.28 -> 2.63` | `14.78 -> 128.02` | `0.311` | $B_{\text{simple}}$ jumps $8.7\times$ into noise-dominated floor |
| | 1,548 | **Muon** | `2.888 -> 1.2536` | `4.28 -> 4.01` | `14.78 -> 144.10` | `0.381` | **Lowest Transformer loss**; $B_{\text{simple}}$ surges $9.7\times$ |

## Interactive Lab 06: Empirical Telemetry Autopsy Viewer

Open [Lab 06: Empirical Telemetry Autopsy Viewer](../labs/lab_06_autopsy.html) to switch among the three bundled JAX traces, overlay SGD, AdamW, and Muon trajectories on the analytic Phase Plane, inspect top-$k$ Hessian spectra and $B_{\text{simple}}$ growth, or drag and drop your own Schema `v1.0.0` JSON trace locally with zero network calls.


<div class="gcl-lab-embed">
  <div class="gcl-lab-embed__bar">
    <span>Interactive Instrument &middot; Lab 06: Empirical Telemetry Autopsy Viewer (JAX / Flax NNX)</span>
    <a class="gcl-lab-embed__cta" href="../../labs/lab_06_autopsy.html" target="_blank" rel="noopener">Open Full-Screen Instrument &nearr;</a>
  </div>
  <iframe src="../../labs/lab_06_autopsy.html" title="Lab 06: Empirical Telemetry Autopsy Viewer (JAX / Flax NNX)" loading="lazy"></iframe>
</div>

??? note "Proof Drawer: HVP Lanczos Precision Guarantee & Telemetry Schema v1.0.0"
    ### 1. Matrix-Free Forward-Over-Reverse HVP & Full Reorthogonalization
    For any Flax NNX module split via `graphdef, params, rest = nnx.split(model, nnx.Param, ...)` and flattened to $w \in \mathbb{R}^d$, computing $H v = \nabla^2 f(w) v$ requires only one forward-mode Jacobian-vector product of the reverse-mode gradient:

    $$H v = \mathrm{jvp}(\nabla f, (w,), (v,))[1]$$

    This costs $O(1)$ gradient evaluations in time and $O(d)$ memory (never materializing the $d \times d$ Hessian). Maintaining the Krylov basis $\{q_1, \dots, q_m\}$ in float64 with **double-pass modified Gram-Schmidt reorthogonalization** prevents numerical loss of orthogonality even when the model runs in float32, matching exact dense `jax.hessian` top eigenvalues to **$< 10^{-4}$ relative error** (verified directly in `tests/test_opt_autopsy_golden.py`).

    ### 2. Telemetry JSON Schema (`v1.0.0`)
    Every file in `opt_autopsy/traces/*.json` (and every custom file accepted by Lab 06) validates against `validate_telemetry_trace()` with required top-level fields (`schema_version`, `experiment_id`, `title`, `architecture`, `param_count`, `batch_size`, `total_steps`, `seed`, `runs`) and per-checkpoint fields (`step`, `loss`, `grad_norm`, `lr`, `lambda_max`, `top_eigenvalues`, `effective_condition_spread`, `b_simple`, `b_crit`, `grad_noise_trace`, `signal_to_noise`, `step_alignment`, `update_norm`, `alpha_times_lmax`).

??? abstract "Epistemic Audit: Micro-Transformer CPU Parity vs. Frontier-Scale Reality"
    - **(a) Holds Empirically Across Scale:** The qualitative phase transitions observed in our 1,548-parameter SwiGLU micro-Transformer—specifically Muon outperforming AdamW and SGD on attention+SwiGLU blocks, `B_simple` surging by an order of magnitude as training leaves the initial gradient-dominated regime, and AdamW failing on the 45° rotated basis—mirror empirical findings at $10^8\text{--}10^{11}$ parameter scale.
    - **(b) Mathematical & Scale Scaffolding:** CPU micro-Transformer diagnostics run in float32 on small synthetic modular token sequences (`V=12, T=6`) with full-eval exact Lanczos over 40–50 steps. Frontier runs introduce BF16/FP8 quantization noise, distributed AllReduce communication overheads, dynamic batch-size ramp schedules, KV-cache attention sinks, and multi-trillion-token non-stationarity that can trigger late-training loss spikes absent in 50-step micro-models.
    - **Falsification Switch:** Export a JSON trace from your own JAX or PyTorch training loop conforming to Schema `v1.0.0` (documented in `SPECIFICATIONS.md`) and drop it directly into [Lab 06](../labs/lab_06_autopsy.html) to test whether your production run's $(\log_{10}(B/B_{\text{crit}}),\, \eta \lambda_{\max})$ trajectory obeys—or falsifies—the phase-plane boundaries.

## Closing Manifesto: Five Post-Rate Laws for Practitioners

1. **Measure local sharpness $\eta_k \lambda_{\max}$ before blaming the optimizer:** Divergence is a local $2/L(w_k)$ geometry event—guard it with warmup and clipping, not blind learning-rate halving.
2. **Track $B / B_{\text{crit}}$ to price your GPUs:** Never scale global batch size far past $B_{\text{simple}}$ without expecting linear FLOP waste; hold peak LR and cool down with WSD to collapse the noise floor.
3. **Match your preconditioner to your parameter basis:** Use diagonal adaptive scaling where coordinates align (embeddings, norms, 1D scales) and spectral orthogonalization (Muon) on 2D hidden matrices where eigenbases rotate.
4. **Precondition in the architecture first:** Residual scaling ($1/\sqrt{D}$), Pre-RMSNorm, and $\mu$P collapse $\kappa(G_{\text{GN}})$ more cheaply and reliably than any second-order optimizer.
5. **Respect your data horizon ($C / n$):** Never deploy multi-epoch variance reduction (SVRG/SAG) in single-pass streaming regimes ($n \ge C$), and never confuse empirical ERM minimization with population risk.
