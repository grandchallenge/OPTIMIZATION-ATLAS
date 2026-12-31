# Chapter 4: Architecture as Preconditioning — Residual Streams, RMSNorm & $\mu$P

Classical optimization theory treats the objective function $f(w)$ as an immutable black box handed down by a user, asking the optimizer to invert whatever horrific condition number $\kappa(H)$ it inherits. Deep learning practice inverted this paradigm completely: **the single most effective preconditioner in modern machine learning is the neural architecture itself**.

Every major architectural milestone of the past decade—ResNet skip connections, Pre-LayerNorm / Pre-RMSNorm, SwiGLU gated blocks, and **Maximal Update Parameterization ($\mu$P)**—acts as an explicit spectral preconditioner on the network's layerwise Jacobian and Gauss-Newton curvature operator, collapsing $\kappa(G_{\text{GN}})$ by orders of magnitude *before* step zero.

## Practitioner Mechanics & Diagnostics

1. **Exponential Spectral Collapse in Bare Deep Chains:**
   Stacking $D$ unnormalized layers $h_\ell = W_\ell h_{\ell-1}$ multiplies per-layer singular values across depth: $\sigma_i(J_{D\leftarrow 0}) \approx \prod_{\ell=1}^D \sigma_i(W_\ell)$. Even with clean Gaussian initialization, random-matrix singular spreads compound exponentially in $D$: the largest singular value explodes (or smallest vanishes), driving the Gauss-Newton condition number $\kappa(G_{\text{GN}}) = \lambda_{\max}/\lambda_{\min}$ to $10^4\text{--}10^{10}$ by depth $D = 10$. No first-order optimizer can rescue an exponentially ill-conditioned chain.
2. **Skip Connections ($I + \frac{1}{\sqrt{D}} f_\ell$):**
   Adding a scaled residual identity path shifts every layer Jacobian to $A_\ell = I + \frac{1}{\sqrt{D}} J_{f_\ell}$. Eigenvalues cluster tightly around $1$, immediately eliminating exponential vanishing/explosion and collapsing $\kappa(G_{\text{GN}})$ by $10\times\text{--}1000\times$.
3. **Pre-RMSNorm Stabilization:**
   Applying $\mathrm{RMSNorm}(h) = h / \sqrt{\frac{1}{n}\|h\|_2^2 + \epsilon}$ before each block clamps layer input RMS strictly to $1.0$ across all depths $\ell = 1\dots D$, equalizing the norm weights $\|u_{\ell-1}\|_2^2$ inside the Gauss-Newton sum so no single deep layer swamps the curvature spectrum.
4. **$\mu$P Width Scaling vs. Standard Parameterization (SP):**
   In Standard Parameterization (SP), widening a network by a multiplier $m$ changes the relative curvature scale of readout layers versus hidden layers by factors of $m$, causing optimal learning rates tuned on a narrow proxy model to explode or stall on a $32\times$ wider target model. **Maximal Update Parameterization ($\mu$P)** (Yang et al., 2022) coordinates initialization scales and per-layer learning rates across input, hidden, and readout tensors so that feature norms, Jacobian singular values, and the effective Gauss-Newton spectrum remain **strictly width-invariant** as $m \to \infty$—enabling zero-shot hyperparameter transfer.

## Interactive Lab 04: Architecture as Preconditioning

Open [Lab 04: Architecture as Preconditioning](../labs/lab_04_arch.html) to toggle **Skip Connections**, **Pre-RMSNorm**, **$\mu$P Width Scaling**, and **Linear vs. SwiGLU** blocks live and watch the exact cyclic Jacobi eigensolver collapse $\kappa(G_{\text{GN}})$ in real time.

| Architectural Configuration | Deep-Link Preset | Signal RMS Propagation | Width $1\times \to 32\times$ Stability | Conditioning Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Bare Deep Chain** | `D=10, gain=1.25, skip=0, norm=0, mup=0` | Exponential growth/decay | Drifts severely | Extreme $\kappa(G_{\text{GN}}) \gg 10^3$ |
| **+ Skip Connections** | `D=10, gain=1.25, skip=1, norm=0, mup=0` | Stabilized via $1/\sqrt{D}$ | Readout still drifts | Massive initial $\kappa$ collapse |
| **Modern Pre-RMSNorm + Skip + $\mu$P** | `D=10, gain=1.25, width=8, act=swiglu, skip=1, norm=1, mup=1` | Clamped $O(1)$ at every layer | **Exact spectral invariance** | Tight, flat Gauss-Newton spectrum |
| **Wide 32x SP Drift** | `D=8, gain=1.15, width=32, act=swiglu, skip=1, norm=1, mup=0` | Readout blows up by $\sqrt{m}$ | **Severe SP curvature drift** | Optimal LR fails to transfer across width |


<div class="gcl-lab-embed">
  <div class="gcl-lab-embed__bar">
    <span>Interactive Instrument &middot; Lab 04: Architecture as Preconditioning</span>
    <a class="gcl-lab-embed__cta" href="../../labs/lab_04_arch.html" target="_blank" rel="noopener">Open Full-Screen Instrument &nearr;</a>
  </div>
  <iframe src="../../labs/lab_04_arch.html" title="Lab 04: Architecture as Preconditioning" loading="lazy"></iframe>
</div>

??? note "Proof Drawer: Exact Output-Space Gauss-Newton Operator, RMSNorm & SwiGLU Jacobians"
    ### 1. Exact Output-Space Gauss-Newton / NTK Dual Operator (Lab 04 Kernel)
    For a depth-$D$ network $h_D(x_0; \theta)$ with layer outputs $z_\ell = W_\ell u_{\ell-1}$, parameter-space Gauss-Newton curvature $J_\theta^\top J_\theta$ shares the **exact same nonzero eigenvalues** as the $n \times n$ output-space Gram matrix $G_{\text{GN}} = J_\theta J_\theta^\top$. Because $\frac{\partial z_\ell}{\partial W_\ell} = u_{\ell-1}^\top \otimes I_n$, each layer contributes:

    $$\left(\frac{\partial h_D}{\partial W_\ell}\right)\left(\frac{\partial h_D}{\partial W_\ell}\right)^\top = \|u_{\ell-1}\|_2^2 \, J_{D \leftarrow \ell} J_{D \leftarrow \ell}^\top, \qquad J_{D \leftarrow \ell} = A_D A_{D-1} \cdots A_{\ell+1}$$

    Summing across layers with residual scale $\alpha_{\text{res}} = 1/\sqrt{D}$ (when Skip is ON, else $1$) and width-scaling preconditioning factor $c_\ell(m)$ yields the exact symmetric positive semidefinite operator:

    $$G_{\text{GN}} = \sum_{\ell=1}^D \alpha_{\text{res}}^2 \, \frac{\|u_{\ell-1}\|_2^2}{n} \, c_\ell(m) \, J_{D \leftarrow \ell} J_{D \leftarrow \ell}^\top$$

    Under $\mu$P (`mup=true`), $c_\ell(m) \equiv 1$ and readout forward scaling stays $O(1)$, making the entire eigenvalue spectrum $\lambda_1(G_{\text{GN}}) \ge \dots \ge \lambda_n(G_{\text{GN}})$ strictly invariant across $m \in \{1, 2, 4, 8, 16, 32\}$ (verified to $10^{-12}$ relative tolerance in `tests/test_hydration_invariants.py`).

    ### 2. Exact Analytical Jacobians of Pre-RMSNorm & SwiGLU
    - **RMSNorm:** Let $r(h) = \sqrt{\frac{1}{n}\|h\|_2^2 + \epsilon}$ and $\mathrm{RMSNorm}(h) = h / r(h)$. Differentiating directly gives the exact projection-like Jacobian:

      $$J_{\text{RMS}}(h) = \frac{1}{r(h)}\left(I_n - \frac{h h^\top}{n\, r(h)^2}\right)$$

      Notice $J_{\text{RMS}}(h)$ annihilates radial norm perturbations along $h$ (up to $\epsilon$), preventing multiplicative radial explosion across depth.
    - **SwiGLU Gated Block:** For $f(u) = W_d \left(\mathrm{SiLU}(W_g u) \odot (W_u u)\right)$ with $\mathrm{SiLU}'(z) = \sigma(z)(1 + z(1 - \sigma(z)))$, the exact Jacobian is:

      $$J_{\text{SwiGLU}}(u) = W_d \left(\mathrm{diag}\!\left(\mathrm{SiLU}'(W_g u) \odot (W_u u)\right) W_g + \mathrm{diag}\!\left(\mathrm{SiLU}(W_g u)\right) W_u\right)$$

    Both analytical Jacobians are verified against central finite differences to $< 10^{-6}$ in `tests/test_hydration_invariants.py`.

??? abstract "Epistemic Audit: Empirical Reality vs. Mathematical Scaffolding"
    - **(a) Holds Empirically in Deep Networks:** Residual connections with depth-aware scaling, Pre-RMSNorm, and $\mu$P width scaling genuinely collapse initialization condition numbers and enable reliable learning-rate transfer across 10x–100x model widths in modern LLMs.
    - **(b) Mathematical Scaffolding:** Lab 04 evaluates the exact Gauss-Newton spectrum at a single initialization probe $x_0$ with fixed width $n = 12$ and analytical width-scaling multipliers $m$, omitting late-training feature learning, attention softmax entropy collapse, and cross-token sequence coupling.
    - **Falsification Switch:** Toggle `mup` OFF at `width = 32x` in [Lab 04](../labs/lab_04_arch.html) to inspect the SP curvature drift; then open [Lab 06](../labs/lab_06_autopsy.html) on `micro_swiglu_transformer` to measure how real HVP Lanczos sharpness $\lambda_{\max}$ evolves dynamically *after* initialization during training.
