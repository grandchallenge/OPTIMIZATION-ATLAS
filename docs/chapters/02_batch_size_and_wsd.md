# Chapter 2: Noise Scales, Critical Batch Size ($B_{\text{crit}}$) & WSD Phase Transitions

When a practitioner doubles the GPU cluster size and doubles the global batch size $B$, will training finish twice as fast? The answer depends entirely on which side of the **critical batch size** $B_{\text{crit}}$ the run currently sits.

Classical stochastic approximation bounds quote asymptotic rates like $O(\sigma / \sqrt{T})$ without distinguishing **wall-clock optimizer steps** $T$ from **total example/FLOP compute** $E = B \cdot T$. Modern pretraining lives on the Pareto frontier between $T(B)$ and $E(B)$—and that exact frontier also explains why **Warmup-Stable-Decay (WSD)** schedules outperform classical Cosine Annealing.

## Practitioner Mechanics & Diagnostics

1. **The Two-Regime Scaling Law:**
   Let $\Sigma = \mathrm{Cov}(g_i(w))$ be the per-example stochastic gradient covariance and $g = \nabla f(w)$ the true gradient. The empirical **gradient noise scale** (McCandlish et al., 2018) is:
   $$B_{\text{simple}} = \frac{\mathrm{tr}(\Sigma)}{\|\nabla f(w)\|_2^2}, \qquad B_{\text{noise}} = \frac{\mathrm{tr}(H \Sigma)}{g^\top H g}$$
   - **Noise-Dominated ($B \ll B_{\text{crit}}$):** Doubling $B$ halves gradient variance and roughly halves steps to target $T(B) \propto 1/B$, keeping total compute $E(B) = B \cdot T(B) \approx E_{\min}$ nearly constant. Perfect data-parallel scaling!
   - **Gradient-Dominated ($B \gg B_{\text{crit}}$):** Mini-batch gradients already match the full batch. Doubling $B$ barely reduces $T(B) \approx T_{\min}$, so total compute $E(B) = B \cdot T_{\min}$ grows linearly—burning GPUs for negligible wall-clock gain.
   - **The Critical Knee ($B \approx B_{\text{crit}}$):** Defined as the batch size where compute overhead reaches $E(B_{\text{crit}}) = 2 E_{\min}$ (trading $2\times$ compute for near-maximal wall-clock speed).
2. **Why $B_{\text{crit}}$ Grows During Training:**
   Early in training, $\|\nabla f(w)\|_2$ is large so $B_{\text{simple}}$ is small. As optimization progresses and the signal shrinks faster than stochastic variance $\mathrm{tr}(\Sigma)$, $B_{\text{simple}}$ climbs dramatically—which our live JAX micro-Transformer trace in Chapter 6 verifies directly (`14.8 -> 144.1`).
3. **Why WSD Beats Cosine Annealing:**
   At fixed step size $\alpha$, SGD rapidly drains fast (steep) eigenmodes and hits a stationary stochastic noise floor $F_\infty \propto \alpha \sigma^2 / B$. Cosine annealing begins decaying $\alpha_k$ immediately from step 0, prematurely starving the slow (flat) eigenmodes $\lambda_2 \ll \lambda_1$. **Warmup-Stable-Decay (WSD)** holds peak $\alpha$ throughout the stable plateau so flat modes drain at maximum speed, then applies a brief $1 - \sqrt{t}$ cooldown over the final 10–25% of steps to collapse the noise ball $F_\infty \to 0$—allowing arbitrary horizon extension without committing to $T$ up front!

## Interactive Lab 02: Critical Batch Size & WSD Phase Transitions

Open [Lab 02: Critical Batch Size ($B_{\text{crit}}$) & WSD Phase Transitions](../labs/lab_02_phase_wsd.html) to inspect the exact two-mode variance recursion and click any column on Panel B to snap batch size $B$ directly onto the compute frontier.

| Batch Regime | Deep-Link Preset | Wall-Clock Steps $T(B)$ | Compute Overhead $E(B)/E_{\min}$ | Operational Prescription |
| :--- | :--- | :--- | :--- | :--- |
| **Noise-Dominated** | `B=4, alpha=1.20, sigma=1.00` | High (variance-throttled) | $\approx 1.0\times$ (compute optimal) | Safe to scale GPUs & increase $B$ |
| **Critical Knee** | `B=16, alpha=1.20, sigma=1.00` | Balanced | $\approx 2.0\times E_{\min}$ | Sweet spot for frontier wall-clock vs. FLOPs |
| **Wasted Compute** | `B=512, alpha=1.20, sigma=1.00` | Saturated near $T_{\min}$ | $\gg 5\times E_{\min}$ | Reduce $B$ or raise step size / add momentum |
| **Near-Deterministic** | `B=1024, alpha=1.40, sigma=0.10` | Minimal | Dominated by curvature $\kappa$ | Geometry-bound; use preconditioning (Ch. 3) |


<div class="gcl-lab-embed">
  <div class="gcl-lab-embed__bar">
    <span>Interactive Instrument &middot; Lab 02: Critical Batch Size & WSD Phase Transitions</span>
    <a class="gcl-lab-embed__cta" href="../../labs/lab_02_phase_wsd.html" target="_blank" rel="noopener">Open Full-Screen Instrument &nearr;</a>
  </div>
  <iframe src="../../labs/lab_02_phase_wsd.html" title="Lab 02: Critical Batch Size & WSD Phase Transitions" loading="lazy"></iframe>
</div>

??? note "Proof Drawer: Exact Two-Mode Variance Recursion, $F_\infty$ & Unbiased $B_{\text{simple}}$"
    ### 1. Exact Two-Mode SGD Variance Recursion (Lab 02 Kernel)
    Consider $f(w) = \frac{1}{2}(\lambda_1 w_1^2 + \lambda_2 w_2^2)$ with $\lambda_1 = 1.0, \lambda_2 = 0.05$ ($\kappa = 20$), initial second moments $v_{1,0} = 4.0, v_{2,0} = 36.0$ ($F_0 = 2.90$), and mini-batch gradient noise variance $\sigma^2 / B$ per coordinate. Taking $w_{k+1} = w_k - \alpha_k (\nabla f(w_k) + \xi_k)$ yields the **exact** deterministic recursion for $v_{j,k} = \mathbb{E}[w_{j,k}^2]$:

    $$v_{j,k+1} = (1 - \alpha_k \lambda_j)^2 v_{j,k} + \alpha_k^2 \frac{\sigma^2}{B}, \qquad F_k = \frac{1}{2}\sum_{j=1}^2 \lambda_j v_{j,k}$$

    ### 2. Closed-Form Stationary Noise Floor ($\alpha \lambda_1 < 2$)
    Setting $v_{j,k+1} = v_{j,k} = v_{j,\infty}$ gives $(2\alpha\lambda_j - \alpha^2\lambda_j^2) v_{j,\infty} = \alpha^2 \sigma^2 / B$, hence:

    $$F_\infty = \frac{1}{2}\sum_{j=1}^2 \lambda_j v_{j,\infty} = \frac{\alpha \sigma^2}{2B}\left(\frac{1}{2 - \alpha\lambda_1} + \frac{1}{2 - \alpha\lambda_2}\right)$$

    Notice two critical laws: (i) $F_\infty$ scales linearly with $\alpha / B$, which is why WSD's cooldown collapses the noise ball, and (ii) as $\alpha \lambda_1 \to 2^-$, $F_\infty$ diverges hyperbolically at the $2/L$ stability cliff.

    ### 3. Exact Single-Step Optimal Step Size $\alpha_k^*(B)$
    Minimizing $F_{k+1}(\alpha)$ with respect to $\alpha \in [0, \alpha_{\max}]$ sets $\frac{dF_{k+1}}{d\alpha} = 0$, giving:

    $$\alpha_k^*(B) = \min\!\left(\alpha_{\max},\; \frac{\sum_{j=1}^2 \lambda_j^2 v_{j,k}}{\sum_{j=1}^2 \lambda_j^3 v_{j,k} + (\sigma^2 / B)\sum_{j=1}^2 \lambda_j}\right)$$

    Lab 02 Panel B integrates this exact recurrence for every $B \in \{2^0, \dots, 2^{10}\}$ until $F_k \le F_{\text{target}} = 0.03$, tracing the exact Pareto frontier $(T(B), E(B)/E_{\min})$ without any approximation.

    ### 4. Unbiased McCandlish Estimator (`opt_autopsy/noise_scale.py`)
    Given $M \ge 2$ independent microbatch gradients $g_1, \dots, g_M$ of size $b$ with sample mean $\bar{g} = \frac{1}{M}\sum_{i=1}^M g_i$:

    $$S_b = \frac{1}{M - 1}\sum_{i=1}^M \|g_i - \bar{g}\|_2^2 \implies \widehat{\mathrm{tr}(\Sigma)} = b \cdot S_b, \qquad \widehat{\|\nabla f\|_2^2} = \max\!\left(\|\bar{g}\|_2^2 - \frac{S_b}{M},\; \epsilon\right)$$

    Subtracting $S_b / M$ removes the upward variance bias in $\|\bar{g}\|_2^2$, guaranteeing $\mathbb{E}[\widehat{\mathrm{tr}(\Sigma)}] = \mathrm{tr}(\Sigma)$ and $\mathbb{E}[\|\bar{g}\|_2^2 - S_b/M] = \|\nabla f\|_2^2$ identically.

??? abstract "Epistemic Audit: Empirical Reality vs. Mathematical Scaffolding"
    - **(a) Holds Empirically in Deep Networks:** The linear-to-saturated batch-size Pareto frontier $E(B)/E_{\min} \approx 1 + B/B_{\text{crit}}$, the rapid growth of $B_{\text{simple}}$ during training, and WSD's ability to match or beat Cosine Annealing while allowing flexible cooldown timing all hold across language models from millions to hundreds of billions of parameters.
    - **(b) Mathematical Scaffolding:** Lab 02 assumes a static 2-mode quadratic with constant isotropic noise $\Sigma = \sigma^2 I$ and SGD without momentum or adaptive preconditioning. Under AdamW/Muon, the effective noise scale is weighted by the preconditioner, and heavy-tailed gradient noise can slightly shift the optimal batch-size scaling exponent.
    - **Falsification Switch:** Inspect the `Noise Scale (B_simple)` tab in [Lab 06](../labs/lab_06_autopsy.html) on `micro_swiglu_transformer` to verify empirically how $B_{\text{simple}}$ grows by nearly $10\times$ across just 40 training steps, crossing from $B > B_{\text{simple}}$ into the noise-dominated regime.
