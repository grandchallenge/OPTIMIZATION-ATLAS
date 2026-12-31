# Chapter 3: Preconditioning Geometry — Diagonal Adam, Basis Rotation & Spectral Muon

Why did **Adam** and **AdamW** dominate deep learning for a decade despite lacking better worst-case convex convergence rates than SGD—and why is **Muon** (orthogonalized momentum) now beating AdamW on large Transformer weight matrices?

The answer lies on the second axis of our phase plane: **Preconditioning Geometry & Basis Equivariance**. Every optimizer implicitly chooses a norm and a coordinate frame in which to measure "step size." When that coordinate frame aligns with the Hessian eigenbasis, diagonal preconditioning is magic. When the eigenbasis rotates away from the coordinate axes, diagonal methods lose invariance—and when stochastic noise enters, full inverse-Hessian methods ($H^{-1}$) explode.

## Practitioner Mechanics & Diagnostics

1. **SGD ($L_2$ Steepest Descent):**
   $w_{k+1} = w_k - \alpha \tilde{g}_k$ is strictly $O(d)$-equivariant (immune to basis rotation), but suffers severe zigzagging across ill-conditioned valleys ($\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$) and hits the hard $2/\lambda_{\max}$ stability cliff.
2. **Axis-Aligned Adam (Diagonal Preconditioning / Smoothed SignGD):**
   Dividing each coordinate by $\sqrt{\hat{v}_{k,i}} + \epsilon$ equalizes step lengths along the **standard coordinate axes**. When the Hessian is diagonal ($\theta = 0^\circ$), Adam rescales $\lambda_{\max}$ and $\lambda_{\min}$ identically and sprints straight to $w^*$. Rotate the exact same quadratic by $\theta = 45^\circ$ (keeping $f(w_0)$ and $\kappa$ identical!), and Adam's coordinate-wise second moment mixes $\lambda_{\max}$ and $\lambda_{\min}$ equally into both axes, destroying its preconditioning advantage and inducing a measurable **Rotation Penalty**.
3. **Stochastic Newton ($H^{-1}$ Preconditioning) Fails Under Noise:**
   Newton's step $w_{k+1} = w_k - \eta H^{-1} \tilde{g}_k$ eliminates ill-conditioning completely when $\sigma = 0$. Inject mini-batch noise $\sigma > 0$, however, and $H^{-1}$ multiplies noise along the flat eigenmode by $1/\lambda_{\min}$, inflating step variance by $\kappa^2$ relative to the steep direction! This is why naive second-order methods collapse in the noise-dominated regime.
4. **Spectral / Muon-Style Orthogonalization ($\mathrm{msign}(M)$):**
   Rather than inverting small eigenvalues (like Newton) or relying on coordinate axes (like Adam), **Muon** (Jordan, 2024; Bernstein & Newhouse, 2024) maps each 2D momentum matrix $M_k = U \Sigma V^\top$ to its nearest orthogonal polar factor $U V^\top$ via 5 fast **Newton-Schulz** iterations. In 2D vector form, this reduces to $O(2)$-equivariant normalized momentum $m_k / \|m_k\|_2$; for hidden weight matrices, it equalizes *all* singular directions simultaneously with exact rotational equivariance and **zero $1/\lambda_{\min}$ noise blowup**.

## Interactive Lab 03: Rotated Geometry & Stochastic Preconditioning

Open [Lab 03: Rotated Geometry, the $2/L$ Cliff & Stochastic Preconditioning](../labs/lab_03_rotated_geometry.html) to rotate the Hessian $\theta \in [0^\circ, 45^\circ]$ with exact $O(2)$-equivariant start/noise anchoring, verifying live that only Axis-Aligned Adam breaks rotational invariance.

| Diagnostic Scenario | Deep-Link Preset | GD / SGD | Axis-Aligned Adam | Spectral / Muon | Stochastic Newton |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Safe Aligned ($\theta=0^\circ$)** | `alphaL=1.00, theta=0, sigma=0.00` | Slow along $\lambda_{\min}$ | Fast diagonal sprint | Steady equivariant descent | Exact straight-line contraction |
| **2.1/L Stability Cliff** | `alphaL=2.10, theta=0, sigma=0.00` | **Diverges exponentially** | Bounded (adaptive scale) | Bounded (unit norm step) | Stable (clamped damping) |
| **45° Rotation Trap** | `alphaL=1.00, theta=45, sigma=0.00` | Identical to $\theta=0^\circ$ | **Degrades sharply (rotation penalty)** | **Identical to $\theta=0^\circ$** | Identical to $\theta=0^\circ$ |
| **Noise-Dominated** | `alphaL=1.00, theta=30, sigma=0.85` | Moderate noise ball | Moderate noise ball | Controlled bounded noise | **Amplifies noise by $1/\lambda_{\min}$** |


<div class="gcl-lab-embed">
  <div class="gcl-lab-embed__bar">
    <span>Interactive Instrument &middot; Lab 03: Rotated Geometry, 2/L Cliff & Preconditioning</span>
    <a class="gcl-lab-embed__cta" href="../../labs/lab_03_rotated_geometry.html" target="_blank" rel="noopener">Open Full-Screen Instrument &nearr;</a>
  </div>
  <iframe src="../../labs/lab_03_rotated_geometry.html" title="Lab 03: Rotated Geometry, 2/L Cliff & Preconditioning" loading="lazy"></iframe>
</div>

??? note "Proof Drawer: $O(2)$-Equivariance, Newton-Schulz Polar Factor & Noise Amplification"
    ### 1. Exact $O(2)$-Equivariant Anchoring (Lab 03 Kernel)
    Define $H(\theta) = R(\theta)^\top \mathrm{diag}(\lambda_{\max}, \lambda_{\min}) R(\theta)$ with $\lambda_{\max} = 10.0, \lambda_{\min} = 0.5$ ($\kappa = 20$), initial iterate $w_0(\theta) = R(\theta)^\top u_0$, and stochastic perturbation $\xi_k(\theta) = R(\theta)^\top \zeta_k$. Let $u_k = R(\theta) w_k$ be the iterate expressed in the eigenbasis.

    - **GD & Normalized Momentum (Muon 1D/2D):** Because $R(\theta)$ is orthogonal, $\nabla f(w_k) = R(\theta)^\top \Lambda u_k$ and $\|R(\theta)^\top m\|_2 = \|m\|_2$. Hence $u_k(\theta)$ is **identically independent of $\theta$** to floating-point machine precision ($< 10^{-11}$ in `tests/test_hydration_invariants.py`).
    - **Axis-Aligned Adam:** Adam applies the nonlinear diagonal operator $\mathcal{D}(g)_i = g_i / (\sqrt{v_i} + \epsilon)$ in the world frame. Since $\mathcal{D}$ does not commute with $R(\theta)$ for $\theta \notin \{0^\circ, 90^\circ\}$, $R(\theta) \mathcal{D}(R(\theta)^\top \tilde{g}_{\text{eig}}) \ne \mathcal{D}(\tilde{g}_{\text{eig}})$, breaking equivariance. At $\theta = 45^\circ$, both world coordinates observe identical expected squared gradients $\frac{1}{2}(\lambda_{\max}^2 u_1^2 + \lambda_{\min}^2 u_2^2)$, completely erasing Adam's ability to separate the steep and flat directions!

    ### 2. Five-Step Quintic Newton-Schulz Orthogonalization (`opt_autopsy/export_telemetry.py`)
    For a 2D momentum matrix $M \in \mathbb{R}^{m \times n}$ normalized to $X_0 = M / (\|M\|_F + \epsilon)$ (so singular values lie in $[0, 1]$), Muon iterates:

    $$X_{t+1} = a X_t + \left(b (X_t X_t^\top) + c (X_t X_t^\top)^2\right) X_t, \qquad (a, b, c) = (3.4445, -4.7750, 2.0315)$$

    Because $X_t = U \Sigma_t V^\top$ preserves singular vectors at every iteration, each singular value $\sigma_i \in (0, 1]$ evolves via the odd quintic map $p(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$, driving all nonzero singular values rapidly into $[0.7, 1.3]$ in 5 matmuls—producing an approximate polar factor $U V^\top$ with strict $O(m) \times O(n)$ left/right equivariance.

    ### 3. Stochastic Newton Variance Amplification
    For $\tilde{g}_k = H w_k + \sigma \xi_k$ with $\mathrm{Cov}(\xi_k) = I$, the single-step excess risk injected by stochastic Newton's noise term $-\eta H^{-1}\sigma \xi_k$ is:

    $$\mathbb{E}\!\left[\frac{1}{2}(\eta \sigma H^{-1}\xi_k)^\top H (\eta \sigma H^{-1}\xi_k)\right] = \frac{\eta^2 \sigma^2}{2}\,\mathrm{tr}(H^{-1}) = \frac{\eta^2 \sigma^2}{2}\left(\frac{1}{\lambda_{\max}} + \frac{1}{\lambda_{\min}}\right)$$

    Comparing against SGD's injected risk $\frac{\alpha^2 \sigma^2}{2}\mathrm{tr}(H)$, Newton's flat-direction variance scales inversely with $\lambda_{\min} \to 0$, explaining why un-damped $H^{-1}$ explodes in high-noise regimes.

??? abstract "Epistemic Audit: Empirical Reality vs. Mathematical Scaffolding"
    - **(a) Holds Empirically in Deep Networks:** On our genuine JAX 45° rotated quadratic trace (`rotated_quadratic_45deg.json`), AdamW stalls at loss `0.1138` while Muon reaches `0.00995` ($>11\times$ lower). More importantly, on our 1-layer Pre-RMSNorm SwiGLU micro-Transformer (`micro_swiglu_transformer.json`), Muon achieves the lowest cross-entropy loss (`1.2536`) ahead of AdamW (`1.3200`) and SGD (`1.4354`).
    - **(b) Mathematical Scaffolding:** Real neural network Hessians are neither strictly axis-aligned nor uniformly rotated—embedding tables, LayerNorm scales, and 1D biases often *are* approximately coordinate-aligned, which is why production Muon recipes apply Newton-Schulz strictly to 2D hidden weight matrices while retaining AdamW on embeddings, LM heads, and 1D parameters.
    - **Falsification Switch:** Drag $\theta$ between `0°` and `45°` and $\sigma$ between `0.00` and `0.85` in [Lab 03](../labs/lab_03_rotated_geometry.html), then compare `micro_swiglu_mlp.json` (where AdamW slightly edges Muon: `0.0200` vs. `0.0325`) against `micro_swiglu_transformer.json` (where Muon wins) in [Lab 06](../labs/lab_06_autopsy.html).
