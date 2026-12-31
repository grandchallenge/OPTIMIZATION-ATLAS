# SPECIFICATIONS.md — SPEC-GCL-OPT-2026-01
**Project:** `gcl-opt-atlas` — *The Post-Rate Optimization Atlas*
**Pedagogical Anchor:** Mark Schmidt (ICML 2026), *"Is numerical optimization theory irrelevant to machine learning practice in 2026?"*

## 1. Unifying 2D Phase-Plane Coordinate System
All chapters and interactive labs map modern deep learning heuristics onto two orthogonal axes:
1. **Signal-to-Noise Axis ($B / B_{\text{crit}}$):** Gradient-Dominated (curvature limited, deterministic rules apply) vs. Noise-Dominated (mini-batch variance limited, schedule decay / averaging required).
2. **Geometry & Basis Axis:** Global $L$-smoothness $\to$ Local $(L_0, L_1)$ smoothness $\to$ Diagonal Preconditioning (Adam/SignGD) $\to$ Spectral Orthogonalization (Muon) & Architectural Preconditioning (Skip + RMSNorm + $\mu$P) vs. Inverse-Hessian (Newton).

## 2. Verified Mathematical Kernels (Labs 01–06 — All Shipped)

### 2.1 Lab 01: The $2/L$ Cliff, $(L_0, L_1)$ Non-Uniform Smoothness & Clipping (`lab_01_cliff.html`)
- **Objective:** Exact 2D coupled quartic landscape ($\lambda_{\min} = 0.25$):
  $$f(w_1, w_2) = \frac{1}{2}\left(L_0 w_1^2 + \lambda_{\min} w_2^2\right) + \frac{1}{4} L_1 \left(w_1^4 + \frac{1}{4} w_1^2 w_2^2\right)$$
- **Exact Analytical Hessian & Local Sharpness:**
  $$H_{11} = L_0 + 3 L_1 w_1^2 + \frac{1}{8} L_1 w_2^2, \quad H_{12} = \frac{1}{4} L_1 w_1 w_2, \quad H_{22} = \lambda_{\min} + \frac{1}{8} L_1 w_1^2$$
  $$\lambda_{\max}(H(w)) = \frac{H_{11} + H_{22} + \sqrt{(H_{11} - H_{22})^2 + 4 H_{12}^2}}{2}$$
- **Methods ($K = 60$ steps):** Unclipped GD ($w_{k+1} = w_k - \eta \nabla f$), Clipped GD ($\eta_{\text{eff}} = \eta \min(1, c / \|\nabla f\|_2)$), Linear LR Warmup GD ($\eta_k = \eta \min(1, (k+1)/K_{\text{warm}})$), and Local Curvature Oracle ($\eta_k = \min(\eta, 1 / \lambda_{\max}(H(w_k)))$).
- **URL Hash Schema:** `#eta=0.35&L0=2.00&L1=0.80&clip=2.50&warm=12&x0=-2.10&y0=1.60&vis=1111&theme=dark`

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

### 2.3 Lab 03: Rotated Geometry & Preconditioning (`lab_03_rotated_geometry.html`)
- **Objective:** $f(w) = \frac{1}{2} w^\top H(\theta) w$, where $H(\theta) = R(\theta)^\top \mathrm{diag}(\lambda_{\max}, \lambda_{\min}) R(\theta)$, $\lambda_{\max} = 10.0$, $\lambda_{\min} = 0.5$ ($\kappa = 20$).
- **Exact $O(2)$-Equivariant Anchoring:** Initial point $w_0(\theta) = R(\theta)^\top u_0$ ($u_0 = (-2.2, 1.8)$ default) and seeded standard normal noise $\xi_k(\theta) = R(\theta)^\top \zeta_k$ (deterministic Mulberry32 + Box-Muller). Ensures $f(w_0)$ is strictly constant across $\theta \in [0^\circ, 45^\circ]$, cleanly isolating basis-alignment failure in diagonal preconditioners.
- **Noisy Gradient:** $\tilde{g}_k = H(\theta) w_k + \sigma \xi_k(\theta)$.
- **Methods ($K = 40$ steps):** GD/SGD, Axis-Aligned Adam ($\beta_1=0.7, \beta_2=0.9, \epsilon=10^{-6}$), Spectral / Muon-Style Normalized Momentum ($O(2)$-equivariant), and Stochastic Newton ($H(\theta)^{-1} \tilde{g}_k$).
- **URL Hash Schema:** `#alphaL=1.00&theta=0&sigma=0.00&u0x=-2.20&u0y=1.80&vis=1111&theme=dark`

### 2.4 Lab 04: Architecture as Preconditioning (`lab_04_arch.html`)
- **Model:** Deterministic depth-$D$ ($D \in [1, 16]$), probe width $n = 12$ Linear or SwiGLU chain with analytical Pre-RMSNorm Jacobian $J_{\text{RMS}}(h) = \frac{1}{r}(I - \frac{h h^\top}{n r^2})$, analytical SwiGLU Jacobian, residual scaling $\alpha_{\text{res}} = 1/\sqrt{D}$ when Skip Connections are active, and $\mu$P vs. SP width-multiplier scaling $m \in \{1, 2, 4, 8, 16, 32\}$.
- **Exact Output-Space Gauss-Newton Operator & Eigensolver:**
  $$G_{\text{GN}} = \sum_{\ell=1}^D \alpha_{\text{res}}^2 \frac{\|u_{\ell-1}\|_2^2}{n} c_\ell(m) J_{D \leftarrow \ell} J_{D \leftarrow \ell}^\top$$
  diagonalized live via exact cyclic Jacobi rotations in float64 alongside end-to-end $J_{D \leftarrow 0} J_{D \leftarrow 0}^\top$ and layerwise cumulative $\kappa(J_{\ell \leftarrow 0})$.
- **URL Hash Schema:** `#D=8&gain=1.15&width=4&act=swiglu&skip=1&norm=1&mup=1&theme=dark`

### 2.5 Lab 05: Finite-Sum vs. Infinite-Stream Data (`lab_05_stream.html`)
- **Exact Gauss-Markov ERM Generalization Floor:** On $\lambda_1 = 1.0, \lambda_2 = 0.05$ with per-example noise $\sigma$ and Hessian heterogeneity $\tau$:
  $$R_{\text{ERM}}(n) = \frac{\sigma^2}{2n}\left(\frac{1}{\lambda_1} + \frac{1}{\lambda_2}\right), \qquad F_{\text{Bayes}}(n) = \frac{1}{2}\sum_{j=1}^2 \lambda_j \frac{v_{j,0}\,\mathrm{erm}_j}{v_{j,0} + \mathrm{erm}_j}$$
- **Methods at Fixed Compute Budget $C \in [300, 3000]$ across $n \in [20, 10^5]$:** Single-Pass Streaming SGD ($n = \infty$), Multi-Epoch Finite-Sum SGD, SVRG ($n$-eval snapshot tax + $2n$ inner evals/epoch), and SAG/SAGA ($O(nd)$ table with first-pass unseen fraction $1 - \min(1, c/n)$).
- **URL Hash Schema:** `#n=200&C=1200&sigma=1.00&tau=0.45&mode=pop&vis=1111&theme=dark`

### 2.6 Lab 06: Empirical Telemetry Autopsy Viewer (`lab_06_autopsy.html`)
- **Zero-Network Architecture:** Embeds the three JAX/Flax NNX JSON traces (`rotated_quadratic_45deg`, `micro_swiglu_mlp`, `micro_swiglu_transformer`) verbatim from `opt_autopsy/traces/*.json` (verified byte/dict-identical in `tests/test_hydration_invariants.py`) and supports client-side `FileReader` drag-and-drop for any Schema `v1.0.0` trace.
- **Phase-Plane Coordinates:** X-axis $\log_{10}(B / B_{\text{crit}})$ with vertical $B = B_{\text{crit}}$ boundary; Y-axis selectable among stability ($\eta \lambda_{\max}$ vs. $2/L$ cliff), step alignment ($\cos(\Delta w_k, -\nabla f)$), or effective condition spread ($\log_{10} \kappa_{\text{eff}}$).
- **URL Hash Schema:** `#preset=micro_swiglu_transformer&yAxis=stability&metric=loss_sharp&vis=111&theme=dark`

## 3. JAX Empirical Telemetry JSON Schema (`v1.0.0` — `opt_autopsy/`)
Validated by `opt_autopsy.export_telemetry.validate_telemetry_trace()` and `tests/test_opt_autopsy_golden.py`:
- **Top-Level Fields:** `schema_version` (`"1.0.0"`), `experiment_id`, `title`, `architecture`, `param_count`, `batch_size`, `total_steps`, `seed`, `runs`.
- **Per-Optimizer Run (`runs[name]`):** `optimizer`, `lr`, `config`, `checkpoints` (strictly increasing `step`, length $\ge 2$).
- **Per-Checkpoint Telemetry:** `step`, `loss`, `grad_norm`, `lr`, `lambda_max`, `top_eigenvalues`, `effective_condition_spread`, `b_simple`, `b_crit`, `grad_noise_trace`, `signal_to_noise`, `step_alignment`, `update_norm`, `alpha_times_lmax`.

## 4. Seven-Chapter Monograph Table (`manuscript/` & `myst.yml`)
| File | Title | Companion Lab(s) |
| :--- | :--- | :--- |
| `manuscript/00_two_cultures.md` | Chapter 0: The Two Cultures & The Phase Plane | Portal (`index.html`), Lab 06 |
| `manuscript/01_local_smoothness_and_clipping.md` | Chapter 1: Beyond Global $L$-Smoothness — The $2/L$ Cliff, $(L_0, L_1)$ Landscapes & Clipping | Lab 01, Lab 03 |
| `manuscript/02_batch_size_and_wsd.md` | Chapter 2: Noise Scales, Critical Batch Size ($B_{\text{crit}}$) & WSD Phase Transitions | Lab 02, `opt_autopsy/noise_scale.py` |
| `manuscript/03_geometry_adam_muon.md` | Chapter 3: Preconditioning Geometry — Diagonal Adam, Basis Rotation & Spectral Muon | Lab 03, `rotated_quadratic_45deg.json` |
| `manuscript/04_architecture_as_preconditioning.md` | Chapter 4: Architecture as Preconditioning — Residual Streams, RMSNorm & $\mu$P | Lab 04 |
| `manuscript/05_finite_sum_vs_streaming.md` | Chapter 5: Finite-Sum vs. Infinite-Stream Data — The Rise & Fall of Variance Reduction | Lab 05 |
| `manuscript/06_post_rate_manifesto.md` | Chapter 6: The Post-Rate Manifesto & Empirical Telemetry Protocol | Lab 06, `opt_autopsy/` |

## 5. Six-Lab Release Roadmap
| Gate | Labs & Deliverables | Status |
| :--- | :--- | :--- |
| **Gate 1 (`v0.1`)** | Hydrator, Governance Bundle, MyST Config, `lab_02_phase_wsd`, `lab_03_rotated_geometry`, Portal | **SHIPPED** |
| **Gate 2 (`v0.2`)** | `opt_autopsy/` JAX/Flax NNX HVP Lanczos & $B_{\text{crit}}$ telemetry + `lab_01_cliff`, `lab_04_arch` | **SHIPPED** |
| **Gate 3 (`v1.0`)** | `lab_05_stream`, `lab_06_autopsy`, full 7-chapter MyST Web Book + arXiv PDF export config | **SHIPPED** |
