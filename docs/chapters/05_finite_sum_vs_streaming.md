# Chapter 5: Finite-Sum vs. Infinite-Stream Data — The Rise & Fall of Variance Reduction

Between 2012 and 2017, **variance-reduced stochastic methods**—SAG, SAGA, SVRG, and Katyusha—represented the crowning triumph of modern numerical optimization theory. For convex finite-sum empirical risk minimization (ERM),
$$\min_{w \in \mathbb{R}^d} \hat{R}_n(w) = \frac{1}{n}\sum_{i=1}^n f_i(w),$$
classical SGD converged only sublinearly at $O(1/T)$ because mini-batch gradient noise never vanished. By caching past gradients (SAG/SAGA) or computing periodic full-dataset snapshots (SVRG), variance-reduced methods restored **linear convergence** $O((n + \kappa)\log(1/\epsilon))$—turning $10^6$ iterations into $10^2$ on logistic regression and kernel benchmarks.

Yet in 2026, almost **zero** frontier foundation-model pretraining runs use SAG, SAGA, or SVRG. Why did one of optimization theory's cleanest breakthroughs vanish from large-scale deep learning?

## Practitioner Mechanics & Diagnostics

The answer is **not** merely non-convexity. Even on a **strictly convex quadratic**, variance reduction collapses the moment data scale crosses the **Single-Pass Streaming Horizon** ($n \ge C$, where $C$ is your total gradient evaluation budget):

1. **The SVRG Snapshot Tax ($n$ Evals Before Step 1):**
   SVRG must compute a full-dataset reference gradient $\nabla \hat{R}_n(\tilde{w})$ costing $n$ gradient evaluations before taking its very first variance-reduced update (and $3n$ total gradient evaluations per outer epoch). Whenever $n \ge C$ (single-pass LLM pretraining on trillions of tokens), SVRG spends **100% of its compute budget computing its initial snapshot and executes exactly zero parameter updates**.
2. **The SAG/SAGA Epoch-1 Barrier & $O(nd)$ Memory Wall:**
   SAG/SAGA avoids the full-pass stall by storing a table of $n$ per-example gradients, costing $O(nd)$ RAM—completely prohibitive when $n = 10^9$ sequences and $d = 10^{11}$ parameters. Worse, during the entire first epoch ($c < n$), every incoming example is **unseen**: its gradient is not yet in the table, so **zero variance cancellation occurs**! By the time SAG's table finally fills at $c = n$, a single-pass training run is already finished.
3. **The Gauss-Markov ERM Generalization Floor ($R_{\text{ERM}}(n)$):**
   Even when $n \ll C$ (classical multi-epoch finite-sum regime), driving empirical training loss $\hat{R}_n(w) - \hat{R}_n(\hat{w}_n)$ to $10^{-8}$ with SVRG only converges to the **empirical risk minimizer** $\hat{w}_n$, whose population (test) excess risk is permanently bounded by the finite-sample estimation floor:
   $$R_{\text{ERM}}(n) = \mathbb{E}[R(\hat{w}_n)] = \frac{\sigma^2}{2n}\left(\frac{1}{\lambda_1} + \frac{1}{\lambda_2}\right)$$
   At fixed compute budget $C$, spending every gradient evaluation on a **fresh unseen sample** (Single-Pass Streaming SGD) completely avoids ERM overfitting and strictly beats multi-epoch variance reduction on population risk!
4. **Where Variance Reduction Still Matters:**
   Flip the regime back to $n \ll C$ (small-sample scientific regression, tabular GLMs, RLHF reward heads on fixed curated preference datasets, or high-precision fine-tuning where $C / n \gg 5$), and SVRG/SAG immediately re-emerge as dominant empirical solvers.

## Interactive Lab 05: Finite-Sum vs. Infinite-Stream Data

Open [Lab 05: Finite-Sum vs. Infinite-Stream Data](../labs/lab_05_stream.html) to sweep dataset size $n \in [20, 100{,}000]$ at fixed compute budget $C$ and toggle between **Population (Test) Risk** and **Empirical (Train) Risk**.

| Data Regime | Deep-Link Preset | Epochs $C/n$ | Dominant Method | Failure Mechanism of Losers |
| :--- | :--- | :---: | :--- | :--- |
| **Classical Finite-Sum (Train)** | `n=80, C=1200, mode=emp` | $15.0\times$ | **SVRG / SAG** | SGD hits stochastic noise floor; SVRG/SAG converge linearly |
| **Classical Finite-Sum (Test)** | `n=80, C=1200, mode=pop` | $15.0\times$ | **Streaming SGD ($n=\infty$)** | All finite-sum methods hit the ERM floor $R_{\text{ERM}}(80) = 0.131$ |
| **Epoch-1 Crossover** | `n=1200, C=1200, mode=pop` | $1.0\times$ | **Streaming SGD** | SVRG finishes snapshot at $c=C$ (0 steps); SAG table barely fills |
| **LLM Infinite Stream** | `n=50000, C=1200, mode=pop` | $0.024\times$ | **Single-Pass Streaming SGD** | SVRG stalled at $F_0 = 2.90$; SAG gets 0% variance reduction |


<div class="gcl-lab-embed">
  <div class="gcl-lab-embed__bar">
    <span>Interactive Instrument &middot; Lab 05: Finite-Sum vs. Infinite-Stream Data</span>
    <a class="gcl-lab-embed__cta" href="../../labs/lab_05_stream.html" target="_blank" rel="noopener">Open Full-Screen Instrument &nearr;</a>
  </div>
  <iframe src="../../labs/lab_05_stream.html" title="Lab 05: Finite-Sum vs. Infinite-Stream Data" loading="lazy"></iframe>
</div>

??? note "Proof Drawer: Exact ERM Floor, Bias-Variance Decomposition & Variance-Reduction Recursions"
    ### 1. Exact Gauss-Markov Finite-Sample ERM Floor
    Consider the 2-mode population quadratic $R(w) = \frac{1}{2}\sum_{j=1}^2 \lambda_j w_j^2$ ($\lambda_1 = 1.0, \lambda_2 = 0.05$) with per-example noisy gradients $g_i(w) = H_i w + \xi_i$, $\mathbb{E}[H_i] = H$, $\mathbb{E}[\xi_i] = 0$, $\mathrm{Cov}(\xi_i) = \sigma^2 I$, and curvature heterogeneity $\mathbb{E}[\|(H_i - H) v\|^2] = \tau^2 \|v\|^2$.

    On a finite dataset of size $n$, the sample-average linear perturbation $\bar{\xi}_n = \frac{1}{n}\sum_{i=1}^n \xi_i$ has variance $\sigma^2 / n$ per coordinate, shifting the empirical risk minimizer to $\hat{w}_{n,j} = -\bar{\xi}_{n,j} / \lambda_j$. Hence the exact expected population risk of the converged ERM solution is:

    $$R_{\text{ERM}}(n) = \mathbb{E}\!\left[\frac{1}{2}\sum_{j=1}^2 \lambda_j \hat{w}_{n,j}^2\right] = \frac{\sigma^2}{2n}\left(\frac{1}{\lambda_1} + \frac{1}{\lambda_2}\right)$$

    ### 2. Exact Empirical vs. Population Risk Decomposition
    Let $a_{j,k} = \prod_{t=1}^k (1 - \alpha_t \lambda_j)$ be the mean contraction factor of any linear finite-sum recursion starting at $w_0$, and let $\delta_{j,k}$ be its accumulated algorithmic variance. Because $w_0$ and $\bar{\xi}_n$ are independent:

    $$\hat{F}_k^{\text{emp}} = \frac{1}{2}\sum_{j=1}^2 \lambda_j \left(a_{j,k}^2\left(v_{j,0} + \frac{\sigma^2}{n\lambda_j^2}\right) + \delta_{j,k}\right)$$

    $$F_k^{\text{pop}} = \frac{1}{2}\sum_{j=1}^2 \lambda_j \left(a_{j,k}^2 v_{j,0} + (1 - a_{j,k})^2 \frac{\sigma^2}{n\lambda_j^2} + \delta_{j,k}\right)$$

    Minimizing $a^2 v_0 + (1-a)^2 \mathrm{erm}$ over $a \in [0, 1]$ yields the **exact early-stopping Bayes ridge lower bound** $F_{\text{Bayes}}(n) = \frac{1}{2}\sum_j \lambda_j \frac{v_{j,0}\,\mathrm{erm}_j}{v_{j,0} + \mathrm{erm}_j} < R_{\text{ERM}}(n)$—explaining why early stopping slightly outperforms converged ERM on finite data (verified explicitly in `tests/test_hydration_invariants.py`).

    ### 3. Why SVRG Cancels Additive Noise Yet Stalls at $n \ge C$
    Inside each SVRG outer epoch (costing $n$ snapshot evals + $2n$ inner evals), the control variate $v_t = g_i(w_t) - g_i(\tilde{w}_s) + \nabla \hat{R}_n(\tilde{w}_s)$ cancels the additive noise $\xi_i$ identically: $\mathrm{Var}(v_t) = \tau^2 \|w_t - \tilde{w}_s\|_2^2 \to 0$ as $w_t, \tilde{w}_s \to \hat{w}_n$. However, no update occurs while $c < n$, creating the hard stalling cliff at $n = C$.

??? abstract "Epistemic Audit: Empirical Reality vs. Mathematical Scaffolding"
    - **(a) Holds Empirically in Deep Networks:** Single-pass token streaming ($C / n \lesssim 1$) renders multi-epoch control variates (SVRG/SAG/SAGA) strictly counterproductive in frontier LLM pretraining due to both the epoch-1 barrier and $O(nd)$ memory costs, whereas multi-epoch fine-tuning on small datasets can exhibit genuine finite-sum dynamics.
    - **(b) Mathematical Scaffolding:** Lab 05 models data augmentation, curriculum ordering, and mini-batch deduplication as i.i.d. draws from a static quadratic with fixed $\sigma, \tau$. In practice, multi-epoch training on high-quality curated subsets (e.g., 2–4 epochs on math/code corpora) can still improve LLM benchmarks when fresh high-quality data is scarce—precisely because real data quality is non-uniform across tokens!
    - **Falsification Switch:** Click across the single-pass horizon $n = C$ in Panel B of [Lab 05](../labs/lab_05_stream.html) and toggle `Metric: Population vs. Empirical Risk` to observe exactly where SVRG wins (small $n$, empirical risk) and where Streaming SGD wins (large $n$ or population risk).
