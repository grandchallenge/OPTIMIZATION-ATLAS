# Empirical Telemetry & Verification (`opt_autopsy/`)

All analytical claims and browser kernels in *The Post-Rate Optimization Atlas* are backed by two layers of automated verification:

1. **Python Kernel Parity & Invariant Suite (`tests/test_hydration_invariants.py`):**
   - Exact floating-point parity checks for Labs 01–06 (analytical Hessians vs. finite differences, $O(2)$ equivariance vs. Adam symmetry breaking, two-mode variance floor $F_\infty$, Gauss-Newton $\mu$P width invariance, early-stopping Bayes floor vs. ERM floor, and verbatim Lab 06 bundled JSON parity).
   - Zero-CDN, zero-raw-LaTeX, LF line-ending, and WCAG AA ($\ge 4.5:1$) contrast verification across both Light and Dark `grandchallenge.ai` themes.
2. **JAX / Flax NNX Golden Telemetry Suite (`opt_autopsy/` & `tests/test_opt_autopsy_golden.py`):**
   - **`opt_autopsy/spectral_lanczos.py`:** Matrix-free forward-over-reverse HVP Lanczos with float64 Parlett-Scott double-pass reorthogonalization (verified to $< 10^{-4}$ relative error against exact `jax.hessian` on Flax NNX networks).
   - **`opt_autopsy/noise_scale.py`:** Unbiased McCandlish et al. (2018) estimator for $\mathrm{tr}(\Sigma)$, $\|\nabla f\|_2^2$, $B_{\text{simple}}$, and optional HVP curvature-weighted $B_{\text{noise}} = \mathrm{tr}(H\Sigma)/(g^\top H g)$.
   - **`opt_autopsy/export_telemetry.py`:** Deterministic SGD vs. AdamW vs. 5-step Newton-Schulz Muon traces across `rotated_quadratic_45deg`, `micro_swiglu_mlp`, and `micro_swiglu_transformer`.

## Reproducing Locally

```bash
# Regenerate all three JAX / Flax NNX JSON telemetry traces
python -m opt_autopsy.export_telemetry

# Sync MkDocs chapters and standalone labs
python scripts/sync_mkdocs_site.py

# Run complete Gate 1-3 parity + JAX golden test suites
python -m unittest discover -s tests -v
pytest -v

# Build strict MkDocs site
mkdocs build --strict
```

## Telemetry JSON Schema (`v1.0.0`)

Every trace in `opt_autopsy/traces/*.json` (and any custom local JSON dropped into [Lab 06](labs/lab_06_autopsy.html)) conforms to Schema `v1.0.0`:

- **Top-Level:** `schema_version`, `experiment_id`, `title`, `architecture`, `param_count`, `batch_size`, `total_steps`, `seed`, `runs`.
- **Per-Run (`runs[optimizer]`):** `optimizer`, `lr`, `config`, `checkpoints`.
- **Per-Checkpoint:** `step`, `loss`, `grad_norm`, `lr`, `lambda_max`, `top_eigenvalues`, `effective_condition_spread`, `b_simple`, `b_crit`, `grad_noise_trace`, `signal_to_noise`, `step_alignment`, `update_norm`, `alpha_times_lmax`.
