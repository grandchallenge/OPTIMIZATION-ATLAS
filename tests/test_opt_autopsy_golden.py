"""Golden invariant tests for opt_autopsy JAX / Flax NNX telemetry (Gate 2)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from opt_autopsy.export_telemetry import (
    DEFAULT_TRACES_DIR,
    SCHEMA_VERSION,
    MicroSwiGLUMLP,
    RotatedQuadraticModel,
    validate_telemetry_trace,
)
from opt_autopsy.noise_scale import (
    estimate_noise_scale,
    estimate_noise_scale_from_gradients,
)
from opt_autopsy.spectral_lanczos import (
    exact_hessian_eigenvalues,
    lanczos_top_eigenvalues,
)


class _TinyTanhMLP(nnx.Module):
    """Small deterministic Flax NNX network whose dense Hessian is tractable for golden tests."""

    def __init__(self, d_in: int = 4, d_hid: int = 6, d_out: int = 2, *, rngs: nnx.Rngs):
        self.l1 = nnx.Linear(d_in, d_hid, rngs=rngs)
        self.l2 = nnx.Linear(d_hid, d_out, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.l2(jax.nn.tanh(self.l1(x)))


class TestOptAutopsyGolden(unittest.TestCase):
    def test_lanczos_lambda_max_matches_exact_jax_hessian_under_1e4(self) -> None:
        rng = np.random.default_rng(1234)
        x = jnp.asarray(rng.standard_normal((16, 4)), dtype=jnp.float32)
        y = jnp.asarray(rng.standard_normal((16, 2)), dtype=jnp.float32)
        model = _TinyTanhMLP(4, 6, 2, rngs=nnx.Rngs(7))

        def loss_fn(m: _TinyTanhMLP, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
            xb, yb = batch
            return 0.5 * jnp.mean((m(xb) - yb) ** 2)

        exact_eigs = exact_hessian_eigenvalues(model, loss_fn, (x, y))
        spec = lanczos_top_eigenvalues(
            model,
            loss_fn,
            (x, y),
            top_k=5,
            num_iters=32,
            seed=42,
        )

        exact_lmax = float(exact_eigs[0])
        rel_err = abs(spec.lambda_max - exact_lmax) / max(abs(exact_lmax), 1e-12)
        self.assertLess(
            rel_err,
            1e-4,
            f"Lanczos lambda_max={spec.lambda_max} vs exact={exact_lmax} (rel_err={rel_err:.2e})",
        )
        # Also verify top-3 eigenvalues match closely
        for idx in range(3):
            err_i = abs(spec.top_eigenvalues[idx] - float(exact_eigs[idx])) / max(
                abs(float(exact_eigs[idx])), 1e-12
            )
            self.assertLess(err_i, 5e-4, f"Top-{idx + 1} eigenvalue rel_err={err_i:.2e}")

    def test_lanczos_exact_on_rotated_quadratic(self) -> None:
        model = RotatedQuadraticModel(theta_deg=37.0, lmax=10.0, lmin=0.5)
        batch = jnp.zeros((4, 2), dtype=jnp.float32)

        def loss_fn(m: RotatedQuadraticModel, b: jax.Array) -> jax.Array:
            return m(b)

        spec = lanczos_top_eigenvalues(model, loss_fn, batch, top_k=2, num_iters=2, seed=0)
        self.assertAlmostEqual(spec.lambda_max, 10.0, places=4)
        self.assertAlmostEqual(spec.top_eigenvalues[1], 0.5, places=4)
        self.assertAlmostEqual(spec.effective_condition_spread, 20.0, places=3)

    def test_noise_scale_b_simple_exact_scaling_under_synthetic_noise(self) -> None:
        rng = np.random.default_rng(2026)
        dim = 64
        m_batches = 256
        mu = rng.standard_normal(dim)
        mu = mu / np.linalg.norm(mu) * 2.0  # ||mu||^2 = 4.0

        # Zero-mean unit-covariance standardized perturbations so sample mean == mu exactly
        z = rng.standard_normal((m_batches, dim))
        z = z - np.mean(z, axis=0, keepdims=True)
        # Rescale so sample per-coordinate variance is exact 1.0 (sum ||z_i||^2 / (M-1) = dim)
        cur_trace = float(np.sum(z * z) / (m_batches - 1))
        z = z * np.sqrt(dim / cur_trace)

        est_s1 = estimate_noise_scale_from_gradients(mu[None, :] + 1.0 * z, microbatch_size=1)
        est_s2 = estimate_noise_scale_from_gradients(mu[None, :] + 2.0 * z, microbatch_size=1)
        est_mu2 = estimate_noise_scale_from_gradients((2.0 * mu)[None, :] + 1.0 * z, microbatch_size=1)

        # Because z has exact zero sample mean, g_bar == mu; check unbiased estimator formula:
        # S_b = sigma^2 * dim, ||g||^2_unbiased = ||mu||^2 - S_b / M
        self.assertAlmostEqual(est_s1.grad_noise_trace, float(dim), places=8)
        self.assertAlmostEqual(est_s2.grad_noise_trace, 4.0 * float(dim), places=8)
        self.assertAlmostEqual(est_s2.grad_noise_trace / est_s1.grad_noise_trace, 4.0, places=8)

        # As M -> large, B_simple approaches dim * sigma^2 / ||mu||^2
        # Check exact ratio when comparing against analytical expectation within small finite-M bias
        expected_s1 = dim * 1.0 / (4.0 - dim / m_batches)
        expected_s2 = dim * 4.0 / (4.0 - 4.0 * dim / m_batches)
        expected_mu2 = dim * 1.0 / (16.0 - dim / m_batches)
        self.assertAlmostEqual(est_s1.b_simple, expected_s1, places=6)
        self.assertAlmostEqual(est_s2.b_simple, expected_s2, places=6)
        self.assertAlmostEqual(est_mu2.b_simple, expected_mu2, places=6)

        # Check Hessian-weighted B_noise = tr(H Sigma) / (g^T H g) with known H = diag(h)
        h_diag = np.linspace(0.5, 5.0, dim)
        est_h = estimate_noise_scale_from_gradients(
            mu[None, :] + 0.5 * z,
            microbatch_size=1,
            hvp_fn=lambda v: h_diag * v,
        )
        self.assertIsNotNone(est_h.b_noise_hessian)
        assert est_h.b_noise_hessian is not None
        self.assertGreater(est_h.b_noise_hessian, 0.0)

    def test_noise_scale_flax_nnx_module_integration(self) -> None:
        model = MicroSwiGLUMLP(d_in=8, d_hidden=12, d_out=2, rngs=nnx.Rngs(11))
        rng = np.random.default_rng(99)
        x = rng.standard_normal((32, 8)).astype(np.float32)
        y_clean = rng.standard_normal((32, 2)).astype(np.float32)
        y_noisy = y_clean + rng.normal(0.0, 2.0, size=y_clean.shape).astype(np.float32)

        def loss_fn(m: MicroSwiGLUMLP, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
            xb, yb = batch
            return 0.5 * jnp.mean((m(xb) - yb) ** 2)

        mb_clean = [(jnp.asarray(x[i : i + 4]), jnp.asarray(y_clean[i : i + 4])) for i in range(0, 32, 4)]
        mb_noisy = [(jnp.asarray(x[i : i + 4]), jnp.asarray(y_noisy[i : i + 4])) for i in range(0, 32, 4)]

        est_clean = estimate_noise_scale(model, loss_fn, mb_clean, microbatch_size=4)
        est_noisy = estimate_noise_scale(model, loss_fn, mb_noisy, microbatch_size=4)
        self.assertGreater(est_noisy.grad_noise_trace, est_clean.grad_noise_trace)
        self.assertGreater(est_clean.b_simple, 0.0)
        self.assertGreater(est_noisy.b_simple, 0.0)

    def test_exported_json_traces_conform_to_schema_and_invariants(self) -> None:
        expected_files = [
            "rotated_quadratic_45deg.json",
            "micro_swiglu_mlp.json",
            "micro_swiglu_transformer.json",
        ]
        for fname in expected_files:
            path = Path(DEFAULT_TRACES_DIR) / fname
            self.assertTrue(path.is_file(), f"Missing exported trace: {path}")
            raw_bytes = path.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes, f"CRLF found in {fname}; expected LF")
            data = json.loads(raw_bytes.decode("utf-8"))
            validate_telemetry_trace(data)
            self.assertEqual(data["schema_version"], SCHEMA_VERSION)
            for opt in ("sgd", "adamw", "muon"):
                self.assertIn(opt, data["runs"], f"Missing optimizer '{opt}' in {fname}")

            # Verify rotated quadratic exact lambda_max = 10.0 across checkpoints
            if fname == "rotated_quadratic_45deg.json":
                for opt in ("sgd", "adamw", "muon"):
                    lmax0 = data["runs"][opt]["checkpoints"][0]["lambda_max"]
                    self.assertAlmostEqual(lmax0, 10.0, places=3)


if __name__ == "__main__":
    unittest.main()
