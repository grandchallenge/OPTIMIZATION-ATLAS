"""Deterministic toy-to-micro-Transformer JAX/Flax NNX parity diagnostics & JSON trace exporter.

Compares SGD, AdamW, and Muon-style orthogonalized updates (Newton-Schulz 5-step polar
orthogonalization on 2D matrices, unit-norm normalized momentum on 1D vectors) across:
  1. ``rotated_quadratic_45deg`` — Exact 2D O(2)-rotated anisotropic quadratic (theta=45 deg).
  2. ``micro_swiglu_mlp`` — Flax NNX Pre-RMSNorm SwiGLU MLP with skip connection.
  3. ``micro_swiglu_transformer`` — Flax NNX 1-layer Pre-RMSNorm SwiGLU causal micro-Transformer.

Exports compact, schema-validated JSON traces to ``opt_autopsy/traces/``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from opt_autopsy.noise_scale import estimate_noise_scale
from opt_autopsy.spectral_lanczos import lanczos_top_eigenvalues

SCHEMA_VERSION = "1.0.0"
DEFAULT_TRACES_DIR = Path(__file__).resolve().parent / "traces"


# =============================================================================
# 1. CANONICAL MUON-STYLE ORTHOGONALIZED MOMENTUM (OPTAX GRADIENT TRANSFORMATION)
# =============================================================================

def newton_schulz_orthogonalize(g: jax.Array, steps: int = 5, eps: float = 1e-7) -> jax.Array:
    """5-step quintic Newton-Schulz polar orthogonalization for 2D matrices (Muon kernel).

    For 1D vectors (biases / RMSNorm scales / 2D-state vector), falls back to L2 unit
    normalization so every parameter leaf receives a basis-invariant normalized step.
    """
    if g.ndim < 2:
        return g / (jnp.linalg.norm(g) + eps)

    orig_shape = g.shape
    x = g.reshape(g.shape[0], -1) if g.ndim > 2 else g
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    # Normalize spectral/Frobenius scale to <= 1 before Newton-Schulz iteration
    x = x / (jnp.linalg.norm(x) + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        xx = x @ x.T
        b_mat = b * xx + c * (xx @ xx)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T
    # Match RMS scale sqrt(max(1, rows / cols)) so updates scale stably across rectangular layers
    rms_scale = math.sqrt(max(1.0, x.shape[0] / max(1, x.shape[1])))
    return (x * rms_scale).reshape(orig_shape)


def muon_optimizer(
    learning_rate: float,
    momentum: float = 0.85,
    weight_decay: float = 0.0,
    ns_steps: int = 5,
) -> optax.GradientTransformation:
    """Optax-compatible Muon-style orthogonalized momentum optimizer."""

    def init_fn(params: Any) -> Any:
        return jax.tree_util.tree_map(jnp.zeros_like, params)

    def update_fn(updates: Any, state: Any, params: Any = None) -> tuple[Any, Any]:
        new_m = jax.tree_util.tree_map(
            lambda m, g: momentum * m + (1.0 - momentum) * g,
            state,
            updates,
        )
        ortho = jax.tree_util.tree_map(
            lambda m: newton_schulz_orthogonalize(m, steps=ns_steps),
            new_m,
        )
        if weight_decay > 0.0 and params is not None:
            step = jax.tree_util.tree_map(
                lambda u, p: -learning_rate * (u + weight_decay * p),
                ortho,
                params,
            )
        else:
            step = jax.tree_util.tree_map(lambda u: -learning_rate * u, ortho)
        return step, new_m

    return optax.GradientTransformation(init_fn, update_fn)


# =============================================================================
# 2. FLAX NNX DIAGNOSTIC MODELS (TOY QUADRATIC -> SWIGLU MLP -> MICRO TRANSFORMER)
# =============================================================================

class _StaticBuffer(nnx.Variable):
    """Non-trainable JAX array buffer stored on an nnx.Module."""


class RotatedQuadraticModel(nnx.Module):
    """2D rotated quadratic objective f(w) = 0.5 * w^T H(theta) w with stochastic gradient noise."""

    def __init__(self, theta_deg: float = 45.0, lmax: float = 10.0, lmin: float = 0.5):
        rad = math.radians(theta_deg)
        c, s = math.cos(rad), math.sin(rad)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        u0 = np.array([-2.2, 1.8], dtype=np.float32)
        w0 = rot @ u0
        self.w = nnx.Param(jnp.asarray(w0, dtype=jnp.float32))
        self.h_mat = _StaticBuffer(jnp.asarray(rot @ np.diag([lmax, lmin]) @ rot.T, dtype=jnp.float32))

    def __call__(self, noise_batch: jax.Array) -> jax.Array:
        # noise_batch has shape (B, 2); linear perturbation g_noise = mean(noise_batch, axis=0)
        # gives exact Hessian H(theta) and noisy gradient H(theta) w + mean(noise_batch).
        w = self.w.value
        quad = 0.5 * jnp.dot(w, self.h_mat.value @ w)
        mean_noise = jnp.mean(noise_batch, axis=0)
        return quad + jnp.dot(w, mean_noise)


class RMSNorm(nnx.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        self.scale = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))
        self.eps = eps

    def __call__(self, x: jax.Array) -> jax.Array:
        rms = jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + self.eps)
        return (x / rms) * self.scale.value


class MicroSwiGLUMLP(nnx.Module):
    """Compact Pre-RMSNorm residual SwiGLU MLP for fast CPU JAX empirical telemetry."""

    def __init__(self, d_in: int = 12, d_hidden: int = 20, d_out: int = 4, *, rngs: nnx.Rngs):
        self.in_proj = nnx.Linear(d_in, d_in, use_bias=False, rngs=rngs)
        self.norm = RMSNorm(d_in)
        self.w_gate = nnx.Linear(d_in, d_hidden, use_bias=False, rngs=rngs)
        self.w_up = nnx.Linear(d_in, d_hidden, use_bias=False, rngs=rngs)
        self.w_down = nnx.Linear(d_hidden, d_in, use_bias=False, rngs=rngs)
        self.out_proj = nnx.Linear(d_in, d_out, use_bias=True, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        h = self.in_proj(x)
        u = self.norm(h)
        gated = jax.nn.silu(self.w_gate(u)) * self.w_up(u)
        h = h + 0.5 * self.w_down(gated)
        return self.out_proj(h)


class MicroSwiGLUTransformer(nnx.Module):
    """Miniature 1-layer Pre-RMSNorm causal SwiGLU Transformer for CPU next-token telemetry."""

    def __init__(
        self,
        vocab_size: int = 12,
        d_model: int = 12,
        d_ff: int = 16,
        n_heads: int = 2,
        seq_len: int = 6,
        *,
        rngs: nnx.Rngs,
    ):
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.tok_emb = nnx.Embed(vocab_size, d_model, rngs=rngs)
        self.pos_emb = nnx.Param(jax.random.normal(rngs.params(), (seq_len, d_model)) * 0.05)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nnx.Linear(d_model, 3 * d_model, use_bias=False, rngs=rngs)
        self.wo = nnx.Linear(d_model, d_model, use_bias=False, rngs=rngs)

        self.norm2 = RMSNorm(d_model)
        self.w_gate = nnx.Linear(d_model, d_ff, use_bias=False, rngs=rngs)
        self.w_up = nnx.Linear(d_model, d_ff, use_bias=False, rngs=rngs)
        self.w_down = nnx.Linear(d_ff, d_model, use_bias=False, rngs=rngs)

        self.norm_f = RMSNorm(d_model)
        self.lm_head = nnx.Linear(d_model, vocab_size, use_bias=False, rngs=rngs)

    def __call__(self, tokens: jax.Array) -> jax.Array:
        bsz, seq = tokens.shape
        x = self.tok_emb(tokens) + self.pos_emb.value[:seq][None, :, :]

        # Causal Multi-Head Self-Attention
        u = self.norm1(x)
        qkv = self.qkv(u).reshape(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        scores = jnp.einsum("bshd,bthd->bhst", q, k) / math.sqrt(self.head_dim)
        mask = jnp.tril(jnp.ones((seq, seq), dtype=jnp.bool_))
        scores = jnp.where(mask[None, None, :, :], scores, -1e9)
        attn = jax.nn.softmax(scores, axis=-1)
        out = jnp.einsum("bhst,bthd->bshd", attn, v).reshape(bsz, seq, self.d_model)
        x = x + 0.5 * self.wo(out)

        # SwiGLU FFN
        u2 = self.norm2(x)
        ff = self.w_down(jax.nn.silu(self.w_gate(u2)) * self.w_up(u2))
        x = x + 0.5 * ff

        return self.lm_head(self.norm_f(x))


# =============================================================================
# 3. TELEMETRY RUNNER & SCHEMA VALIDATOR
# =============================================================================

REQUIRED_TOP_KEYS = {
    "schema_version",
    "experiment_id",
    "title",
    "architecture",
    "param_count",
    "batch_size",
    "total_steps",
    "seed",
    "runs",
}
REQUIRED_RUN_KEYS = {"optimizer", "lr", "config", "checkpoints"}
REQUIRED_CHECKPOINT_KEYS = {
    "step",
    "loss",
    "grad_norm",
    "lr",
    "lambda_max",
    "top_eigenvalues",
    "effective_condition_spread",
    "b_simple",
    "b_crit",
    "grad_noise_trace",
    "signal_to_noise",
    "step_alignment",
    "update_norm",
    "alpha_times_lmax",
}


def validate_telemetry_trace(trace: dict[str, Any]) -> None:
    """Validate that a telemetry trace conforms strictly to GCL-OPT-2026 schema v1.0.0."""
    missing_top = REQUIRED_TOP_KEYS - set(trace.keys())
    if missing_top:
        raise ValueError(f"Trace missing top-level keys: {sorted(missing_top)}")
    if trace["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unexpected schema_version: {trace['schema_version']}")
    if not isinstance(trace["runs"], dict) or not trace["runs"]:
        raise ValueError("Trace 'runs' must be a non-empty mapping.")

    for opt_name, run in trace["runs"].items():
        missing_run = REQUIRED_RUN_KEYS - set(run.keys())
        if missing_run:
            raise ValueError(f"Run '{opt_name}' missing keys: {sorted(missing_run)}")
        ckpts = run["checkpoints"]
        if not isinstance(ckpts, list) or len(ckpts) < 2:
            raise ValueError(f"Run '{opt_name}' must contain at least 2 checkpoints.")
        prev_step = -1
        for ckpt in ckpts:
            missing_c = REQUIRED_CHECKPOINT_KEYS - set(ckpt.keys())
            if missing_c:
                raise ValueError(f"Checkpoint in '{opt_name}' missing keys: {sorted(missing_c)}")
            if ckpt["step"] <= prev_step:
                raise ValueError(f"Non-increasing checkpoint steps in '{opt_name}'")
            prev_step = ckpt["step"]
            for num_key in (
                "loss",
                "grad_norm",
                "lr",
                "lambda_max",
                "effective_condition_spread",
                "b_simple",
                "b_crit",
                "grad_noise_trace",
                "signal_to_noise",
                "step_alignment",
                "update_norm",
                "alpha_times_lmax",
            ):
                val = ckpt[num_key]
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError(
                        f"Non-finite value for '{num_key}' in '{opt_name}' step {ckpt['step']}: {val}"
                    )
            if not isinstance(ckpt["top_eigenvalues"], list) or len(ckpt["top_eigenvalues"]) < 1:
                raise ValueError(f"Empty top_eigenvalues in '{opt_name}' step {ckpt['step']}")


def _run_optimizer_trace(
    model_factory: Callable[[], nnx.Module],
    loss_fn: Callable[[nnx.Module, Any], jax.Array],
    batch_sampler: Callable[[int], Any],
    eval_batch: Any,
    microbatches: list[Any],
    microbatch_size: int,
    batch_size: int,
    optimizer_name: str,
    tx: optax.GradientTransformation,
    lr: float,
    opt_config: dict[str, Any],
    total_steps: int,
    eval_every: int,
    lanczos_iters: int,
    top_k: int,
    seed: int,
) -> tuple[int, dict[str, Any]]:
    """Train one model copy and capture spectral + noise-scale + alignment telemetry."""
    model = model_factory()
    graphdef, params, rest = nnx.split(model, nnx.Param, ...)
    flat_init, _ = jax.flatten_util.ravel_pytree(params)
    param_count = int(flat_init.shape[0])
    opt_state = tx.init(params)

    def loss_and_grad_params(p: Any, batch: Any) -> tuple[jax.Array, Any]:
        def _l(pp: Any) -> jax.Array:
            m = nnx.merge(graphdef, pp, rest)
            return loss_fn(m, batch)

        return jax.value_and_grad(_l)(p)

    step_value_and_grad = jax.jit(loss_and_grad_params)
    eval_value_and_grad = jax.jit(loss_and_grad_params)

    checkpoints: list[dict[str, Any]] = []
    last_alignment = 1.0
    last_update_norm = 0.0

    def record_checkpoint(step: int, p: Any, align: float, upd_norm: float) -> None:
        merged = nnx.merge(graphdef, p, rest)
        eval_loss, eval_grad = eval_value_and_grad(p, eval_batch)
        flat_g, _ = jax.flatten_util.ravel_pytree(eval_grad)
        grad_norm = float(jnp.linalg.norm(flat_g))

        spec = lanczos_top_eigenvalues(
            merged,
            loss_fn,
            eval_batch,
            top_k=top_k,
            num_iters=lanczos_iters,
            seed=seed + step,
        )
        ns = estimate_noise_scale(
            merged,
            loss_fn,
            microbatches,
            microbatch_size=microbatch_size,
            compute_hessian_weighted=False,
        )
        snr_at_batch = float(
            ns.grad_norm_sq_unbiased / max(ns.grad_noise_trace / max(1, batch_size), 1e-12)
        )
        checkpoints.append(
            {
                "step": int(step),
                "loss": round(float(eval_loss), 6),
                "grad_norm": round(grad_norm, 6),
                "lr": float(lr),
                "lambda_max": round(float(spec.lambda_max), 6),
                "top_eigenvalues": [round(float(v), 6) for v in spec.top_eigenvalues],
                "effective_condition_spread": round(float(spec.effective_condition_spread), 4),
                "b_simple": round(float(ns.b_simple), 4),
                "b_crit": round(float(ns.b_crit), 4),
                "grad_noise_trace": round(float(ns.grad_noise_trace), 6),
                "signal_to_noise": round(snr_at_batch, 6),
                "step_alignment": round(float(align), 6),
                "update_norm": round(float(upd_norm), 6),
                "alpha_times_lmax": round(float(lr * spec.lambda_max), 6),
            }
        )

    record_checkpoint(0, params, 1.0, 0.0)

    for step in range(1, total_steps + 1):
        batch = batch_sampler(step)
        _, grads = step_value_and_grad(params, batch)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

        if step % eval_every == 0 or step == total_steps:
            flat_u, _ = jax.flatten_util.ravel_pytree(updates)
            flat_g, _ = jax.flatten_util.ravel_pytree(grads)
            u_norm = float(jnp.linalg.norm(flat_u))
            g_norm = float(jnp.linalg.norm(flat_g))
            if u_norm > 1e-12 and g_norm > 1e-12:
                last_alignment = float(jnp.dot(flat_u, -flat_g) / (u_norm * g_norm))
            else:
                last_alignment = 0.0
            last_update_norm = u_norm
            record_checkpoint(step, params, last_alignment, last_update_norm)

    run_payload = {
        "optimizer": optimizer_name,
        "lr": float(lr),
        "config": opt_config,
        "checkpoints": checkpoints,
    }
    return param_count, run_payload


def build_rotated_quadratic_trace(seed: int = 2026) -> dict[str, Any]:
    """Generate empirical JAX trace for 45-degree rotated anisotropic quadratic."""
    rng = np.random.default_rng(seed)
    theta_deg = 45.0
    batch_size = 8
    sigma = 0.65
    total_steps = 40
    eval_every = 4

    eval_batch = jnp.zeros((batch_size, 2), dtype=jnp.float32)
    microbatches = [
        jnp.asarray(rng.normal(0.0, sigma, size=(1, 2)), dtype=jnp.float32)
        for _ in range(16)
    ]
    step_batches = [
        jnp.asarray(rng.normal(0.0, sigma, size=(batch_size, 2)), dtype=jnp.float32)
        for _ in range(total_steps + 1)
    ]

    def loss_fn(m: RotatedQuadraticModel, b: jax.Array) -> jax.Array:
        return m(b)

    optimizers: list[tuple[str, optax.GradientTransformation, float, dict[str, Any]]] = [
        ("sgd", optax.sgd(learning_rate=0.14, momentum=0.0), 0.14, {"momentum": 0.0}),
        (
            "adamw",
            optax.adamw(learning_rate=0.18, b1=0.7, b2=0.9, weight_decay=0.0),
            0.18,
            {"b1": 0.7, "b2": 0.9, "weight_decay": 0.0},
        ),
        (
            "muon",
            muon_optimizer(learning_rate=0.18, momentum=0.7, weight_decay=0.0),
            0.18,
            {"momentum": 0.7, "ns_steps": 5},
        ),
    ]

    runs: dict[str, Any] = {}
    param_count = 0
    for name, tx, lr, cfg in optimizers:
        param_count, run_data = _run_optimizer_trace(
            model_factory=lambda: RotatedQuadraticModel(theta_deg=theta_deg),
            loss_fn=loss_fn,
            batch_sampler=lambda s: step_batches[s],
            eval_batch=eval_batch,
            microbatches=microbatches,
            microbatch_size=1,
            batch_size=batch_size,
            optimizer_name=name,
            tx=tx,
            lr=lr,
            opt_config=cfg,
            total_steps=total_steps,
            eval_every=eval_every,
            lanczos_iters=2,
            top_k=2,
            seed=seed,
        )
        runs[name] = run_data

    trace = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "rotated_quadratic_45deg",
        "title": "45-deg Rotated Anisotropic Quadratic (kappa=20, sigma=0.65)",
        "architecture": "RotatedQuadraticModel(d=2, theta=45deg)",
        "param_count": param_count,
        "batch_size": batch_size,
        "total_steps": total_steps,
        "seed": seed,
        "runs": runs,
    }
    validate_telemetry_trace(trace)
    return trace


def build_micro_swiglu_mlp_trace(seed: int = 2026) -> dict[str, Any]:
    """Generate empirical JAX/Flax NNX trace for a Pre-RMSNorm SwiGLU MLP."""
    rng = np.random.default_rng(seed)
    n_samples = 128
    d_in, d_hidden, d_out = 12, 20, 4
    batch_size = 16
    total_steps = 50
    eval_every = 5

    # Anisotropic input covariance (eigenvalue decay creates realistic Hessian condition spread)
    scales = np.geomspace(1.8, 0.25, d_in).astype(np.float32)
    q_mat, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    x_all = (rng.standard_normal((n_samples, d_in)) * scales) @ q_mat.T
    x_all = x_all.astype(np.float32)

    w_true = rng.standard_normal((d_in, d_out)).astype(np.float32) * 0.6
    w_nl = rng.standard_normal((d_in, d_out)).astype(np.float32) * 0.3
    y_all = (x_all @ w_true + 0.35 * np.tanh(x_all @ w_nl) + rng.normal(0.0, 0.08, (n_samples, d_out))).astype(
        np.float32
    )

    eval_batch = (jnp.asarray(x_all), jnp.asarray(y_all))
    micro_b = 8
    microbatches = [
        (jnp.asarray(x_all[i : i + micro_b]), jnp.asarray(y_all[i : i + micro_b]))
        for i in range(0, min(64, n_samples), micro_b)
    ]

    batch_indices = [rng.integers(0, n_samples, size=batch_size) for _ in range(total_steps + 1)]

    def batch_sampler(step: int) -> tuple[jax.Array, jax.Array]:
        idx = batch_indices[step]
        return jnp.asarray(x_all[idx]), jnp.asarray(y_all[idx])

    def loss_fn(model: MicroSwiGLUMLP, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
        xb, yb = batch
        preds = model(xb)
        return 0.5 * jnp.mean((preds - yb) ** 2)

    optimizers: list[tuple[str, optax.GradientTransformation, float, dict[str, Any]]] = [
        ("sgd", optax.sgd(learning_rate=0.12, momentum=0.9), 0.12, {"momentum": 0.9}),
        (
            "adamw",
            optax.adamw(learning_rate=0.03, b1=0.9, b2=0.999, weight_decay=0.01),
            0.03,
            {"b1": 0.9, "b2": 0.999, "weight_decay": 0.01},
        ),
        (
            "muon",
            muon_optimizer(learning_rate=0.03, momentum=0.85, weight_decay=0.01),
            0.03,
            {"momentum": 0.85, "weight_decay": 0.01, "ns_steps": 5},
        ),
    ]

    runs: dict[str, Any] = {}
    param_count = 0
    for name, tx, lr, cfg in optimizers:
        param_count, run_data = _run_optimizer_trace(
            model_factory=lambda: MicroSwiGLUMLP(d_in, d_hidden, d_out, rngs=nnx.Rngs(seed)),
            loss_fn=loss_fn,
            batch_sampler=batch_sampler,
            eval_batch=eval_batch,
            microbatches=microbatches,
            microbatch_size=micro_b,
            batch_size=batch_size,
            optimizer_name=name,
            tx=tx,
            lr=lr,
            opt_config=cfg,
            total_steps=total_steps,
            eval_every=eval_every,
            lanczos_iters=20,
            top_k=5,
            seed=seed,
        )
        runs[name] = run_data

    trace = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "micro_swiglu_mlp",
        "title": "Pre-RMSNorm Residual SwiGLU MLP (Anisotropic Regression)",
        "architecture": f"MicroSwiGLUMLP(d_in={d_in}, d_hidden={d_hidden}, d_out={d_out})",
        "param_count": param_count,
        "batch_size": batch_size,
        "total_steps": total_steps,
        "seed": seed,
        "runs": runs,
    }
    validate_telemetry_trace(trace)
    return trace


def build_micro_swiglu_transformer_trace(seed: int = 2026) -> dict[str, Any]:
    """Generate empirical JAX/Flax NNX trace for a 1-layer Pre-RMSNorm SwiGLU micro-Transformer."""
    rng = np.random.default_rng(seed)
    vocab_size = 12
    seq_len = 6
    n_seqs = 96
    batch_size = 16
    total_steps = 40
    eval_every = 5

    # Deterministic structured Markov / modular pattern task for next-token prediction
    tokens_all = np.zeros((n_seqs, seq_len + 1), dtype=np.int32)
    for i in range(n_seqs):
        start = int(rng.integers(0, vocab_size))
        stride = int(rng.choice([1, 2, 3]))
        for t in range(seq_len + 1):
            jitter = int(rng.choice([0, 0, 0, 1]))
            tokens_all[i, t] = (start + t * stride + jitter) % vocab_size

    x_all = tokens_all[:, :-1]
    y_all = tokens_all[:, 1:]
    eval_batch = (jnp.asarray(x_all[:48]), jnp.asarray(y_all[:48]))

    micro_b = 8
    microbatches = [
        (jnp.asarray(x_all[i : i + micro_b]), jnp.asarray(y_all[i : i + micro_b]))
        for i in range(0, 48, micro_b)
    ]
    batch_indices = [rng.integers(0, n_seqs, size=batch_size) for _ in range(total_steps + 1)]

    def batch_sampler(step: int) -> tuple[jax.Array, jax.Array]:
        idx = batch_indices[step]
        return jnp.asarray(x_all[idx]), jnp.asarray(y_all[idx])

    def loss_fn(model: MicroSwiGLUTransformer, batch: tuple[jax.Array, jax.Array]) -> jax.Array:
        xb, yb = batch
        logits = model(xb)
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, yb))

    optimizers: list[tuple[str, optax.GradientTransformation, float, dict[str, Any]]] = [
        ("sgd", optax.sgd(learning_rate=0.35, momentum=0.9), 0.35, {"momentum": 0.9}),
        (
            "adamw",
            optax.adamw(learning_rate=0.04, b1=0.9, b2=0.95, weight_decay=0.01),
            0.04,
            {"b1": 0.9, "b2": 0.95, "weight_decay": 0.01},
        ),
        (
            "muon",
            muon_optimizer(learning_rate=0.05, momentum=0.85, weight_decay=0.01),
            0.05,
            {"momentum": 0.85, "weight_decay": 0.01, "ns_steps": 5},
        ),
    ]

    runs: dict[str, Any] = {}
    param_count = 0
    for name, tx, lr, cfg in optimizers:
        param_count, run_data = _run_optimizer_trace(
            model_factory=lambda: MicroSwiGLUTransformer(
                vocab_size=vocab_size,
                d_model=12,
                d_ff=16,
                n_heads=2,
                seq_len=seq_len,
                rngs=nnx.Rngs(seed),
            ),
            loss_fn=loss_fn,
            batch_sampler=batch_sampler,
            eval_batch=eval_batch,
            microbatches=microbatches,
            microbatch_size=micro_b,
            batch_size=batch_size,
            optimizer_name=name,
            tx=tx,
            lr=lr,
            opt_config=cfg,
            total_steps=total_steps,
            eval_every=eval_every,
            lanczos_iters=18,
            top_k=5,
            seed=seed,
        )
        runs[name] = run_data

    trace = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "micro_swiglu_transformer",
        "title": "1-Layer Pre-RMSNorm SwiGLU Micro-Transformer (Next-Token Prediction)",
        "architecture": f"MicroSwiGLUTransformer(V={vocab_size}, d=12, ff=16, H=2, T={seq_len})",
        "param_count": param_count,
        "batch_size": batch_size,
        "total_steps": total_steps,
        "seed": seed,
        "runs": runs,
    }
    validate_telemetry_trace(trace)
    return trace


def export_all_traces(output_dir: Path | None = None, seed: int = 2026) -> list[Path]:
    """Generate and write all canonical JSON telemetry traces with UTF-8 LF encoding."""
    out_dir = DEFAULT_TRACES_DIR if output_dir is None else Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        build_rotated_quadratic_trace,
        build_micro_swiglu_mlp_trace,
        build_micro_swiglu_transformer_trace,
    ]
    written: list[Path] = []
    for builder in builders:
        trace = builder(seed=seed)
        path = out_dir / f"{trace['experiment_id']}.json"
        payload = json.dumps(trace, indent=2) + "\n"
        path.write_text(payload, encoding="utf-8", newline="\n")
        written.append(path)
    return written


if __name__ == "__main__":
    paths = export_all_traces()
    for p in paths:
        print(f"Exported telemetry trace: {p}")
