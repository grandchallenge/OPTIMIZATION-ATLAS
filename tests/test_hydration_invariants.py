import math
import re
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class TestOptAtlasInvariants(unittest.TestCase):
    def test_required_estate_files_exist(self) -> None:
        required = [
            "GEMINI.md",
            "SPECIFICATIONS.md",
            "SKILLS.md",
            "myst.yml",
            "pyproject.toml",
            "README.md",
            "manuscript/00_two_cultures.md",
            "manuscript/01_local_smoothness_and_clipping.md",
            "manuscript/02_batch_size_and_wsd.md",
            "manuscript/03_geometry_adam_muon.md",
            "manuscript/04_architecture_as_preconditioning.md",
            "manuscript/05_finite_sum_vs_streaming.md",
            "manuscript/06_post_rate_manifesto.md",
            "opt_autopsy/__init__.py",
            "opt_autopsy/spectral_lanczos.py",
            "opt_autopsy/noise_scale.py",
            "opt_autopsy/export_telemetry.py",
            "widgets/standalone/index.html",
            "widgets/standalone/lab_01_cliff.html",
            "widgets/standalone/lab_02_phase_wsd.html",
            "widgets/standalone/lab_03_rotated_geometry.html",
            "widgets/standalone/lab_04_arch.html",
            "widgets/standalone/lab_05_stream.html",
            "widgets/standalone/lab_06_autopsy.html",
        ]
        for rel in required:
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing hydrated artifact: {rel}")

    def test_widgets_have_zero_external_cdn_links_and_no_raw_latex(self) -> None:
        html_files = list((ROOT / "widgets" / "standalone").glob("*.html"))
        self.assertGreaterEqual(len(html_files), 5)
        for html_path in html_files:
            raw_bytes = html_path.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes, f"CRLF line endings found in {html_path.name}")
            text = raw_bytes.decode("utf-8")
            self.assertNotIn("http://", text, f"External HTTP link found in {html_path.name}")
            self.assertNotIn("https://", text, f"External HTTPS link found in {html_path.name}")
            body_only = text.split("<script>")[0]
            self.assertIsNone(
                re.search(r"\$[^$\n]+\$", body_only),
                f"Raw LaTeX dollar-math leak found in {html_path.name}",
            )

    def test_two_mode_variance_floor_matches_recursion(self) -> None:
        l1, l2 = 1.0, 0.05
        alpha, sigma, B = 1.2, 1.0, 16.0
        v1, v2 = 4.0, 36.0
        for _ in range(800):
            v1 = ((1.0 - alpha * l1) ** 2) * v1 + (alpha ** 2) * (sigma ** 2) / B
            v2 = ((1.0 - alpha * l2) ** 2) * v2 + (alpha ** 2) * (sigma ** 2) / B
        f_num = 0.5 * (l1 * v1 + l2 * v2)
        f_inf = 0.5 * (alpha * sigma * sigma / B) * (
            1.0 / (2.0 - alpha * l1) + 1.0 / (2.0 - alpha * l2)
        )
        self.assertAlmostEqual(f_num, f_inf, places=6)

    def test_rotation_invariance_and_adam_symmetry_breaking(self) -> None:
        lmax, lmin = 10.0, 0.5
        alpha_l = 1.0
        alpha = alpha_l / lmax
        u0 = (-2.2, 1.8)

        def run_methods(theta_deg: float) -> tuple[float, float, float]:
            rad = math.radians(theta_deg)
            c, s = math.cos(rad), math.sin(rad)

            def e2w(ux: float, uy: float) -> tuple[float, float]:
                return (c * ux - s * uy, s * ux + c * uy)

            def w2e(wx: float, wy: float) -> tuple[float, float]:
                return (c * wx + s * wy, -s * wx + c * wy)

            def loss(wx: float, wy: float) -> float:
                ux, uy = w2e(wx, wy)
                return 0.5 * (lmax * ux * ux + lmin * uy * uy)

            def grad(wx: float, wy: float) -> tuple[float, float]:
                ux, uy = w2e(wx, wy)
                return e2w(lmax * ux, lmin * uy)

            gd = list(e2w(*u0))
            mu = list(e2w(*u0))
            mu_m = [0.0, 0.0]
            ad = list(e2w(*u0))
            ad_m, ad_v = [0.0, 0.0], [0.0, 0.0]

            for k in range(40):
                gx, gy = grad(gd[0], gd[1])
                gd = [gd[0] - alpha * gx, gd[1] - alpha * gy]

                mgx, mgy = grad(mu[0], mu[1])
                mu_m = [0.7 * mu_m[0] + 0.3 * mgx, 0.7 * mu_m[1] + 0.3 * mgy]
                nrm = math.hypot(mu_m[0], mu_m[1]) + 1e-6
                mu = [mu[0] - 0.22 * alpha_l * mu_m[0] / nrm, mu[1] - 0.22 * alpha_l * mu_m[1] / nrm]

                agx, agy = grad(ad[0], ad[1])
                ad_m = [0.7 * ad_m[0] + 0.3 * agx, 0.7 * ad_m[1] + 0.3 * agy]
                ad_v = [0.9 * ad_v[0] + 0.1 * agx * agx, 0.9 * ad_v[1] + 0.1 * agy * agy]
                mhx, mhy = ad_m[0] / (1 - 0.7 ** (k + 1)), ad_m[1] / (1 - 0.7 ** (k + 1))
                vhx, vhy = ad_v[0] / (1 - 0.9 ** (k + 1)), ad_v[1] / (1 - 0.9 ** (k + 1))
                ad = [
                    ad[0] - 0.18 * alpha_l * mhx / (math.sqrt(vhx) + 1e-6),
                    ad[1] - 0.18 * alpha_l * mhy / (math.sqrt(vhy) + 1e-6),
                ]
            return loss(*gd), loss(*mu), loss(*ad)

        gd0, mu0, ad0 = run_methods(0.0)
        gd45, mu45, ad45 = run_methods(45.0)
        self.assertAlmostEqual(gd0, gd45, places=11)
        self.assertAlmostEqual(mu0, mu45, places=11)
        self.assertNotAlmostEqual(ad0, ad45, places=3)

    def test_bcrit_steps_monotone_nonincreasing(self) -> None:
        l1, l2, alpha, sigma, f_target = 1.0, 0.05, 1.2, 1.0, 0.03

        def steps_to_target(B: int) -> int:
            v1, v2 = 4.0, 36.0
            noise_term = ((sigma * sigma) / B) * (l1 + l2)
            for t in range(4000):
                if 0.5 * (l1 * v1 + l2 * v2) <= f_target:
                    return t
                num = l1 * l1 * v1 + l2 * l2 * v2
                den = l1 ** 3 * v1 + l2 ** 3 * v2 + noise_term
                lr = min(alpha, num / max(1e-12, den))
                v1 = (1.0 - lr * l1) ** 2 * v1 + (lr * lr * sigma * sigma) / B
                v2 = (1.0 - lr * l2) ** 2 * v2 + (lr * lr * sigma * sigma) / B
            return 4000

        steps = [steps_to_target(2 ** p) for p in range(11)]
        for a, b in zip(steps, steps[1:]):
            self.assertGreaterEqual(a, b)
        self.assertLess(steps[-1], steps[0])

    def test_lab01_l0_l1_wall_blowup_and_clipping_rescue(self) -> None:
        l0, l1, lmin = 2.0, 0.80, 0.25
        eta, clip_c, warm_steps = 0.35, 2.50, 12
        x0, y0 = -2.10, 1.60

        def loss(x: float, y: float) -> float:
            return 0.5 * (l0 * x * x + lmin * y * y) + 0.25 * l1 * (x ** 4 + 0.25 * x * x * y * y)

        def grad(x: float, y: float) -> tuple[float, float]:
            gx = l0 * x + l1 * (x ** 3) + 0.125 * l1 * x * y * y
            gy = lmin * y + 0.125 * l1 * x * x * y
            return gx, gy

        def lmax_exact(x: float, y: float) -> float:
            h11 = l0 + 3.0 * l1 * x * x + 0.125 * l1 * y * y
            h22 = lmin + 0.125 * l1 * x * x
            h12 = 0.25 * l1 * x * y
            return 0.5 * (h11 + h22 + math.hypot(h11 - h22, 2.0 * h12))

        # Verify analytical Hessian top eigenvalue matches finite-difference Hessian
        eps = 1e-6
        gx_p, gy_p = grad(x0 + eps, y0)
        gx_m, gy_m = grad(x0 - eps, y0)
        gx_yp, gy_yp = grad(x0, y0 + eps)
        gx_ym, gy_ym = grad(x0, y0 - eps)
        h_fd = np.array(
            [
                [(gx_p - gx_m) / (2 * eps), (gx_yp - gx_ym) / (2 * eps)],
                [(gy_p - gy_m) / (2 * eps), (gy_yp - gy_ym) / (2 * eps)],
            ]
        )
        fd_lmax = float(np.linalg.eigvalsh(0.5 * (h_fd + h_fd.T))[-1])
        self.assertAlmostEqual(lmax_exact(x0, y0), fd_lmax, places=5)

        # Verify initial sharpness > 2/eta while origin basin is stable
        self.assertGreater(eta * lmax_exact(x0, y0), 2.0)
        self.assertLess(eta * l0, 2.0)

        p_gd = [x0, y0]
        p_clip = [x0, y0]
        p_warm = [x0, y0]
        p_orc = [x0, y0]
        gd_diverged = False
        orc_losses = [loss(x0, y0)]

        for k in range(60):
            if not gd_diverged:
                gx, gy = grad(*p_gd)
                p_gd = [p_gd[0] - eta * gx, p_gd[1] - eta * gy]
                if not math.isfinite(p_gd[0]) or math.hypot(*p_gd) > 80.0:
                    gd_diverged = True

            gx, gy = grad(*p_clip)
            gn = math.hypot(gx, gy)
            sc = clip_c / gn if gn > clip_c else 1.0
            p_clip = [p_clip[0] - eta * sc * gx, p_clip[1] - eta * sc * gy]

            lr_w = eta * min(1.0, (k + 1) / warm_steps)
            gx, gy = grad(*p_warm)
            p_warm = [p_warm[0] - lr_w * gx, p_warm[1] - lr_w * gy]

            gx, gy = grad(*p_orc)
            lr_o = min(eta, 1.0 / lmax_exact(*p_orc))
            p_orc = [p_orc[0] - lr_o * gx, p_orc[1] - lr_o * gy]
            orc_losses.append(loss(*p_orc))

        self.assertTrue(gd_diverged, "Unclipped GD must diverge on (L0, L1) steep wall")
        self.assertLess(loss(*p_clip), 0.05, "Clipped GD must rescue convergence")
        self.assertLess(loss(*p_warm), 0.05, "LR Warmup GD must rescue convergence")
        self.assertLess(orc_losses[-1], 0.05, "Local 1/L(w_k) oracle must converge")
        for a, b in zip(orc_losses, orc_losses[1:]):
            self.assertGreaterEqual(a + 1e-12, b, "Local 1/L(w_k) oracle must descend monotonically")

    def test_lab04_architecture_preconditioning_and_mup_invariance(self) -> None:
        n = 12
        eps = 1e-6
        rng = np.random.default_rng(20260404)
        x0 = rng.standard_normal(n)
        x0 = x0 / np.sqrt(np.mean(x0 * x0))
        base_scale = 1.0 / math.sqrt(n)
        bank = [
            (
                rng.standard_normal((n, n)) * base_scale,
                rng.standard_normal((n, n)) * base_scale,
                rng.standard_normal((n, n)) * base_scale,
                rng.standard_normal((n, n)) * base_scale,
            )
            for _ in range(12)
        ]

        def rms_norm_and_jac(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            r = math.sqrt(float(np.mean(h * h)) + eps)
            out = h / r
            jac = (np.eye(n) - np.outer(h, h) / (n * r * r)) / r
            return out, jac

        def silu(z: np.ndarray) -> np.ndarray:
            return z / (1.0 + np.exp(-z))

        def silu_prime(z: np.ndarray) -> np.ndarray:
            s = 1.0 / (1.0 + np.exp(-z))
            return s * (1.0 + z * (1.0 - s))

        # Finite-difference check on analytical RMSNorm and SwiGLU Jacobians
        _, j_rms = rms_norm_and_jac(x0)
        h_fd = 1e-6
        for j in range(3):
            ej = np.zeros(n)
            ej[j] = h_fd
            out_p, _ = rms_norm_and_jac(x0 + ej)
            out_m, _ = rms_norm_and_jac(x0 - ej)
            np.testing.assert_allclose(j_rms[:, j], (out_p - out_m) / (2 * h_fd), atol=1e-6)

        def eval_gn_spectrum(
            depth: int, gain: float, width: int, act: str, skip: bool, norm: bool, mup: bool
        ) -> tuple[np.ndarray, float]:
            alpha_res = 1.0 / math.sqrt(depth) if skip else 1.0
            readout_fwd = 1.0 if mup else math.sqrt(width)
            h = x0.copy()
            layer_inputs = []
            layer_jacs = []
            for l in range(depth):
                W, Wg, Wu, Wd = bank[l]
                if norm:
                    u, j_norm = rms_norm_and_jac(h)
                else:
                    u, j_norm = h, None
                layer_inputs.append(u)
                eff_gain = gain * (readout_fwd if l == depth - 1 else 1.0)
                if act == "linear":
                    f_out = (eff_gain * W) @ u
                    j_block = eff_gain * W
                else:
                    g_pre = Wg @ u
                    u_pre = Wu @ u
                    sg = silu(g_pre)
                    f_out = eff_gain * (Wd @ (sg * u_pre))
                    mid = (silu_prime(g_pre) * u_pre)[:, None] * Wg + sg[:, None] * Wu
                    j_block = (eff_gain * Wd) @ mid
                j_pre = j_block @ j_norm if j_norm is not None else j_block
                a_mat = (np.eye(n) if skip else np.zeros((n, n))) + alpha_res * j_pre
                layer_jacs.append(a_mat)
                h = (h if skip else np.zeros(n)) + alpha_res * f_out

            back = [np.eye(n)] * depth
            for l in range(depth - 2, -1, -1):
                back[l] = back[l + 1] @ layer_jacs[l + 1]

            g_mat = np.zeros((n, n))
            for l in range(depth):
                u_norm_sq = float(np.dot(layer_inputs[l], layer_inputs[l])) / n
                lr_w = 1.0 if mup else (width if l == depth - 1 else 1.0 / math.sqrt(width))
                coeff = (alpha_res ** 2) * u_norm_sq * lr_w
                g_mat += coeff * (back[l] @ back[l].T)

            eigs = np.maximum(1e-14, np.linalg.eigvalsh(0.5 * (g_mat + g_mat.T))[::-1])
            kappa = float(eigs[0] / eigs[-1])
            return eigs, kappa

        _, kappa_bare = eval_gn_spectrum(10, 1.25, 4, "linear", skip=False, norm=False, mup=False)
        _, kappa_modern = eval_gn_spectrum(10, 1.25, 4, "linear", skip=True, norm=True, mup=True)
        self.assertGreater(
            kappa_bare / kappa_modern,
            10.0,
            f"Expected >=10x condition collapse: bare={kappa_bare:.2f}, modern={kappa_modern:.2f}",
        )

        # muP width invariance vs SP width drift
        eigs_mup_1, _ = eval_gn_spectrum(8, 1.15, 1, "swiglu", skip=True, norm=True, mup=True)
        eigs_mup_32, _ = eval_gn_spectrum(8, 1.15, 32, "swiglu", skip=True, norm=True, mup=True)
        np.testing.assert_allclose(eigs_mup_1, eigs_mup_32, rtol=1e-12, atol=1e-12)

        eigs_sp_1, _ = eval_gn_spectrum(8, 1.15, 1, "swiglu", skip=True, norm=True, mup=False)
        eigs_sp_32, _ = eval_gn_spectrum(8, 1.15, 32, "swiglu", skip=True, norm=True, mup=False)
        self.assertGreater(abs(eigs_sp_32[0] / eigs_sp_1[0] - 1.0), 1.0, "SP top eigenvalue must drift with width")

    def test_lab05_finite_sum_vs_infinite_stream_crossover(self) -> None:
        l1, l2 = 1.0, 0.05
        v1_0, v2_0 = 4.0, 36.0
        batch = 4
        budget_c = 1200
        sigma, tau = 1.0, 0.45

        def erm_floor(n: int) -> float:
            return 0.5 * ((sigma * sigma) / n) * (1.0 / l1 + 1.0 / l2)

        def sim_final(n: int, c_budget: int = budget_c) -> dict[str, tuple[float, float]]:
            s2, t2 = sigma * sigma, tau * tau
            erm1, erm2 = s2 / (n * l1 * l1), s2 / (n * l2 * l2)
            n_steps = c_budget // batch
            cool_start = int(0.75 * n_steps)

            # 1. Streaming SGD
            v1, v2 = v1_0, v2_0
            for s in range(n_steps):
                lr = 0.85
                if s >= cool_start:
                    prog = (s - cool_start) / max(1, n_steps - cool_start)
                    lr = 0.85 * (0.04 + 0.96 * (1.0 - math.sqrt(min(1.0, prog))))
                noise = (s2 + t2 * (v1 + v2)) / batch
                v1 = ((1.0 - lr * l1) ** 2) * v1 + lr * lr * noise
                v2 = ((1.0 - lr * l2) ** 2) * v2 + lr * lr * noise
            stream_risk = 0.5 * (l1 * v1 + l2 * v2)

            # 2. Finite-Sum SGD
            a1, a2, d1, d2 = 1.0, 1.0, 0.0, 0.0
            finite_fac = max(0.0, 1.0 - 1.0 / n)
            for s in range(n_steps):
                emp1 = a1 * a1 * (v1_0 + erm1) + d1
                emp2 = a2 * a2 * (v2_0 + erm2) + d2
                lr = 0.85
                if s >= cool_start:
                    prog = (s - cool_start) / max(1, n_steps - cool_start)
                    lr = 0.85 * (0.04 + 0.96 * (1.0 - math.sqrt(min(1.0, prog))))
                noise = (finite_fac / batch) * (s2 + t2 * (emp1 + emp2))
                a1 *= 1.0 - lr * l1
                a2 *= 1.0 - lr * l2
                d1 = ((1.0 - lr * l1) ** 2) * d1 + lr * lr * noise
                d2 = ((1.0 - lr * l2) ** 2) * d2 + lr * lr * noise
            fsgd_emp = 0.5 * (l1 * (a1 * a1 * (v1_0 + erm1) + d1) + l2 * (a2 * a2 * (v2_0 + erm2) + d2))
            fsgd_pop = 0.5 * (
                l1 * (a1 * a1 * v1_0 + ((1.0 - a1) ** 2) * erm1 + d1)
                + l2 * (a2 * a2 * v2_0 + ((1.0 - a2) ** 2) * erm2 + d2)
            )

            # 3. SVRG
            a1, a2, d1, d2 = 1.0, 1.0, 0.0, 0.0
            sa1, sa2, sd1, sd2 = 1.0, 1.0, 0.0, 0.0
            lr_vr = 0.65 / (1.0 + 0.5 * t2)
            epoch_evals = 3 * n
            for s in range(n_steps):
                c_start, c_end = s * batch, (s + 1) * batch
                inner_budget = 0
                cur = c_start
                while cur < c_end:
                    in_ep = cur % epoch_evals
                    if in_ep < n:
                        if in_ep == 0:
                            sa1, sa2, sd1, sd2 = a1, a2, d1, d2
                        cur += min(c_end - cur, n - in_ep)
                    else:
                        take = min(c_end - cur, epoch_evals - in_ep)
                        inner_budget += take
                        cur += take
                if inner_budget > 0:
                    lr = lr_vr * (inner_budget / (2.0 * batch))
                    dist1 = ((a1 - sa1) ** 2) * (v1_0 + erm1) + d1 + sd1
                    dist2 = ((a2 - sa2) ** 2) * (v2_0 + erm2) + d2 + sd2
                    vr_noise = (t2 / batch) * (dist1 + dist2)
                    a1 *= 1.0 - lr * l1
                    a2 *= 1.0 - lr * l2
                    d1 = ((1.0 - lr * l1) ** 2) * d1 + lr * lr * vr_noise
                    d2 = ((1.0 - lr * l2) ** 2) * d2 + lr * lr * vr_noise
            svrg_emp = 0.5 * (l1 * (a1 * a1 * (v1_0 + erm1) + d1) + l2 * (a2 * a2 * (v2_0 + erm2) + d2))
            svrg_pop = 0.5 * (
                l1 * (a1 * a1 * v1_0 + ((1.0 - a1) ** 2) * erm1 + d1)
                + l2 * (a2 * a2 * v2_0 + ((1.0 - a2) ** 2) * erm2 + d2)
            )
            return {
                "stream": (stream_risk, stream_risk),
                "fsgd": (fsgd_pop, fsgd_emp),
                "svrg": (svrg_pop, svrg_emp),
            }

        # Classical finite-sum (n=80 << C=1200): SVRG beats finite-sum SGD on empirical risk,
        # finite-sample population risk is bounded below by the exact Bayes ridge floor, and
        # as C grows large SVRG converges to exact ERM floor R_ERM(n).
        res_small = sim_final(80)
        self.assertLess(res_small["svrg"][1], res_small["fsgd"][1])
        erm1_80 = (sigma * sigma) / (80 * l1 * l1)
        erm2_80 = (sigma * sigma) / (80 * l2 * l2)
        bayes_floor_80 = 0.5 * (
            l1 * (v1_0 * erm1_80) / (v1_0 + erm1_80)
            + l2 * (v2_0 * erm2_80) / (v2_0 + erm2_80)
        )
        self.assertGreaterEqual(res_small["svrg"][0], bayes_floor_80 - 1e-9)
        self.assertLess(res_small["stream"][0], res_small["svrg"][0])

        res_converged = sim_final(80, c_budget=4800)
        self.assertLess(res_converged["svrg"][1], 1e-3)
        self.assertAlmostEqual(res_converged["svrg"][0], erm_floor(80), delta=0.005)

        # Infinite-stream LLM regime (n=50000 >> C=1200): SVRG never completes its first snapshot
        # (loss remains at initial F0 = 2.90) while Single-Pass Streaming SGD achieves low risk.
        res_large = sim_final(50000)
        self.assertAlmostEqual(res_large["svrg"][0], 2.90, places=4)
        self.assertLess(res_large["stream"][0], 0.05)

    def test_lab06_bundled_traces_match_exported_json(self) -> None:
        import json

        lab06_text = (ROOT / "widgets" / "standalone" / "lab_06_autopsy.html").read_text(encoding="utf-8")
        m = re.search(r"const BUNDLED_TRACES = (\{.*?\});", lab06_text, flags=re.DOTALL)
        self.assertIsNotNone(m, "BUNDLED_TRACES JSON payload not found in lab_06_autopsy.html")
        assert m is not None
        bundled = json.loads(m.group(1))
        for trace_path in sorted((ROOT / "opt_autopsy" / "traces").glob("*.json")):
            disk = json.loads(trace_path.read_text(encoding="utf-8"))
            exp_id = disk["experiment_id"]
            self.assertIn(exp_id, bundled, f"Missing bundled trace '{exp_id}' in lab_06_autopsy.html")
            self.assertEqual(bundled[exp_id], disk, f"Bundled trace '{exp_id}' drifted from disk JSON")

    def test_myst_monograph_structure_and_lf_normalization(self) -> None:
        myst_bytes = (ROOT / "myst.yml").read_bytes()
        self.assertNotIn(b"\r\n", myst_bytes, "CRLF found in myst.yml")
        myst_text = myst_bytes.decode("utf-8")
        self.assertIn("format: pdf", myst_text)
        self.assertIn("template: book-theme", myst_text)

        toc_files = re.findall(r"-\s+file:\s+([^\s]+)", myst_text)
        self.assertEqual(len(toc_files), 7, f"Expected 7 TOC chapters in myst.yml, found {len(toc_files)}")
        for rel in toc_files:
            ch_path = ROOT / rel
            self.assertTrue(ch_path.is_file(), f"TOC chapter missing: {rel}")
            raw = ch_path.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {rel}")
            ch_text = raw.decode("utf-8")
            self.assertIn(":class: dropdown", ch_text, f"Missing dual-track dropdown admonition in {rel}")

        # Verify LF line endings across all Python & governance files we ship
        for pattern in ("opt_autopsy/*.py", "tests/*.py"):
            for fp in ROOT.glob(pattern):
                self.assertNotIn(b"\r\n", fp.read_bytes(), f"CRLF found in {fp}")

    def test_gcl_tokens_meet_wcag_aa_contrast_light_and_dark(self) -> None:
        def rel_lum(hex_color: str) -> float:
            h = hex_color.lstrip("#")
            rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
            lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
            return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

        def contrast(c1: str, c2: str) -> float:
            l1, l2 = sorted([rel_lum(c1), rel_lum(c2)], reverse=True)
            return (l1 + 0.05) / (l2 + 0.05)

        def parse_block(css_text: str, marker: str) -> dict[str, str]:
            idx = css_text.find(marker)
            self.assertGreaterEqual(idx, 0, f"Missing CSS block {marker}")
            start = css_text.find("{", idx)
            end = css_text.find("}", start)
            block = css_text[start + 1 : end]
            return dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})\s*;", block))

        for fname in ("lab_01_cliff.html", "lab_02_phase_wsd.html", "lab_03_rotated_geometry.html",
                      "lab_04_arch.html", "lab_05_stream.html", "lab_06_autopsy.html"):
            text = (ROOT / "widgets" / "standalone" / fname).read_text(encoding="utf-8")
            light = parse_block(text, '[data-theme="light"]')
            dark = parse_block(text, '[data-theme="dark"]')
            # Authentic grandchallenge.ai light archival anchors
            self.assertEqual(light["--bg"].lower(), "#f8f7f2")
            self.assertEqual(light["--ink"].lower(), "#11151b")
            self.assertEqual(light["--blue"].lower(), "#0647a6")

            for theme_name, tok in (("light", light), ("dark", dark)):
                checks = [
                    (tok["--ink"], tok["--bg"]),
                    (tok["--ink-muted"], tok["--bg"]),
                    (tok["--ink-dim"], tok["--bg"]),
                    (tok["--accent"], tok["--bg"]),
                    (tok["--c-gd"], tok["--bg-control"]),
                    (tok["--c-adam"], tok["--bg-control"]),
                    (tok["--c-muon"], tok["--bg-control"]),
                    (tok["--c-newton"], tok["--bg-control"]),
                    (tok["--c-ref"], tok["--bg-control"]),
                    (tok["--ok-ink"], tok["--ok-bg"]),
                    (tok["--mid-ink"], tok["--mid-bg"]),
                    (tok["--warn-ink"], tok["--warn-bg"]),
                ]
                for fg, bg in checks:
                    ratio = contrast(fg, bg)
                    self.assertGreaterEqual(
                        ratio,
                        4.5,
                        f"WCAG AA failure in {fname} ({theme_name}): {fg} on {bg} = {ratio:.2f}:1",
                    )


if __name__ == "__main__":
    unittest.main()
