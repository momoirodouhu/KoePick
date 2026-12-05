"""Preference Bayesian Optimization (PairwiseGP) and exploration state machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from koepick.voice_space import VoiceSpace

FeedbackType = Literal[
    "prefer_a",
    "prefer_b",
    "near_a",
    "near_b",
    "neither",
]


@dataclass
class _FittedGPState:
    """Cached posterior state of `PairwiseGPModel` for fast point/gradient queries."""

    observed_x: np.ndarray
    lengthscale: float
    prior_var: float
    alpha: np.ndarray  # (n,)
    M: np.ndarray  # (n, n) = K_inv - K_inv @ post_cov @ K_inv

    def predict_and_grad(self, x: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Return `(mean, std, grad_mean, grad_std)` at a single point `x` `(d,)`."""
        diff = x[None, :] - self.observed_x  # (n, d)
        sq = np.sum(diff**2, axis=1)  # (n,)
        inv_l2 = 1.0 / (self.lengthscale**2)
        k = self.prior_var * np.exp(-0.5 * sq * inv_l2)  # (n,)
        # dk/dx: (n, d)
        dk_dx = (-k[:, None] * inv_l2) * diff

        mean = float(k @ self.alpha)
        grad_mean = dk_dx.T @ self.alpha  # (d,)

        Mk = self.M @ k  # (n,)
        var = max(1e-8, float(self.prior_var - k @ Mk))
        std = float(np.sqrt(var))
        # d(var)/dx = -2 * dk_dx^T @ (M @ k)  =>  d(std)/dx = -(dk_dx^T @ Mk) / std
        grad_std = -(dk_dx.T @ Mk) / std
        return mean, std, grad_mean, grad_std


@dataclass
class PairwiseGPModel:
    """Lightweight Pairwise Gaussian Process (Bradley-Terry / logit MAP + Laplace).

    Fits latent utility values `f_i` at observed points `X` given pairwise
    comparisons `(winner_idx, loser_idx)`, and predicts posterior `(mean, std)`
    at candidate points.
    """

    lengthscale: float = 1.0
    noise: float = 1e-4
    prior_var: float = 1.0

    def _rbf(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sq = (
            np.sum(a**2, axis=1, keepdims=True)
            + np.sum(b**2, axis=1, keepdims=True).T
            - 2.0 * (a @ b.T)
        )
        return self.prior_var * np.exp(-0.5 * np.maximum(0.0, sq) / (self.lengthscale**2))

    def fit(
        self,
        observed_x: np.ndarray,
        comparisons: list[tuple[int, int]],
    ) -> _FittedGPState | None:
        """Fit MAP latent utilities on `observed_x` and return cached posterior state."""
        n = len(observed_x)
        if n == 0 or not comparisons:
            return None

        K = self._rbf(observed_x, observed_x) + self.noise * np.eye(n)
        L = np.linalg.cholesky(K)
        K_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))

        winners = np.array([w for w, _ in comparisons], dtype=np.int64)
        losers = np.array([l_idx for _, l_idx in comparisons], dtype=np.int64)

        def neg_log_post_and_grad(f: np.ndarray) -> tuple[float, np.ndarray]:
            diff = f[winners] - f[losers]
            loss = np.sum(np.logaddexp(0.0, -diff))
            prior = 0.5 * float(f @ (K_inv @ f))

            sig = 1.0 / (1.0 + np.exp(np.clip(diff, -30.0, 30.0)))
            grad = K_inv @ f
            np.add.at(grad, winners, -sig)
            np.add.at(grad, losers, sig)
            return float(loss + prior), grad

        res = minimize(
            neg_log_post_and_grad,
            np.zeros(n, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
        )
        f_map = res.x

        diff = f_map[winners] - f_map[losers]
        p = 1.0 / (1.0 + np.exp(np.clip(-diff, -30.0, 30.0)))
        w_vec = p * (1.0 - p)
        W = np.zeros((n, n), dtype=np.float64)
        np.add.at(W, (winners, winners), w_vec)
        np.add.at(W, (losers, losers), w_vec)
        np.add.at(W, (winners, losers), -w_vec)
        np.add.at(W, (losers, winners), -w_vec)

        post_prec = K_inv + W + self.noise * np.eye(n)
        post_cov = np.linalg.inv(post_prec)

        alpha = K_inv @ f_map
        M = K_inv - K_inv @ post_cov @ K_inv
        return _FittedGPState(
            observed_x=observed_x,
            lengthscale=self.lengthscale,
            prior_var=self.prior_var,
            alpha=alpha,
            M=M,
        )

    def predict_with_state(
        self,
        state: _FittedGPState | None,
        query_x: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict `(mean, std)` on `query_x` using a pre-fitted posterior state."""
        m = len(query_x)
        if state is None:
            return np.zeros(m, dtype=np.float64), np.full(
                m, np.sqrt(self.prior_var), dtype=np.float64
            )
        K_s = self._rbf(state.observed_x, query_x)  # (n, m)
        K_ss_diag = np.full(m, self.prior_var, dtype=np.float64)
        mean = K_s.T @ state.alpha
        var = K_ss_diag - np.sum(K_s * (state.M @ K_s), axis=0)
        std = np.sqrt(np.maximum(1e-8, var))
        return mean, std

    def fit_predict(
        self,
        observed_x: np.ndarray,
        comparisons: list[tuple[int, int]],
        query_x: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit MAP latent utilities on `observed_x` and return `(mean, std)` on `query_x`."""
        state = self.fit(observed_x, comparisons)
        return self.predict_with_state(state, query_x)


@dataclass
class VoiceExplorer:
    """Interactive voice exploration session using continuous VAE VoiceSpace + PairwiseGP."""

    space: VoiceSpace
    seed: int = 42
    global_steps: int = 8
    wildcard_interval: int = 5

    # Session state
    step: int = 0
    incumbent_z: np.ndarray = field(init=False)
    observed_z: list[np.ndarray] = field(default_factory=list)
    comparisons: list[tuple[int, int]] = field(default_factory=list)
    negative_z: list[np.ndarray] = field(default_factory=list)
    momentum_dir: np.ndarray | None = None
    spread_boost: float = 0.0
    onboarding_filter: tuple[str | None, str | None, str | None] = (None, None, None)
    search_radius: float = field(init=False)
    _space_scale: float = field(init=False)
    _min_radius: float = field(init=False)
    _max_radius: float = field(init=False)
    _rng: np.random.Generator = field(init=False)
    _gp: PairwiseGPModel = field(init=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._space_scale = float(np.sqrt(max(1, self.space.latent_dim)))
        self.search_radius = 0.80 * self._space_scale
        self._min_radius = 0.22 * self._space_scale
        self._max_radius = 1.60 * self._space_scale
        self._gp = PairwiseGPModel(lengthscale=0.75 * self._space_scale)
        self.incumbent_z = self.space.centroid_coord()

    def start_from_onboarding_coords(
        self,
        *,
        gender: str | None = None,
        age: str | None = None,
        style: str | None = None,
        count: int = 3,
    ) -> list[np.ndarray]:
        """Step 1: sample `count` diverse starting coordinates from the matching region profile."""
        self.onboarding_filter = (gender, age, style)
        coords = self.space.sample_region_coords(
            gender=gender,
            age=age,
            style=style,
            count=count,
        )
        self.incumbent_z = (
            np.mean(coords, axis=0)
            if coords
            else self.space.centroid_coord(gender=gender, age=age, style=style)
        )
        return coords

    def select_initial_coord(self, z: np.ndarray) -> None:
        """Lock in the user's pick from an arbitrary initial coordinate."""
        self.incumbent_z = np.asarray(z, dtype=np.float64).copy()
        self._add_observed(self.incumbent_z)

    def _add_observed(self, z: np.ndarray) -> int:
        for idx, existing in enumerate(self.observed_z):
            if np.linalg.norm(existing - z) < 1e-6:
                return idx
        self.observed_z.append(z.copy())
        return len(self.observed_z) - 1

    def _generate_candidate_pool(self, pool_size: int = 128) -> np.ndarray:
        """Generate candidate coordinates (region samples, momentum extrapolations, and local samples)."""
        candidates: list[np.ndarray] = []

        # Sample from the active region profile during early global steps
        use_filter = self.step < self.global_steps and self.spread_boost <= 0.0
        g, a, s = self.onboarding_filter if use_filter else (None, None, None)
        sampled = self.space.sample_region_coords(
            gender=g,
            age=a,
            style=s,
            count=24,
            n_pool=32,
            rng=self._rng,
        )
        candidates.extend(sampled)

        # Inject momentum extrapolation candidates along the recent winning direction
        if self.momentum_dir is not None:
            for scale in (0.5, 1.0, 1.5, 2.0):
                raw_m = self.incumbent_z + scale * self.momentum_dir
                candidates.append(self.space.clamp_coord(raw_m))

        # Inject symmetric contrast pairs centered on incumbent_z at the adaptive search_radius
        r = self.search_radius
        is_global = (self.step < self.global_steps) or (r > 0.35 * self._space_scale)
        radii = (0.80 * r, 1.15 * r, 1.50 * r) if is_global else (0.65 * r, r, 1.35 * r)
        for radius in radii:
            for _ in range(8):
                vec = self._rng.normal(0.0, 1.0, size=self.space.latent_dim)
                norm = float(np.linalg.norm(vec))
                if norm < 1e-8:
                    continue
                unit = vec / norm
                for sign in (1.0, -1.0):
                    candidates.append(self.space.clamp_coord(self.incumbent_z + (sign * radius) * unit))

        # Fill remaining pool with spherical shell samples scaled to search_radius
        idx_sample = 0
        while len(candidates) < pool_size:
            radius = (0.55 * r) if (idx_sample % 2 == 0) else r
            idx_sample += 1
            vec = self._rng.normal(0.0, 1.0, size=self.space.latent_dim)
            norm = float(np.linalg.norm(vec))
            if norm < 1e-8:
                continue
            unit = vec / norm
            scale = float(self._rng.uniform(0.5, 1.25)) * radius
            candidates.append(self.space.clamp_coord(self.incumbent_z + scale * unit))

        return np.stack(candidates[:pool_size], axis=0)

    def _optimize_gp_candidates(
        self,
        gp_state: _FittedGPState,
        starts: list[np.ndarray],
        beta: float,
        neg_stack: np.ndarray | None,
    ) -> list[np.ndarray]:
        """Continuously optimize GP acquisition `mean + beta * std - neg_penalty` via L-BFGS-B."""

        def neg_acq_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            mean, std, grad_mean, grad_std = gp_state.predict_and_grad(x)
            pen = 0.0
            grad_pen = np.zeros_like(x)
            if neg_stack is not None and len(neg_stack) > 0:
                diff_neg = x[None, :] - neg_stack
                sq_neg = np.sum(diff_neg**2, axis=1)
                min_idx = int(np.argmin(sq_neg))
                min_sq = float(sq_neg[min_idx])
                pen = float(1.5 * np.exp(-min_sq / 0.5))
                grad_pen = -4.0 * pen * diff_neg[min_idx]
            val = -(mean + beta * std - pen)
            grad = -(grad_mean + beta * grad_std - grad_pen)
            return val, grad

        optimized: list[np.ndarray] = []
        for x0 in starts:
            res = minimize(
                neg_acq_and_grad,
                x0.astype(np.float64),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 20},
            )
            optimized.append(self.space.clamp_coord(res.x.astype(np.float64)))
        return optimized

    def _neg_penalty(self, points: np.ndarray, neg_stack: np.ndarray | None) -> np.ndarray:
        if neg_stack is None or len(neg_stack) == 0:
            return np.zeros(len(points), dtype=np.float64)
        min_neg_d = np.min(
            np.linalg.norm(points[:, None, :] - neg_stack[None, :, :], axis=2), axis=1
        )
        return 1.5 * np.exp(-(min_neg_d**2) / 0.5)

    def _pick_distinct_pair(
        self,
        pool: np.ndarray,
        reference: np.ndarray,
        scores: np.ndarray,
        min_pair_dist: float = 0.8,
        *,
        avoid_observed: bool = True,
        obs_min_dist: float = 0.25,
    ) -> np.ndarray:
        """Pick the highest-scoring candidate from `pool` clearly separated from `reference`."""
        dists = np.linalg.norm(pool - reference[None, :], axis=1)
        masked = scores.copy()
        masked[dists < min_pair_dist] = -1e9

        if avoid_observed and self.observed_z:
            obs = np.stack(self.observed_z, axis=0)
            min_obs_d = np.min(
                np.linalg.norm(pool[:, None, :] - obs[None, :, :], axis=2), axis=1
            )
            obs_masked = masked.copy()
            obs_masked[min_obs_d < obs_min_dist] = -1e9
            if np.max(obs_masked) > -1e8:
                return pool[int(np.argmax(obs_masked))].copy()

        if np.max(masked) > -1e8:
            return pool[int(np.argmax(masked))].copy()

        # Fallback: relax distance constraints while still avoiding exact duplicates
        non_dup = scores.copy()
        non_dup[dists < 1e-6] = -1e9
        if np.max(non_dup) > -1e8:
            return pool[int(np.argmax(non_dup))].copy()
        return pool[int(np.argmax(dists))].copy()

    def next_ab_pair(self) -> tuple[np.ndarray, np.ndarray, str]:
        """Propose two distinct `(cand_a_z, cand_b_z, mode_tag)` candidates for A/B comparison.

        Both A and B are selected as novel candidates away from previously observed
        coordinates (A favoring continuous GP exploitation, B balancing utility + uncertainty).
        """
        pool = self._generate_candidate_pool()
        neg_stack = np.stack(self.negative_z, axis=0) if self.negative_z else None

        r = self.search_radius
        is_global = (self.step < self.global_steps) or (r > 0.35 * self._space_scale)
        a_min_dist = max(0.15, 0.50 * r) if is_global else max(0.10, 0.35 * r)
        min_pair_dist = max(0.50, 1.15 * r) if is_global else max(0.35, 0.85 * r)
        obs_min_dist = max(0.08, 0.25 * r) if is_global else max(0.05, 0.20 * r)
        beta = (2.0 if is_global else 1.0) + self.spread_boost
        a_explore_weight = 0.55 if is_global else 0.25

        gp_state = (
            self._gp.fit(np.stack(self.observed_z, axis=0), self.comparisons)
            if (self.observed_z and self.comparisons)
            else None
        )

        # Augment candidate pool with continuously optimized GP acquisition peaks
        if gp_state is not None:
            init_mean, init_std = self._gp.predict_with_state(gp_state, pool)
            init_neg = self._neg_penalty(pool, neg_stack)
            init_ucb = init_mean + beta * init_std - init_neg
            top_idx = np.argsort(init_ucb)[-2:]
            starts = [self.incumbent_z, pool[int(top_idx[-1])], pool[int(top_idx[0])]]
            if self.momentum_dir is not None:
                starts.append(self.incumbent_z + self.momentum_dir)
            opt_exploit = self._optimize_gp_candidates(gp_state, starts[:2], a_explore_weight, neg_stack)
            opt_explore = self._optimize_gp_candidates(gp_state, starts, beta, neg_stack)
            pool = np.vstack([pool, np.stack(opt_exploit + opt_explore, axis=0)])

        neg_penalty = self._neg_penalty(pool, neg_stack)

        # Wildcard every N steps to avoid local optima
        if self.step > 0 and self.step % self.wildcard_interval == 0:
            if gp_state is not None:
                mean, std = self._gp.predict_with_state(gp_state, pool)
                exploit = mean + a_explore_weight * std - neg_penalty
                cand_a = self._pick_distinct_pair(
                    pool,
                    self.incumbent_z,
                    exploit,
                    min_pair_dist=a_min_dist,
                    avoid_observed=True,
                    obs_min_dist=obs_min_dist,
                )
            else:
                cand_a = self._pick_distinct_pair(
                    pool,
                    self.incumbent_z,
                    np.zeros(len(pool), dtype=np.float64),
                    min_pair_dist=a_min_dist,
                    avoid_observed=True,
                    obs_min_dist=obs_min_dist,
                )
            far_dists = np.linalg.norm(pool - cand_a[None, :], axis=1)
            if neg_stack is not None:
                min_neg_d = np.min(
                    np.linalg.norm(pool[:, None, :] - neg_stack[None, :, :], axis=2), axis=1
                )
                far_dists = far_dists + 0.5 * min_neg_d
            cand_b = self._pick_distinct_pair(
                pool,
                cand_a,
                far_dists,
                min_pair_dist=min_pair_dist,
                avoid_observed=True,
                obs_min_dist=obs_min_dist,
            )
            return cand_a.copy(), cand_b.copy(), "wildcard"

        if gp_state is not None:
            mean, std = self._gp.predict_with_state(gp_state, pool)

            # Pick A near the predicted optimum, but distinct from incumbent & past observed points
            exploit = mean + a_explore_weight * std - neg_penalty
            cand_a = self._pick_distinct_pair(
                pool,
                self.incumbent_z,
                exploit,
                min_pair_dist=a_min_dist,
                avoid_observed=True,
                obs_min_dist=obs_min_dist,
            )

            # Pick B via UCB, ensuring clear audible separation from A and past voices
            ucb = mean + beta * std - neg_penalty
            cand_b = self._pick_distinct_pair(
                pool,
                cand_a,
                ucb,
                min_pair_dist=min_pair_dist,
                avoid_observed=True,
                obs_min_dist=obs_min_dist,
            )
            mode = "global" if is_global else "local"
            return cand_a.copy(), cand_b.copy(), mode

        # Cold-start: compare initial incumbent against a diverse candidate
        dists = np.linalg.norm(pool - self.incumbent_z[None, :], axis=1)
        cand_b = pool[int(np.argmax(dists))]
        return self.incumbent_z.copy(), cand_b.copy(), "global"

    def next_near_variation(self, base_z: np.ndarray, step_scale: float = 0.35) -> np.ndarray:
        """Generate a subtle variation around `base_z` for the '惜しい (near)' button."""
        noise = self._rng.normal(0.0, step_scale, size=self.space.latent_dim)
        return self.space.clamp_coord(base_z + noise)

    def record_feedback(
        self,
        cand_a_z: np.ndarray,
        cand_b_z: np.ndarray,
        feedback: FeedbackType,
    ) -> None:
        """Update GP observations, incumbent, momentum, and exploration schedule."""
        idx_a = self._add_observed(cand_a_z)
        idx_b = self._add_observed(cand_b_z)
        prev_incumbent = self.incumbent_z.copy()

        in_global_phase = self.step < self.global_steps
        prefer_shrink = 0.96 if in_global_phase else 0.90
        near_shrink = 0.86 if in_global_phase else 0.82

        if feedback in ("prefer_a", "near_a"):
            if idx_a != idx_b:
                self.comparisons.append((idx_a, idx_b))
            self.negative_z.append(cand_b_z.copy())
            near_scale = min(0.40, 0.32 * self.search_radius)
            self.incumbent_z = (
                cand_a_z.copy()
                if feedback == "prefer_a"
                else self.next_near_variation(cand_a_z, step_scale=near_scale)
            )
            shrink = prefer_shrink if feedback == "prefer_a" else near_shrink
            self.search_radius = max(self._min_radius, self.search_radius * shrink)
            self.spread_boost = max(0.0, self.spread_boost - 0.25)
        elif feedback in ("prefer_b", "near_b"):
            if idx_a != idx_b:
                self.comparisons.append((idx_b, idx_a))
            self.negative_z.append(cand_a_z.copy())
            near_scale = min(0.40, 0.32 * self.search_radius)
            self.incumbent_z = (
                cand_b_z.copy()
                if feedback == "prefer_b"
                else self.next_near_variation(cand_b_z, step_scale=near_scale)
            )
            shrink = prefer_shrink if feedback == "prefer_b" else near_shrink
            self.search_radius = max(self._min_radius, self.search_radius * shrink)
            self.spread_boost = max(0.0, self.spread_boost - 0.25)
        elif feedback == "neither":
            self.negative_z.append(cand_a_z.copy())
            self.negative_z.append(cand_b_z.copy())
            self.momentum_dir = None
            # Keep search_radius nearly unchanged so we probe other directions at a similar distance
            self.search_radius = min(self._max_radius, self.search_radius * 1.05)
            self.spread_boost = min(2.0, self.spread_boost + 0.2)
        else:
            raise ValueError(f"Unknown feedback type: {feedback}")

        if feedback != "neither":
            delta = self.incumbent_z - prev_incumbent
            delta_norm = float(np.linalg.norm(delta))
            if delta_norm > 1e-6:
                max_step = max(1.0, self.search_radius)
                if delta_norm > max_step:
                    delta = delta * (max_step / delta_norm)
                self.momentum_dir = delta

        self.step += 1

    def expand_search(self) -> None:
        """Handle '方向性を広げる' button: keep negatives, widen search radius."""
        self.negative_z.append(self.incumbent_z.copy())
        self.momentum_dir = None
        self.search_radius = min(self._max_radius, self.search_radius * 1.65)
        self.spread_boost = min(2.5, self.spread_boost + 0.8)
