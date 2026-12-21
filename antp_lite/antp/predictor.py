"""ANTP-Lite transport-layer ML burst predictor & degraded-mode controller (Section VI-E & VI-F).

- Evaluates every 50 ms on link, agent-inference, and queue features (Table XI).
- Uses `scikit-learn` HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
  class_weight="balanced") when available, and automatically falls back to a built-in
  pure-Python Gradient-Boosted Decision Stump ensemble trained on the exact same
  synthetic traces so it works out-of-the-box with zero external dependencies.
- Also implements the empirical counting baseline (`baseline_p`) from Section X-B.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Deque, List, Optional, Sequence, Tuple


def _try_import_sklearn():
    try:
        import numpy as np  # type: ignore
        from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore

        return np, HistGradientBoostingClassifier
    except Exception:
        return None, None


def baseline_p(durations: Sequence[float], elapsed: float, H: float) -> float:
    """Empirical hazard counting baseline from Section X-B.

    Among recent inference durations that lasted > elapsed, returns the fraction
    that finished within the next H seconds.
    """
    alive = [d for d in durations if d > elapsed]
    if not alive:
        return 1.0
    hits = sum(1 for d in alive if d <= elapsed + H)
    return hits / len(alive)


def compute_horizon(b_low_bytes: float, rate_Bps: float, margin_s: float = 0.02) -> float:
    """Prediction horizon H = lower-layer buffer drain time + safety margin (Section VI-E)."""
    safe_rate = max(1000.0, rate_Bps)
    return max(0.02, (b_low_bytes / safe_rate) + margin_s)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 1.0
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 35.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -35.0))
    return ez / (1.0 + ez)


@dataclass
class _Stump:
    feature_idx: int
    threshold: float
    left_val: float
    right_val: float


class _PurePythonGBDT:
    """Lightweight pure-Python Gradient Boosted Decision Stump classifier (logistic loss).

    Used transparently when scikit-learn is not installed. Trains in milliseconds on
    synthetic traces and predicts in microseconds on a CPU.
    """

    def __init__(self, n_estimators: int = 45, learning_rate: float = 0.15) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.init_logit: float = 0.0
        self.stumps: List[_Stump] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "_PurePythonGBDT":
        n = len(X)
        if n == 0:
            return self
        n_features = len(X[0])
        pos = sum(1 for v in y if v == 1)
        neg = n - pos
        w_pos = n / (2.0 * max(1, pos))
        w_neg = n / (2.0 * max(1, neg))
        weights = [w_pos if v == 1 else w_neg for v in y]

        # Balanced prior logit = 0
        self.init_logit = 0.0
        scores = [self.init_logit] * n

        # Precompute candidate thresholds per feature (12 quantiles)
        cand_thresholds: List[List[float]] = []
        for f in range(n_features):
            col = sorted(row[f] for row in X)
            th = []
            for k in range(1, 13):
                idx = min(n - 1, int(k * n / 13))
                val = col[idx]
                if not th or val != th[-1]:
                    th.append(val)
            cand_thresholds.append(th)

        self.stumps = []
        for _ in range(self.n_estimators):
            # Gradient & Hessian of weighted log-loss
            g = [0.0] * n
            h = [0.0] * n
            for i in range(n):
                p = _sigmoid(scores[i])
                w = weights[i]
                g[i] = w * (y[i] - p)
                h[i] = max(1e-6, w * p * (1.0 - p))

            best_gain = -1.0
            best_stump = _Stump(0, 0.0, 0.0, 0.0)
            total_g = sum(g)
            total_h = sum(h)
            reg = 1.0

            for f in range(n_features):
                for thr in cand_thresholds[f]:
                    lg = 0.0
                    lh = 0.0
                    for i in range(n):
                        if X[i][f] <= thr:
                            lg += g[i]
                            lh += h[i]
                    rg = total_g - lg
                    rh = total_h - lh
                    gain = (lg * lg) / (lh + reg) + (rg * rg) / (rh + reg)
                    if gain > best_gain:
                        best_gain = gain
                        best_stump = _Stump(
                            feature_idx=f,
                            threshold=thr,
                            left_val=lg / (lh + reg),
                            right_val=rg / (rh + reg),
                        )

            self.stumps.append(best_stump)
            lr = self.learning_rate
            f_idx = best_stump.feature_idx
            thr = best_stump.threshold
            lv = best_stump.left_val
            rv = best_stump.right_val
            for i in range(n):
                scores[i] += lr * (lv if X[i][f_idx] <= thr else rv)
        return self

    def predict_proba_one(self, x: Sequence[float]) -> float:
        s = self.init_logit
        lr = self.learning_rate
        for st in self.stumps:
            s += lr * (st.left_val if x[st.feature_idx] <= st.threshold else st.right_val)
        return _sigmoid(s)


@dataclass
class PredictorDecision:
    burst_prob: float
    baseline_prob: float
    horizon_s: float
    pause_bulk: bool
    degraded_mode: bool
    theta: float


def generate_training_samples(
    seeds: Sequence[int] = range(0, 15),
    steps_per_seed: int = 35,
    dt_s: float = 0.05,
) -> Tuple[List[List[float]], List[int]]:
    """Build labelled 50 ms decision-point samples from synthetic agent inference traces."""
    X: List[List[float]] = []
    y: List[int] = []
    for seed in seeds:
        rng = random.Random(seed)
        recent: Deque[float] = deque([1.0, 1.2, 0.9, 3.8, 1.1], maxlen=20)
        for _ in range(steps_per_seed):
            long_step = rng.random() < 0.3
            mu = math.log(4.0) if long_step else math.log(1.0)
            dur = max(0.25, min(10.0, rng.lognormvariate(mu, 0.4)))
            # Random link profile conditions during training
            profile_choice = rng.choice(
                [
                    (40.0, 5.0, 0.001, 20e6),
                    (150.0, 20.0, 0.02, 2e6),
                    (300.0, 40.0, 0.05, 0.5e6),
                ]
            )
            srtt_ms, rttvar_ms, loss_rate, rate_bps = profile_choice
            b_low = rng.uniform(0.0, 32768.0)
            H = compute_horizon(b_low, rate_bps / 8.0, margin_s=0.02)

            t = 0.0
            mean_d = sum(recent) / len(recent)
            med_d = _percentile(recent, 0.5)
            p90_d = _percentile(recent, 0.9)
            while t < dur:
                bp = baseline_p(recent, t, H)
                qb_bytes = rng.uniform(0.0, 24000.0)
                feat = [
                    srtt_ms,
                    rttvar_ms,
                    loss_rate,
                    rate_bps,
                    b_low,
                    t,
                    mean_d,
                    med_d,
                    p90_d,
                    0.0,
                    0.0,
                    qb_bytes,
                    H,
                    bp,
                ]
                label = 1 if (dur - t) <= H else 0
                X.append(feat)
                y.append(label)
                t += dt_s
            recent.append(dur)
    return X, y


class MLBurstPredictor:
    """Transport-layer ML burst predictor + degraded-mode detector with hysteresis."""

    def __init__(self, theta: float = 0.35, history_size: int = 25) -> None:
        self.theta = theta
        self.recent_durations: Deque[float] = deque([0.95, 1.15, 1.35, 3.8, 1.05], maxlen=history_size)
        self.degraded_mode: bool = False
        self._degraded_streak: int = 0
        self._healthy_streak: int = 0
        self._hysteresis_ticks: int = 3

        self._np, self._sklearn_cls = _try_import_sklearn()
        self._model = None
        self.backend_name: str = "untrained"

        # Metrics
        self.total_ticks: int = 0
        self.pause_ticks: int = 0
        self.true_positives: int = 0
        self.false_positives: int = 0
        self.false_negatives: int = 0
        self.last_decision: Optional[PredictorDecision] = None

    def train_offline(self, seeds: Sequence[int] = range(0, 12), steps_per_seed: int = 30) -> dict:
        """Train offline on synthetic agent traces (disjoint from evaluation seeds 100+)."""
        X, y = generate_training_samples(seeds=seeds, steps_per_seed=steps_per_seed)
        if self._sklearn_cls is not None and self._np is not None:
            X_arr = self._np.asarray(X, dtype=float)
            y_arr = self._np.asarray(y, dtype=int)
            model = self._sklearn_cls(
                max_iter=200,
                learning_rate=0.1,
                class_weight="balanced",
                random_state=42,
            )
            model.fit(X_arr, y_arr)
            self._model = model
            self.backend_name = "scikit-learn HistGradientBoostingClassifier"
        else:
            model = _PurePythonGBDT(n_estimators=40, learning_rate=0.15)
            model.fit(X, y)
            self._model = model
            self.backend_name = "builtin-gradient-boosted-trees"

        return {
            "backend": self.backend_name,
            "samples": len(y),
            "positives": sum(y),
        }

    def record_inference_duration(self, duration_s: float) -> None:
        if duration_s > 0.01:
            self.recent_durations.append(duration_s)

    def _update_degraded_flag(self, rate_bps: float, loss_rate: float, srtt_ms: float) -> bool:
        looks_degraded = (rate_bps < 5_000_000.0) or (loss_rate > 0.01) or (srtt_ms > 100.0)
        if looks_degraded:
            self._degraded_streak += 1
            self._healthy_streak = 0
            if self._degraded_streak >= self._hysteresis_ticks:
                self.degraded_mode = True
        else:
            self._healthy_streak += 1
            self._degraded_streak = 0
            if self._healthy_streak >= self._hysteresis_ticks:
                self.degraded_mode = False
        return self.degraded_mode

    def force_link_hint(self, rate_bps: float, loss_rate: float, srtt_ms: float) -> None:
        """Seed degraded-mode state immediately when user switches link profile in demo."""
        looks_degraded = (rate_bps < 5_000_000.0) or (loss_rate > 0.01) or (srtt_ms > 100.0)
        self.degraded_mode = looks_degraded
        self._degraded_streak = self._hysteresis_ticks if looks_degraded else 0
        self._healthy_streak = 0 if looks_degraded else self._hysteresis_ticks

    def predict(
        self,
        srtt_ms: float,
        rttvar_ms: float,
        loss_rate: float,
        delivered_bps: float,
        lower_buf_bytes: float,
        elapsed_infer_s: float,
        qc_bytes: int,
        qd_bytes: int,
        qb_bytes: int,
        burst_in_flight: bool = False,
        update_degraded: bool = True,
    ) -> PredictorDecision:
        """Compute burst probability within horizon H and return pause + degraded flags."""
        if self._model is None:
            self.train_offline()

        H = compute_horizon(lower_buf_bytes, delivered_bps / 8.0, margin_s=0.02)
        durations = list(self.recent_durations)
        mean_d = sum(durations) / max(1, len(durations))
        med_d = _percentile(durations, 0.5)
        p90_d = _percentile(durations, 0.9)
        bp = baseline_p(durations, elapsed_infer_s, H)

        feat = [
            srtt_ms,
            rttvar_ms,
            loss_rate,
            delivered_bps,
            lower_buf_bytes,
            elapsed_infer_s,
            mean_d,
            med_d,
            p90_d,
            float(qc_bytes),
            float(qd_bytes),
            float(qb_bytes),
            H,
            bp,
        ]

        if self._sklearn_cls is not None and self._np is not None and not isinstance(self._model, _PurePythonGBDT):
            prob = float(self._model.predict_proba(self._np.asarray([feat], dtype=float))[0, 1])
        else:
            prob = float(self._model.predict_proba_one(feat))

        degraded = (
            self._update_degraded_flag(delivered_bps, loss_rate, srtt_ms)
            if update_degraded
            else self.degraded_mode
        )
        should_pause = (prob > self.theta) or burst_in_flight

        self.total_ticks += 1
        if should_pause:
            self.pause_ticks += 1

        dec = PredictorDecision(
            burst_prob=prob,
            baseline_prob=bp,
            horizon_s=H,
            pause_bulk=should_pause,
            degraded_mode=degraded,
            theta=self.theta,
        )
        self.last_decision = dec
        return dec

    def evaluate_on_seeds(self, seeds: Sequence[int] = range(100, 105), steps_per_seed: int = 25) -> dict:
        """Evaluate binary burst prediction on held-out seeds vs the counting baseline."""
        if self._model is None:
            self.train_offline()
        X_test, y_test = generate_training_samples(seeds=seeds, steps_per_seed=steps_per_seed)
        ml_tp = ml_fp = ml_fn = 0
        bl_tp = bl_fp = bl_fn = 0
        for row, yt in zip(X_test, y_test):
            if self._sklearn_cls is not None and self._np is not None and not isinstance(self._model, _PurePythonGBDT):
                p_ml = float(self._model.predict_proba(self._np.asarray([row], dtype=float))[0, 1])
            else:
                p_ml = float(self._model.predict_proba_one(row))
            p_bl = row[-1]

            pred_ml = 1 if p_ml > self.theta else 0
            pred_bl = 1 if p_bl > self.theta else 0

            if pred_ml == 1 and yt == 1:
                ml_tp += 1
            elif pred_ml == 1 and yt == 0:
                ml_fp += 1
            elif pred_ml == 0 and yt == 1:
                ml_fn += 1

            if pred_bl == 1 and yt == 1:
                bl_tp += 1
            elif pred_bl == 1 and yt == 0:
                bl_fp += 1
            elif pred_bl == 0 and yt == 1:
                bl_fn += 1

        def _f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec) / max(1e-9, prec + rec)
            return prec, rec, f1

        ml_p, ml_r, ml_f1 = _f1(ml_tp, ml_fp, ml_fn)
        bl_p, bl_r, bl_f1 = _f1(bl_tp, bl_fp, bl_fn)
        return {
            "backend": self.backend_name,
            "samples": len(y_test),
            "ml_precision": round(ml_p, 4),
            "ml_recall": round(ml_r, 4),
            "ml_f1": round(ml_f1, 4),
            "baseline_precision": round(bl_p, 4),
            "baseline_recall": round(bl_r, 4),
            "baseline_f1": round(bl_f1, 4),
        }
