#Калибраторы вероятностей (единый интерфейс .predict(proba) -> np.ndarray) и метрики калибровки.
#Классы живут в fraudcore.calibration, чтобы pickle из training загружался в serving без регистраций.
import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def _as_1d(x) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=float).reshape(-1), 1e-6, 1 - 1e-6)


class IsotonicCalibrator:
    def __init__(self):
        self.model = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)

    def fit(self, proba, y):
        self.model.fit(_as_1d(proba), np.asarray(y, dtype=int))
        return self

    def predict(self, proba) -> np.ndarray:
        return np.clip(self.model.predict(_as_1d(proba)), 0.0, 1.0)


class PlattCalibrator:
    """Platt scaling: сигмоида от линейной функции логита сырой вероятности."""

    def __init__(self):
        self.coef_ = 1.0
        self.intercept_ = 0.0

    def fit(self, proba, y):
        z = logit(_as_1d(proba)).reshape(-1, 1)
        lr = LogisticRegression(C=1e4, solver='lbfgs', max_iter=1000)
        lr.fit(z, np.asarray(y, dtype=int))
        self.coef_ = float(lr.coef_[0][0])
        self.intercept_ = float(lr.intercept_[0])
        return self

    def predict(self, proba) -> np.ndarray:
        z = logit(_as_1d(proba))
        return np.clip(expit(self.coef_ * z + self.intercept_), 0.0, 1.0)


class BetaCalibrator:
    """Beta calibration: логистическая регрессия по [log p, -log(1-p)]."""

    def __init__(self):
        self.coef_ = [1.0, 1.0]
        self.intercept_ = 0.0

    @staticmethod
    def _features(proba):
        p = _as_1d(proba)
        return np.column_stack([np.log(p), -np.log(1.0 - p)])

    def fit(self, proba, y):
        lr = LogisticRegression(C=1e4, solver='lbfgs', max_iter=1000)
        lr.fit(self._features(proba), np.asarray(y, dtype=int))
        self.coef_ = [float(c) for c in lr.coef_[0]]
        self.intercept_ = float(lr.intercept_[0])
        return self

    def predict(self, proba) -> np.ndarray:
        X = self._features(proba)
        z = X @ np.asarray(self.coef_) + self.intercept_
        return np.clip(expit(z), 0.0, 1.0)


class IdentityCalibrator:
    def fit(self, proba, y):
        return self

    def predict(self, proba) -> np.ndarray:
        return _as_1d(proba)


CALIBRATORS = {
    'isotonic': IsotonicCalibrator,
    'platt': PlattCalibrator,
    'beta': BetaCalibrator,
    'identity': IdentityCalibrator,
}


def fit_calibrator(method: str, proba, y):
    if method not in CALIBRATORS:
        raise ValueError(f'unknown calibration method: {method}')
    return CALIBRATORS[method]().fit(proba, y)


def expected_calibration_error(y, proba, n_bins: int = 10) -> float:
    """ECE: суммарное |mean_pred - observed_freq| по бинам, взвешенное по доле."""
    y = np.asarray(y, dtype=float)
    p = _as_1d(proba)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    if n == 0:
        return 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        cnt = int(mask.sum())
        if cnt:
            ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return round(float(ece), 6)


def reliability_bins(y, proba, n_bins: int = 10):
    y = np.asarray(y, dtype=float)
    p = _as_1d(proba)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        cnt = int(mask.sum())
        if cnt:
            out.append({'bin': [round(float(lo), 2), round(float(hi), 2)], 'n': cnt,
                        'mean_pred': round(float(p[mask].mean()), 4),
                        'observed_freq': round(float(y[mask].mean()), 4)})
    return out


def calibration_metrics(y, proba) -> dict:
    y_arr = np.asarray(y, dtype=int)
    p = _as_1d(proba)
    return {
        'brier': round(float(brier_score_loss(y_arr, p)), 6),
        'log_loss': round(float(log_loss(y_arr, p, labels=[0, 1])), 6),
        'ece': expected_calibration_error(y_arr, p),
        'reliability': reliability_bins(y_arr, p),
    }
