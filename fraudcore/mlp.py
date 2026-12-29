#TemporalMLP: нейросеть MLP с честной ранней остановкой на НЕзависимой (не oversampled)
#временной выборке. Oversampling применяется ТОЛЬКО к fit-части, early stopping — к исходным
#наблюдениям, которые модель не видела при обучении.
import copy
import warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def oversample_positive(X, y, seed: int = 42):
    """Дублирует позитивы до баланса 1:1 ТОЛЬКО в обучающей части."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(pos) >= len(neg):
        idx = np.arange(len(y))
    else:
        extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        rng.shuffle(idx)
    X_arr = X.iloc[idx] if hasattr(X, 'iloc') else np.asarray(X)[idx]
    return X_arr, y[idx]


class TemporalMLP:
    """MLP (64→32) + StandardScaler. Сериализуется через joblib и грузится в сервинге."""

    def __init__(self, hidden_layer_sizes=(64, 32), alpha: float = 1e-3,
                 learning_rate_init: float = 1e-3, max_epochs: int = 400,
                 patience: int = 30, random_state: int = 42):
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state
        self.scaler = None
        self.clf = None
        self.best_epoch_ = None
        self.best_es_loss_ = None
        self.classes_ = np.array([0, 1])

    def _new_clf(self):
        return MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, activation='relu',
                             alpha=self.alpha, learning_rate_init=self.learning_rate_init,
                             warm_start=True, max_iter=1, random_state=self.random_state)

    def fit(self, X_fit, y_fit, X_es, y_es):
        """fit на X_fit (с oversampling), early stopping по log_loss на X_es (без oversampling)."""
        y_fit = np.asarray(y_fit).astype(int)
        y_es = np.asarray(y_es).astype(int)
        self.scaler = StandardScaler().fit(np.asarray(X_fit, dtype=float))
        Xf, yf = oversample_positive(np.asarray(X_fit, dtype=float), y_fit, self.random_state)
        Xf = self.scaler.transform(Xf)
        Xe = self.scaler.transform(np.asarray(X_es, dtype=float))
        self.clf = self._new_clf()
        best_loss, best_state, bad = float('inf'), None, 0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            for epoch in range(1, self.max_epochs + 1):
                self.clf.fit(Xf, yf)  # warm_start + max_iter=1 -> одна эпоха
                p_es = self.clf.predict_proba(Xe)[:, 1]
                loss = float(log_loss(y_es, p_es, labels=[0, 1]))
                if loss < best_loss - 1e-6:
                    best_loss, bad = loss, 0
                    best_state = (copy.deepcopy(self.clf.coefs_), copy.deepcopy(self.clf.intercepts_))
                    self.best_epoch_ = epoch
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.clf.coefs_, self.clf.intercepts_ = best_state
        self.best_es_loss_ = best_loss
        self.classes_ = np.array([0, 1])
        return self

    def fit_fixed(self, X, y, epochs: int):
        """Финальное обучение на всех dev-данных: фиксированное число эпох (из OOF-фолдов)."""
        y = np.asarray(y).astype(int)
        self.scaler = StandardScaler().fit(np.asarray(X, dtype=float))
        Xb, yb = oversample_positive(np.asarray(X, dtype=float), y, self.random_state)
        Xb = self.scaler.transform(Xb)
        self.clf = self._new_clf()
        self.clf.max_iter = 1
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            for _ in range(max(1, int(epochs))):
                self.clf.fit(Xb, yb)
        self.best_epoch_ = int(epochs)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        Xs = self.scaler.transform(np.asarray(X, dtype=float))
        return self.clf.predict_proba(Xs)
