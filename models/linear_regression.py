import numpy as np


class MyLinearRegression:
    def __init__(
        self,
        method="analytic",
        alpha=0.0,
        l1_ratio=0.0,
        p=None,
        lr=None,
        max_iter=5000,
        tol=1e-9,
        seed=42,
    ):
        self.method = method
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.p = p
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n, d = X.shape
        if self.alpha < 0 or not 0 <= self.l1_ratio <= 1 or (self.p is not None and self.p < 1):
            raise ValueError("alpha >= 0, l1_ratio in [0, 1], p >= 1")
        xm, ym = X.mean(axis=0), y.mean()
        A, target = X - xm, y - ym
        l1 = self.alpha * self.l1_ratio if self.p is None else self.alpha if self.p == 1 else 0.0
        l2 = self.alpha * (1 - self.l1_ratio) if self.p is None else self.alpha if self.p == 2 else 0.0
        lp = self.alpha if self.p is not None and self.p not in (1, 2) else 0.0
        p = self.p if lp else 2.0
        gram, covariance = A.T @ A / n, A.T @ target / n

        def smooth(w):
            return 0.5 * w @ gram @ w - covariance @ w + 0.5 * l2 * (w @ w) + lp * np.sum(np.abs(w) ** p) / p

        def penalty_grad(w):
            return l2 * w + lp * np.sign(w) * np.abs(w) ** (p - 1)

        def prox(w, step):
            return np.sign(w) * np.maximum(np.abs(w) - step * l1, 0.0)

        w = np.zeros(d)
        if self.method == "analytic":
            if l1 or lp:
                raise ValueError("For L1 or general Lp use gradient descent")
            w = np.linalg.solve(gram + l2 * np.eye(d), covariance) if l2 else np.linalg.pinv(A) @ target
            self.n_iter_ = 1
        elif self.method == "gd":
            initial_step = self.lr or 1 / max(np.linalg.eigvalsh(gram).max() + l2, 1e-12)
            for i in range(self.max_iter):
                gradient = gram @ w - covariance + penalty_grad(w)
                step = initial_step
                while True:
                    candidate = prox(w - step * gradient, step)
                    difference = candidate - w
                    bound = smooth(w) + gradient @ difference + difference @ difference / (2 * step) + 1e-12
                    if smooth(candidate) <= bound:
                        break
                    step *= 0.5
                    if step < 1e-16:
                        raise RuntimeError("Gradient descent step is too small")
                w = candidate
                if np.linalg.norm(difference) <= self.tol * (1 + np.linalg.norm(w)):
                    break
            self.n_iter_ = i + 1
        elif self.method == "sgd":
            rng = np.random.default_rng(self.seed)
            initial_step = self.lr or 0.01
            update = 0
            for _ in range(self.max_iter):
                for j in rng.permutation(n):
                    step = initial_step / (1 + update / n) ** 0.75
                    gradient = A[j] * (A[j] @ w - target[j]) + penalty_grad(w)
                    w = prox(w - step * gradient, step)
                    update += 1
            self.n_iter_ = self.max_iter
        else:
            raise ValueError("method must be analytic, gd or sgd")
        self.coef_ = w
        self.intercept_ = ym - xm @ w
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
