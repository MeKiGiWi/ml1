import numpy as np
from sklearn.linear_model import ElasticNet

from .features import RiskScoreFeatureBuilder


class RiskScoreModel:
    def __init__(self, alpha=0.03, l1_ratio=0.9, random_state=42):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.random_state = random_state

    def fit(self, X, y):
        self.features_ = RiskScoreFeatureBuilder()
        design = self.features_.fit_transform(X)
        self.target_mean_ = float(np.mean(y))
        self.model_ = ElasticNet(
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            fit_intercept=False,
            precompute=True,
            max_iter=30000,
            tol=1e-7,
            random_state=self.random_state,
        )
        self.model_.fit(design, np.asarray(y) - self.target_mean_)
        return self

    def predict(self, X):
        design = self.features_.transform(X)
        prediction = np.einsum("ij,j->i", design, self.model_.coef_) + self.target_mean_
        return np.clip(prediction, 0, 100)
