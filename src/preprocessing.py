import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class ZeroToNaNTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X[self.columns] = X[self.columns].replace(0, np.nan)

        return X