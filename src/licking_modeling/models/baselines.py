"""
baselines.py
------------
Baseline models for licking behavior prediction.

Implements:
- Mean curve baseline: predicts average rates from training data
- Logistic regression baseline: simple per-trial logistic regression
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.linear_model import LogisticRegression
from dataclasses import dataclass


@dataclass
class BaselinePredictions:
    """Container for baseline model predictions."""
    p_spont: np.ndarray  # (T,) array of spontaneous lick probabilities
    p_go: np.ndarray  # (T,) array of go response probabilities
    p_nogo: np.ndarray  # (T,) array of nogo response probabilities


class MeanCurveBaseline:
    """
    Baseline that predicts mean rates from training data.

    This is the simplest baseline - it uses the overall training set
    rates for each outcome type.
    """

    def __init__(self):
        self.mean_p_spont = 0.5
        self.mean_p_go = 0.5
        self.mean_p_nogo = 0.5
        self._fitted = False

    def fit(
        self,
        sessions: List[Dict],
    ) -> "MeanCurveBaseline":
        """
        Fit the baseline on training sessions.

        Args:
            sessions: List of session dictionaries with labels

        Returns:
            Self
        """
        n_spont = 0
        n_total = 0
        n_hit = 0
        n_go = 0
        n_fa = 0
        n_nogo = 0

        for session in sessions:
            spont = np.array(session["spont"])
            response = np.array(session["response"])
            stimulus = np.array(session["stimulus"])

            n_total += len(spont)
            n_spont += np.sum(spont == 1)

            # go trials (non-spont, stimulus=0)
            go_mask = (spont == 0) & (stimulus == 0)
            n_go += np.sum(go_mask)
            n_hit += np.sum((response == 1) & go_mask)

            # nogo trials (non-spont, stimulus=1)
            nogo_mask = (spont == 0) & (stimulus == 1)
            n_nogo += np.sum(nogo_mask)
            n_fa += np.sum((response == 1) & nogo_mask)

        self.mean_p_spont = n_spont / max(n_total, 1)
        self.mean_p_go = n_hit / max(n_go, 1)
        self.mean_p_nogo = n_fa / max(n_nogo, 1)
        self._fitted = True

        return self

    def predict(
        self,
        session: Dict,
    ) -> BaselinePredictions:
        """
        Predict probabilities for a session.

        Args:
            session: Session dictionary

        Returns:
            BaselinePredictions object
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        T = len(session["spont"])

        return BaselinePredictions(
            p_spont=np.full(T, self.mean_p_spont),
            p_go=np.full(T, self.mean_p_go),
            p_nogo=np.full(T, self.mean_p_nogo),
        )

    def predict_batch(
        self,
        sessions: List[Dict],
    ) -> List[BaselinePredictions]:
        """
        Predict probabilities for multiple sessions.

        Args:
            sessions: List of session dictionaries

        Returns:
            List of BaselinePredictions objects
        """
        return [self.predict(session) for session in sessions]


class LogisticRegressionBaseline:
    """
    Baseline using per-trial logistic regression.

    Fits separate logistic regression models for:
    - Spontaneous lick probability
    - Response probability on go trials
    - Response probability on nogo trials
    """

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        C: float = 1.0,
        max_iter: int = 1000,
    ):
        """
        Initialize the baseline.

        Args:
            feature_names: Names of features to use
            C: Regularization strength (smaller = stronger regularization)
            max_iter: Maximum iterations for solver
        """
        self.feature_names = feature_names
        self.C = C
        self.max_iter = max_iter

        self.model_spont = None
        self.model_go = None
        self.model_nogo = None
        self._fitted = False

    def _extract_features(
        self,
        session: Dict,
    ) -> np.ndarray:
        """Extract features from session."""
        return np.array(session["features"])

    def fit(
        self,
        sessions: List[Dict],
    ) -> "LogisticRegressionBaseline":
        """
        Fit the baseline on training sessions.

        Args:
            sessions: List of session dictionaries with features and labels

        Returns:
            Self
        """
        # collect data for each model
        X_spont, y_spont = [], []
        X_go, y_go = [], []
        X_nogo, y_nogo = [], []

        for session in sessions:
            X = self._extract_features(session)
            spont = np.array(session["spont"])
            response = np.array(session["response"])
            stimulus = np.array(session["stimulus"])

            # all trials for spont model
            X_spont.append(X)
            y_spont.append(spont)

            # go trials for go model
            go_mask = (spont == 0) & (stimulus == 0)
            if np.any(go_mask):
                X_go.append(X[go_mask])
                y_go.append(response[go_mask])

            # nogo trials for nogo model
            nogo_mask = (spont == 0) & (stimulus == 1)
            if np.any(nogo_mask):
                X_nogo.append(X[nogo_mask])
                y_nogo.append(response[nogo_mask])

        # concatenate
        X_spont = np.vstack(X_spont) if X_spont else np.array([])
        y_spont = np.concatenate(y_spont) if y_spont else np.array([])
        X_go = np.vstack(X_go) if X_go else np.array([])
        y_go = np.concatenate(y_go) if y_go else np.array([])
        X_nogo = np.vstack(X_nogo) if X_nogo else np.array([])
        y_nogo = np.concatenate(y_nogo) if y_nogo else np.array([])

        # fit models
        self.model_spont = LogisticRegression(
            C=self.C, max_iter=self.max_iter, solver="lbfgs"
        )
        if len(X_spont) > 0 and len(np.unique(y_spont)) > 1:
            self.model_spont.fit(X_spont, y_spont)
        else:
            self.model_spont = None

        self.model_go = LogisticRegression(
            C=self.C, max_iter=self.max_iter, solver="lbfgs"
        )
        if len(X_go) > 0 and len(np.unique(y_go)) > 1:
            self.model_go.fit(X_go, y_go)
        else:
            self.model_go = None

        self.model_nogo = LogisticRegression(
            C=self.C, max_iter=self.max_iter, solver="lbfgs"
        )
        if len(X_nogo) > 0 and len(np.unique(y_nogo)) > 1:
            self.model_nogo.fit(X_nogo, y_nogo)
        else:
            self.model_nogo = None

        self._fitted = True
        return self

    def predict(
        self,
        session: Dict,
    ) -> BaselinePredictions:
        """
        Predict probabilities for a session.

        Args:
            session: Session dictionary with features

        Returns:
            BaselinePredictions object
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        X = self._extract_features(session)
        T = X.shape[0]

        # predict spont
        if self.model_spont is not None:
            p_spont = self.model_spont.predict_proba(X)[:, 1]
        else:
            p_spont = np.full(T, 0.1)  # default low spont rate

        # predict go
        if self.model_go is not None:
            p_go = self.model_go.predict_proba(X)[:, 1]
        else:
            p_go = np.full(T, 0.5)

        # predict nogo
        if self.model_nogo is not None:
            p_nogo = self.model_nogo.predict_proba(X)[:, 1]
        else:
            p_nogo = np.full(T, 0.5)

        return BaselinePredictions(
            p_spont=p_spont,
            p_go=p_go,
            p_nogo=p_nogo,
        )

    def predict_batch(
        self,
        sessions: List[Dict],
    ) -> List[BaselinePredictions]:
        """
        Predict probabilities for multiple sessions.

        Args:
            sessions: List of session dictionaries

        Returns:
            List of BaselinePredictions objects
        """
        return [self.predict(session) for session in sessions]
