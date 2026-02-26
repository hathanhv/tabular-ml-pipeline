"""
Module Mô Hình Histogram-based Gradient Boosting
================================================
Wrapper cho HistGradientBoostingClassifier từ scikit-learn.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from typing import Optional, Union, Dict, Any
import warnings

from .base import BaseModel
from src.utils import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


class HistGradientBoostingModel(BaseModel):
    """
    Histogram-based Gradient Boosting wrapper.
    Phù hợp dữ liệu lớn, nhiều feature.
    """

    def __init__(self, name: str, params: Dict[str, Any]):
        super().__init__(name, params)
        self.model = HistGradientBoostingClassifier(**params)

    def fit(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_valid: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_valid: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> "HistGradientBoostingModel":
        """
        Huấn luyện HistGradientBoosting.
        """
        self._set_feature_names_from_X(X_train)
        y_train = self._validate_y(y_train)

        logger.info(f"[{self.name}] Training HistGradientBoosting...")

        # Sklearn HistGradientBoosting không hỗ trợ eval_set trong fit()
        # Nó tự động split nếu validation_fraction > 0 và early_stopping=True
        self.model.fit(X_train, y_train)

        # Logging scores
        if X_valid is not None and y_valid is not None:
            train_score = self.model.score(X_train, y_train)
            valid_score = self.model.score(X_valid, y_valid)

            logger.info(f"[{self.name}] Train accuracy: {train_score:.4f}")
            logger.info(f"[{self.name}] Valid accuracy: {valid_score:.4f}")

        self.is_fitted_ = True
        logger.info(f"[{self.name}] Training completed")

        return self

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Dự đoán xác suất lớp 1.
        """
        self._check_is_fitted()
        X = self._align_X(X)

        proba = self.model.predict_proba(X)
        return proba[:, 1]

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        HistGradientBoosting không hỗ trợ feature_importances_.
        """
        logger.warning(
            "HistGradientBoostingClassifier không hỗ trợ feature_importances_. "
            "Hãy dùng permutation importance hoặc SHAP."
        )
        return None

    def get_training_stats(self) -> Optional[Dict[str, Any]]:
        """
        Thống kê huấn luyện.
        """
        if not self.is_fitted_:
            logger.warning("Model chưa được huấn luyện")
            return None

        stats = {
            "n_iter": self.model.n_iter_,
            "n_features": self.model.n_features_in_,
            "max_depth": self.model.max_depth,
            "n_classes": len(self.model.classes_),
            "early_stopping": self.model.early_stopping,
        }

        return stats