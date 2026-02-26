"""
Module Mô Hình Gradient Boosting
================================
Mục đích: Wrapper cho GradientBoostingClassifier từ scikit-learn.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from typing import Optional, Union, Dict, Any
import warnings

from .base import BaseModel
from src.utils import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


class GradientBoostingModel(BaseModel):
    """
    Gradient Boosting Model wrapper kế thừa từ BaseModel.

    Dùng cho:
    - Benchmark
    - Ensemble truyền thống
    - Dataset nhỏ / vừa
    """

    def __init__(self, name: str, params: Dict[str, Any]):
        """
        Khởi tạo Gradient Boosting model.

        Args:
            name: Tên mô hình
            params: Tham số cho sklearn.ensemble.GradientBoostingClassifier
        """
        super().__init__(name, params)
        self.model = GradientBoostingClassifier(**params)

    def fit(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_valid: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_valid: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> "GradientBoostingModel":
        """
        Huấn luyện mô hình Gradient Boosting.
        """
        # Lưu feature names
        self._set_feature_names_from_X(X_train)

        # Validate y
        y_train = self._validate_y(y_train)

        logger.info(f"[{self.name}] Training Gradient Boosting...")

        # FIT (KHÔNG xử lý feature tại đây)
        self.model.fit(X_train, y_train)

        self.is_fitted_ = True
        logger.info(f"[{self.name}] Training completed")

        # Logging validation score (nếu có)
        if X_valid is not None and y_valid is not None:
            y_valid = self._validate_y(y_valid)
            train_score = self.model.score(X_train, y_train)
            valid_score = self.model.score(X_valid, y_valid)

            logger.info(f"[{self.name}] Train accuracy: {train_score:.4f}")
            logger.info(f"[{self.name}] Valid accuracy: {valid_score:.4f}")

        return self

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Dự đoán xác suất lớp 1.

        Returns:
            ndarray shape (n_samples,)
        """
        self._check_is_fitted()

        X = self._align_X(X)

        proba = self.model.predict_proba(X)

        return proba[:, 1]

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Lấy độ quan trọng của các đặc trưng.
        """
        if not self.is_fitted_:
            logger.warning("Model chưa được huấn luyện")
            return None

        importance = self.model.feature_importances_

        df = pd.DataFrame(
            {
                "feature": self.feature_names_,
                "importance": importance,
            }
        )

        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def get_training_stats(self) -> Optional[Dict[str, Any]]:
        """
        Lấy thống kê về quá trình huấn luyện.
        """
        if not self.is_fitted_:
            logger.warning("Model chưa được huấn luyện")
            return None

        stats = {
            "n_estimators": self.model.n_estimators,
            "n_features": self.model.n_features_in_,
        }

        return stats