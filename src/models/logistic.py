"""
Module Mô Hình Logistic Regression
=================================
Mục đích: Wrapper cho Logistic Regression từ scikit-learn.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from typing import Optional, Union, Dict, Any
import warnings

from .base import BaseModel
from src.utils import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


class LogisticModel(BaseModel):
    """
    Logistic Regression Model wrapper kế thừa từ BaseModel.

    Dùng cho:
    - Baseline
    - Interpretability
    - Benchmark với model phức tạp
    """

    def __init__(self, name: str, params: Dict[str, Any]):
        """
        Khởi tạo Logistic Regression model.

        Args:
            name: Tên mô hình
            params: Tham số cho sklearn.linear_model.LogisticRegression
        """
        super().__init__(name, params)
        self.model = LogisticRegression(**params)

    def fit(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_valid: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_valid: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> "LogisticModel":
        """
        Huấn luyện mô hình Logistic Regression.
        """
        # Lưu feature names
        self._set_feature_names_from_X(X_train)

        # Validate y
        y_train = self._validate_y(y_train)

        logger.info(f"[{self.name}] Training Logistic Regression...")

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

        # Lấy xác suất lớp dương (class 1)
        return proba[:, 1]

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Lấy độ quan trọng của feature dựa trên |coefficient|.
        """
        if not self.is_fitted_:
            logger.warning("Model chưa được huấn luyện")
            return None

        coefficients = self.model.coef_[0]

        df = pd.DataFrame(
            {
                "feature": self.feature_names_,
                "importance": np.abs(coefficients),
                "coefficient": coefficients,
            }
        )

        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def get_coefficients(self) -> Optional[pd.DataFrame]:
        """
        Lấy hệ số hồi quy + intercept (phục vụ interpret).
        """
        if not self.is_fitted_:
            logger.warning("Model chưa được huấn luyện")
            return None

        coef_df = pd.DataFrame(
            {
                "feature": self.feature_names_,
                "coefficient": self.model.coef_[0],
                "abs_coefficient": np.abs(self.model.coef_[0]),
            }
        )

        intercept_df = pd.DataFrame(
            {
                "feature": ["(intercept)"],
                "coefficient": [self.model.intercept_[0]],
                "abs_coefficient": [np.abs(self.model.intercept_[0])],
            }
        )

        return pd.concat([intercept_df, coef_df], ignore_index=True)