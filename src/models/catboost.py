"""
Module Mô Hình CatBoost
========================
Mục đích: Wrapper cho CatBoost Classifier với hỗ trợ categorical features.
"""

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from typing import Optional, Union, Dict, Any, List
import warnings

from .base import BaseModel
from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


class CatBoostModel(BaseModel):
    """
    CatBoost Model wrapper kế thừa từ BaseModel.
    
    Hỗ trợ categorical features tự động.
    """
    
    def __init__(self, name: str, params: Dict[str, Any], cat_cols: Optional[List[Union[str, int]]] = None):
        """
        Khởi tạo CatBoost model.
        
        Args:
            name: Tên mô hình
            params: Tham số mô hình
            cat_cols: Danh sách cột categorical (tên hoặc index)
        """
        super().__init__(name, params)
        
        self.cat_cols = cat_cols or []
        
        # Tách early_stopping params ra khỏi model params
        self.early_stopping_rounds = None
        if 'early_stopping_rounds' in params:
            self.early_stopping_rounds = params.pop('early_stopping_rounds')
        
        # Khởi tạo model
        self.model = CatBoostClassifier(**params)
    
    def fit(self, 
            X_train: Union[pd.DataFrame, np.ndarray], 
            y_train: Union[pd.Series, np.ndarray],
            X_valid: Optional[Union[pd.DataFrame, np.ndarray]] = None,
            y_valid: Optional[Union[pd.Series, np.ndarray]] = None) -> 'CatBoostModel':
        """
        Huấn luyện mô hình CatBoost.
        
        Args:
            X_train: Dữ liệu huấn luyện
            y_train: Nhãn huấn luyện
            X_valid: Dữ liệu validation (tùy chọn)
            y_valid: Nhãn validation (tùy chọn)
            
        Returns:
            self: Mô hình đã được huấn luyện
        """
        # Lưu tên đặc trưng
        self._set_feature_names_from_X(X_train)
        
        # Validate nhãn
        y_train = self._validate_y(y_train)
        
        # Chuyển đổi cat_cols sang indices nếu cần
        cat_features = self._get_cat_indices(X_train)
        
        # Tạo Pool cho CatBoost
        train_pool = Pool(
            data=X_train,
            label=y_train,
            cat_features=cat_features
        )
        
        eval_set = None
        if X_valid is not None and y_valid is not None:
            y_valid = self._validate_y(y_valid)
            eval_set = Pool(
                data=X_valid,
                label=y_valid,
                cat_features=cat_features
            )
        
        # Huấn luyện
        logger.info(f"[{self.name}] Đang huấn luyện CatBoost...")
        
        fit_params = {}
        if eval_set is not None:
            fit_params['eval_set'] = eval_set
            if self.early_stopping_rounds:
                fit_params['early_stopping_rounds'] = self.early_stopping_rounds
        
        self.model.fit(train_pool, **fit_params)
        
        self.is_fitted_ = True
        logger.info(f"[{self.name}] Hoàn thành huấn luyện")
        
        return self
    
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Dự đoán xác suất lớp 1.
        
        Args:
            X: Dữ liệu đầu vào
            
        Returns:
            Xác suất lớp 1, shape (n_samples,)
        """
        X = self._align_X(X)
        
        # CatBoost trả về shape (n_samples, n_classes)
        # Ta chỉ lấy cột thứ 2 (xác suất lớp 1)
        proba = self.model.predict_proba(X)
        
        if proba.ndim == 2:
            return proba[:, 1]
        return proba
    
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Lấy độ quan trọng của các đặc trưng.
        
        Returns:
            DataFrame với cột ['feature', 'importance']
        """
        if not self.is_fitted_:
            logger.warning("Mô hình chưa được huấn luyện")
            return None
        
        importance = self.model.get_feature_importance()
        
        df = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': importance
        })
        
        df = df.sort_values('importance', ascending=False).reset_index(drop=True)
        
        return df
    
    def _get_cat_indices(self, X: Union[pd.DataFrame, np.ndarray]) -> List[int]:
        """
        Chuyển đổi cat_cols sang danh sách indices.
        
        Args:
            X: Dữ liệu đầu vào
            
        Returns:
            Danh sách indices của categorical columns
        """
        if not self.cat_cols:
            return []
        
        if isinstance(X, pd.DataFrame):
            # Nếu cat_cols là tên cột
            if isinstance(self.cat_cols[0], str):
                return [X.columns.get_loc(col) for col in self.cat_cols if col in X.columns]
            # Nếu cat_cols đã là indices
            else:
                return self.cat_cols
        else:
            # Với numpy array, chỉ có thể dùng indices
            if isinstance(self.cat_cols[0], int):
                return self.cat_cols
            else:
                logger.warning("cat_cols phải là indices khi dùng numpy array")
                return []

