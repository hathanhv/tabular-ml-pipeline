"""
Module Mô Hình XGBoost
=======================
Mục đích: Wrapper cho XGBoost Classifier với đầy đủ tính năng.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from typing import Optional, Union, Dict, Any
import warnings

from .base import BaseModel
from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


class XGBoostModel(BaseModel):
    """
    XGBoost Model wrapper kế thừa từ BaseModel.
    """
    
    def __init__(self, name: str, params: Dict[str, Any], cat_cols: Optional[list] = None):
        """
        Khởi tạo XGBoost model.
        
        Args:
            name: Tên mô hình
            params: Tham số mô hình
            cat_cols: Danh sách các cột categorical (nếu có)
        """
        super().__init__(name, params)
        self.cat_cols = cat_cols or []
        
        # Tách early_stopping params ra khỏi model params
        self.early_stopping_rounds = None
        if 'early_stopping_rounds' in params:
            self.early_stopping_rounds = params.pop('early_stopping_rounds')
        
        # Enable categorical nếu có categorical columns
        if self.cat_cols:
            params['enable_categorical'] = True
        
        # Khởi tạo model
        self.model = xgb.XGBClassifier(**params)
    
    def fit(self, 
            X_train: Union[pd.DataFrame, np.ndarray], 
            y_train: Union[pd.Series, np.ndarray],
            X_valid: Optional[Union[pd.DataFrame, np.ndarray]] = None,
            y_valid: Optional[Union[pd.Series, np.ndarray]] = None) -> 'XGBoostModel':
        """
        Huấn luyện mô hình XGBoost.
        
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
        
        # Chuẩn bị eval_set
        eval_set = None
        
        if X_valid is not None and y_valid is not None:
            y_valid = self._validate_y(y_valid)
            eval_set = [(X_valid, y_valid)]
        
        # Huấn luyện
        logger.info(f"[{self.name}] Đang huấn luyện XGBoost...")
        
        fit_params = {}
        if eval_set:
            fit_params['eval_set'] = eval_set
            if self.early_stopping_rounds:
                fit_params['early_stopping_rounds'] = self.early_stopping_rounds
                fit_params['verbose'] = False
        
        self.model.fit(X_train, y_train, **fit_params)
        
        self.is_fitted_ = True
        logger.info(f"[{self.name}] Hoàn thành huấn luyện")
        
        return self
    
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Dự đoán xác suất lớp 1.
        
        Args:
            X: Dữ liệu cần dự đoán
            
        Returns:
            np.ndarray: Xác suất lớp 1, shape (n_samples,)
        """
        # Dự đoán xác suất cho lớp 1
        proba = self.model.predict_proba(X)
        return proba[:, 1]
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Dự đoán nhãn.
        
        Args:
            X: Dữ liệu cần dự đoán
            
        Returns:
            np.ndarray: Nhãn dự đoán
        """
        return self.model.predict(X)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Lấy feature importance.
        
        Returns:
            pd.DataFrame: DataFrame với các cột 'feature', 'importance', 'importance_type'
        """
        
        # XGBoost có 3 loại importance
        importance_types = ['weight', 'gain', 'cover']
        
        result = []
        for imp_type in importance_types:
            importance_dict = self.model.get_booster().get_score(importance_type=imp_type)
            
            for feat, score in importance_dict.items():
                result.append({
                    'feature': feat,
                    'importance': score,
                    'importance_type': imp_type
                })
        
        return pd.DataFrame(result)
