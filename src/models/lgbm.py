"""
Module Mô Hình LightGBM
========================
Mục đích: Wrapper cho LightGBM Classifier với đầy đủ tính năng.
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from typing import Optional, Union, Dict, Any
import warnings

from .base import BaseModel
from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


class LGBMModel(BaseModel):
    """
    LightGBM Model wrapper kế thừa từ BaseModel.
    """
    
    def __init__(self, name: str, params: Dict[str, Any]):
        """
        Khởi tạo LightGBM model.
        
        Args:
            name: Tên mô hình
            params: Tham số mô hình
        """
        super().__init__(name, params)
        
        # Tách early_stopping params ra khỏi model params
        self.early_stopping_rounds = None
        if 'early_stopping_rounds' in params:
            self.early_stopping_rounds = params.pop('early_stopping_rounds')
        
        # Khởi tạo model
        self.model = lgb.LGBMClassifier(**params)
    
    def fit(self, 
            X_train: Union[pd.DataFrame, np.ndarray], 
            y_train: Union[pd.Series, np.ndarray],
            X_valid: Optional[Union[pd.DataFrame, np.ndarray]] = None,
            y_valid: Optional[Union[pd.Series, np.ndarray]] = None) -> 'LGBMModel':
        """
        Huấn luyện mô hình LightGBM.
        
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
        
        # Chuẩn bị callbacks
        callbacks = []
        eval_set = None
        
        if X_valid is not None and y_valid is not None:
            y_valid = self._validate_y(y_valid)
            eval_set = [(X_valid, y_valid)]
            
            # Thêm early stopping nếu có
            if self.early_stopping_rounds:
                callbacks.append(lgb.early_stopping(
                    stopping_rounds=self.early_stopping_rounds,
                    verbose=False
                ))
        
        # Huấn luyện
        logger.info(f"[{self.name}] Đang huấn luyện LightGBM...")
        
        self.model.fit(
            X_train, 
            y_train,
            eval_set=eval_set,
            callbacks=callbacks if callbacks else None
        )
        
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
        
        # LightGBM trả về shape (n_samples, n_classes)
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
        
        importance = self.model.feature_importances_
        
        df = pd.DataFrame({
            'feature': self.feature_names_,
            'importance': importance
        })
        
        df = df.sort_values('importance', ascending=False).reset_index(drop=True)
        
        return df

