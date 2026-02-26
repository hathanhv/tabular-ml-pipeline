"""
Module Mô Hình Cơ Sở (Base Model)
=================================
Mục đích: Định nghĩa abstract base class cho tất cả các mô hình.
"""

import pandas as pd
import numpy as np
import joblib
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Union
from pathlib import Path
import warnings

from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


class BaseModel(ABC):
    """
    Abstract Base Class cho tất cả các mô hình.
    
    Tất cả mô hình con phải implement:
    - fit()
    - predict_proba()
    - get_feature_importance()
    """
    
    def __init__(self, name: str, params: Dict[str, Any]):
        """
        Khởi tạo mô hình cơ sở.
        
        Args:
            name: Tên mô hình
            params: Tham số mô hình
        """
        self.name = name
        self.params = params
        self.model = None
        self.feature_names_ = None
        self.is_fitted_ = False
        
    @abstractmethod
    def fit(self, 
            X_train: Union[pd.DataFrame, np.ndarray], 
            y_train: Union[pd.Series, np.ndarray],
            X_valid: Optional[Union[pd.DataFrame, np.ndarray]] = None,
            y_valid: Optional[Union[pd.Series, np.ndarray]] = None) -> 'BaseModel':
        """
        Huấn luyện mô hình.
        
        Args:
            X_train: Dữ liệu huấn luyện (features)
            y_train: Nhãn huấn luyện (target)
            X_valid: Dữ liệu validation (tùy chọn)
            y_valid: Nhãn validation (tùy chọn)
            
        Returns:
            self: Mô hình đã được huấn luyện
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Dự đoán xác suất cho từng lớp.
        
        Args:
            X: Dữ liệu đầu vào
            
        Returns:
            Xác suất lớp 1 (binary classification), shape (n_samples,)
        """
        pass
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray], threshold: float = 0.5) -> np.ndarray:
        """
        Dự đoán nhãn lớp dựa trên ngưỡng.
        
        Args:
            X: Dữ liệu đầu vào
            threshold: Ngưỡng quyết định (mặc định 0.5)
            
        Returns:
            Nhãn dự đoán (0 hoặc 1), shape (n_samples,)
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    @abstractmethod
    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """
        Lấy độ quan trọng của các đặc trưng.
        
        Returns:
            DataFrame với cột ['feature', 'importance']
        """
        pass
    
    def _check_is_fitted(self) -> None:
        """
        Kiểm tra xem mô hình đã được huấn luyện chưa.
        
        Raises:
            ValueError: Nếu mô hình chưa được huấn luyện
        """
        if not self.is_fitted_:
            raise ValueError(f"Mô hình '{self.name}' chưa được huấn luyện. Gọi fit() trước.")
    
    def save(self, path: Union[str, Path]) -> None:
        """
        Lưu mô hình và metadata.
        
        Args:
            path: Đường dẫn lưu mô hình (.joblib)
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Chuẩn bị dữ liệu lưu trữ
        save_dict = {
            'model': self.model,
            'name': self.name,
            'params': self.params,
            'feature_names': self.feature_names_,
            'is_fitted': self.is_fitted_,
        }
        
        joblib.dump(save_dict, path)
        logger.info(f"[OK] Đã lưu mô hình: {path}")
    
    def load(self, path: Union[str, Path]) -> 'BaseModel':
        """
        Tải mô hình và metadata.
        
        Args:
            path: Đường dẫn file mô hình (.joblib)
            
        Returns:
            self: Mô hình đã được tải
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file mô hình: {path}")
        
        # Tải dữ liệu
        save_dict = joblib.load(path)
        
        self.model = save_dict['model']
        self.name = save_dict['name']
        self.params = save_dict['params']
        self.feature_names_ = save_dict['feature_names']
        self.is_fitted_ = save_dict['is_fitted']
        
        logger.info(f"[OK] Đã tải mô hình: {path}")
        return self
    
    def _set_feature_names_from_X(self, X: Union[pd.DataFrame, np.ndarray]) -> None:
        """
        Lưu tên các đặc trưng từ dữ liệu đầu vào.
        
        Args:
            X: Dữ liệu đầu vào
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f"feature_{i}" for i in range(X.shape[1])]
    
    def _align_X(self, X: Union[pd.DataFrame, np.ndarray]) -> Union[pd.DataFrame, np.ndarray]:
        """
        Kiểm tra và sắp xếp lại các cột của X theo thứ tự đã học.
        
        Args:
            X: Dữ liệu đầu vào
            
        Returns:
            Dữ liệu đã được sắp xếp
        """
        if not self.is_fitted_:
            raise ValueError("Mô hình chưa được huấn luyện. Gọi fit() trước.")
        
        if self.feature_names_ is None:
            return X
        
        if isinstance(X, pd.DataFrame):
            # Kiểm tra các cột
            missing_cols = set(self.feature_names_) - set(X.columns)
            extra_cols = set(X.columns) - set(self.feature_names_)
            
            if missing_cols:
                raise ValueError(f"Thiếu các cột: {missing_cols}")
            
            if extra_cols:
                logger.warning(f"Phát hiện các cột thừa (sẽ bỏ qua): {extra_cols}")
            
            # Sắp xếp lại theo thứ tự đã học
            return X[self.feature_names_]
        
        return X
    
    def _validate_y(self, y: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """
        Kiểm tra và chuyển đổi nhãn về dạng numpy array.
        
        Args:
            y: Nhãn đầu vào
            
        Returns:
            Nhãn dạng numpy array
        """
        if isinstance(y, pd.Series):
            y = y.values
        
        # Kiểm tra giá trị
        unique_vals = np.unique(y)
        if len(unique_vals) > 2:
            logger.warning(f"Phát hiện {len(unique_vals)} lớp khác nhau: {unique_vals}")
        
        return y
    
    def __repr__(self) -> str:
        """Biểu diễn chuỗi của mô hình."""
        return f"{self.__class__.__name__}(name='{self.name}', fitted={self.is_fitted_})"

