"""
Module Dự Đoán và Tạo Submission
================================
Mục đích: Thực hiện dự đoán trên test set và tạo file submission.
"""

import pandas as pd
import numpy as np
import joblib
import yaml
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
from datetime import datetime
import json
import warnings

from .base import BaseModel
from .lgbm import LGBMModel
from .catboost import CatBoostModel
from .logistic import LogisticModel
from .gradient import GradientBoostingModel
from .hist_gbdt import HistGradientBoostingModel
from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


class ModelPredictor:
    """
    Lớp thực hiện dự đoán trên test set và tạo submission.
    
    Hỗ trợ:
    - Dự đoán ensemble từ multiple fold models
    - Tính toán confidence scores
    - Tạo file submission theo định dạng yêu cầu
    """
    
    def __init__(self, config_path: str = "configs/base.yaml"):
        """
        Khởi tạo Predictor.
        
        Args:
            config_path: Đường dẫn tới file config chính
        """
        self.config_path = config_path
        self.config = None
        self.X_test = None
        self.test_ids = None
        self.model_paths = []
        self.predictions = None
        
        self._load_config()
    
    def _load_config(self) -> None:
        """Load cấu hình từ yaml."""
        logger.info(f"Đang tải config từ: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        logger.info("[OK] Đã load config")
    
    def load_test_data(self) -> None:
        """Tải dữ liệu test features (đồng bộ với training)."""
        test_path = self.config['paths']['features_test']
        logger.info(f"Đang tải test features: {test_path}")
        
        self.X_test = pd.read_parquet(test_path)
        logger.info(f"[OK] Raw test shape: {self.X_test.shape}")

        # ================================
        # 1. Load feature_info.json
        # ================================
        feature_info_path = Path("data/features/feature_info.json")
        if not feature_info_path.exists():
            raise FileNotFoundError("feature_info.json không tồn tại")

        with open(feature_info_path, "r", encoding="utf-8") as f:
            feature_info = json.load(f)

        # ================================
        # 2. Lọc feature giống training
        #    (bỏ categorical original)
        # ================================
        valid_features = [
            name for name, info in feature_info["feature_provenance"].items()
            if not (info.get("type") == "categorical" and info.get("source") == "original")
        ]

        self.X_test = self.X_test[valid_features]
        logger.info(f"[OK] Filtered test shape: {self.X_test.shape}")

        # ================================
        # 3. Ép numeric + fillna
        # ================================
        self.X_test = self.X_test.apply(pd.to_numeric, errors="coerce")
        self.X_test = self.X_test.fillna(-1)

        # ================================
        # 4. Lưu test IDs (nếu có)
        # ================================
        id_cols = self.config['columns'].get('id_cols', [])
        if id_cols and id_cols[0] in self.X_test.columns:
            self.test_ids = self.X_test[id_cols[0]].values
            logger.info(f"[OK] Lưu {len(self.test_ids)} test IDs")

    
    def load_models(self, model_dir: str = "outputs/models", model_type: str = "lgbm") -> None:
        """
        Tải tất cả fold models theo đúng model_type.
        """
        model_dir = Path(model_dir)

        # 👉 CHỖ QUAN TRỌNG NẰM Ở ĐÂY
        model_paths = sorted(model_dir.glob(f"{model_type}*.joblib"))

        logger.info(f"[LOAD MODELS] Tìm thấy {len(model_paths)} {model_type} models")

        if not model_paths:
            logger.warning(f"Không tìm thấy {model_type} models trong {model_dir}")
            return

        self.model_paths = model_paths
        logger.info(f"[OK] Đã load {len(self.model_paths)} model paths")

    
    def ensemble_predict(self, 
                        model_type: str = 'lgbm',
                        use_median: bool = False) -> np.ndarray:
        """
        Dự đoán ensemble từ multiple fold models.
        
        Args:
            model_type: Loại model (lgbm, catboost, logistic, gradient_boosting, hist_gradient_boosting)
            use_median: Dùng median thay vì mean để combine predictions
            
        Returns:
            Predictions shape (n_test,)
        """
        if not self.model_paths:
            logger.error("Chưa load models. Gọi load_models() trước.")
            return None
        
        if self.X_test is None:
            logger.error("Chưa load test data. Gọi load_test_data() trước.")
            return None
        
        logger.info(f"[ENSEMBLE] Đang dự đoán với {len(self.model_paths)} fold models...")
        
        all_preds = []
        
        for i, model_path in enumerate(self.model_paths):
            logger.info(f"[{i+1}/{len(self.model_paths)}] Loading {model_path.name}...")
            
            # Tạo model instance
            model = self._create_model_instance(model_type)
            
            # Tải model
            model.load(str(model_path))
            
            # Dự đoán
            preds = model.predict_proba(self.X_test)
            all_preds.append(preds)
        
        # Combine predictions
        if use_median:
            ensemble_preds = np.median(all_preds, axis=0)
            logger.info("[ENSEMBLE] Dùng median để combine predictions")
        else:
            ensemble_preds = np.mean(all_preds, axis=0)
            logger.info("[ENSEMBLE] Dùng mean để combine predictions")
        
        self.predictions = ensemble_preds
        logger.info(f"[OK] Ensemble predictions shape: {ensemble_preds.shape}")
        
        return ensemble_preds
    
    def _create_model_instance(self, model_type: str) -> BaseModel:
        """
        Tạo model instance.
        
        Args:
            model_type: Loại model
            
        Returns:
            Model instance
        """
        if model_type == 'lgbm':
            return LGBMModel(name='ensemble', params={})
        elif model_type == 'catboost':
            return CatBoostModel(name='ensemble', params={})
        elif model_type == 'logistic':
            return LogisticModel(name='ensemble', params={})
        elif model_type == 'gradient_boosting':
            return GradientBoostingModel(name='ensemble', params={})
        elif model_type == 'hist_gradient_boosting':
            return HistGradientBoostingModel(name='ensemble', params={})
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def load_sample_submission(self) -> pd.DataFrame:
        """
        Tải sample submission template.
        
        Returns:
            Sample submission DataFrame
        """
        sub_path = self.config['paths']['raw_submission']
        logger.info(f"Đang tải sample submission: {sub_path}")
        
        sample_sub = pd.read_csv(sub_path)
        logger.info(f"[OK] Sample submission shape: {sample_sub.shape}")
        
        return sample_sub
    
    def create_submission(self, 
                         predictions: Optional[np.ndarray] = None,
                         threshold: float = 0.5,
                         save_path: Optional[str] = None) -> pd.DataFrame:
        """
        Tạo file submission.
        
        Args:
            predictions: Dự đoán xác suất (nếu None dùng self.predictions)
            threshold: Ngưỡng quyết định cho binary classification
            save_path: Đường dẫn lưu file (nếu None sẽ auto-generate)
            
        Returns:
            Submission DataFrame
        """
        if predictions is None:
            predictions = self.predictions
        
        if predictions is None:
            logger.error("Chưa có predictions. Gọi ensemble_predict() trước.")
            return None
        
        # Tải sample submission
        sample_sub = self.load_sample_submission()
        
        # Tạo submission
        submission = sample_sub.copy()
        
        # Cột target
        target_col = self.config['columns']['target_col']
        
        # Xác định format submission (probability hay class prediction)
        if len(sample_sub) == len(predictions):
            # Có thể là probability hoặc prediction
            if sample_sub[target_col].dtype == 'float64' or sample_sub[target_col].min() >= 0 and sample_sub[target_col].max() <= 1:
                # Format probability
                submission[target_col] = predictions
                logger.info("[SUBMISSION] Dùng format probability")
            else:
                # Format binary prediction
                submission[target_col] = (predictions >= threshold).astype(int)
                logger.info(f"[SUBMISSION] Dùng format binary prediction (threshold={threshold})")
        else:
            logger.error(f"Shape mismatch: predictions {len(predictions)} vs submission {len(sample_sub)}")
            return None
        
        # Lưu file
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            sub_dir = Path(self.config['paths']['submissions_dir'])
            sub_dir.mkdir(parents=True, exist_ok=True)
            save_path = sub_dir / f'submission_{timestamp}.csv'
        
        submission.to_csv(save_path, index=False)
        logger.info(f"[OK] Đã lưu submission: {save_path}")
        
        return submission
    
    def analyze_predictions(self) -> Dict:
        """
        Phân tích thống kê predictions.
        
        Returns:
            Dictionary với các thống kê
        """
        if self.predictions is None:
            logger.error("Chưa có predictions")
            return None
        
        stats = {
            'count': len(self.predictions),
            'mean': float(np.mean(self.predictions)),
            'std': float(np.std(self.predictions)),
            'min': float(np.min(self.predictions)),
            'max': float(np.max(self.predictions)),
            'median': float(np.median(self.predictions)),
            'q25': float(np.percentile(self.predictions, 25)),
            'q75': float(np.percentile(self.predictions, 75)),
        }
        
        # Tính phần trăm class 1 nếu binary
        if np.max(self.predictions) <= 1 and np.min(self.predictions) >= 0:
            class1_pct = float(np.mean(self.predictions >= 0.5) * 100)
            stats['class_1_percentage'] = class1_pct
        
        return stats
    
    def run_pipeline(self, 
                    model_type: str = 'lgbm',
                    model_dir: str = "outputs/models",
                    save_submission: bool = True) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Chạy toàn bộ pipeline prediction và submission.
        
        Args:
            model_type: Loại model
            model_dir: Thư mục chứa fold models
            save_submission: Có lưu file submission không
            
        Returns:
            (predictions, submission_df)
        """
        print("\n" + "="*70)
        print("[START] PIPELINE DỰ ĐOÁN VÀ SUBMISSION")
        print("="*70)
        
        # Load test data
        print("\n" + "-"*70)
        print("BƯỚC 1: TẢI DỮ LIỆU TEST")
        print("-"*70)
        self.load_test_data()
        
        # Load models
        print("\n" + "-"*70)
        print("BƯỚC 2: TẢI CÁC FOLD MODELS")
        print("-"*70)
        self.load_models(model_dir)
        
        # Ensemble predict
        print("\n" + "-"*70)
        print("BƯỚC 3: ENSEMBLE PREDICTION")
        print("-"*70)
        predictions = self.ensemble_predict(model_type)
        
        # Analyze predictions
        print("\n" + "-"*70)
        print("BƯỚC 4: PHÂN TÍCH PREDICTIONS")
        print("-"*70)
        stats = self.analyze_predictions()
        for key, value in stats.items():
            print(f"  {key}: {value:.6f}" if isinstance(value, float) else f"  {key}: {value}")
        
        # Create submission
        submission = None
        if save_submission:
            print("\n" + "-"*70)
            print("BƯỚC 5: TẠO FILE SUBMISSION")
            print("-"*70)
            submission = self.create_submission()
        
        print("\n" + "="*70)
        print("[DONE] HOÀN THÀNH PIPELINE DỰ ĐOÁN")
        print("="*70)
        
        return predictions, submission
