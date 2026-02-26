"""
Feature Engineering Pipeline
============================
Mục đích: Điều phối toàn bộ quy trình tạo đặc trưng.
"""

import pandas as pd
import json
import os
from typing import Dict, Tuple
from pathlib import Path

from .basic import BasicTransformer
from .categorical import CategoricalEncoder
from .aggregation import AggregationTransformer
from src.utils import get_logger

logger = get_logger(__name__)


class FeatureEngineeringPipeline:
    """
    Pipeline tạo đặc trưng toàn diện.
    
    Đầu vào: Dữ liệu sạch từ Person 1.
    Đầu ra: Các đặc trưng đã được kỹ thuật cho Modeling Lead.
    """
    
    def __init__(self, config: Dict):
        """
        Khởi tạo pipeline với cấu hình.
        
        Args:
            config: Từ điển cấu hình (base + feature engineering)
        """
        self.config = config
        self.basic_transformer = BasicTransformer(config)
        self.categorical_encoder = CategoricalEncoder(config)
        self.aggregation_transformer = AggregationTransformer(config)
        
        # Tải thông tin cột từ Data Cleaning
        self.column_info = self._load_column_info()
        
    def _load_column_info(self) -> Dict:
        """Tải thông tin cột từ đầu ra của Data Cleaning."""
        column_info_path = self.config['paths']['column_info']
        
        if not os.path.exists(column_info_path):
            raise FileNotFoundError(
                f"Không tìm thấy thông tin cột: {column_info_path}\n"
                f"Person 1 đã hoàn thành việc làm sạch dữ liệu chưa?"
            )
        
        with open(column_info_path, 'r', encoding='utf-8') as f:
            column_info = json.load(f)
        
        logger.info(f"Da tai thong tin cot tu Data Cleaning.")
        return column_info
    
    def run(self, save_outputs: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Chạy toàn bộ pipeline tạo đặc trưng.
        
        Args:
            save_outputs: Có lưu các đặc trưng đã tạo hay không
            
        Returns:
            Tuple (train_features, test_features)
        """
        logger.info("="*70)
        logger.info("BATCH DAU FEATURE ENGINEERING PIPELINE")
        logger.info("="*70)
        
        # Bước 1: Tải dữ liệu sạch
        logger.info("-"*70)
        logger.info("BUOC 1: TAI DU LIEU SACH (tu Data Cleaning)")
        logger.info("-"*70)
        train_df, test_df = self._load_cleaned_data()
        
        # Bước 2: Kiểm tra cấu trúc dữ liệu
        logger.info("-"*70)
        logger.info("BUOC 2: PHAN TICH CAU TRUC DU LIEU")
        logger.info("-"*70)
        is_transactional = self._check_transactional(train_df)
        
        # Bước 3: Biến đổi cơ bản
        logger.info("-"*70)
        logger.info("BUOC 3: BIEN DOI CO BAN")
        logger.info("-"*70)
        train_df = self._apply_basic_transforms(train_df, fit=True)
        test_df = self._apply_basic_transforms(test_df, fit=False)
        
        # Bước 4: Mã hóa phân loại
        logger.info("-"*70)
        logger.info("BUOC 4: MA HOA PHAN LOAI")
        logger.info("-"*70)
        train_df = self._apply_categorical_encoding(train_df, fit=True)
        test_df = self._apply_categorical_encoding(test_df, fit=False)
        
        # Bước 5: Tổng hợp (nếu là dữ liệu giao dịch)
        if is_transactional:
            logger.info("-"*70)
            logger.info("BUOC 5: DAC TRUNG TONG HOP (AGGREGATION)")
            logger.info("-"*70)
            train_df = self._apply_aggregation(train_df, fit=True)
            test_df = self._apply_aggregation(test_df, fit=False)
        
        # Bước 6: Chuẩn bị cuối cùng
        logger.info("-"*70)
        logger.info("BUOC 6: CHUAN BI CUOI CUNG")
        logger.info("-"*70)
        train_features, test_features = self._prepare_final_features(train_df, test_df)
        
        # Bước 7: Lưu đầu ra
        if save_outputs:
            logger.info("-"*70)
            logger.info("BUOC 7: LUU DAU RA")
            logger.info("-"*70)
            self._save_outputs(train_features, test_features)
        
        # Tổng kết
        self._print_summary(train_features, test_features)
        
        logger.info("="*70)
        logger.info("HOAN THANH FEATURE ENGINEERING PIPELINE")
        logger.info("="*70)
        
        return train_features, test_features
    
    def _load_cleaned_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Tải dữ liệu sạch từ Person 1."""
        train_path = self.config['paths']['processed_train']
        test_path = self.config['paths']['processed_test']
        
        logger.info(f"Dang tai du lieu sach...")
        try:
            train_df = pd.read_parquet(train_path)
            test_df = pd.read_parquet(test_path)
        except Exception as e:
             logger.error(f"Lỗi khi đọc file parquet: {e}")
             raise e
        
        logger.info(f"   -> Train: {train_df.shape}")
        logger.info(f"   -> Test: {test_df.shape}")
        
        return train_df, test_df
    
    def _check_transactional(self, train_df: pd.DataFrame) -> bool:
        """Kiểm tra xem dữ liệu có phải dạng giao dịch không."""
        agg_config = self.config.get('feature_engineering', {}).get('aggregation', {})
        
        if not agg_config.get('enabled', False):
            logger.info("   -> Aggregation da bi tat trong config")
            return False
        
        group_col = agg_config.get('group_by', 'customer_id')
        
        if group_col not in train_df.columns:
            logger.warning(f"   -> Khong tim thay cot nhom '{group_col}'")
            return False
        
        n_unique = train_df[group_col].nunique()
        n_rows = len(train_df)
        
        is_transactional = n_unique < n_rows
        
        if is_transactional:
            logger.info(f"   ✓ Du lieu giao dich: {n_rows} dong, {n_unique} '{group_col}' du nhat")
        else:
            logger.info(f"   -> Khong phai giao dich: 1 dong moi '{group_col}'")
        
        return is_transactional
    
    def _apply_basic_transforms(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Áp dụng các biến đổi cơ bản."""
        numeric_cols = self.column_info.get('numeric_cols', [])
        target_col = self.column_info.get('target_col')
        
        if fit:
            df = self.basic_transformer.fit_transform(df, numeric_cols, target_col)
        else:
            df = self.basic_transformer.transform(df)
        
        return df
    
    def _apply_categorical_encoding(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Áp dụng mã hóa phân loại."""
        categorical_cols = self.column_info.get('categorical_cols', [])
        target_col = self.column_info.get('target_col')
        
        if fit:
            # Chỉ truyền target nếu nó tồn tại trong train
            target = target_col if target_col in df.columns else None
            df = self.categorical_encoder.fit_transform(df, categorical_cols, target)
        else:
            df = self.categorical_encoder.transform(df, is_train=False)
        
        return df
    
    def _apply_aggregation(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """Áp dụng đặc trưng tổng hợp."""
        numeric_cols = self.column_info.get('numeric_cols', [])
        time_col = self.column_info.get('time_col') # Sử dụng time_col từ column_info (nếu có)
        
        # Nếu column_info không có time_col nhưng config có
        if not time_col:
             time_col = self.config['columns'].get('time_col')

        if fit:
            df = self.aggregation_transformer.fit_transform(df, numeric_cols, time_col)
        else:
            df = self.aggregation_transformer.transform(df, numeric_cols, time_col)
        
        return df
    
    def _prepare_final_features(self, train_df: pd.DataFrame, 
                                test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Chuẩn bị tập đặc trưng cuối cùng."""
        logger.info("Dang chuan bi cac dac trung cuoi cung...")
        
        # Lấy metadata
        id_cols = self.column_info.get('id_cols', [])
        target_col = self.column_info.get('target_col')
        
        # Tách đặc trưng và mục tiêu
        # Loại bỏ các cột ID và Target khỏi tập features
        feature_cols = [c for c in train_df.columns if c not in id_cols and c != target_col]
        
        # Train features (giữ lại target để huấn luyện)
        # Sắp xếp cột để nhất quán
        final_cols = feature_cols + [target_col] if target_col in train_df.columns else feature_cols
        train_features = train_df[final_cols].copy()
        
        # Test features (không có target)
        test_features = test_df[feature_cols].copy()
        
        logger.info(f"   -> Train features: {train_features.shape}")
        logger.info(f"   -> Test features: {test_features.shape}")
        logger.info(f"   -> Tong so dac trung: {len(feature_cols)}")
        
        return train_features, test_features
    
    def _save_outputs(self, train_features: pd.DataFrame, test_features: pd.DataFrame):
        """Lưu các đặc trưng và metadata."""
        from src.utils import save_parquet_optimized
        
        # Tạo thư mục đầu ra
        features_dir = Path(self.config['paths']['features_train']).parent
        features_dir.mkdir(parents=True, exist_ok=True)
        
        # Lưu features (Dùng hàm tối ưu)
        train_path = self.config['paths']['features_train']
        test_path = self.config['paths']['features_test']
        
        logger.info(f"Dang luu cac dac trung (Optimized Parquet)...")
        save_parquet_optimized(train_features, train_path)
        save_parquet_optimized(test_features, test_path)
        
        # Lưu thông tin đặc trưng (cho Modeling Lead)
        feature_info = self._generate_feature_info(train_features, test_features)
        feature_info_path = self.config['paths']['feature_info']
        
        with open(feature_info_path, 'w', encoding='utf-8') as f:
            json.dump(feature_info, f, indent=2, default=str)
        logger.info(f"   ---> Thong tin dac trung: {feature_info_path}")
        
        logger.info(f"Da luu tat ca dau ra.")
    
    def _generate_feature_info(self, train_features: pd.DataFrame,
                               test_features: pd.DataFrame) -> Dict:
        """Tạo metadata đặc trưng cho Modeling Lead (kèm Nguồn gốc - Provenance)."""
        
        target_col = self.config['columns'].get('target_col')
        feature_cols = [c for c in train_features.columns if c != target_col]
        
        # NEW: Theo dõi nguồn gốc đặc trưng (Provenance)
        feature_provenance = {}
        
        # 1. Đặc trưng gốc từ Person 1
        for col in self.column_info.get('numeric_cols', []):
            if col in feature_cols:
                feature_provenance[col] = {'source': 'original', 'type': 'numeric'}
        
        for col in self.column_info.get('categorical_cols', []):
            if col in feature_cols:
                feature_provenance[col] = {'source': 'original', 'type': 'categorical'}
        
        # 2. Đặc trưng kỹ thuật (Engineered)
        # Basic
        for col in self.basic_transformer.get_feature_names(): # Giả định method này tồn tại hoặc được thêm vào
            if col in feature_cols:
                if '_log' in col:
                    feature_provenance[col] = {'source': 'engineered', 'transformer': 'log_transform', 'parent': col.replace('_log', '')}
                elif '_bin' in col:
                    feature_provenance[col] = {'source': 'engineered', 'transformer': 'binning', 'parent': col.replace('_bin', '')}
                elif '_per_' in col or '_div_' in col:
                     feature_provenance[col] = {'source': 'engineered', 'transformer': 'ratio'}

        # Categorical
        for col in getattr(self.categorical_encoder, 'encoders', {}).get('frequency', {}).get('maps', {}).keys():
             encoded_col = f"{col}_freq" # Convention
             if encoded_col in feature_cols:
                 feature_provenance[encoded_col] = {'source': 'encoded', 'transformer': 'frequency', 'parent': col}

        # Target Encoding
        for col in getattr(self.categorical_encoder, 'encoders', {}).get('target', {}).get('categorical_cols', []):
             encoded_col = f"{col}_te" # Convention
             if encoded_col in feature_cols:
                 feature_provenance[encoded_col] = {'source': 'encoded', 'transformer': 'target_encoding', 'parent': col}

        # Aggregation
        agg_feats = getattr(self.aggregation_transformer, 'agg_features', [])
        for col in agg_feats:
            if col in feature_cols:
                feature_provenance[col] = {'source': 'aggregated', 'transformer': 'aggregation'}

        feature_info = {
            'target_col': target_col,
            'n_features': len(feature_cols),
            'feature_names': feature_cols,
            'feature_provenance': feature_provenance, # ADDED
            'feature_stats': {
                'n_original': len([v for v in feature_provenance.values() if v['source'] == 'original']),
                'n_engineered': len([v for v in feature_provenance.values() if v['source'] == 'engineered']),
                'n_encoded': len([v for v in feature_provenance.values() if v['source'] == 'encoded']),
                 'n_aggregated': len([v for v in feature_provenance.values() if v['source'] == 'aggregated']),
            },
            'warnings': [],
            'ready_for_modeling': True
        }
        
        # Cảnh báo nếu Agggregation Strategy có thể không khớp mục tiêu
        if feature_info['feature_stats']['n_aggregated'] > 0:
            strategy = self.config.get('aggregation', {}).get('strategy', 'broadcast')
            feature_info['warnings'].append(f"Aggregation Strategy: {strategy}. Hãy đảm bảo nó khớp với mục tiêu dự báo (Transaction vs User).")
            
        return feature_info
    
    def _print_summary(self, train_features: pd.DataFrame, test_features: pd.DataFrame):
        """In tổng kết pipeline."""
        logger.info("="*70)
        logger.info("TONG KET FEATURE ENGINEERING")
        logger.info("="*70)
        
        target_col = self.config['columns'].get('target_col')
        feature_cols = [c for c in train_features.columns if c != target_col]
        
        logger.info(f"So luong dac trung:")
        logger.info(f"   Dac trung goc: {len(self.column_info.get('numeric_cols', [])) + len(self.column_info.get('categorical_cols', []))}")
        logger.info(f"   Tong so dac trung mo hinh: {len(feature_cols)}")
        
        logger.info(f"Su dung bo nho:")
        train_mem = train_features.memory_usage(deep=True).sum() / 1024**2
        test_mem = test_features.memory_usage(deep=True).sum() / 1024**2
        logger.info(f"   Train: {train_mem:.1f} MB")
        logger.info(f"   Test: {test_mem:.1f} MB")
        
        logger.info(f"Kich thuoc du lieu:")
        logger.info(f"   Train: {train_features.shape}")
        logger.info(f"   Test: {test_features.shape}")
        
        logger.info("-"*70)
        logger.info("DAU RA CHO MODELING LEAD:")
        logger.info("-"*70)
        logger.info(f"   Checking: {self.config['paths']['features_train']}")
        logger.info(f"   Checking: {self.config['paths']['features_test']}")
        logger.info(f"   Checking: {self.config['paths']['feature_info']}")
        logger.info(f"   -> Modeling Lead có thể bắt đầu huấn luyện!")


def run_feature_pipeline(config: Dict = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hàm tiện ích giúp chạy pipeline tạo đặc trưng với một config duy nhất (đã merge).
    """
    if config is None:
        from src.config import BASE_CONFIG
        config = BASE_CONFIG
        
    pipeline = FeatureEngineeringPipeline(config)
    return pipeline.run(save_outputs=True)


def run_pipeline(base_config: Dict, feature_config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hàm tiện ích để chạy toàn bộ pipeline.
    
    Args:
        base_config: Cấu hình cơ bản (base.yaml)
        feature_config: Cấu hình tạo đặc trưng (feature_engineering.yaml)
        
    Returns:
        Tuple (train_features, test_features)
    """
    # Merge configs
    # Lưu ý: feature_config nên nằm trong key 'feature_engineering' của base_config
    # Nhưng nếu format của feature_config là dict phẳng chứa key 'feature_engineering', ta merge thẳng
    # Giả định feature_config có cấu trúc: {'feature_engineering': {...}}
    config = base_config.copy()
    if 'feature_engineering' in feature_config:
        config['feature_engineering'] = feature_config['feature_engineering']
    else:
        # Fallback nếu feature_config chính là nội dung bên trong
        config['feature_engineering'] = feature_config
        
    pipeline = FeatureEngineeringPipeline(config)
    return pipeline.run(save_outputs=True)


if __name__ == "__main__":
    logger.info("Feature Engineering Pipeline - Da san sang!")
