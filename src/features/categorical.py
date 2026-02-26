"""
Module Mã Hóa Biến Phân Loại (Categorical Encoding)
===================================================
Mục đích: Mã hóa tần suất, mã hóa mục tiêu (Target Encoding).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from sklearn.model_selection import KFold
import warnings
from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


class CategoricalEncoder:
    """
    Mã hóa các biến phân loại sử dụng nhiều phương pháp.
    Frequency encoding và Target encoding là hiệu quả nhất cho dữ liệu khách hàng.
    """
    
    def __init__(self, config: Dict):
        """
        Khởi tạo encoder với cấu hình.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.cat_config = config.get('feature_engineering', {}).get('categorical_encoding', {})
        self.encoders = {}
        
    def fit(self, df: pd.DataFrame, categorical_cols: List[str],
            target_col: Optional[str] = None) -> 'CategoricalEncoder':
        """
        Học quy tắc mã hóa từ dữ liệu huấn luyện.
        
        Args:
            df: Training DataFrame
            categorical_cols: Danh sách cột phân loại
            target_col: Cột mục tiêu (cần cho target encoding)
            
        Returns:
            self
        """
        logger.info("Đang học quy tắc mã hóa phân loại...")
        
        # Frequency encoding
        if self.cat_config.get('frequency', {}).get('enabled', True):
            self._fit_frequency_encoding(df, categorical_cols)
        
        # Target encoding
        if self.cat_config.get('target', {}).get('enabled', True) and target_col:
            self._fit_target_encoding_params(df, categorical_cols, target_col)
        
        logger.info(f"Đã học quy tắc cho {len(self.encoders)} loại mã hóa phân loại.")
        return self
    
    def transform(self, df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        """
        Áp dụng mã hóa.
        
        Args:
            df: DataFrame đầu vào
            is_train: Có phải tập huấn luyện không (để dùng OOF cho Target Enc)
            
        Returns:
            DataFrame đã biến đổi
        """
        logger.info("Đang áp dụng mã hóa phân loại...")
        df_encoded = df.copy()
        n_features_before = df_encoded.shape[1]
        
        # Áp dụng Frequency Encoding
        if 'frequency' in self.encoders:
            df_encoded = self._apply_frequency_encoding(df_encoded)
        
        # Áp dụng Target Encoding
        if 'target' in self.encoders:
            # QUAN TRỌNG: Nếu là train, ta phải dùng K-Fold OOF để tránh Data Leakage
            # Nếu là test, ta dùng global mean maps đã học
            if is_train:
                df_encoded = self._apply_target_encoding_oof(df_encoded)
            else:
                df_encoded = self._apply_target_encoding_test(df_encoded)
        
        n_features_after = df_encoded.shape[1]
        n_new = n_features_after - n_features_before
        logger.info(f"Đã tạo {n_new} đặc trưng mã hóa phân loại mới.")
        
        return df_encoded
    
    def fit_transform(self, df: pd.DataFrame, categorical_cols: List[str],
                     target_col: Optional[str] = None) -> pd.DataFrame:
        """Học và biến đổi trong một bước (cho tập huấn luyện)."""
        return self.fit(df, categorical_cols, target_col).transform(df, is_train=True)
    
    def _safe_cast_float(self, series: pd.Series) -> pd.Series:
        """Helper để đảm bảo kiểu float an toàn (tránh float16)."""
        if pd.api.types.is_float_dtype(series) and series.dtype == 'float16':
            return series.astype('float32')
        return series

    def _fit_frequency_encoding(self, df: pd.DataFrame, categorical_cols: List[str]):
        """Học map tần suất."""
        freq_config = self.cat_config.get('frequency', {})
        normalize = freq_config.get('normalize', True)
        
        freq_maps = {}
        
        for col in categorical_cols:
            if col not in df.columns: continue
            
            try:
                # Đếm tần suất
                freq = df[col].value_counts()
                
                if normalize:
                    freq = freq / len(df)
                
                freq_maps[col] = freq.to_dict()
            except Exception as e:
                logger.error(f"Lỗi khi fit frequency encoding cho cột {col}: {str(e)}")
        
        self.encoders['frequency'] = {
            'maps': freq_maps,
            'normalize': normalize,
            'suffix': freq_config.get('add_suffix', '_freq')
        }
        
        if freq_maps:
            logger.info(f"  -> Frequency encoding: {len(freq_maps)} cột.")
    
    def _apply_frequency_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        """Áp dụng Frequency Encoding."""
        freq_encoder = self.encoders.get('frequency', {})
        maps = freq_encoder.get('maps', {})
        suffix = freq_encoder.get('suffix', '_freq')
        
        for col, freq_map in maps.items():
            if col not in df.columns: continue

            try:
                new_col = f"{col}{suffix}"
                
                # Safe cast input
                col_data = self._safe_cast_float(df[col])

                # Map và ép kiểu float32
                df[new_col] = col_data.map(freq_map).astype('float32').fillna(0)
            except Exception as e:
                logger.warning(f"Lỗi khi apply frequency encoding cho cột {col}: {str(e)}. Gán 0.")
                df[f"{col}{suffix}"] = 0.0
        
        return df
    
    def _fit_target_encoding_params(self, df: pd.DataFrame, categorical_cols: List[str],
                            target_col: str):
        """
        Lưu các tham số cần thiết cho Target Encoding.
        """
        target_config = self.cat_config.get('target', {})
        smoothing = target_config.get('smoothing', 10)
        
        target_maps = {} 
        
        # Target đã được transform 0/1 bởi TargetTransformer, nên ta dùng trực tiếp
        # Tuy nhiên vẫn nên convert sang float để tính toán mean an toàn
        try:
            target_series = df[target_col].astype(float)
            global_mean = target_series.mean()
        except Exception as e:
            logger.error(f"Lỗi khi tính global mean cho target encoding: {str(e)}")
            return
        
        for col in categorical_cols:
            if col not in df.columns: continue
            
            try:
                # Safe cast feature
                col_data = self._safe_cast_float(df[col])
                
                # Tính mean
                temp_df = pd.DataFrame({col: col_data, 'target': target_series})
                category_means = temp_df.groupby(col)['target'].agg(['mean', 'count'])
                
                # Smoothing
                smoothed_means = (
                    (category_means['mean'] * category_means['count'] + global_mean * smoothing) /
                    (category_means['count'] + smoothing)
                )
                
                target_maps[col] = {
                    'means': smoothed_means.to_dict(),
                    'global_mean': global_mean
                }
            except Exception as e:
                logger.error(f"Lỗi khi fit target encoding cho cột {col}: {str(e)}")
        
        self.encoders['target'] = {
            'maps': target_maps,
            'target_col': target_col,
            'categorical_cols': categorical_cols,
            'suffix': target_config.get('add_suffix', '_te'),
            'smoothing': smoothing,
            'cv_folds': target_config.get('cv_folds', 5),
            'noise': target_config.get('noise', 0.01)
        }
        
        if target_maps:
            logger.info(f"  -> Target encoding: {len(target_maps)} cột.")

    def _apply_target_encoding_oof(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Áp dụng Target Encoding OOF an toàn.
        """
        target_encoder = self.encoders.get('target', {})
        target_col = target_encoder.get('target_col')
        categorical_cols = target_encoder.get('categorical_cols', [])
        suffix = target_encoder.get('suffix', '_te')
        n_splits = target_encoder.get('cv_folds', 5)
        smoothing = target_encoder.get('smoothing', 10)
        noise_level = target_encoder.get('noise', 0.01)
        
        df_out = df.copy()
        
        try:
            kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
            target_series = df[target_col].astype(float)
        except Exception as e:
            logger.error(f"Lỗi khởi tạo OOF Target Encoding: {str(e)}")
            return df

        # Khởi tạo cột
        for col in categorical_cols:
            if col in df.columns:
                df_out[f"{col}{suffix}"] = np.nan
                df_out[f"{col}{suffix}"] = df_out[f"{col}{suffix}"].astype('float32')

        # Chạy từng fold
        try:
            for train_idx, val_idx in kf.split(df):
                X_tr, X_val = df.iloc[train_idx], df.iloc[val_idx]
                y_tr = target_series.iloc[train_idx]
                global_mean_fold = y_tr.mean()
                
                for col in categorical_cols:
                    if col not in df.columns: continue
                    
                    try:
                        # Safe cast
                        col_data_tr = self._safe_cast_float(X_tr[col])
                        val_col_data = self._safe_cast_float(X_val[col])

                        temp_df_fold = pd.DataFrame({col: col_data_tr, 'target': y_tr})
                        agg = temp_df_fold.groupby(col)['target'].agg(['count', 'mean'])
                        
                        smooth_map = (
                            (agg['count'] * agg['mean'] + global_mean_fold * smoothing) / 
                            (agg['count'] + smoothing)
                        )
                        
                        # Map
                        df_out.loc[X_val.index, f"{col}{suffix}"] = val_col_data.map(smooth_map).astype('float32').fillna(global_mean_fold)
                    except Exception as e:
                        # Chỉ log warning 1 lần hoặc debug, tránh spam log nếu lỗi lặp lại mọi fold
                         pass 
        except Exception as e:
            logger.error(f"Lỗi trong vòng lặp OOF: {str(e)}")

        # Add noise
        if noise_level > 0:
            for col in categorical_cols:
                col_name = f"{col}{suffix}"
                if col_name in df_out.columns:
                    df_out[col_name] += np.random.normal(0, noise_level, size=len(df_out))

        return df_out

    def _apply_target_encoding_test(self, df: pd.DataFrame) -> pd.DataFrame:
        """Áp dụng Target Encoding cho tập Test (Dùng map toàn cục đã học)."""
        target_encoder = self.encoders.get('target', {})
        maps = target_encoder.get('maps', {})
        suffix = target_encoder.get('suffix', '_te')
        
        for col, encoding_map in maps.items():
            if col in df.columns:
                new_col = f"{col}{suffix}"
                means = encoding_map['means']
                global_mean = encoding_map['global_mean']
                
                # Map giá trị
                
                # Upcast float16 to float32
                col_data = df[col]
                if pd.api.types.is_float_dtype(col_data) and col_data.dtype == 'float16':
                    col_data = col_data.astype('float32')

                df[new_col] = col_data.map(means).astype('float32').fillna(global_mean)
        
        return df


if __name__ == "__main__":
    logger.info("Module Categorical Encoder - Đã sẵn sàng!")
