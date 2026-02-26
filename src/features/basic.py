"""
Module Đặc Trưng Cơ Bản (Basic Features)
========================================
Mục đích: Biến đổi log, tạo tỷ lệ, chia nhóm (binning).
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import KBinsDiscretizer
import warnings
from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


class BasicTransformer:
    """
    Các biến đổi đặc trưng cơ bản: log, tỷ lệ, binning.
    """
    
    def __init__(self, config: Dict):
        """
        Khởi tạo bộ biến đổi với cấu hình.
        
        Args:
            config: Từ điển cấu hình
        """
        self.config = config
        self.basic_config = config.get('feature_engineering', {}).get('basic_transforms', {})
        self.transform_rules = {}
        self.binners = {}
        
    def fit(self, df: pd.DataFrame, numeric_cols: List[str],
            target_col: Optional[str] = None) -> 'BasicTransformer':
        """
        Học các quy tắc biến đổi từ dữ liệu huấn luyện.
        
        Args:
            df: DataFrame huấn luyện
            numeric_cols: Danh sách tên cột số
            target_col: Tên cột mục tiêu
            
        Returns:
            self
        """
        logger.info("Đang học quy tắc biến đổi cơ bản...")
        
        # === CẢNH BÁO LEAKAGE CHO TIME SERIES ===
        time_col = self.config.get('columns', {}).get('time_col')
        binning_enabled = self.basic_config.get('binning', {}).get('enabled', True)
        
        if time_col is not None and binning_enabled:
            logger.warning(
                f"⚠️ CẢNH BÁO TIỀM ẨN LEAKAGE: Đang có time_col='{time_col}' và binning=enabled. "
                f"KBinsDiscretizer fit trên toàn bộ train set có thể gây minor leakage cho time series. "
                f"Đề xuất: Tắt binning trong config (binning.enabled: false) hoặc chấp nhận rủi ro nhỏ này."
            )
        
        # Học quy tắc biến đổi log
        if self.basic_config.get('log_transform', {}).get('enabled', True):
            self._learn_log_transform(df, numeric_cols)
        
        # Học quy tắc binning
        if self.basic_config.get('binning', {}).get('enabled', True):
            self._learn_binning(df, numeric_cols)
            
        # Học quy tắc tỷ lệ (Smart Ratio Selection)
        if self.basic_config.get('ratio_features', {}).get('enabled', False):
            self._learn_ratio_features(df, numeric_cols, target_col)
        
        logger.info(f"Đã học quy tắc cho {len(self.transform_rules)} loại biến đổi cơ bản.")
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Áp dụng các biến đổi đã học.
        
        Args:
            df: DataFrame đầu vào
            
        Returns:
            DataFrame đã được biến đổi với các đặc trưng mới
        """
        logger.info("Đang áp dụng biến đổi cơ bản...")
        df_transformed = df.copy()
        n_features_before = df_transformed.shape[1]
        
        # Áp dụng biến đổi log
        if 'log_transform' in self.transform_rules:
            df_transformed = self._apply_log_transform(df_transformed)
        
        # Tạo đặc trưng tỷ lệ (Ratio)
        if self.basic_config.get('ratio_features', {}).get('enabled', False):
            df_transformed = self._create_ratio_features(df_transformed)
        
        # Áp dụng binning
        if 'binning' in self.transform_rules:
            df_transformed = self._apply_binning(df_transformed)
        
        n_features_after = df_transformed.shape[1]
        n_new = n_features_after - n_features_before
        logger.info(f"Đã tạo {n_new} đặc trưng cơ bản mới.")
        
        return df_transformed
    
    def fit_transform(self, df: pd.DataFrame, numeric_cols: List[str],
                     target_col: Optional[str] = None) -> pd.DataFrame:
        """Học và biến đổi trong một bước."""
        return self.fit(df, numeric_cols, target_col).transform(df)
    
    def _learn_log_transform(self, df: pd.DataFrame, numeric_cols: List[str]):
        """Xác định cột nào nên được biến đổi log."""
        log_config = self.basic_config.get('log_transform', {})
        
        # Cột chỉ định thủ công
        manual_cols = log_config.get('manual_cols', [])
        
        # Tự động phát hiện cột bị lệch
        auto_detect = log_config.get('auto_detect', True)
        skew_threshold = log_config.get('skew_threshold', 1.0)
        
        cols_to_log = set(manual_cols)
        
        if auto_detect:
            for col in numeric_cols:
                if col in df.columns:
                    # Bỏ qua nếu có giá trị âm
                    if (df[col] < 0).any():
                        continue
                    
                    # Kiểm tra độ lệch (skewness)
                    skewness = df[col].skew()
                    if abs(skewness) > skew_threshold:
                        cols_to_log.add(col)
        
        self.transform_rules['log_transform'] = {
            'cols': list(cols_to_log),
            'method': log_config.get('method', 'log1p')
        }
        
        if cols_to_log:
            logger.info(f"  -> Biến đổi log: {len(cols_to_log)} cột.")
    
    def _apply_log_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Áp dụng biến đổi log."""
        rules = self.transform_rules.get('log_transform', {})
        cols = rules.get('cols', [])
        method = rules.get('method', 'log1p')
        
        for col in cols:
            if col in df.columns:
                new_col = f"{col}_log"
                if method == 'log1p':
                    # log1p an toàn hơn cho số 0
                    df[new_col] = np.log1p(df[col])
                else:
                    df[new_col] = np.log(df[col] + 1e-6)
        
        return df
    
    def _learn_ratio_features(self, df: pd.DataFrame, numeric_cols: List[str], target_col: Optional[str] = None):
        """Học các cặp tỷ lệ (Smart Selection)."""
        ratio_config = self.basic_config.get('ratio_features', {})
        
        # 1. Cặp thủ công (Manual pairs)
        manual_pairs = ratio_config.get('pairs', [])
        
        # 2. Tự động chọn (Auto select)
        auto_enabled = ratio_config.get('auto_select', True)
        n_auto_cols = ratio_config.get('n_auto_cols', 10)
        auto_pairs = []
        
        if auto_enabled and len(numeric_cols) > 0:
            logger.info(f"   [SMART RATIO] Đang tự động chọn top {n_auto_cols} cột tiềm năng...")
            
            top_cols = []
            
            # Chiến lược 1: Chọn theo tương quan với Target (Nếu có Target)
            if target_col and target_col in df.columns:
                try:
                    # Loại bỏ ID và Target khỏi danh sách cột số cần xem xét
                    # Đã được lọc bởi pipeline nhưng check lại cho chắc
                    candidate_cols = [c for c in numeric_cols if c != target_col]
                    
                    correlations = df[candidate_cols].corrwith(df[target_col]).abs()
                    top_cols = correlations.nlargest(n_auto_cols).index.tolist()
                    logger.info(f"   ---> Chọn dựa trên tương quan Target: {top_cols[:5]}...")
                except Exception as e:
                    logger.warning(f"   [LOI] Không thể tính tương quan trong fit ratio: {e}")
            
            # Chiến lược 2: Chọn theo phương sai (Fallback nếu không có target hoặc lỗi)
            if not top_cols:
                candidate_cols = [c for c in numeric_cols if c != target_col] if target_col else numeric_cols
                variances = df[candidate_cols].var()
                top_cols = variances.nlargest(n_auto_cols).index.tolist()
                logger.info(f"   ---> Chọn dựa trên phương sai (Fallback): {top_cols[:5]}...")
            
            # Sinh các cặp tỷ lệ từ top columns
            if top_cols:
                 auto_pairs = self._generate_smart_pairs(df, top_cols)
        
        # Lưu quy tắc
        # Loại bỏ các cặp trùng lặp
        all_pairs = manual_pairs + auto_pairs
        
        # Deduplicate (giữ thứ tự)
        unique_pairs = []
        seen = set()
        for p in all_pairs:
            # p = [col1, col2, new_name]
            if len(p) >= 3:
                key = (p[0], p[1])
                if key not in seen:
                    unique_pairs.append(p)
                    seen.add(key)
        
        self.transform_rules['ratio_features'] = unique_pairs
        
        if unique_pairs:
            logger.info(f"  -> Ratio Features: Đã học {len(unique_pairs)} cặp (Manual + Auto).")

    def _create_ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tạo đặc trưng tỷ lệ dựa trên quy tắc đã học.
        """
        pairs = self.transform_rules.get('ratio_features', [])
        
        count = 0
        for pair in pairs:
            if len(pair) < 3: continue
            
            num_col, denom_col, new_name = pair[0], pair[1], pair[2]
            
            if num_col in df.columns and denom_col in df.columns:
                 # Tránh chia cho 0
                df[new_name] = df[num_col] / (df[denom_col] + 1e-8)
                count += 1
        
        # Chỉ log nếu > 0 để tránh spam log mỗi batch (nếu có)
        # logger.info(f"Đã tạo {count} đặc trưng tỷ lệ.")
        return df

    def _generate_smart_pairs(self, df: pd.DataFrame, top_cols: List[str]) -> List[List]:
        """
        Sinh các cặp tỷ lệ có ý nghĩa từ top columns.
        Chiến lược: Ghép các cột có liên quan ngữ nghĩa hoặc brute-force top K.
        """
        pairs = []
        max_pairs = 20  # Giới hạn số lượng cặp sinh ra
        
        # Các từ khóa ngữ nghĩa
        patterns = {
            'total': ['count', 'num', 'quantity', 'so_luong'],
            'amount': ['count', 'transactions', 'giao_dich'],
            'revenue': ['customers', 'orders', 'don_hang'],
            'spend': ['visits', 'sessions', 'luot_truy_cap'],
            'chi_tieu': ['giao_dich', 'luot_mua'],
        }
        
        # 1. Tìm cặp dựa trên ngữ nghĩa
        for i, col1 in enumerate(top_cols):
            for col2 in top_cols[i+1:]:
                if len(pairs) >= max_pairs: break
                
                col1_lower = col1.lower()
                col2_lower = col2.lower()
                
                is_related = False
                for key, related_terms in patterns.items():
                    if key in col1_lower and any(t in col2_lower for t in related_terms):
                        is_related = True; break
                    if key in col2_lower and any(t in col1_lower for t in related_terms):
                        is_related = True; break
                
                if is_related:
                    new_name = f"{col1}_per_{col2}"
                    pairs.append([col1, col2, new_name])
        
        # 2. Nếu ít cặp, brute-force top 5 quan trọng nhất
        if len(pairs) < 5 and len(top_cols) >= 2:
            limit_cols = min(5, len(top_cols))
            for i in range(limit_cols):
                for j in range(i+1, limit_cols):
                    if len(pairs) >= max_pairs: break
                    c1, c2 = top_cols[i], top_cols[j]
                    pairs.append([c1, c2, f"{c1}_div_{c2}"])
        
        return pairs
    
    def _learn_binning(self, df: pd.DataFrame, numeric_cols: List[str]):
        """Học quy tắc binning."""
        binning_config = self.basic_config.get('binning', {})
        
        if not binning_config.get('enabled', True):
            return
        
        method = binning_config.get('method', 'quantile')
        n_bins = binning_config.get('n_bins', 5)
        auto_cols = binning_config.get('auto_cols', True)
        manual_config = binning_config.get('manual_config', {})
        
        binning_rules = {}
        
        # Tự động binning cho các cột số
        if auto_cols:
            for col in numeric_cols:
                if col in df.columns:
                    # Bỏ qua nếu quá ít giá trị duy nhất
                    if df[col].nunique() < n_bins * 2:
                        continue
                    
                    binning_rules[col] = {
                        'n_bins': n_bins,
                        'method': method
                    }
        
        # Ghi đè bằng manual config
        binning_rules.update(manual_config)
        
        # Fit binners (KBinsDiscretizer)
        self.binners = {}
        valid_rules_cols = []
        
        for col, config in binning_rules.items():
            if col in df.columns:
                strategy = 'quantile' if config['method'] == 'quantile' else 'uniform'
                try:
                    binner = KBinsDiscretizer(
                        n_bins=config['n_bins'],
                        encode='ordinal',
                        strategy=strategy,
                        subsample=200000 # Tăng tốc nếu data lớn
                    )
                    
                    # Fit binner
                    X = df[[col]].dropna().values
                    if len(X) > 0:
                        binner.fit(X)
                        self.binners[col] = binner
                        valid_rules_cols.append(col)
                except Exception as e:
                    logger.warning(f"Lỗi binning cột {col}: {e}")

        self.transform_rules['binning'] = valid_rules_cols
        
        if valid_rules_cols:
            logger.info(f"  -> Binning: {len(valid_rules_cols)} cột.")
    
    def _apply_binning(self, df: pd.DataFrame) -> pd.DataFrame:
        """Áp dụnng binning."""
        cols = self.transform_rules.get('binning', [])
        
        for col in cols:
            if col in df.columns and col in self.binners:
                new_col = f"{col}_bin"
                # Handle NaNs logic if needed, KBinsDiscretizer might fail on NaNs depending on version
                # Here we assume clean data or fillna logic handled before
                try:
                    # Fill NaNs tạm thời để transform không lỗi
                    X = df[[col]].fillna(df[col].mean()).values 
                    df[new_col] = self.binners[col].transform(X).astype(int)
                except Exception:
                    pass
        
        return df


    def get_feature_names(self) -> List[str]:
        """Trả về danh sách tên các đặc trưng đã tạo."""
        feature_names = []
        
        # Log features
        log_rules = self.transform_rules.get('log_transform', {})
        for col in log_rules.get('cols', []):
            feature_names.append(f"{col}_log")
            
        # Ratio features
        ratio_pairs = self.transform_rules.get('ratio_features', [])
        for pair in ratio_pairs:
            if len(pair) >= 3:
                feature_names.append(pair[2])
        
        # Binning features
        bin_cols = self.transform_rules.get('binning', [])
        for col in bin_cols:
            feature_names.append(f"{col}_bin")
            
        return feature_names


# Wrapper function để giữ tương thích (Backward Compatibility)
def create_basic_features(df: pd.DataFrame, config: Dict, numeric_cols: List[str]) -> pd.DataFrame:
    """Wrapper function để giữ tương thích với code cũ."""
    # Lưu ý: Class mới thiết kế theo kiểu SKLearn (Fit/Transform).
    # Hàm cũ là stateless (chỉ transform), nhưng để tận dụng KBinsDiscretizer cần fit.
    # Ở đây chấp nhận Fit lại mỗi lần gọi (biết là hơi tốn kém nếu gọi nhiều lần, nhưng an toàn)
    # Trong pipeline.py nên khởi tạo object 1 lần thì tốt hơn.
    # Nhưng để fix nhanh, ta làm thế này:
    
    transformer = BasicTransformer(config)
    return transformer.fit_transform(df, numeric_cols)

if __name__ == "__main__":
    print("Module Basic Transformer - Đã sẵn sàng!")
