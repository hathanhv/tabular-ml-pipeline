"""
Module Tổng Hợp Đặc Trưng (Aggregation Features)
================================================
Mục đích: Tổng hợp dữ liệu cấp giao dịch lên cấp khách hàng/đối tượng.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import warnings
from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


class AggregationTransformer:
    """
    Tạo các đặc trưng tổng hợp cho dữ liệu giao dịch.
    Ví dụ: Nhiều giao dịch mỗi khách hàng -> tổng hợp về cấp khách hàng.
    """
    
    def __init__(self, config: Dict):
        """
        Khởi tạo bộ biến đổi với cấu hình.
        
        Args:
            config: Từ điển cấu hình
        """
        self.config = config
        self.agg_config = config.get('feature_engineering', {}).get('aggregation', {})
        self.agg_features = []
        
    def fit(self, df: pd.DataFrame) -> 'AggregationTransformer':
        """
        Phân tích cấu trúc dữ liệu để xác định cách tổng hợp.
        
        Args:
            df: DataFrame huấn luyện
            
        Returns:
            self
        """
        if not self.agg_config.get('enabled', False):
            logger.info("Tính năng tổng hợp (Aggregation) đang TẮT - bỏ qua.")
            return self
        
        logger.info("Đang phân tích cấu trúc dữ liệu cho Aggregation...")
        
        group_col = self.agg_config.get('group_by', 'customer_id')
        
        # Kiểm tra xem dữ liệu có phải dạng giao dịch không
        if group_col in df.columns:
            n_unique = df[group_col].nunique()
            n_rows = len(df)
            
            if n_unique < n_rows:
                logger.info(f"  -> Phát hiện dữ liệu giao dịch!")
                logger.info(f"  -> {n_rows} dòng, {n_unique} giá trị '{group_col}' duy nhất.")
                logger.info(f"  -> Trung bình {n_rows/n_unique:.1f} dòng mỗi '{group_col}'.")
            else:
                logger.info(f"  -> Dữ liệu KHÔNG phải dạng giao dịch (1 dòng mỗi '{group_col}').")
                # Nếu không phải giao dịch, có thể tắt aggregation hoặc vẫn chạy nếu user muốn
                # self.agg_config['enabled'] = False 
        else:
            logger.warning(f"  -> Không tìm thấy cột nhóm '{group_col}'.")
            self.agg_config['enabled'] = False
        
        return self
    
    def transform(self, df: pd.DataFrame, numeric_cols: List[str],
                  time_col: Optional[str] = None) -> pd.DataFrame:
        """
        Áp dụng biến đổi tổng hợp.
        
        Args:
            df: DataFrame đầu vào
            numeric_cols: Danh sách cột số cần tổng hợp
            time_col: Cột thời gian (nếu có)
            
        Returns:
            DataFrame với các đặc trưng đã tổng hợp (được merge vào bảng gốc)
        """
        if not self.agg_config.get('enabled', False):
            return df
        
        logger.info("Đang tạo đặc trưng tổng hợp...")
        
        group_col = self.agg_config.get('group_by', 'customer_id')
        agg_funcs = self.agg_config.get('numeric_aggs', ['count', 'sum', 'mean', 'std', 'min', 'max'])
        
        # 1. Tổng hợp số học
        df_agg = self._aggregate_numeric(df, group_col, numeric_cols, agg_funcs)
        
        # 2. Đặc trưng thời gian (RFM)
        if time_col and self.agg_config.get('time_features', {}).get('enabled', False):
            df_agg = self._create_time_features(df, df_agg, group_col, time_col)
            
        # 3. Áp dụng Strategy
        strategy = self.agg_config.get('strategy', 'broadcast')
        
        if strategy == 'reduce':
            # Rút gọn về 1 dòng mỗi nhóm
            logger.info(f"   -> Strategy: REDUCE (Rút gọn) về 1 dòng mỗi '{group_col}'")
            logger.info(f"   -> Kết quả: {len(df_agg):,} dòng (từ {len(df):,})")
            return df_agg
            
        elif strategy == 'broadcast':
            # Merge lại vào bảng gốc (Broadcast)
            logger.info(f"   -> Strategy: BROADCAST (Giữ nguyên) số dòng")
            logger.info(f"   -> Kết quả: {len(df):,} dòng (như cũ)")
            
            # Chỉ merge các cột mới
            new_cols = [c for c in df_agg.columns if c != group_col]
            if new_cols:
                df_out = df.merge(df_agg, on=group_col, how='left')
                return df_out
        else:
            raise ValueError(f"Unknown aggregation strategy: {strategy}")
        
        return df
        
        return df
    
    def fit_transform(self, df: pd.DataFrame, numeric_cols: List[str],
                     time_col: Optional[str] = None) -> pd.DataFrame:
        """Học và biến đổi trong một bước."""
        return self.fit(df).transform(df, numeric_cols, time_col)
    
    def _aggregate_numeric(self, df: pd.DataFrame, group_col: str,
                          numeric_cols: List[str], agg_funcs: List[str]) -> pd.DataFrame:
        """Tổng hợp các cột số."""
        
        # Lọc các cột số tồn tại
        numeric_cols = [c for c in numeric_cols if c in df.columns and c != group_col]
        
        if not numeric_cols:
            return pd.DataFrame({group_col: df[group_col].unique()})
        
        # Xây dựng dict aggregation
        agg_dict = {}
        for col in numeric_cols:
            agg_dict[col] = agg_funcs
        
        # Thực hiện Groupby Aggregation
        df_agg = df.groupby(group_col).agg(agg_dict)
        
        # Làm phẳng tên cột (Flatten multi-index columns)
        # Ví dụ: amount_mean, amount_sum
        df_agg.columns = [f"{col[0]}_{col[1]}" if col[1] else col[0] 
                          for col in df_agg.columns.values]
        
        df_agg = df_agg.reset_index()
        
        # Lưu lại danh sách feature tạo ra
        self.agg_features = [c for c in df_agg.columns if c != group_col]
        
        return df_agg
    
    def _create_time_features(self, df: pd.DataFrame, df_agg: pd.DataFrame,
                             group_col: str, time_col: str) -> pd.DataFrame:
        """Tạo đặc trưng RFM (Recency, Frequency, Monetary)."""
        
        if time_col not in df.columns:
            return df_agg
        
        logger.info("  -> Đang tạo đặc trưng RFM...")
        
        # Chuyển đổi sang datetime nếu cần
        if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        
        # Ngày tham chiếu (ngày cuối cùng trong dữ liệu)
        reference_date = df[time_col].max()
        
        # Recency: Số ngày từ giao dịch cuối
        if self.agg_config.get('time_features', {}).get('recency', True):
            recency = df.groupby(group_col)[time_col].max()
            df_agg['recency_days'] = (reference_date - recency).dt.days
            self.agg_features.append('recency_days')
        
        # Frequency: Số lượng giao dịch
        if self.agg_config.get('time_features', {}).get('frequency', True):
            # Nếu chưa có count
            if 'frequency_count' not in df_agg.columns:
                 frequency = df.groupby(group_col).size()
                 # Set index để gán đúng
                 df_agg = df_agg.set_index(group_col)
                 df_agg['frequency_count'] = frequency
                 df_agg = df_agg.reset_index()
                 self.agg_features.append('frequency_count')
        
        # Monetary: Tổng giá trị (nếu có cột tiền)
        if self.agg_config.get('time_features', {}).get('monetary', True):
            # Tìm cột tiền
            amount_cols = [c for c in df.columns if any(x in c.lower() for x in ['amount', 'value', 'price', 'total', 'tien', 'gia'])]
            if amount_cols:
                amount_col = amount_cols[0]
                monetary = df.groupby(group_col)[amount_col].sum()
                
                df_agg = df_agg.set_index(group_col)
                df_agg['monetary_total'] = monetary
                df_agg = df_agg.reset_index()
                
                self.agg_features.append('monetary_total')
        
        return df_agg
    
    def get_feature_names(self) -> List[str]:
        """Lấy danh sách tên đặc trưng tổng hợp."""
        return self.agg_features


# Wrapper function để tương thích ngược (giữ lại cho pipeline.py)
def create_agg_features(df: pd.DataFrame, config: Dict, numeric_cols: List[str]) -> pd.DataFrame:
    """Wrapper: Fit và Transform."""
    time_col = config['columns'].get('time_col')
    transformer = AggregationTransformer(config)
    return transformer.fit_transform(df, numeric_cols, time_col=time_col)

def create_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """
    Bóc tách đặc trưng thời gian (Giữ nguyên hàm này vì nó xử lý row-level).
    Bao gồm: Year, Month, Day, DOW, Hour, Cyclical Features.
    """
    if not time_col or time_col not in df.columns:
        return df
        
    df_out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df_out[time_col]):
        df_out[time_col] = pd.to_datetime(df_out[time_col])
        
    # Basic
    df_out[f"{time_col}_year"] = df_out[time_col].dt.year
    df_out[f"{time_col}_month"] = df_out[time_col].dt.month
    df_out[f"{time_col}_day"] = df_out[time_col].dt.day
    df_out[f"{time_col}_dow"] = df_out[time_col].dt.dayofweek
    df_out[f"{time_col}_hour"] = df_out[time_col].dt.hour
    
    # Cyclical Encoding (Bắt buộc cho Deep Learning, tốt cho Tree Models)
    # Month (1-12)
    df_out[f"{time_col}_month_sin"] = np.sin(2 * np.pi * df_out[time_col].dt.month / 12)
    df_out[f"{time_col}_month_cos"] = np.cos(2 * np.pi * df_out[time_col].dt.month / 12)
    
    # Day of Week (0-6)
    df_out[f"{time_col}_dow_sin"] = np.sin(2 * np.pi * df_out[time_col].dt.dayofweek / 7)
    df_out[f"{time_col}_dow_cos"] = np.cos(2 * np.pi * df_out[time_col].dt.dayofweek / 7)
    
    return df_out

if __name__ == "__main__":
    logger.info("Module Aggregation Transformer - Đã sẵn sàng!")
