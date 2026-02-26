import logging
import pandas as pd
from pathlib import Path

def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

def save_parquet_optimized(df: pd.DataFrame, path: str, **kwargs):
    """
    Lưu DataFrame sang Parquet với nén tối ưu (Snappy).
    """
    
    # Tạo thư mục nếu chưa có
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    
    # Sử dụng nén snappy (nhanh + tỷ lệ tốt)
    df.to_parquet(
        path,
        index=False,
        compression='snappy',  # Nén nhanh
        engine='pyarrow',      # Nhanh hơn fastparquet
        **kwargs
    )
    
    # Báo cáo kích thước
    try:
        size_mb = Path(path).stat().st_size / 1024**2
        print(f"   ---> Đã lưu: {path} ({size_mb:.1f} MB)")
    except Exception:
        pass
