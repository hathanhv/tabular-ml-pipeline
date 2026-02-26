"""
Module Huấn Luyện Mô Hình (Model Trainer)
==========================================
Mục đích: Điều phối toàn bộ quy trình huấn luyện, tuning và đánh giá mô hình.
"""

import pandas as pd
import numpy as np
import json
import yaml
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime

from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, GroupKFold, train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, 
    log_loss, precision_score, recall_score
)
import optuna

from .lgbm import LGBMModel
from .catboost import CatBoostModel
from .xgboost import XGBoostModel
from .logistic import LogisticModel
from .gradient import GradientBoostingModel
from .hist_gbdt import HistGradientBoostingModel
from src.utils import get_logger

warnings.filterwarnings('ignore')
logger = get_logger(__name__)


@dataclass
class ModelSpec:
    """Đặc tả mô hình từ config."""
    name: str
    type: str
    config_path: str
    params: Dict[str, Any] = None


@dataclass
class CVResult:
    """Kết quả Cross-Validation."""
    model_name: str
    fold_scores: List[float]
    mean_score: float
    std_score: float
    oof_pred_path: str
    fold_model_paths: List[str]


class ModelTrainer:
    """
    Quản lý toàn bộ quy trình huấn luyện mô hình.
    
    Pipeline:
    1. Load config và features
    2. Split holdout
    3. Baseline CV cho tất cả models
    4. Select best model
    5. Optuna tuning
    6. Re-run CV với best params
    7. Holdout sanity check
    8. Final prediction (ensemble hoặc full-train)
    9. Make submission
    """
    
    def __init__(self, base_config_path: str = "configs/base.yaml"):
        """
        Khởi tạo Trainer.
        
        Args:
            base_config_path: Đường dẫn tới file config chính
        """
        self.base_config_path = base_config_path
        self.config = None
        self.model_specs = []
        self.model_registry = {}
        
        # Data
        self.X_all = None
        self.y_all = None
        self.X_test = None
        self.X_train_full = None
        self.y_train_full = None
        self.X_holdout = None
        self.y_holdout = None
        
        # Results
        self.cv_results = []
        self.best_model_spec = None
        self.best_params = None
        
        # Khởi tạo
        self._load_config()
        self._setup_paths()
        
    def run(self) -> None:
        """Chạy toàn bộ pipeline huấn luyện."""
        print("\n" + "="*70)
        print("[START] BẮT ĐẦU PIPELINE HUẤN LUYỆN MÔ HÌNH")
        print("="*70)
        
        # Bước 1: Load features
        print("\n" + "-"*70)
        print("BƯỚC 1: TẢI DỮ LIỆU FEATURES")
        print("-"*70)
        self._load_features()
        
        # Bước 2: Split holdout
        print("\n" + "-"*70)
        print("BƯỚC 2: CHIA TẬP HOLDOUT")
        print("-"*70)
        self._split_holdout()
        
        # Bước 3: Baseline CV
        print("\n" + "-"*70)
        print("BƯỚC 3: BASELINE CROSS-VALIDATION")
        print("-"*70)
        self._run_baseline_cv()
        
        # Bước 4: Select best model
        print("\n" + "-"*70)
        print("BƯỚC 4: CHỌN MÔ HÌNH TỐT NHẤT")
        print("-"*70)
        self.best_model_spec = self._select_best_model()
        
        # Bước 5: Optuna tuning
        print("\n" + "-"*70)
        print("BƯỚC 5: OPTUNA HYPERPARAMETER TUNING")
        print("-"*70)
        self.best_params = self._tune_optuna(self.best_model_spec)
        
        # Bước 6: Re-run CV với best params
        print("\n" + "-"*70)
        print("BƯỚC 6: RE-RUN CV VỚI BEST PARAMS")
        print("-"*70)
        self._rerun_cv_with_best_params()
        
        # Bước 7: Holdout sanity check
        print("\n" + "-"*70)
        print("BƯỚC 7: HOLDOUT SANITY CHECK")
        print("-"*70)
        holdout_score = self._holdout_check()
        
        # Bước 8: Final prediction
        print("\n" + "-"*70)
        print("BƯỚC 8: DỰ ĐOÁN TEST SET")
        print("-"*70)
        test_preds = self._predict_test_ensemble()
        
        # Bước 9: Make submission
        print("\n" + "-"*70)
        print("BƯỚC 9: TẠO FILE NỘP BÀI")
        print("-"*70)
        self._make_submission(test_preds)
        
        # Bước 10: Save metrics
        print("\n" + "-"*70)
        print("BƯỚC 10: LƯU BÁO CÁO")
        print("-"*70)
        self._save_metrics(holdout_score)
        
        print("\n" + "="*70)
        print("[DONE] HOÀN THÀNH PIPELINE HUẤN LUYỆN")
        print("="*70)
    
    def _load_config(self) -> None:
        """Load cấu hình từ base.yaml."""
        logger.info(f"Đang tải config từ: {self.base_config_path}")
        
        with open(self.base_config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # Build model specs
        models_config = self.config.get('models', [])
        for m in models_config:
            spec = ModelSpec(
                name=m['name'],
                type=m['type'],
                config_path=m['config_path']
            )
            
            # Load model params
            with open(spec.config_path, 'r', encoding='utf-8') as f:
                model_cfg = yaml.safe_load(f)
                spec.params = model_cfg.get('model_params', {})
            
            self.model_specs.append(spec)
        
        logger.info(f"[OK] Đã load {len(self.model_specs)} model specs")
    
    def _setup_paths(self) -> None:
        """Tạo các thư mục output."""
        paths = self.config.get('paths', {})
        
        for key in ['models_dir', 'predictions_dir', 'submissions_dir', 'reports_dir']:
            path = Path(paths.get(key, f'outputs/{key}'))
            path.mkdir(parents=True, exist_ok=True)
    
    def _load_features(self) -> None:
        """Load features từ parquet và lọc feature hợp lệ cho modeling."""
        paths = self.config['paths']

        # Load train
        train_path = paths.get('features_train', 'data/features/train_features.parquet')
        logger.info(f"Đang tải train features: {train_path}")
        train_df = pd.read_parquet(train_path)

        # Load test
        test_path = paths.get('features_test', 'data/features/test_features.parquet')
        logger.info(f"Đang tải test features: {test_path}")
        self.X_test = pd.read_parquet(test_path)

        # Load feature_info
        feature_info_path = Path("data/features/feature_info.json")
        if not feature_info_path.exists():
            raise FileNotFoundError("feature_info.json không tồn tại")

        with open(feature_info_path, "r", encoding="utf-8") as f:
            feature_info = json.load(f)

        # Lọc feature: bỏ categorical original
        valid_features = [
            name for name, info in feature_info["feature_provenance"].items()
            if not (info.get("type") == "categorical" and info.get("source") == "original")
        ]

        logger.info(f"Số feature hợp lệ cho modeling: {len(valid_features)}")

        # Target + ID
        target_col = self.config['columns']['target_col']
        id_cols = self.config['columns'].get('id_cols', [])

        # y
        self.y_all = train_df[target_col].values

        # X
        self.X_all = train_df[valid_features]
        self.X_test = self.X_test[valid_features]

        # Ép numeric an toàn
        self.X_all = self.X_all.apply(pd.to_numeric, errors="coerce")
        self.X_test = self.X_test.apply(pd.to_numeric, errors="coerce")

        # Fill NA (LightGBM xử lý tốt -1)
        self.X_all = self.X_all.fillna(-1)
        self.X_test = self.X_test.fillna(-1)

        logger.info(f"[OK] Train shape: {self.X_all.shape}")
        logger.info(f"[OK] Test shape: {self.X_test.shape}")

    
    def _split_holdout(self) -> None:
        """Chia tập holdout để sanity check."""
        holdout_config = self.config.get('holdout', {})
        test_size = holdout_config.get('test_size', 0.2)
        random_state = holdout_config.get('random_state', 42)
        stratified = holdout_config.get('stratified', True)
        
        stratify = self.y_all if stratified else None
        
        self.X_train_full, self.X_holdout, self.y_train_full, self.y_holdout = train_test_split(
            self.X_all, 
            self.y_all,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify
        )
        
        logger.info(f"[OK] Train full: {self.X_train_full.shape}, Holdout: {self.X_holdout.shape}")
    
    def _run_baseline_cv(self) -> None:
        """Chạy baseline CV cho tất cả models."""
        self.cv_results = []
        
        for spec in self.model_specs:
            logger.info(f"\n{'='*50}")
            logger.info(f"[CV] Model: {spec.name} ({spec.type})")
            logger.info(f"{'='*50}")
            
            result = self._run_cv(spec, self.X_train_full, self.y_train_full)
            self.cv_results.append(result)
            
            logger.info(f"[{spec.name}] CV Score: {result.mean_score:.6f} ± {result.std_score:.6f}")
    
    def _run_cv(self, 
                spec: ModelSpec, 
                X: pd.DataFrame, 
                y: np.ndarray,
                params_override: Optional[Dict] = None) -> CVResult:
        """
        Chạy Cross-Validation cho 1 model.
        
        Args:
            spec: Model specification
            X: Features
            y: Target
            params_override: Override params (dùng cho tuning)
            
        Returns:
            CVResult
        """
        cv_config = self.config['cv']
        n_splits = cv_config.get('n_splits', 10)
        random_state = cv_config.get('random_state', 42)
        cv_method = cv_config.get('method', 'stratified_kfold')
        gap = cv_config.get('gap', 0)  # Embargo gap
        time_col = self.config['columns'].get('time_col')
        group_col = cv_config.get('group_col')  # Entity/Customer column
        
        # === PHÒNG NGỪA TIME SERIES LEAKAGE ===
        # Tự động phát hiện và cảnh báo nếu có time_col nhưng dùng stratified_kfold
        if time_col is not None:
            if cv_method == 'stratified_kfold':
                logger.warning(
                    f"⚠️ CẢNH BÁO: Đã phát hiện cột thời gian '{time_col}' "
                    f"nhưng đang dùng {cv_method}. "
                    f"Tự động chuyển sang TimeSeriesSplit để tránh data leakage!"
                )
                cv_method = 'time_split'
        
        # Lấy groups nếu có group_col
        groups = None
        if group_col and group_col in X.columns:
            groups = X[group_col].values
            logger.info(f"[CV] Sử dụng group column: '{group_col}'")
        
        # Chọn CV Splitter phù hợp
        if cv_method == 'time_split':
            # Sắp xếp theo thời gian trước khi split (nếu time_col có trong features)
            if time_col and time_col in X.columns:
                sort_idx = X[time_col].argsort()
                X = X.iloc[sort_idx].reset_index(drop=True)
                y = y[sort_idx]
                if groups is not None:
                    groups = groups[sort_idx]
                logger.info(f"[TIME SERIES] Đã sắp xếp data theo '{time_col}'")
            
            # Nếu có cả time_col và group_col → cần GroupTimeSeriesSplit
            # Sklearn không có sẵn, ta dùng custom logic hoặc GroupKFold với time sorting
            if groups is not None:
                logger.warning(
                    f"⚠️ PHÒNG NGỪA ENTITY LEAKAGE: Có cả time_col và group_col. "
                    f"Sử dụng GroupKFold (đã sort theo time) để entity không xuất hiện cả train và val."
                )
                cv_splitter = GroupKFold(n_splits=n_splits)
                logger.info(f"[CV] Sử dụng GroupKFold với {n_splits} folds (Time-sorted + Group-aware)")
            else:
                # TimeSeriesSplit với embargo gap
                cv_splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap)
                if gap > 0:
                    logger.info(f"[CV] Sử dụng TimeSeriesSplit với {n_splits} splits, gap={gap} (Embargo)")
                else:
                    logger.info(f"[CV] Sử dụng TimeSeriesSplit với {n_splits} splits (Forward Chaining)")
        else:
            # Mặc định: StratifiedKFold cho dữ liệu thường
            cv_splitter = StratifiedKFold(
                n_splits=n_splits, 
                shuffle=True, 
                random_state=random_state
            )
            logger.info(f"[CV] Sử dụng StratifiedKFold với {n_splits} folds")
        
        fold_scores = []
        fold_model_paths = []
        oof_preds = np.zeros(len(y))
        
        metric_name = self.config['task']['metric']
        
        # Sử dụng cv_splitter thay vì skf cứng
        # GroupKFold cần groups parameter trong split()
        for fold, (train_idx, valid_idx) in enumerate(cv_splitter.split(X, y, groups=groups), 1):
            logger.info(f"  Fold {fold}/{n_splits}...")
            
            X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
            y_train, y_valid = y[train_idx], y[valid_idx]
            
            # Build model
            model = self._build_model(spec, params_override)
            
            # Train
            model.fit(X_train, y_train, X_valid, y_valid)
            
            # Predict
            preds = model.predict_proba(X_valid)
            oof_preds[valid_idx] = preds
            
            # Evaluate
            score = self._compute_metric(y_valid, preds, metric_name)
            fold_scores.append(score)
            
            logger.info(f"    {metric_name}: {score:.6f}")
            
            # Save fold model
            model_path = Path(self.config['paths']['models_dir']) / f"{spec.name}_fold_{fold}.joblib"
            model.save(model_path)
            fold_model_paths.append(str(model_path))
        
        # Save OOF predictions
        oof_path = Path(self.config['paths']['predictions_dir']) / f"{spec.name}_oof.npy"
        np.save(oof_path, oof_preds)
        
        # Summary
        mean_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        
        return CVResult(
            model_name=spec.name,
            fold_scores=fold_scores,
            mean_score=mean_score,
            std_score=std_score,
            oof_pred_path=str(oof_path),
            fold_model_paths=fold_model_paths
        )
    
    def _build_model(self, spec: ModelSpec, params_override: Optional[Dict] = None):
        """
        Build model từ spec.
        
        Args:
            spec: Model specification
            params_override: Override params
            
        Returns:
            Model instance
        """
        params = spec.params.copy()
        if params_override:
            params.update(params_override)
        
        # Get categorical columns if needed
        cat_cols = self.config['columns'].get('cat_cols', None)
        
        if spec.type == 'lgbm':
            return LGBMModel(name=spec.name, params=params)
        elif spec.type == 'catboost':
            return CatBoostModel(name=spec.name, params=params, cat_cols=cat_cols)
        elif spec.type == 'xgboost':
            return XGBoostModel(name=spec.name, params=params, cat_cols=cat_cols)
        elif spec.type in ['logistic', 'logistic_regression']:
            return LogisticModel(name=spec.name, params=params)
        elif spec.type in ['gradient_boosting', 'gbdt']:
            return GradientBoostingModel(name=spec.name, params=params)
        elif spec.type in ['hist_gradient_boosting', 'hist_gbdt']:
            return HistGradientBoostingModel(name=spec.name, params=params)
        else:
            raise ValueError(f"Unknown model type: {spec.type}")
    
    def _select_best_model(self) -> ModelSpec:
        """Chọn model tốt nhất dựa trên metric."""
        metric_name = self.config['task']['metric']
        
        # Các metric cần minimize
        minimize_metrics = ['logloss', 'log_loss']
        
        if metric_name.lower() in minimize_metrics:
            best_result = min(self.cv_results, key=lambda x: x.mean_score)
        else:
            best_result = max(self.cv_results, key=lambda x: x.mean_score)
        
        # Tìm spec tương ứng
        best_spec = next(s for s in self.model_specs if s.name == best_result.model_name)
        
        logger.info(f"\n[BEST MODEL] {best_spec.name}: {best_result.mean_score:.6f} ± {best_result.std_score:.6f}")
        
        return best_spec
    
    def _tune_optuna(self, spec: ModelSpec) -> Dict:
        """
        Tune hyperparameters với Optuna.
        
        Args:
            spec: Model specification
            
        Returns:
            Best params dict
        """
        # Load tuning config
        with open(spec.config_path, 'r', encoding='utf-8') as f:
            model_cfg = yaml.safe_load(f)
        
        tuning_cfg = model_cfg.get('tuning', {})
        n_trials = tuning_cfg.get('n_trials', 5)
        timeout = tuning_cfg.get('timeout', 3600)
        cv_folds = tuning_cfg.get('cv_folds', 3)
        search_space = tuning_cfg.get('search_space', {})
        
        logger.info(f"[OPTUNA] Tuning {spec.name} với {n_trials} trials...")
        
        # Create study
        metric_name = self.config['task']['metric']
        minimize_metrics = ['logloss', 'log_loss']
        direction = 'minimize' if metric_name.lower() in minimize_metrics else 'maximize'
        
        study = optuna.create_study(direction=direction)
        
        # Objective function
        def objective(trial):
            # Sample hyperparameters
            params = {}
            for param_name, param_config in search_space.items():
                param_type = param_config['type']
                
                if param_type == 'int':
                    params[param_name] = trial.suggest_int(
                        param_name,
                        param_config['low'],
                        param_config['high'],
                        step=param_config.get('step', 1)
                    )
                elif param_type == 'float':
                    if param_config.get('log', False):
                        params[param_name] = trial.suggest_float(
                            param_name,
                            param_config['low'],
                            param_config['high'],
                            log=True
                        )
                    else:
                        params[param_name] = trial.suggest_float(
                            param_name,
                            param_config['low'],
                            param_config['high']
                        )
            
            # Quick CV với fewer folds
            score = self._optuna_objective(spec, params, cv_folds)
            
            return score
        
        # Optimize
        study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
        
        logger.info(f"[OPTUNA] Best value: {study.best_value:.6f}")
        logger.info(f"[OPTUNA] Best params: {study.best_params}")
        
        return study.best_params
    
    def _optuna_objective(self, spec: ModelSpec, params: Dict, cv_folds: int) -> float:
        """
        Objective function cho Optuna.
        
        Args:
            spec: Model specification
            params: Hyperparameters to test
            cv_folds: Number of CV folds
            
        Returns:
            Mean CV score
        """
        cv_config = self.config['cv']
        random_state = cv_config.get('random_state', 42)
        cv_method = cv_config.get('method', 'stratified_kfold')
        gap = cv_config.get('gap', 0)  # Embargo gap
        time_col = self.config['columns'].get('time_col')
        group_col = cv_config.get('group_col')  # Entity/Customer column
        
        X = self.X_train_full.copy()
        y = self.y_train_full.copy()
        
        # Phòng ngừa time series leakage (đồng bộ với _run_cv)
        if time_col is not None:
            cv_method = 'time_split'
        
        # Lấy groups nếu có group_col
        groups = None
        if group_col and group_col in X.columns:
            groups = X[group_col].values
        
        if cv_method == 'time_split':
            # Sort by time nếu có
            if time_col and time_col in X.columns:
                sort_idx = X[time_col].argsort()
                X = X.iloc[sort_idx].reset_index(drop=True)
                y = y[sort_idx]
                if groups is not None:
                    groups = groups[sort_idx]
            
            # GroupKFold hoặc TimeSeriesSplit
            if groups is not None:
                cv_splitter = GroupKFold(n_splits=cv_folds)
            else:
                cv_splitter = TimeSeriesSplit(n_splits=cv_folds, gap=gap)
        else:
            cv_splitter = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=random_state
            )
        
        fold_scores = []
        metric_name = self.config['task']['metric']
        
        for train_idx, valid_idx in cv_splitter.split(X, y, groups=groups):
            X_train = X.iloc[train_idx]
            X_valid = X.iloc[valid_idx]
            y_train = y[train_idx]
            y_valid = y[valid_idx]
            
            # Build model with trial params
            model = self._build_model(spec, params)
            model.fit(X_train, y_train, X_valid, y_valid)
            
            preds = model.predict_proba(X_valid)
            score = self._compute_metric(y_valid, preds, metric_name)
            
            fold_scores.append(score)
        
        return np.mean(fold_scores)
    
    def _rerun_cv_with_best_params(self) -> None:
        """Re-run CV với best params từ Optuna."""
        logger.info(f"[RE-RUN CV] Với best params...")
        
        result = self._run_cv(
            self.best_model_spec, 
            self.X_train_full, 
            self.y_train_full,
            params_override=self.best_params
        )
        
        # Update cv_results
        for i, r in enumerate(self.cv_results):
            if r.model_name == self.best_model_spec.name:
                self.cv_results[i] = result
                break
        
        logger.info(f"[TUNED] {result.model_name}: {result.mean_score:.6f} ± {result.std_score:.6f}")
    
    def _holdout_check(self) -> float:
        """Sanity check trên holdout set."""
        logger.info("[HOLDOUT] Training on full train set...")
        
        # Train model on train_full
        model = self._build_model(self.best_model_spec, self.best_params)
        model.fit(self.X_train_full, self.y_train_full)
        
        # Predict holdout
        preds = model.predict_proba(self.X_holdout)
        
        # Evaluate
        metric_name = self.config['task']['metric']
        score = self._compute_metric(self.y_holdout, preds, metric_name)
        
        logger.info(f"[HOLDOUT] {metric_name}: {score:.6f}")
        
        return score
    
    def _predict_test_ensemble(self) -> np.ndarray:
        """
        Ensemble prediction từ các fold models (Option A - default).
        
        Returns:
            Test predictions, shape (n_test,)
        """
        logger.info("[ENSEMBLE] Averaging predictions from fold models...")
        
        # Lấy fold model paths của best model
        best_result = next(r for r in self.cv_results if r.model_name == self.best_model_spec.name)
        fold_paths = best_result.fold_model_paths
        
        all_preds = []
        
        for fold_path in fold_paths:
            # Load model
            if self.best_model_spec.type == 'lgbm':
                model = LGBMModel(name=self.best_model_spec.name, params={})
            elif self.best_model_spec.type == 'xgboost':
                model = XGBoostModel(name=self.best_model_spec.name, params={})
            elif self.best_model_spec.type == 'logistic' or self.best_model_spec.type == 'logistic_regression':
                model = LogisticModel(name=self.best_model_spec.name, params={})
            elif self.best_model_spec.type == 'gradient_boosting' or self.best_model_spec.type == 'gbdt': 
                model = GradientBoostingModel(name=self.best_model_spec.name, params={})
            elif self.best_model_spec.type == 'hist_gradient_boosting' or self.best_model_spec.type == 'hist_gbdt':
                model = HistGradientBoostingModel(name=self.best_model_spec.name, params={})
            else:
                model = CatBoostModel(name=self.best_model_spec.name, params={})
            
            model.load(fold_path)
            
            # Predict
            preds = model.predict_proba(self.X_test)
            all_preds.append(preds)
        
        # Average
        ensemble_preds = np.mean(all_preds, axis=0)
        
        # Save
        pred_path = Path(self.config['paths']['predictions_dir']) / 'test_predictions.npy'
        np.save(pred_path, ensemble_preds)
        
        logger.info(f"[OK] Saved test predictions: {pred_path}")
        
        return ensemble_preds
    
    def _make_submission(self, test_preds: np.ndarray) -> None:
        """
        Tạo file submission.
        
        Args:
            test_preds: Test predictions
        """
        # Check if sample submission exists
        sample_path = self.config['paths'].get('raw_submission', 'data/raw/sample_submission.csv')
        
        if Path(sample_path).exists():
            # Use sample submission template
            sample_sub = pd.read_csv(sample_path)
            target_col = sample_sub.columns[1]
            sample_sub[target_col] = test_preds
        else:
            # Create submission from scratch
            logger.info(f"[WARNING] Sample submission not found, creating new one...")
            
            # Create ID column (0 to n_test-1)
            n_test = len(test_preds)
            
            # Convert predictions to labels if binary classification
            target_col = self.config['columns']['target_col']
            
            # Check if predictions are probabilities (0-1) or labels
            if test_preds.max() <= 1.0 and test_preds.min() >= 0.0:
                # Convert probabilities to Y/N labels
                pred_labels = ['Y' if p >= 0.5 else 'N' for p in test_preds]
            else:
                pred_labels = test_preds
            
            sample_sub = pd.DataFrame({
                'id': range(n_test),
                target_col: pred_labels
            })
        
        # Save
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sub_path = Path(self.config['paths']['submissions_dir']) / f'submission_{timestamp}.csv'
        sample_sub.to_csv(sub_path, index=False)
        
        logger.info(f"[OK] Saved submission: {sub_path}")
    
    def _save_metrics(self, holdout_score: float) -> None:
        """
        Lưu metrics report.
        
        Args:
            holdout_score: Holdout score
        """
        metrics_dict = {
            'timestamp': datetime.now().isoformat(),
            'metric': self.config['task']['metric'],
            'cv_results': [
                {
                    'model_name': r.model_name,
                    'fold_scores': r.fold_scores,
                    'mean_score': r.mean_score,
                    'std_score': r.std_score
                }
                for r in self.cv_results
            ],
            'best_model': {
                'name': self.best_model_spec.name,
                'type': self.best_model_spec.type,
                'best_params': self.best_params
            },
            'holdout_score': holdout_score
        }
        
        # Save
        report_path = Path(self.config['paths']['reports_dir']) / 'training_metrics.json'
        self._save_json(report_path, metrics_dict)
        
        logger.info(f"[OK] Saved metrics: {report_path}")
    
    def _compute_metric(self, y_true: np.ndarray, y_pred: np.ndarray, metric_name: str) -> float:
        """
        Tính metric.
        
        Args:
            y_true: True labels
            y_pred: Predicted probabilities
            metric_name: Metric name
            
        Returns:
            Metric value
        """
        metric_name = metric_name.lower()
        
        if metric_name == 'auc':
            return roc_auc_score(y_true, y_pred)
        elif metric_name == 'logloss' or metric_name == 'log_loss':
            return log_loss(y_true, y_pred)
        elif metric_name == 'f1':
            return f1_score(y_true, (y_pred >= 0.5).astype(int))
        elif metric_name == 'accuracy':
            return accuracy_score(y_true, (y_pred >= 0.5).astype(int))
        elif metric_name == 'precision':
            return precision_score(y_true, (y_pred >= 0.5).astype(int))
        elif metric_name == 'recall':
            return recall_score(y_true, (y_pred >= 0.5).astype(int))
        else:
            raise ValueError(f"Unknown metric: {metric_name}")
    
    def _save_json(self, path: Path, obj: Any) -> None:
        """Lưu object thành JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)


def train_model(config_path: str = "configs/base.yaml"):
    """
    Hàm tiện ích để chạy pipeline huấn luyện.
    Được import bởi run_full_pipeline.py
    """
    trainer = ModelTrainer(config_path)
    trainer.run()