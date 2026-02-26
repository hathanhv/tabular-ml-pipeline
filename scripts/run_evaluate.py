"""
Script Đánh Giá Mô Hình (Model Evaluation)
==========================================
Mục đích: Đánh giá toàn diện các models đã train, tạo reports và plots.

Sử dụng:
    python scripts/run_evaluate.py                    # Đánh giá tất cả models
    python scripts/run_evaluate.py --model lgbm_v1    # Đánh giá 1 model cụ thể
    python scripts/run_evaluate.py --no-shap          # Bỏ qua SHAP analysis
"""

import sys
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import joblib
from typing import Dict, List, Optional

# Thêm thư mục gốc vào sys.path
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))

from src.config import load_config
from src.utils import get_logger

# Import evaluation modules
from src.evaluation.metrics import (
    calculate_metrics,
    calculate_oof_metrics,
    compare_models,
    print_metrics_summary,
    save_metrics_report,
    get_best_threshold
)

from src.evaluation.plots import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_feature_importance,
    plot_model_comparison,
    save_all_plots
)

from src.evaluation.explain import (
    compute_feature_importance,
    generate_explanation_report
)

logger = get_logger(__name__)


class ModelEvaluator:
    """Class để đánh giá models đã train."""
    
    def __init__(self, config_path: str = "configs/base.yaml"):
        """
        Khởi tạo evaluator.
        
        Args:
            config_path: Đường dẫn tới file config
        """
        self.config = load_config(config_path)
        self.paths = self.config.get('paths', {})
        self.columns = self.config.get('columns', {})
        
        # Setup paths
        self.models_dir = Path(self.paths.get('models_dir', 'outputs/models'))
        self.predictions_dir = Path(self.paths.get('predictions_dir', 'outputs/predictions'))
        self.reports_dir = Path(self.paths.get('reports_dir', 'outputs/reports'))
        
        # Create output directories
        self.plots_dir = Path('outputs/plots')
        self.explanations_dir = Path('outputs/explanations')
        self.plots_dir.mkdir(parents=True, exist_ok=True)
        self.explanations_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("ModelEvaluator initialized")
    
    def load_training_data(self, use_holdout_split: bool = True) -> tuple:
        """
        Load dữ liệu training để đánh giá.
        
        Args:
            use_holdout_split: Nếu True, chỉ lấy 80% data (phù hợp với OOF predictions)
        
        Returns:
            Tuple of (X_train, y_train, feature_names)
        """
        logger.info("Loading training data...")
        
        # Load features
        features_path = Path(self.paths.get('features_train', 'data/features/train_features.parquet'))
        if not features_path.exists():
            logger.error(f"Features file not found: {features_path}")
            raise FileNotFoundError(f"Please run feature engineering first: {features_path}")
        
        df_train = pd.read_parquet(features_path)
        
        # Separate features and target
        target_col = self.columns.get('target_col', 'Dry Eye Disease')
        id_cols = self.columns.get('id_cols', [])
        
        # Drop ID columns if exist
        feature_cols = [col for col in df_train.columns 
                       if col != target_col and col not in id_cols]
        
        X_full = df_train[feature_cols]
        y_full = df_train[target_col].values
        
        # Apply holdout split if needed (để match với OOF predictions)
        if use_holdout_split:
            from sklearn.model_selection import train_test_split
            X_train, X_holdout, y_train, y_holdout = train_test_split(
                X_full, y_full,
                test_size=0.2,
                random_state=42,
                stratify=y_full
            )
            logger.info(f"Applied holdout split (80/20): {len(X_train)} training samples")
        else:
            X_train = X_full
            y_train = y_full
        
        logger.info(f"Loaded {len(X_train)} samples with {len(feature_cols)} features")
        logger.info(f"Target distribution: {np.bincount(y_train)}")
        
        return X_train, y_train, feature_cols
    
    def get_available_models(self) -> List[str]:
        """
        Lấy danh sách các models có sẵn.
        
        Returns:
            List of model names
        """
        model_files = list(self.models_dir.glob("*_fold_1.joblib"))
        model_names = [f.stem.replace('_fold_1', '') for f in model_files]
        return sorted(model_names)
    
    def load_oof_predictions(self, model_name: str) -> Optional[np.ndarray]:
        """
        Load out-of-fold predictions.
        
        Args:
            model_name: Tên model
            
        Returns:
            OOF predictions array hoặc None
        """
        oof_path = self.predictions_dir / f"{model_name}_oof.npy"
        if oof_path.exists():
            oof_preds = np.load(oof_path)
            logger.info(f"Loaded OOF predictions for {model_name}: shape {oof_preds.shape}")
            return oof_preds
        else:
            logger.warning(f"OOF predictions not found: {oof_path}")
            return None
    
    def load_model(self, model_name: str, fold: int = 1) -> Optional[object]:
        """
        Load 1 model từ fold cụ thể.
        
        Args:
            model_name: Tên model
            fold: Fold number
            
        Returns:
            Loaded model hoặc None
        """
        model_path = self.models_dir / f"{model_name}_fold_{fold}.joblib"
        if model_path.exists():
            model_data = joblib.load(model_path)
            # Model có thể được lưu dưới dạng dict hoặc trực tiếp
            if isinstance(model_data, dict) and 'model' in model_data:
                model = model_data['model']
                logger.info(f"Loaded model from dict: {model_path.name}")
            else:
                model = model_data
                logger.info(f"Loaded model: {model_path.name}")
            return model
        else:
            logger.warning(f"Model not found: {model_path}")
            return None
    
    def evaluate_model(
        self, 
        model_name: str,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        feature_names: List[str],
        compute_shap: bool = True
    ) -> Dict:
        """
        Đánh giá 1 model cụ thể.
        
        Args:
            model_name: Tên model
            X_train: Training features
            y_train: Training labels
            feature_names: List of feature names
            compute_shap: Whether to compute SHAP values
            
        Returns:
            Dictionary chứa evaluation results
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating: {model_name}")
        logger.info(f"{'='*60}")
        
        results = {'model_name': model_name}
        
        # 1. Load OOF predictions
        oof_preds = self.load_oof_predictions(model_name)
        if oof_preds is None:
            logger.error(f"Cannot evaluate {model_name} without OOF predictions")
            return results
        
        # Convert probabilities to predictions (if needed)
        if len(oof_preds.shape) == 2:
            # Probabilities for each class (2D array)
            y_pred_proba = oof_preds[:, 1]  # Positive class
            y_pred = (y_pred_proba > 0.5).astype(int)
        elif oof_preds.max() <= 1.0 and oof_preds.min() >= 0.0 and len(np.unique(oof_preds)) > 10:
            # 1D probabilities (nhiều unique values)
            y_pred_proba = oof_preds
            y_pred = (y_pred_proba > 0.5).astype(int)
        else:
            # Binary predictions (0/1)
            y_pred = oof_preds.astype(int)
            y_pred_proba = None
        
        # 2. Calculate metrics
        logger.info("Calculating metrics...")
        metrics = calculate_oof_metrics(y_pred, y_train, y_pred_proba)
        results['metrics'] = metrics
        
        # 3. Save metrics report
        save_metrics_report(
            metrics,
            output_path=self.reports_dir / f"{model_name}_evaluation.json",
            model_name=model_name,
            additional_info={
                'n_samples': len(y_train),
                'n_features': len(feature_names),
                'evaluation_type': 'out_of_fold'
            }
        )
        
        # 4. Create plots
        logger.info("Creating plots...")
        save_all_plots(
            y_true=y_train,
            y_pred=y_pred,
            y_pred_proba=y_pred_proba if y_pred_proba is not None else y_pred,
            output_dir=str(self.plots_dir / model_name),
            prefix=model_name
        )
        
        # 5. Feature importance
        logger.info("Computing feature importance...")
        model = self.load_model(model_name, fold=1)
        if model is not None:
            fi_df = compute_feature_importance(model, feature_names)
            results['feature_importance'] = fi_df
            
            # Save feature importance
            fi_df.to_csv(
                self.reports_dir / f"{model_name}_feature_importance.csv",
                index=False
            )
            logger.info(f"Saved feature importance to: {model_name}_feature_importance.csv")
        
        # 6. SHAP explanation (optional)
        if compute_shap and model is not None:
            logger.info("Generating SHAP explanations...")
            try:
                # Determine model type
                model_type = 'tree'  # Default for gradient boosting models
                if 'logreg' in model_name.lower():
                    model_type = 'linear'
                
                explanation_report = generate_explanation_report(
                    model=model,
                    X=X_train,
                    y_true=y_train,
                    y_pred=y_pred,
                    y_pred_proba=y_pred_proba if y_pred_proba is not None else y_pred,
                    feature_names=feature_names,
                    output_dir=str(self.explanations_dir / model_name),
                    model_name=model_name,
                    compute_shap=True,
                    model_type=model_type
                )
                results['explanation_report'] = explanation_report
            except Exception as e:
                logger.warning(f"Could not generate SHAP explanations: {e}")
        
        logger.info(f"✅ Completed evaluation for {model_name}\n")
        return results
    
    def evaluate_all_models(
        self,
        model_names: Optional[List[str]] = None,
        compute_shap: bool = True
    ) -> Dict[str, Dict]:
        """
        Đánh giá tất cả models.
        
        Args:
            model_names: List of model names to evaluate (None = all)
            compute_shap: Whether to compute SHAP values
            
        Returns:
            Dictionary chứa results cho tất cả models
        """
        # Load training data
        X_train, y_train, feature_names = self.load_training_data()
        
        # Get models to evaluate
        if model_names is None:
            model_names = self.get_available_models()
        
        if not model_names:
            logger.error("No models found to evaluate!")
            return {}
        
        logger.info(f"Found {len(model_names)} models to evaluate: {model_names}")
        
        # Evaluate each model
        all_results = {}
        all_metrics = {}
        
        for model_name in model_names:
            results = self.evaluate_model(
                model_name, 
                X_train, 
                y_train, 
                feature_names,
                compute_shap=compute_shap
            )
            all_results[model_name] = results
            
            if 'metrics' in results:
                all_metrics[model_name] = results['metrics']
        
        # Compare all models
        if all_metrics:
            logger.info("\n" + "="*60)
            logger.info("MODEL COMPARISON")
            logger.info("="*60)
            
            comparison_df = compare_models(all_metrics, primary_metric='accuracy')
            print("\n", comparison_df[['accuracy', 'f1_score', 'roc_auc', 'rank']])
            
            # Save comparison
            comparison_df.to_csv(
                self.reports_dir / "models_comparison.csv"
            )
            
            # Plot comparison
            from src.evaluation.plots import plot_model_comparison
            plot_model_comparison(
                comparison_df,
                metric_col='accuracy',
                save_path=str(self.plots_dir / "models_comparison.png")
            )
            
            logger.info(f"\n✅ Saved model comparison to: {self.reports_dir / 'models_comparison.csv'}")
        
        return all_results
    
    def find_best_threshold(
        self,
        model_name: str,
        y_train: np.ndarray,
        metric: str = 'f1'
    ) -> Dict:
        """
        Tìm threshold tối ưu cho 1 model.
        
        Args:
            model_name: Tên model
            y_train: Training labels
            metric: Metric to optimize
            
        Returns:
            Dictionary with threshold info
        """
        logger.info(f"Finding best threshold for {model_name} optimizing {metric}...")
        
        # Load OOF predictions
        oof_preds = self.load_oof_predictions(model_name)
        if oof_preds is None:
            return {}
        
        # Get probabilities
        if len(oof_preds.shape) == 2:
            y_pred_proba = oof_preds[:, 1]
        else:
            logger.warning("OOF predictions are not probabilities")
            return {}
        
        # Find best threshold
        best_threshold, best_score = get_best_threshold(
            y_train, y_pred_proba, metric=metric
        )
        
        result = {
            'model': model_name,
            'metric': metric,
            'best_threshold': best_threshold,
            'best_score': best_score
        }
        
        # Save result
        with open(self.reports_dir / f"{model_name}_best_threshold.json", 'w') as f:
            json.dump(result, f, indent=2)
        
        logger.info(f"Best threshold saved to: {model_name}_best_threshold.json")
        return result


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Specific model to evaluate (e.g., lgbm_v1). If not specified, evaluate all.'
    )
    parser.add_argument(
        '--no-shap',
        action='store_true',
        help='Skip SHAP analysis (faster evaluation)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/base.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--find-threshold',
        action='store_true',
        help='Find optimal threshold for specified model'
    )
    parser.add_argument(
        '--threshold-metric',
        type=str,
        default='f1',
        choices=['f1', 'accuracy', 'precision', 'recall'],
        help='Metric to optimize for threshold search'
    )
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = ModelEvaluator(config_path=args.config)
    
    # Determine models to evaluate
    if args.model:
        model_names = [args.model]
    else:
        model_names = None  # Will evaluate all
    
    # Run evaluation
    logger.info("\n" + "🎯" * 30)
    logger.info("STARTING MODEL EVALUATION")
    logger.info("🎯" * 30 + "\n")
    
    results = evaluator.evaluate_all_models(
        model_names=model_names,
        compute_shap=not args.no_shap
    )
    
    # Find optimal threshold if requested
    if args.find_threshold and args.model:
        _, y_train, _ = evaluator.load_training_data()
        threshold_result = evaluator.find_best_threshold(
            args.model, 
            y_train,
            metric=args.threshold_metric
        )
    
    logger.info("\n" + "✅" * 30)
    logger.info("EVALUATION COMPLETED!")
    logger.info("✅" * 30)
    logger.info("\n📁 Check results in:")
    logger.info(f"   - Plots: outputs/plots/")
    logger.info(f"   - Reports: outputs/reports/")
    logger.info(f"   - Explanations: outputs/explanations/\n")


if __name__ == "__main__":
    main()
