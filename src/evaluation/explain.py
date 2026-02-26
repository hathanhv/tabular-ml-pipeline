"""
Module Giải Thích Mô Hình (Model Explainability)
================================================
Mục đích: SHAP values, feature importance, và model interpretation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import warnings

from src.utils import get_logger

logger = get_logger(__name__)

# Import SHAP (with fallback)
try:
    import shap
    SHAP_AVAILABLE = True
    logger.info("SHAP library is available")
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP library not available. Install with: pip install shap")

warnings.filterwarnings('ignore')


def compute_feature_importance(
    model: Any,
    feature_names: List[str],
    importance_type: str = 'gain'
) -> pd.DataFrame:
    """
    Tính feature importance từ model.
    
    Args:
        model: Trained model (LightGBM, XGBoost, CatBoost, etc.)
        feature_names: List of feature names
        importance_type: Type of importance ('gain', 'split', 'weight')
        
    Returns:
        DataFrame với columns ['feature', 'importance']
    """
    logger.info(f"Computing feature importance (type: {importance_type})...")
    
    importance_values = None
    
    # LightGBM
    if hasattr(model, 'feature_importances_'):
        importance_values = model.feature_importances_
    
    # XGBoost
    elif hasattr(model, 'get_score'):
        importance_dict = model.get_score(importance_type=importance_type)
        importance_values = np.array([
            importance_dict.get(f, 0) for f in feature_names
        ])
    
    # CatBoost
    elif hasattr(model, 'get_feature_importance'):
        importance_values = model.get_feature_importance()
    
    # Sklearn models
    elif hasattr(model, 'coef_'):
        # For linear models, use absolute coefficients
        importance_values = np.abs(model.coef_).flatten()
    
    else:
        logger.warning("Model does not support feature importance")
        return pd.DataFrame({
            'feature': feature_names,
            'importance': np.zeros(len(feature_names))
        })
    
    # Create DataFrame
    fi_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_values
    })
    
    # Sort by importance
    fi_df = fi_df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    logger.info(f"Computed importance for {len(fi_df)} features")
    return fi_df


def compute_shap_values(
    model: Any,
    X: Union[pd.DataFrame, np.ndarray],
    model_type: str = 'tree',
    max_samples: int = 500
) -> Tuple[Any, Any]:
    """
    Tính SHAP values cho model.
    
    Args:
        model: Trained model
        X: Input features
        model_type: Type of model ('tree', 'linear', 'kernel', 'deep')
        max_samples: Maximum samples for SHAP computation (để tránh quá chậm)
        
    Returns:
        Tuple of (explainer, shap_values)
    """
    if not SHAP_AVAILABLE:
        logger.error("SHAP is not installed. Cannot compute SHAP values.")
        return None, None
    
    logger.info(f"Computing SHAP values (model_type: {model_type})...")
    
    # Sample data if too large
    if len(X) > max_samples:
        logger.info(f"Sampling {max_samples} samples from {len(X)} for SHAP computation")
        sample_indices = np.random.choice(len(X), max_samples, replace=False)
        X_sample = X.iloc[sample_indices] if isinstance(X, pd.DataFrame) else X[sample_indices]
    else:
        X_sample = X
    
    try:
        # Select appropriate explainer
        if model_type == 'tree':
            # For tree-based models (LightGBM, XGBoost, CatBoost, RandomForest)
            explainer = shap.TreeExplainer(model)
        elif model_type == 'linear':
            # For linear models
            explainer = shap.LinearExplainer(model, X_sample)
        elif model_type == 'kernel':
            # For any model (slower but universal)
            explainer = shap.KernelExplainer(model.predict, X_sample)
        elif model_type == 'deep':
            # For deep learning models
            explainer = shap.DeepExplainer(model, X_sample)
        else:
            logger.warning(f"Unknown model_type: {model_type}. Using TreeExplainer as default.")
            explainer = shap.TreeExplainer(model)
        
        # Compute SHAP values
        shap_values = explainer.shap_values(X_sample)
        
        logger.info(f"SHAP values computed successfully for {len(X_sample)} samples")
        return explainer, shap_values
        
    except Exception as e:
        logger.error(f"Error computing SHAP values: {e}")
        return None, None


def plot_shap_summary(
    shap_values: np.ndarray,
    X: Union[pd.DataFrame, np.ndarray],
    feature_names: Optional[List[str]] = None,
    plot_type: str = 'dot',
    max_display: int = 20,
    title: str = 'SHAP Summary Plot',
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ SHAP summary plot.
    
    Args:
        shap_values: SHAP values
        X: Input features
        feature_names: Feature names (optional)
        plot_type: 'dot' or 'bar'
        max_display: Maximum features to display
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    if not SHAP_AVAILABLE:
        logger.error("SHAP is not installed.")
        return None
    
    logger.info(f"Plotting SHAP summary ({plot_type})...")
    
    plt.figure(figsize=figsize)
    
    # For binary classification, shap_values might be a list
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Use positive class
    
    # Create DataFrame if needed
    if isinstance(X, np.ndarray) and feature_names is not None:
        X = pd.DataFrame(X, columns=feature_names)
    
    shap.summary_plot(
        shap_values, 
        X,
        plot_type=plot_type,
        max_display=max_display,
        show=False
    )
    
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved SHAP summary plot to: {save_path}")
    
    fig = plt.gcf()
    return fig


def plot_shap_waterfall(
    explainer: Any,
    shap_values: np.ndarray,
    X: Union[pd.DataFrame, np.ndarray],
    sample_idx: int = 0,
    max_display: int = 10,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ SHAP waterfall plot cho 1 sample cụ thể.
    
    Args:
        explainer: SHAP explainer
        shap_values: SHAP values
        X: Input features
        sample_idx: Index of sample to explain
        max_display: Maximum features to display
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    if not SHAP_AVAILABLE:
        logger.error("SHAP is not installed.")
        return None
    
    logger.info(f"Plotting SHAP waterfall for sample {sample_idx}...")
    
    plt.figure(figsize=figsize)
    
    # For binary classification
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    # Create explanation object
    if hasattr(shap, 'Explanation'):
        # For newer SHAP versions
        if isinstance(X, pd.DataFrame):
            feature_names = X.columns.tolist()
            data = X.iloc[sample_idx].values
        else:
            feature_names = [f"Feature {i}" for i in range(X.shape[1])]
            data = X[sample_idx]
        
        explanation = shap.Explanation(
            values=shap_values[sample_idx],
            base_values=explainer.expected_value if hasattr(explainer, 'expected_value') else 0,
            data=data,
            feature_names=feature_names
        )
        
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
    else:
        # Fallback for older versions
        logger.warning("Using force_plot instead of waterfall (SHAP version compatibility)")
        shap.force_plot(
            explainer.expected_value,
            shap_values[sample_idx],
            X.iloc[sample_idx] if isinstance(X, pd.DataFrame) else X[sample_idx],
            matplotlib=True,
            show=False
        )
    
    if title:
        plt.title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved SHAP waterfall plot to: {save_path}")
    
    fig = plt.gcf()
    return fig


def plot_shap_dependence(
    shap_values: np.ndarray,
    X: Union[pd.DataFrame, np.ndarray],
    feature_name: str,
    interaction_feature: Optional[str] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Vẽ SHAP dependence plot cho 1 feature.
    
    Args:
        shap_values: SHAP values
        X: Input features
        feature_name: Feature to plot
        interaction_feature: Feature for interaction coloring (optional)
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure (optional)
        
    Returns:
        Matplotlib figure
    """
    if not SHAP_AVAILABLE:
        logger.error("SHAP is not installed.")
        return None
    
    logger.info(f"Plotting SHAP dependence for {feature_name}...")
    
    plt.figure(figsize=figsize)
    
    # For binary classification
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    
    shap.dependence_plot(
        feature_name,
        shap_values,
        X,
        interaction_index=interaction_feature,
        show=False
    )
    
    if title:
        plt.title(title, fontsize=14, fontweight='bold')
    else:
        plt.title(f'SHAP Dependence Plot: {feature_name}', 
                 fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved SHAP dependence plot to: {save_path}")
    
    fig = plt.gcf()
    return fig


def plot_shap_force(
    explainer: Any,
    shap_values: np.ndarray,
    X: Union[pd.DataFrame, np.ndarray],
    sample_idx: int = 0,
    save_path: Optional[str] = None
) -> Any:
    """
    Vẽ SHAP force plot (interactive HTML).
    
    Args:
        explainer: SHAP explainer
        shap_values: SHAP values
        X: Input features
        sample_idx: Index of sample to explain
        save_path: Path to save HTML (optional)
        
    Returns:
        SHAP force plot object
    """
    if not SHAP_AVAILABLE:
        logger.error("SHAP is not installed.")
        return None
    
    logger.info(f"Creating SHAP force plot for sample {sample_idx}...")
    
    # For binary classification
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
        base_value = explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value
    else:
        base_value = explainer.expected_value
    
    force_plot = shap.force_plot(
        base_value,
        shap_values[sample_idx],
        X.iloc[sample_idx] if isinstance(X, pd.DataFrame) else X[sample_idx]
    )
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        shap.save_html(save_path, force_plot)
        logger.info(f"Saved SHAP force plot to: {save_path}")
    
    return force_plot


def analyze_model_predictions(
    model: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_names: List[str],
    top_n: int = 10
) -> Dict[str, Any]:
    """
    Phân tích chi tiết predictions của model.
    
    Args:
        model: Trained model
        X: Input features
        y_true: Ground truth labels
        y_pred: Predicted labels
        feature_names: List of feature names
        top_n: Number of top features to analyze
        
    Returns:
        Dictionary chứa analysis results
    """
    logger.info("Analyzing model predictions...")
    
    results = {}
    
    # Feature importance
    fi_df = compute_feature_importance(model, feature_names)
    results['feature_importance'] = fi_df.head(top_n)
    
    # Prediction errors
    errors = y_true != y_pred
    error_rate = errors.mean()
    results['error_rate'] = error_rate
    results['num_errors'] = errors.sum()
    results['num_correct'] = (~errors).sum()
    
    # Analyze errors by features (if possible)
    if isinstance(X, pd.DataFrame):
        X_errors = X[errors]
        X_correct = X[~errors]
        
        # Compare feature distributions
        feature_diff = {}
        for col in X.columns[:top_n]:
            if X[col].dtype in ['int64', 'float64']:
                mean_error = X_errors[col].mean() if len(X_errors) > 0 else 0
                mean_correct = X_correct[col].mean() if len(X_correct) > 0 else 0
                feature_diff[col] = abs(mean_error - mean_correct)
        
        results['feature_diff'] = pd.DataFrame.from_dict(
            feature_diff, orient='index', columns=['mean_diff']
        ).sort_values('mean_diff', ascending=False)
    
    logger.info(f"Analysis complete: {error_rate:.2%} error rate")
    return results


def generate_explanation_report(
    model: Any,
    X: Union[pd.DataFrame, np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    feature_names: List[str],
    output_dir: str = "outputs/explanations",
    model_name: str = "model",
    compute_shap: bool = True,
    model_type: str = 'tree'
) -> Dict[str, Any]:
    """
    Tạo báo cáo giải thích toàn diện cho model.
    
    Args:
        model: Trained model
        X: Input features
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities
        feature_names: List of feature names
        output_dir: Output directory
        model_name: Model name
        compute_shap: Whether to compute SHAP values
        model_type: Type of model for SHAP
        
    Returns:
        Dictionary chứa tất cả explanation results
    """
    logger.info(f"Generating explanation report for {model_name}...")
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    report = {}
    
    # 1. Feature Importance
    fi_df = compute_feature_importance(model, feature_names)
    report['feature_importance'] = fi_df
    
    # Save feature importance plot
    from .plots import plot_feature_importance
    plot_feature_importance(
        fi_df,
        save_path=f"{output_dir}/{model_name}_feature_importance.png"
    )
    plt.close()
    
    # 2. Prediction Analysis
    analysis = analyze_model_predictions(
        model, X, y_true, y_pred, feature_names
    )
    report['prediction_analysis'] = analysis
    
    # 3. SHAP Analysis (if enabled)
    if compute_shap and SHAP_AVAILABLE:
        logger.info("Computing SHAP analysis...")
        
        explainer, shap_values = compute_shap_values(
            model, X, model_type=model_type
        )
        
        if shap_values is not None:
            report['shap_values'] = shap_values
            report['shap_explainer'] = explainer
            
            # SHAP Summary Plot
            plot_shap_summary(
                shap_values, X, feature_names,
                save_path=f"{output_dir}/{model_name}_shap_summary.png"
            )
            plt.close()
            
            # SHAP Bar Plot
            plot_shap_summary(
                shap_values, X, feature_names,
                plot_type='bar',
                save_path=f"{output_dir}/{model_name}_shap_bar.png"
            )
            plt.close()
            
            # SHAP Waterfall for first sample
            plot_shap_waterfall(
                explainer, shap_values, X,
                sample_idx=0,
                save_path=f"{output_dir}/{model_name}_shap_waterfall_sample0.png"
            )
            plt.close()
            
            logger.info("SHAP analysis completed")
    
    logger.info(f"Explanation report saved to: {output_dir}")
    return report

