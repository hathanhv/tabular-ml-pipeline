"""
Module Đánh Giá Mô Hình (Evaluation Module)
==========================================
Mục đích: Cung cấp các công cụ để đánh giá, visualize và giải thích mô hình.
"""

from .metrics import (
    calculate_metrics,
    calculate_cv_metrics,
    compare_models,
    generate_classification_report,
    print_metrics_summary
)

from .plots import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_feature_importance,
    plot_learning_curve,
    plot_calibration_curve,
    plot_cv_scores,
    plot_model_comparison,
    save_all_plots
)

from .explain import (
    compute_feature_importance,
    compute_shap_values,
    plot_shap_summary,
    plot_shap_waterfall,
    plot_shap_dependence,
    plot_shap_force,
    analyze_model_predictions,
    generate_explanation_report
)

__all__ = [
    # Metrics
    'calculate_metrics',
    'calculate_cv_metrics',
    'compare_models',
    'generate_classification_report',
    'print_metrics_summary',
    
    # Plots
    'plot_confusion_matrix',
    'plot_roc_curve',
    'plot_precision_recall_curve',
    'plot_feature_importance',
    'plot_learning_curve',
    'plot_calibration_curve',
    'plot_cv_scores',
    'plot_model_comparison',
    'save_all_plots',
    
    # Explainability
    'compute_feature_importance',
    'compute_shap_values',
    'plot_shap_summary',
    'plot_shap_waterfall',
    'plot_shap_dependence',
    'plot_shap_force',
    'analyze_model_predictions',
    'generate_explanation_report',
]
