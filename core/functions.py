################################################################################
######################### Import Requisite Libraries ###########################
################################################################################

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient
import pickle
import os
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import RFE

from sklearn.metrics import (
    auc,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    brier_score_loss,
    precision_recall_curve,
)

from sklearn.calibration import calibration_curve

from core.constants import (
    mlflow_artifacts_data,
    mlflow_models_data,
    databricks_username,
)

################################################################################
############################## Preprocessing ###################################
################################################################################


def clean_feature_selection_params(pipeline_steps, tuned_parameters):
    """
    Remove feature selection parameters from tuned_parameters if RFE is not in
    0pipeline_steps.

    Args:
        pipeline_steps (list): List of tuples containing pipeline steps
        (name, estimator).
        tuned_parameters (list): List of dictionaries with parameters to tune.
    """
    # Check if any step in pipeline_steps is an RFE instance
    has_rfe = any(isinstance(step[1], RFE) for step in pipeline_steps)

    # If no RFE is found, remove feature selection-related parameters
    if not has_rfe:
        for key in list(tuned_parameters[0].keys()):
            if "feature_selection" in key:
                del tuned_parameters[0][key]


def adjust_preprocessing_pipeline(
    model_type,
    pipeline_steps,
    numerical_cols,
    categorical_cols,
    sampler=None,  # Add sampler as an optional argument
):
    no_scale_models = ["xgb", "cat"]
    has_rfe = any(isinstance(step[1], RFE) for step in pipeline_steps)
    use_smote = isinstance(sampler, SMOTE)  # Check if sampler is SMOTE

    if model_type in no_scale_models:
        # Impute if RFE or SMOTE is present
        if has_rfe or use_smote:
            numerical_transformer = Pipeline(
                steps=[("imputer", SimpleImputer(strategy="mean"))],
            )
            categorical_transformer = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="constant",
                            fill_value="missing",
                        ),
                    ),
                    (
                        "encoder",
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                ]
            )
        else:
            numerical_transformer = Pipeline(
                steps=[("passthrough", "passthrough")],
            )
            categorical_transformer = Pipeline(
                steps=[
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            )

        adjusted_preprocessor = ColumnTransformer(
            transformers=[
                ("num", numerical_transformer, numerical_cols),
                ("cat", categorical_transformer, categorical_cols),
            ],
            remainder="passthrough",
        )
        return [
            (name, adjusted_preprocessor if name == "Preprocessor" else step)
            for name, step in pipeline_steps
        ]

    return pipeline_steps


################################################################################
####################### Safe Conversion of Numeric Features ####################
################################################################################


def safe_to_numeric(series):
    """
    Safely converts a pandas Series to a numeric type, handling errors explicitly.

    This function attempts to convert a pandas Series to a numeric type using
    `pd.to_numeric`. If the conversion fails due to a `ValueError` or `TypeError`,
    it will return the original Series unmodified.

    Parameters:
    -----------
    series : pandas.Series
        The input Series to be converted to a numeric type.

    Returns:
    --------
    pandas.Series
        The converted Series if the conversion is successful; otherwise, the
        original Series is returned.
    """
    try:
        return pd.to_numeric(series)
    except (ValueError, TypeError):
        return series  # If conversion fails, return the original series


################################################################################
########################  Metrics to Store in MLFlow ###########################
#                                                                              #
############################# Plot Model Metrics ###############################
################################################################################


class PlotMetrics:
    def __init__(self, images_path=None):
        """
        Initialize the PlotMetrics class.

        Parameters:
        -----------
        images_path : str, optional
            Path to save the generated plots.
        """
        self.images_path = images_path

    def _save_plot(self, title, extension="png"):
        """
        Save the plot to the specified path if images_path is provided.

        Parameters:
        -----------
        title : str
            Title of the plot.
        extension : str, optional (default="png")
            File extension for the saved plot.
        """
        if self.images_path:
            filename = f"{title.replace(' ', '_').replace(':', '')}.{extension}"
            plt.savefig(os.path.join(self.images_path, filename), format=extension)

    def plot_roc(
        self,
        df=None,
        outcome_cols=None,
        pred_cols=None,
        models=None,
        X_valid=None,
        y_valid=None,
        pred_probs_df=None,
        model_name=None,
        custom_name=None,
        show=True,
    ):
        """
        Plot ROC curves from model predictions or predicted probabilities.

        Parameters
        ----------
        df : pd.DataFrame, optional
            DataFrame containing actual and predicted probability columns.
        outcome_cols : list of str, optional
            Column names for actual binary outcomes in `df`.
        pred_cols : list of str, optional
            Column names for predicted probabilities in `df`.
        models : dict, optional
            Dictionary of trained models with `.predict_proba()` methods.
        X_valid : pd.DataFrame, optional
            Validation features for generating model predictions.
        y_valid : array-like, optional
            True binary labels corresponding to `X_valid`.
        pred_probs_df : pd.DataFrame, optional
            DataFrame of predicted probabilities (one column per model or method).
        model_name : str, optional
            Key to select a specific model from `models`.
        custom_name : str, optional
            Custom title prefix to display on the plot.
        show : bool, default=True
            Whether to display the plot immediately.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The resulting matplotlib figure object.
        """

        fig, _ = plt.subplots(figsize=(8, 8))
        title = None

        if outcome_cols and pred_cols and df is not None:
            for outcome_col, pred_col in zip(outcome_cols, pred_cols):
                y_prob = df[pred_col]
                fpr, tpr, _ = roc_curve(df[outcome_col], y_prob)
                auc_score = roc_auc_score(df[outcome_col], y_prob)
                plt.plot(fpr, tpr, label=f"{outcome_col} (AUC={auc_score:.2f})")

        if models and X_valid is not None and y_valid is not None:
            if model_name:
                y_score = models[model_name].predict_proba(X_valid)[:, 1]
                fpr, tpr, _ = roc_curve(y_valid, y_score)
                auc_score = roc_auc_score(y_valid, y_score)
                plt.plot(fpr, tpr, label=f"{model_name} (AUC={auc_score:.2f})")
            else:
                for name, model in models.items():
                    y_score = model.predict_proba(X_valid)[:, 1]
                    fpr, tpr, _ = roc_curve(y_valid, y_score)
                    auc_score = roc_auc_score(y_valid, y_score)
                    plt.plot(fpr, tpr, label=f"{name} (AUC={auc_score:.2f})")

        if pred_probs_df is not None:
            for col in pred_probs_df.columns:
                y_score = pred_probs_df[col].values
                fpr, tpr, _ = roc_curve(y_valid, y_score)
                auc_score = roc_auc_score(y_valid, y_score)
                plt.plot(fpr, tpr, label=f"{col} (AUC={auc_score:.2f})")

        plt.plot([0, 1], [0, 1], color="navy", linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")

        title = (
            f"{custom_name} - Receiver Operating Characteristic"
            if custom_name
            else "Receiver Operating Characteristic"
        )

        plt.title(title)
        self._save_plot(title)
        if show:
            plt.show()

        return fig

    def plot_precision_recall(
        self,
        df=None,
        outcome_cols=None,
        pred_cols=None,
        models=None,
        X_valid=None,
        y_valid=None,
        pred_probs_df=None,
        model_name=None,
        custom_name=None,
        show=True,
    ):
        """
        Plot precision-recall curves from model predictions or predicted
        probabilities.

        Parameters
        ----------
        df : pd.DataFrame, optional
            DataFrame containing actual and predicted probability columns.
        outcome_cols : list of str, optional
            Column names for actual binary outcomes in `df`.
        pred_cols : list of str, optional
            Column names for predicted probabilities in `df`.
        models : dict, optional
            Dictionary of trained models with `.predict_proba()` methods.
        X_valid : pd.DataFrame, optional
            Validation features for generating model predictions.
        y_valid : array-like, optional
            True binary labels corresponding to `X_valid`.
        pred_probs_df : pd.DataFrame, optional
            DataFrame of predicted probabilities (one column per model).
        model_name : str, optional
            Key to select a specific model from `models`.
        custom_name : str, optional
            Custom title prefix to display on the plot.
        show : bool, default=True
            Whether to display the plot immediately.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The resulting matplotlib figure object.
        """

        fig, _ = plt.subplots(figsize=(8, 8))
        title = None

        if outcome_cols and pred_cols and df is not None:
            for outcome_col, pred_col in zip(outcome_cols, pred_cols):
                y_prob = df[pred_col]
                precision, recall, _ = precision_recall_curve(df[outcome_col], y_prob)
                auc_pr = auc(recall, precision)
                plt.plot(
                    recall, precision, label=f"{outcome_col} (AUC-PR={auc_pr:.2f})"
                )

        if models and X_valid is not None and y_valid is not None:
            if model_name:
                y_score = models[model_name].predict_proba(X_valid)[:, 1]
                precision, recall, _ = precision_recall_curve(y_valid, y_score)
                auc_pr = auc(recall, precision)
                plt.plot(recall, precision, label=f"{model_name} (AUC-PR={auc_pr:.2f})")
            else:
                for name, model in models.items():
                    y_score = model.predict_proba(X_valid)[:, 1]
                    precision, recall, _ = precision_recall_curve(y_valid, y_score)
                    auc_pr = auc(recall, precision)
                    plt.plot(recall, precision, label=f"{name} (AUC-PR={auc_pr:.2f})")

        if pred_probs_df is not None:
            for col in pred_probs_df.columns:
                y_score = pred_probs_df[col].values
                precision, recall, _ = precision_recall_curve(y_valid, y_score)
                auc_pr = auc(recall, precision)
                plt.plot(recall, precision, label=f"{col} (AUC-PR={auc_pr:.2f})")

        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend(loc="lower left")

        title = (
            f"{custom_name} - Precision-Recall Curve"
            if custom_name
            else "Precision-Recall Curve"
        )

        plt.title(title)
        self._save_plot(title)
        if show:
            plt.show()

        return fig

    def plot_confusion_matrix(
        self,
        df=None,
        outcome_cols=None,
        pred_cols=None,
        models=None,
        X_valid=None,
        y_valid=None,
        threshold=0.5,
        custom_name=None,
        model_name=None,
        normalize=None,
        cmap="Blues",
        show=True,
        use_optimal_threshold=False,
    ):
        """
        Plot a confusion matrix from predicted probabilities or model outputs.

        Parameters
        ----------
        df : pd.DataFrame, optional
            DataFrame containing actual and predicted probability columns.
        outcome_cols : list of str, optional
            Column names for actual binary outcomes in `df`.
        pred_cols : list of str, optional
            Column names for predicted probabilities in `df`.
        models : dict, optional
            Dictionary of trained models with `.predict_proba()` or `.predict()`
            methods.
        X_valid : pd.DataFrame, optional
            Validation features to use for model predictions.
        y_valid : array-like, optional
            True labels corresponding to `X_valid`.
        threshold : float, default=0.5
            Threshold to binarize predicted probabilities when `optimal_threshold`
            is False.
        custom_name : str, optional
            Custom name to use in the plot title.
        model_name : str, optional
            Key to select a specific model from `models`.
        normalize : {'true', 'pred', 'all'}, optional
            Normalization method for the confusion matrix.
        cmap : str, default='Blues'
            Matplotlib colormap for the heatmap.
        show : bool, default=True
            Whether to display the plot immediately.
        use_optimal_threshold : bool, default=False
            If True, uses model's `predict(..., optimal_threshold=True)` method
            instead of manual thresholding.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The resulting matplotlib figure object.
        """

        fig, ax = plt.subplots(figsize=(8, 8))
        title = None

        if outcome_cols and pred_cols and df is not None:
            for outcome_col, pred_col in zip(outcome_cols, pred_cols):
                y_true = df[outcome_col]
                if use_optimal_threshold and hasattr(model, "predict"):
                    y_pred = model.predict(X_valid, optimal_threshold=True)
                else:
                    y_pred = (df[pred_col] > threshold).astype(int)
                cm = confusion_matrix(y_true, y_pred, normalize=normalize)
                disp = ConfusionMatrixDisplay(
                    confusion_matrix=cm,
                    display_labels=[0, 1],
                )
                disp.plot(ax=ax, cmap=cmap, colorbar=False)

                # Add TP, FP, TN, FN labels
                labels = [["TN", "FP"], ["FN", "TP"]]
                # Normalize for brightness scaling
                norm_cm = cm.astype(float) / cm.max()

                for i in range(2):
                    for j in range(2):
                        # Get colormap color
                        color = plt.get_cmap(cmap)(norm_cm[i, j])
                        brightness = (
                            color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114
                        )  # Grayscale brightness
                        text_color = (
                            "white" if brightness < 0.5 else "black"
                        )  # Adaptive text color

                        ax.text(
                            j,
                            i - 0.15,
                            labels[i][j],  # Position slightly above the number
                            ha="center",
                            va="center",
                            fontsize=12,
                            color=text_color,
                        )

        if models and X_valid is not None and y_valid is not None:
            if model_name:
                model = models[model_name]
                if use_optimal_threshold:
                    y_pred = model.predict(X_valid, optimal_threshold=True)
                else:
                    y_pred = (model.predict_proba(X_valid)[:, 1] > threshold).astype(
                        int
                    )
                cm = confusion_matrix(y_valid, y_pred, normalize=normalize)
                disp = ConfusionMatrixDisplay(
                    confusion_matrix=cm, display_labels=[0, 1]
                )
                disp.plot(ax=ax, cmap=cmap, colorbar=False)

                # Add TP, FP, TN, FN labels
                labels = [["TN", "FP"], ["FN", "TP"]]
                norm_cm = cm.astype(float) / cm.max()

                for i in range(2):
                    for j in range(2):
                        color = plt.get_cmap(cmap)(norm_cm[i, j])
                        brightness = (
                            color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114
                        )
                        text_color = "white" if brightness < 0.5 else "black"

                        ax.text(
                            j,
                            i - 0.15,
                            labels[i][j],
                            ha="center",
                            va="center",
                            fontsize=12,
                            color=text_color,
                        )
            else:
                for _, model in models.items():
                    y_pred = (model.predict_proba(X_valid)[:, 1] > threshold).astype(
                        int
                    )
                    cm = confusion_matrix(
                        y_valid,
                        y_pred,
                        normalize=normalize,
                    )
                    disp = ConfusionMatrixDisplay(
                        confusion_matrix=cm,
                        display_labels=[0, 1],
                    )
                    disp.plot(ax=ax, cmap=cmap, colorbar=False)

                    # Add TP, FP, TN, FN labels
                    labels = [["TN", "FP"], ["FN", "TP"]]
                    norm_cm = cm.astype(float) / cm.max()

                    for i in range(2):
                        for j in range(2):
                            color = plt.get_cmap(cmap)(norm_cm[i, j])
                            brightness = (
                                color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114
                            )
                            text_color = "white" if brightness < 0.5 else "black"

                            ax.text(
                                j,
                                i - 0.15,
                                labels[i][j],
                                ha="center",
                                va="center",
                                fontsize=12,
                                color=text_color,
                            )

        if title is None:
            title = (
                f"{custom_name} - Confusion Matrix"
                if custom_name
                else "Confusion Matrix"
            )

        plt.title(title)
        self._save_plot(title)
        if show:
            plt.show()

        return fig

    def plot_calibration_curve(
        self,
        df=None,
        outcome_cols=None,
        pred_cols=None,
        models=None,
        X_valid=None,
        y_valid=None,
        pred_probs_df=None,
        model_name=None,
        custom_name=None,
        n_bins=10,
        show=True,
    ):
        """
        Plot calibration curves to assess the agreement between predicted
        probabilities and actual outcomes.

        Parameters
        ----------
        df : pd.DataFrame, optional
            DataFrame containing actual and predicted probability columns.
        outcome_cols : list of str, optional
            Column names for actual binary outcomes in `df`.
        pred_cols : list of str, optional
            Column names for predicted probabilities in `df`.
        models : dict, optional
            Dictionary of trained models with `.predict_proba()` methods.
        X_valid : pd.DataFrame, optional
            Validation features for generating model predictions.
        y_valid : array-like, optional
            True binary labels corresponding to `X_valid`.
        pred_probs_df : pd.DataFrame, optional
            DataFrame of predicted probabilities (one column per model or method).
        model_name : str, optional
            Key to select a specific model from `models`.
        custom_name : str, optional
            Custom title to display on the plot.
        n_bins : int, default=10
            Number of bins to use when grouping predicted probabilities for
            calibration.
        show : bool, default=True
            Whether to display the plot immediately.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The resulting matplotlib figure object.
        """

        fig, _ = plt.subplots(figsize=(8, 8))

        # Handle predictions and true labels
        if df is not None and outcome_cols and pred_cols:
            for outcome_col, pred_col in zip(outcome_cols, pred_cols):
                y_true = df[outcome_col]
                y_prob = df[pred_col]
                frac_pos, mean_pred = calibration_curve(
                    y_true,
                    y_prob,
                    n_bins=n_bins,
                )
                brier = brier_score_loss(y_true, y_prob)
                plt.plot(
                    mean_pred,
                    frac_pos,
                    marker="o",
                    label=f"{pred_col} (Brier={brier:.3f})",
                )

        elif models and X_valid is not None and y_valid is not None:
            if model_name:
                y_prob = models[model_name].predict_proba(X_valid)[:, 1]
                frac_pos, mean_pred = calibration_curve(
                    y_valid,
                    y_prob,
                    n_bins=n_bins,
                )
                brier = brier_score_loss(y_valid, y_prob)
                plt.plot(
                    mean_pred,
                    frac_pos,
                    marker="o",
                    label=f"{model_name} (Brier={brier:.3f})",
                )
            else:
                for name, model in models.items():
                    y_prob = model.predict_proba(X_valid)[:, 1]
                    frac_pos, mean_pred = calibration_curve(
                        y_valid,
                        y_prob,
                        n_bins=n_bins,
                    )
                    brier = brier_score_loss(y_valid, y_prob)
                    plt.plot(
                        mean_pred,
                        frac_pos,
                        marker="o",
                        label=f"{name} (Brier={brier:.3f})",
                    )

        elif pred_probs_df is not None and y_valid is not None:
            for col in pred_probs_df.columns:
                y_prob = pred_probs_df[col].values
                frac_pos, mean_pred = calibration_curve(
                    y_valid,
                    y_prob,
                    n_bins=n_bins,
                )
                brier = brier_score_loss(y_valid, y_prob)
                plt.plot(
                    mean_pred,
                    frac_pos,
                    marker="o",
                    label=f"{col} (Brier={brier:.3f})",
                )

        # Perfect calibration line
        plt.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Fraction of Positives")
        plt.legend(loc="lower right")

        # Set title with custom_name or default to "Calibration Curve"
        title = custom_name if custom_name else "Calibration Curve"
        plt.title(title)
        self._save_plot(title)
        if show:
            plt.show()

        return fig

    def plot_metrics_vs_thresholds(
        self,
        models=None,
        X_valid=None,
        y_valid=None,
        df=None,
        outcome_cols=None,
        pred_cols=None,
        pred_probs_df=None,
        model_name=None,
        custom_name=None,
        scoring=None,
        show=True,
    ):
        """
        Plot Precision, Recall, F1 Score, and Specificity against thresholds,
        automatically marking the optimal threshold from the model.

        Parameters:
        -----------
        models : dict, optional
            Dictionary of model names and their fitted instances.
        X_valid : array-like, optional
            Validation features for the models.
        y_valid : array-like or pandas.Series, optional
            True labels for validation data.
        df : pandas.DataFrame, optional
            DataFrame containing true outcomes and predicted probabilities.
        outcome_cols : list, optional
            Column names in df for true outcomes.
        pred_cols : list, optional
            Column names in df for predicted probabilities.
        pred_probs_df : pandas.DataFrame, optional
            DataFrame with precomputed predicted probabilities.
        model_name : str, optional
            Specific model name to plot.
        custom_name : str, optional
            Custom name for the plot title.
        show : bool, optional (default=True)
            Whether to display the plot.

        Returns:
        --------
        fig : matplotlib.figure.Figure
            The generated figure object.
        """

        fig, ax = plt.subplots(figsize=(10, 6))
        title = custom_name or "Precision, Recall, F1, Specificity vs. Thresholds"

        def plot_curves(
            y_true,
            y_pred_probs,
            threshold,
            label_prefix="",
        ):
            precision, recall, thresholds = precision_recall_curve(
                y_true,
                y_pred_probs,
            )
            # Avoid div by zero
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-9)
            fpr, _, roc_thresholds = roc_curve(y_true, y_pred_probs)
            specificity = 1 - fpr

            ax.plot(
                thresholds,
                f1_scores[:-1],
                label=f"{label_prefix}F1 Score",
                color="red",
            )
            ax.plot(
                thresholds,
                recall[:-1],
                label=f"{label_prefix}Recall",
                color="green",
            )
            ax.plot(
                thresholds,
                precision[:-1],
                label=f"{label_prefix}Precision",
                color="blue",
            )
            ax.plot(
                roc_thresholds,
                specificity,
                label=f"{label_prefix}Specificity",
                color="purple",
            )

            # Add vertical line for the model's threshold
            ax.axvline(
                x=float(threshold),  # Ensure it's a float
                color="black",
                linestyle="--",
                linewidth=2,
                label=f"{label_prefix}Threshold ({float(threshold):.2f})",
            )

        # Case 1: Direct model predictions
        if models and X_valid is not None and y_valid is not None:
            y_valid = y_valid.squeeze()
            if model_name:
                model = models[model_name]
                # Get the threshold dictionary
                threshold_dict = getattr(model, "threshold", {})
                # Extract using `scoring`
                threshold = float(threshold_dict.get(scoring, 0.5))
                plot_curves(
                    y_valid,
                    model.predict_proba(X_valid)[:, 1],
                    threshold,
                    label_prefix=f"{model_name} ",
                )
            else:
                for name, model in models.items():
                    threshold_dict = getattr(model, "threshold", {})
                    # Extract using `scoring`
                    threshold = float(threshold_dict.get(scoring, 0.5))
                    plot_curves(
                        y_valid,
                        model.predict_proba(X_valid)[:, 1],
                        threshold,
                        label_prefix=f"{name} ",
                    )

        # Case 2: Provided dataframe with outcome/prediction columns
        # (defaults to 0.5)
        elif df is not None and outcome_cols and pred_cols:
            for outcome_col, pred_col in zip(outcome_cols, pred_cols):
                plot_curves(
                    df[outcome_col],
                    df[pred_col],
                    threshold=0.5,
                    label_prefix=f"{pred_col} ",
                )

        # Case 3: Precomputed prediction probabilities DataFrame with y_valid
        # (defaults to 0.5)
        elif pred_probs_df is not None and y_valid is not None:
            y_valid = y_valid.squeeze()
            for col in pred_probs_df.columns:
                plot_curves(
                    y_valid,
                    pred_probs_df[col].values,
                    threshold=0.5,
                    label_prefix=f"{col} ",
                )

        ax.set_title(title)
        ax.set_xlabel("Thresholds")
        ax.set_ylabel("Metrics")
        ax.legend(loc="best")
        ax.grid()

        if show:
            plt.show()

        return fig


################################################################################
####################### MLFlow Models and Artifacts ############################
################################################################################


###################### MLFlow Helper Functions #################################
def set_or_create_experiment(experiment_name, verbose=True, databricks=False):
    """
    Set up or create an MLflow experiment.

    Args:
        experiment_name (str): Name of the experiment.
        verbose (bool): Whether to print progress messages.
        databricks (bool): If True, prepend the Databricks username path.

    Returns:
        str: Experiment ID.
    """
    # Build full experiment path conditionally
    if databricks:
        full_experiment_name = databricks_username + experiment_name
    else:
        full_experiment_name = experiment_name

    if verbose:
        print(f"Using experiment path: {full_experiment_name}")

    existing_experiment = mlflow.get_experiment_by_name(full_experiment_name)

    if existing_experiment is None:
        if verbose:
            print(f"Experiment '{experiment_name}' does not exist. Creating a new one.")
        experiment_id = mlflow.create_experiment(full_experiment_name)
    else:
        experiment_id = existing_experiment.experiment_id
        if verbose:
            print(f"Using Existing Experiment_ID: {experiment_id}")

    mlflow.set_experiment(full_experiment_name)
    return experiment_id


def start_new_run(run_name):
    """
    Start a new MLflow run with the given name.

    Args:
        run_name: Name of the run.

    Returns:
        Run ID of the newly started run.
    """
    run = mlflow.start_run(run_name=run_name)
    run_id = run.info.run_id
    mlflow.end_run()
    print(f"Starting New Run_ID: {run_id} for {run_name}")
    return run_id


def get_run_id_by_name(
    experiment_name,
    run_name,
    verbose=True,
    databricks=False,
):
    """
    Query MLflow to find the run_id for the given run_name in the experiment.
    If no run exists, create a new one.

    Args:
        experiment_name: Name of the MLflow experiment.
        run_name: Name of the run to search for or create.

    Returns:
        Run ID of the most recent run matching the run_name, or a new run ID
        if none exists.
    """
    client = MlflowClient()

    # Get the experiment
    if databricks:
        experiment = mlflow.get_experiment_by_name(
            databricks_username + experiment_name
        )
    else:
        experiment = mlflow.get_experiment_by_name(experiment_name)
    if not experiment:
        raise ValueError(f"Experiment {experiment_name} not found.")

    # Search for existing runs
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["start_time DESC"],  # Get the most recent run
    )

    if runs:
        run_id = runs[0].info.run_id  # Use the latest run_id for this run_name
        if verbose:
            print(
                f"Found Run_ID: {run_id} for run_name '{run_name}' in experiment '{experiment_name}'"
            )
    else:
        # No runs found, create a new one
        if verbose:
            print(
                f"No runs found with run_name '{run_name}' in experiment '{experiment_name}'. Creating a new run."
            )
        run_id = start_new_run(run_name)

    return run_id


################## Dump artificats (e.g. to preprocessing) #####################


def mlflow_dumpArtifact(
    experiment_name,
    run_name,
    obj_name,
    obj,
    get_existing_id=True,
    artifact_run_id=None,
    databricks=False,
    artifacts_data_path=mlflow_artifacts_data,
    artifact_format="pkl",
):
    """
    Log an object as an MLflow artifact with a persistent run ID.

    Args:
        experiment_name: Name of the MLflow experiment.
        run_name: Name of the run within the experiment.
        obj_name: Name of the artifact (without .pkl extension).
        obj: Object to serialize and log.
        get_existing_id: If True, try to reuse an existing run ID (default: True).
        artifact_run_id: Specific run ID to use (optional).
        artifacts_data_path: Path to MLflow artifacts directory
        (default: mlflow_artifacts_data from constants).
        artifact_format: Format to save the artifact ('pkl' or 'csv').

    Returns:
        None
    """

    # Initialize or reuse the artifacts_run_id as a function attribute
    if not hasattr(mlflow_dumpArtifact, "artifacts_run_id"):
        mlflow_dumpArtifact.artifacts_run_id = None
    else:
        mlflow_dumpArtifact.artifacts_run_id = artifact_run_id
    abs_mlflow_data = os.path.abspath(artifacts_data_path)

    if databricks:
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
    else:
        mlflow.set_tracking_uri(f"file://{abs_mlflow_data}")

    # Set or create experiment
    experiment_id = set_or_create_experiment(experiment_name, databricks=databricks)
    print(f"Experiment_ID for artifact {obj_name}: {experiment_id}")

    if get_existing_id:
        mlflow_dumpArtifact.artifacts_run_id = get_run_id_by_name(
            experiment_name, run_name, databricks=databricks
        )

    # Get or create a single run_id for all artifacts
    if mlflow_dumpArtifact.artifacts_run_id:
        run_id = mlflow_dumpArtifact.artifacts_run_id
        print(f"Reusing Existing Artifacts Run_ID: {run_id} for {run_name}")
    else:
        run_id = start_new_run(run_name)
        # Store the run_id for future calls
        mlflow_dumpArtifact.artifacts_run_id = run_id

    with mlflow.start_run(run_id=run_id, nested=True):
        if artifact_format == "csv":
            temp_file = f"{obj_name}.csv"

            if hasattr(obj, "to_csv"):
                # pandas DataFrame
                obj.to_csv(temp_file, index=False)
            elif isinstance(obj, str):
                # already a CSV string
                with open(temp_file, "w") as f:
                    f.write(obj)
            else:
                raise TypeError(
                    "artifact_format='csv' requires a DataFrame or CSV string"
                )

        else:
            # default: pickle
            temp_file = f"{obj_name}.pkl"
            with open(temp_file, "wb") as f:
                pickle.dump(obj, f)

        mlflow.log_artifact(temp_file)
        os.remove(temp_file)

    print(
        f"Artifact {obj_name}.{artifact_format} logged successfully in MLflow "
        f"under Run_ID: {run_id}."
    )
    return None


################# Load artificats (e.g. from preprocessing) ####################


def mlflow_loadArtifact(
    experiment_name,
    run_name,  # Use run_name to query the single artifacts run_id
    obj_name,
    verbose=True,
    databricks=False,
    artifacts_data_path=mlflow_artifacts_data,
):
    """
    Load an object from MLflow artifacts by experiment and run name.

    Args:
        experiment_name: Name of the MLflow experiment.
        run_name: Name of the run within the experiment.or
        obj_name: Name of the artifact (without .pkl extension).

    Returns:
        Deserialized object from the artifact.

    Raises:
        ValueError: If experiment or run is not found.
    """
    abs_mlflow_data = os.path.abspath(artifacts_data_path)

    if databricks:
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
    else:
        mlflow.set_tracking_uri(f"file://{abs_mlflow_data}")

    set_or_create_experiment(experiment_name, verbose=verbose, databricks=databricks)

    # Get the run_id using the helper function
    run_id = get_run_id_by_name(
        experiment_name,
        run_name,
        verbose=verbose,
        databricks=databricks,
    )

    # Download the artifact from the run's artifact directory
    client = MlflowClient()

    local_path = client.download_artifacts(run_id, f"{obj_name}.pkl")
    with open(local_path, "rb") as f:
        obj = pickle.load(f)
    return obj


################### Return model metrics to be used in MlFlow ##################


def return_model_metrics(inputs: dict, model, estimator_name) -> pd.Series:
    """
    Compute and return model performance metrics for multiple input types.

    Parameters:
    ----------
    inputs : dict
        A dictionary where keys are dataset names (e.g., "train", "test") and
        values are tuples containing feature matrices (X) and target arrays (y).
    model : object
        A model instance with a `return_metrics` method that computes evaluation
        metrics.
    estimator_name : str
        The name of the estimator to label the output.

    Returns:
    -------
    pd.Series
        A Series containing the computed metrics, indexed by input type and
        metric name.
    """

    all_metrics = []
    for input_type, (X, y) in inputs.items():
        print(input_type)
        return_metrics_dict = model.return_metrics(
            X,
            y,
            optimal_threshold=True,
            print_threshold=True,
            model_metrics=True,
        )

        metrics = pd.Series(return_metrics_dict).to_frame(estimator_name)
        metrics = round(metrics, 3)
        metrics.index = [input_type + " " + ind for ind in metrics.index]
        all_metrics.append(metrics)
    return pd.concat(all_metrics)


####################### Enter the model plots into MlFlow ######################


def return_model_plots(
    inputs,
    model,
    estimator_name,
    scoring,
):
    """
    Generate evaluation plots for a given model on multiple input datasets.

    Parameters:
    ----------
    inputs : dict
        A dictionary where keys are dataset names (e.g., "train", "test") and
        values are tuples containing feature matrices (X) and target arrays (y).
    model : object
        A trained model with a `threshold` attribute used for evaluation.
    estimator_name : str
        The name of the estimator to label the plots.

    Returns:
    -------
    dict
        A dictionary mapping plot filenames to generated plots, including:
        - ROC curves (`roc_{input_type}.png`)
        - Confusion matrices (`cm_{input_type}.png`)
        - Precision-recall curves (`pr_{input_type}.png`)
    """

    all_plots = {}
    plotter = PlotMetrics()
    for input_type, (X, y) in inputs.items():
        all_plots[f"roc_{input_type}.png"] = plotter.plot_roc(
            models={estimator_name: model},
            X_valid=X,
            y_valid=y,
            custom_name=estimator_name,
            show=False,
        )
        all_plots[f"cm_{input_type}.png"] = plotter.plot_confusion_matrix(
            models={estimator_name: model},
            X_valid=X,
            y_valid=y,
            threshold=next(iter(model.threshold.values())),
            custom_name=estimator_name,
            show=False,
            use_optimal_threshold=True,
        )

        all_plots[f"pr_{input_type}.png"] = plotter.plot_precision_recall(
            models={estimator_name: model},
            X_valid=X,
            y_valid=y,
            custom_name=estimator_name,
            show=False,
        )

        all_plots[f"calib_{input_type}.png"] = plotter.plot_calibration_curve(
            models={estimator_name: model},
            X_valid=X,
            y_valid=y,
            custom_name=f"{estimator_name} - Calibration Curve",
            show=False,
        )

        all_plots[f"metrics_thresh_{input_type}.png"] = (
            plotter.plot_metrics_vs_thresholds(
                models={estimator_name: model},
                X_valid=X,
                y_valid=y,
                custom_name=f"{estimator_name} - Precision, Recall, F1 Score, Specificity vs. Thresholds",
                scoring=scoring,
                show=False,
            )
        )

    return all_plots


def mlflow_log_parameters_model(
    model_type: str = None,
    n_iter: int = None,
    kfold: bool = None,
    outcome: str = None,
    run_name: str = None,
    experiment_name: str = None,
    model_name: str = None,
    model=None,
    databricks=False,
    hyperparam_dict=None,
):
    """
    Log model-specific parameters, hyperparameters from a dictionary, and the
    trained model under a single MLflow run in mlruns/modeling.

    Args:
        model_type: Type of the model (e.g., 'lr', 'rf', 'xgb', 'cat').
        n_iter: Number of iterations for hyperparameter tuning.
        kfold: Whether k-fold cross-validation was used.
        outcome: Target variable name.
        run_name: Name of the MLflow run.
        experiment_name: Name of the MLflow experiment.
        model_name: Name for the logged model artifact.
        model: The trained model object.
        hyperparam_dict: Dictionary of hyperparameters to loop through and log
        (default None).
    """

    abs_mlflow_data = os.path.abspath(mlflow_models_data)

    if databricks:
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
    else:
        mlflow.set_tracking_uri(f"file://{abs_mlflow_data}")

    # Set or create the experiment_id for the model and parameters
    experiment_id = set_or_create_experiment(experiment_name, databricks=databricks)
    run_id = get_run_id_by_name(experiment_name, run_name, databricks=databricks)

    print(f"Experiment_ID for model {model_type} and parameters: {experiment_id}")

    with mlflow.start_run(experiment_id=experiment_id, run_id=run_id) as run:
        print(f"experiment_id={experiment_id}, run_id={run_id}")

        # Log parameters under the active run
        if model_type is not None:
            mlflow.log_param("model_type", model_type)
        if n_iter is not None:
            mlflow.log_param("n_iter", n_iter)
        if kfold is not None:
            mlflow.log_param("kfold", kfold)
        if outcome is not None:
            mlflow.log_param("outcome", outcome)

        # Logging best model hyperparameters
        if hyperparam_dict is not None:
            mlflow.log_params(hyperparam_dict)

        # Logging model
        mlflow.sklearn.log_model(
            model,
            model_name,
        )

        print("Parameters and model logged successfully in MLflow.")

    return None


########################## Load the model object ###############################


def mlflow_load_model(
    experiment_name,
    run_name,
    model_name,
    databricks=False,
    mlruns_location: str = None,
):
    """
    Load a scikit-learn model from MLflow by experiment and run name.

    Args:
        experiment_name: Name of the MLflow experiment.
        run_name: Name of the run within the experiment.
        model_name: Name of the model artifact.

    Returns:
        Scikit-learn model instance.

    Raises:
        ValueError: If experiment or run is not found.
    """
    if mlruns_location is None:
        abs_mlflow_data = os.path.abspath(mlflow_models_data)
    else:
        abs_mlflow_data = os.path.abspath(mlruns_location)

    if databricks:
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
    else:
        mlflow.set_tracking_uri(f"file://{abs_mlflow_data}")

    # Query MLflow to find the latest run_id for the given run_name in the
    # experiment (for models)
    client = MlflowClient()
    if databricks:
        experiment = mlflow.get_experiment_by_name(
            databricks_username + experiment_name
        )
    else:
        experiment = mlflow.get_experiment_by_name(experiment_name)
    if not experiment:
        raise ValueError(f"Experiment {experiment_name} not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        order_by=["start_time DESC"],  # Get the most recent run
    )

    if not runs:
        raise ValueError(
            f"No runs found with run_name '{run_name}' in experiment '{experiment_name}'."
        )

    run_id = runs[
        0
    ].info.run_id  # Use the latest run_id for this run_name (for the specific model)

    # Load the scikit-learn model
    model = mlflow.sklearn.load_model(f"runs:/{run_id}/{model_name}")
    return model


########################### MLFlow Model Evaluation ############################


def log_mlflow_metrics(
    experiment_name,
    run_name,
    metrics=None,
    databricks=False,
    images={},
):
    """
    Logs experiment metrics and visualizations to MLflow.

    This function sets up an MLflow experiment, retrieves the appropriate run,
    and logs key metrics and visual artifacts for model evaluation.

    Parameters:
    -----------
    - experiment_name (str):
        The name of the MLflow experiment.
    - run_name (str):
        The name of the specific run within the experiment.
    - metrics (pd.Series, optional):
        A Pandas Series containing performance metrics (e.g., precision,
        recall, F1-score). Each metric is logged individually.
    - images (dict, optional):
        A dictionary where keys are filenames and values are Matplotlib figure
        objects. These visualizations are logged to MLflow as artifacts.
    Returns:
    --------
    None
    """

    # Set the tracking URI to the specified mlflow_data location
    abs_mlflow_data = os.path.abspath(mlflow_models_data)  # Use models path

    if databricks:
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
    else:
        mlflow.set_tracking_uri(f"file://{abs_mlflow_data}")

    # Set or create the experiment_id for the model and parameters
    experiment_id = set_or_create_experiment(experiment_name, databricks=databricks)
    run_id = get_run_id_by_name(experiment_name, run_name, databricks=databricks)

    # Iterate over the models and log their metrics and parameters
    with mlflow.start_run(experiment_id=experiment_id, run_id=run_id):

        # Extract the row for the current model
        if metrics is not None:
            result = metrics
            if not result.empty:

                # Log the parameters and metrics
                for col in result.index:
                    value = result[col]
                    mlflow.log_metric(col, float(value))

        for name, image in images.items():
            mlflow.log_figure(image, name)


################################################################################
######################### Threshold Sensitivity ################################
################################################################################


def group_rates(y_true, y_prob, thr, mask):
    """
    Computes FPR, predicted prevalence, and TPR for one group at one threshold.

    Parameters
    ----------
    y_true : numpy.ndarray
        Binary outcome labels.
    y_prob : numpy.ndarray
        Predicted probabilities for the positive class.
    thr : float
        Classification threshold; probabilities >= thr are flagged.
    mask : numpy.ndarray of bool
        Selects the rows belonging to the group.

    Returns
    -------
    tuple of float
        (FPR, predicted prevalence, TPR) for the group.
    """
    yt = y_true[mask]
    yp = (y_prob[mask] >= thr).astype(int)  # same rule as the audit notebooks
    fpr = yp[yt == 0].mean()  # FP / negatives
    prev = yp.mean()  # share flagged as high risk
    tpr = yp[yt == 1].mean()  # TP / positives
    return fpr, prev, tpr


def threshold_disparity_sweep(y_true, probs, group_mask, grid):
    """
    Computes group differences in FPR, predicted prevalence, and TPR across a
    grid of thresholds for one or more models.

    Differences are the group selected by `group_mask` minus its complement
    (e.g., women minus men).

    Parameters
    ----------
    y_true : numpy.ndarray
        Binary outcome labels.
    probs : dict of str -> numpy.ndarray
        Predicted probabilities keyed by model name.
    group_mask : numpy.ndarray of bool
        True for the comparison group, False for the reference group.
    grid : array-like
        Thresholds at which to evaluate.

    Returns
    -------
    pandas.DataFrame
        One row per model and threshold, with columns "model", "threshold",
        "FPR", "Predicted prevalence", and "TPR".
    """
    rows = []
    for name, p in probs.items():
        for thr in grid:
            g = group_rates(y_true, p, thr, group_mask)
            r = group_rates(y_true, p, thr, ~group_mask)
            rows.append(
                {
                    "model": name,
                    "threshold": thr,
                    "FPR": g[0] - r[0],
                    "Predicted prevalence": g[1] - r[1],
                    "TPR": g[2] - r[2],
                }
            )
    return pd.DataFrame(rows)


def plot_threshold_disparities(
    sweep,
    selected=None,
    colors=None,
    metrics=("FPR", "Predicted prevalence", "TPR"),
    ylabel="Difference (women minus men)",
    figsize=(15, 4),
    title_fontsize=None,
    label_fontsize=None,
    tick_fontsize=None,
    legend_fontsize=None,
    selected_linestyle=":",
    selected_linewidth=1.2,
    parity_linestyle="--",
    parity_linewidth=1.0,
    parity_color="#888888",
    filename=None,
    image_dir="../images",
):
    """
    Plots group differences against threshold, one panel per metric and one
    line per model, and optionally saves the figure in four formats.

    Parameters
    ----------
    sweep : pandas.DataFrame
        Output of `threshold_disparity_sweep`.
    selected : dict of str -> float, optional
        Selected threshold per model, drawn as a vertical line in that
        model's color.
    colors : dict of str -> str, optional
        Line color per model. Defaults to matplotlib's color cycle.
    metrics : sequence of str
        Columns of `sweep` to plot, one panel each.
    ylabel : str
        Label for the y-axis of the first panel.
    figsize : tuple
        Figure size.
    title_fontsize : float, optional
        Font size for panel titles. Defaults to matplotlib's setting.
    label_fontsize : float, optional
        Font size for axis labels. Defaults to matplotlib's setting.
    tick_fontsize : float, optional
        Font size for tick labels. Defaults to matplotlib's setting.
    legend_fontsize : float, optional
        Font size for legend entries. Defaults to matplotlib's setting.
    selected_linestyle : str
        Line style for the selected-threshold lines.
    selected_linewidth : float
        Line width for the selected-threshold lines.
    parity_linestyle : str
        Line style for the horizontal line at zero difference.
    parity_linewidth : float
        Line width for the horizontal line at zero difference.
    parity_color : str
        Color for the horizontal line at zero difference.
    filename : str, optional
        Base filename without extension. If given, the figure is saved as
        PNG, SVG, TIFF, and PDF under `image_dir/{ext}_images/`.
    image_dir : str
        Root directory for saved images.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    models = list(dict.fromkeys(sweep["model"]))  # preserve input order
    colors = colors or {m: f"C{i}" for i, m in enumerate(models)}
    selected = selected or {}

    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, sharex=True)
    axes = np.atleast_1d(axes)

    for ax, letter, metric in zip(axes, "abcdefgh", metrics):
        for name in models:
            d = sweep[sweep["model"] == name]
            ax.plot(d["threshold"], d[metric], color=colors[name], label=name)
            if name in selected:
                ax.axvline(
                    selected[name],
                    color=colors[name],
                    linestyle=selected_linestyle,
                    linewidth=selected_linewidth,
                )
        ax.axhline(
            0,
            color=parity_color,
            linestyle=parity_linestyle,
            linewidth=parity_linewidth,
        )
        ax.set_title(
            f"({letter}) {metric} difference",
            loc="left",
            fontweight="bold",
            fontsize=title_fontsize,
        )
        ax.set_xlabel("Threshold", fontsize=label_fontsize)
        ax.tick_params(axis="both", labelsize=tick_fontsize)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel(ylabel, fontsize=label_fontsize)
    axes[0].legend(loc="lower right", frameon=False, fontsize=legend_fontsize)
    fig.tight_layout()

    if filename:
        # Save in all four formats, creating each directory as needed
        out = {
            "png": dict(dpi=300),
            "svg": dict(),
            "tiff": dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}),
            "pdf": dict(),
        }
        for ext, kw in out.items():
            path = Path(image_dir) / f"{ext}_images" / f"{filename}.{ext}"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, bbox_inches="tight", **kw)

    return fig


def load_script_output(path, make_target, depends_on=(), auto_run=False, cwd=".."):
    """
    Loads a CSV produced by a modeling script, failing clearly if it is missing
    or older than the inputs it was built from.

    Parameters
    ----------
    path : str or Path
        CSV written by the script.
    make_target : str
        Makefile target that produces the file (e.g. "threshold_audit").
    depends_on : sequence of str or Path
        Input files; if any is newer than `path`, the output is treated as stale.
    auto_run : bool
        If True, run `make <make_target>` from `cwd` when the output is missing
        or stale, instead of raising.
    cwd : str or Path
        Project root, relative to the notebook, where `make` is run.

    Returns
    -------
    pandas.DataFrame
        The loaded results.
    """
    import subprocess

    path = Path(path)
    stale = [
        str(d)
        for d in map(Path, depends_on)
        if path.exists() and d.exists() and d.stat().st_mtime > path.stat().st_mtime
    ]

    if not path.exists() or stale:
        reason = "missing" if not path.exists() else f"older than {', '.join(stale)}"
        if not auto_run:
            raise FileNotFoundError(
                f"{path} is {reason}. Run `make {make_target}` from the project "
                f"root, or pass auto_run=True."
            )
        print(f"{path} is {reason}; running `make {make_target}`...")
        subprocess.run(["make", make_target], cwd=cwd, check=True)

    return pd.read_csv(path)


################################################################################
############################# FPR Ratio Decomposition ##########################
################################################################################


def decompose_fpr_ratio(y_true, y_pred, group, num_group, den_group, tol=1e-9):
    """
    Decompose the FPR ratio between two groups with the Chouldechova identity.

    Within each group a:
        FPR_a = [p_a / (1 - p_a)] * [(1 - PPV_a) / PPV_a] * TPR_a

    so the ratio FPR_num / FPR_den is the product of three factors:
    prevalence odds, (1 - PPV)/PPV, and TPR. Shares are reported on the
    log scale, where the factors become additive.

    Parameters
    ----------
    y_true, y_pred : array-like of 0/1
    group : array-like of group labels, same length as y_true
    num_group, den_group : labels for the numerator and denominator groups
    tol : tolerance for the identity check

    Returns
    -------
    dict with keys:
        "by_group": DataFrame of counts and rates per group
        "factors": dict of {"Prevalence odds", "PPV", "TPR"} ratios
        "ratio": observed FPR ratio
        "logs": dict of log factors
        "shares": dict of log-scale shares (sum to 1)
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    group = np.asarray(group)

    rows = {}
    for g in (num_group, den_group):
        m = group == g
        tp = int(((y_true == 1) & (y_pred == 1) & m).sum())
        fp = int(((y_true == 0) & (y_pred == 1) & m).sum())
        fn = int(((y_true == 1) & (y_pred == 0) & m).sum())
        tn = int(((y_true == 0) & (y_pred == 0) & m).sum())
        n = tp + fp + fn + tn
        p = (tp + fn) / n
        ppv = tp / (tp + fp)
        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)

        # Identity check: the right-hand side must reproduce the observed FPR
        rhs = (p / (1 - p)) * ((1 - ppv) / ppv) * tpr
        if abs(rhs - fpr) > tol:
            raise ValueError(
                f"Identity failed for {g}: observed FPR {fpr:.6f}, "
                f"identity {rhs:.6f}"
            )

        rows[g] = {
            "n": n,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Prevalence": p,
            "PPV": ppv,
            "TPR": tpr,
            "FNR": 1 - tpr,
            "FPR": fpr,
        }

    by_group = pd.DataFrame(rows).T
    a, b = rows[num_group], rows[den_group]

    def odds(x):
        return x / (1 - x)

    factors = {
        "Prevalence odds": odds(a["Prevalence"]) / odds(b["Prevalence"]),
        "PPV": ((1 - a["PPV"]) / a["PPV"]) / ((1 - b["PPV"]) / b["PPV"]),
        "TPR": a["TPR"] / b["TPR"],
    }
    ratio = a["FPR"] / b["FPR"]

    product = np.prod(list(factors.values()))
    if abs(product - ratio) > tol:
        raise ValueError(f"Factors multiply to {product:.6f}, ratio is {ratio:.6f}")

    logs = {k: np.log(v) for k, v in factors.items()}
    total = sum(logs.values())
    shares = {k: v / total for k, v in logs.items()}

    return {
        "by_group": by_group,
        "factors": factors,
        "ratio": ratio,
        "logs": logs,
        "shares": shares,
    }


def _wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for k events out of n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # Clamp so the interval always contains p and stays in [0, 1];
    # guards against floating-point error at k = 0 or k = n
    lo = max(0.0, min(centre - half, p))
    hi = min(1.0, max(centre + half, p))
    return lo, hi


def plot_calibration_by_group(
    y_true,
    probs,
    group_mask,
    group_labels=("Women", "Men"),
    group_colors=("#1f77b4", "#ff7f0e"),
    n_bins=5,
    figsize=(12, 5),
    lim=None,
    offset=0.002,
    connect=True,
    title_fontsize=None,
    label_fontsize=None,
    tick_fontsize=None,
    legend_fontsize=None,
    legend_loc="upper left",
    filename=None,
    image_dir="../images",
):
    """
    Plots calibration by group using quantile bins, one panel per model, with
    95% Wilson intervals on the observed event rate in each bin.

    Parameters
    ----------
    y_true : numpy.ndarray
        Binary outcome labels.
    probs : dict of str -> numpy.ndarray
        Predicted probabilities keyed by model name; one panel per model.
    group_mask : numpy.ndarray of bool
        True for the first group in `group_labels`, False for the second.
    group_labels : tuple of str
        Display names for the masked and unmasked groups.
    group_colors : tuple of str
        Colors for the two groups.
    n_bins : int
        Number of quantile bins per group. Bins hold roughly equal numbers of
        patients, so sparse high-risk regions are not left empty.
    figsize : tuple
        Figure size.
    lim : float, optional
        Upper limit for the y-axis. Defaults to just above the largest
        predicted or observed value.
    offset : float
        Horizontal display offset applied to the second group's points so
        overlapping intervals stay legible. Set to 0 to disable.
    connect : bool
        If True, join each group's bin points with lines; if False, plot
        markers only.
    title_fontsize, label_fontsize, tick_fontsize, legend_fontsize : float, optional
        Font sizes. Default to matplotlib's settings.
    legend_loc : str or sequence of str/None
        Legend position, passed to matplotlib. A single value applies to every
        panel; a sequence gives one position per panel, with None hiding that
        panel's legend.
    filename : str, optional
        Base filename without extension. If given, the figure is saved as
        PNG, SVG, TIFF, and PDF under `image_dir/{ext}_images/`.
    image_dir : str
        Root directory for saved images.

    Returns
    -------
    tuple of (matplotlib.figure.Figure, pandas.DataFrame)
        The figure, and one row per model, group, and bin with the mean
        predicted risk, observed rate, Wilson interval, n, and events.
    """
    y_true = np.asarray(y_true).astype(int)
    masks = {group_labels[0]: group_mask, group_labels[1]: ~group_mask}
    colors = dict(zip(group_labels, group_colors))

    rows = []
    for model, p in probs.items():
        for g, m in masks.items():
            yt, pg = y_true[m], p[m]
            # Quantile bin edges within this group; duplicates collapse
            edges = np.unique(np.quantile(pg, np.linspace(0, 1, n_bins + 1)))
            idx = np.digitize(pg, edges[1:-1], right=True)
            for b in np.unique(idx):
                sel = idx == b
                n, k = int(sel.sum()), int(yt[sel].sum())
                lo, hi = _wilson_ci(k, n)
                rows.append(
                    {
                        "model": model,
                        "group": g,
                        "bin": int(b) + 1,
                        "mean_pred": pg[sel].mean(),
                        "observed": k / n,
                        "lo": lo,
                        "hi": hi,
                        "n": n,
                        "events": k,
                    }
                )
    bins = pd.DataFrame(rows)

    upper = lim or min(1.0, 1.05 * max(bins["mean_pred"].max(), bins["hi"].max()))

    fig, axes = plt.subplots(1, len(probs), figsize=figsize, sharey=True)
    axes = np.atleast_1d(axes)

    # One legend position per panel; None hides that panel's legend
    locs = (
        list(legend_loc)
        if isinstance(legend_loc, (list, tuple))
        else [legend_loc] * len(probs)
    )

    for ax, letter, model, loc in zip(axes, "abcdefgh", probs, locs):
        ax.plot([0, upper], [0, upper], color="#888888", linestyle="--", linewidth=1)
        for g in group_labels:
            d = bins[(bins["model"] == model) & (bins["group"] == g)]
            ax.errorbar(
                d["mean_pred"] + (offset if g == group_labels[1] else 0),
                d["observed"],
                yerr=[d["observed"] - d["lo"], d["hi"] - d["observed"]],
                fmt="o-" if connect else "o",
                color=colors[g],
                capsize=3,
                label=f"{g} ({int(d['events'].sum())} events)",
            )
        ax.set_xlim(0, bins["mean_pred"].max() * 1.15)
        ax.set_ylim(0, upper)
        ax.set_title(
            f"({letter}) {model}",
            loc="left",
            fontweight="bold",
            fontsize=title_fontsize,
        )
        ax.set_xlabel("Mean predicted risk", fontsize=label_fontsize)
        ax.tick_params(axis="both", labelsize=tick_fontsize)
        ax.grid(alpha=0.3)
        if loc is not None:
            ax.legend(loc=loc, frameon=False, fontsize=legend_fontsize)

    axes[0].set_ylabel("Observed mortality", fontsize=label_fontsize)
    fig.tight_layout()

    if filename:
        # Save in all four formats, creating each directory as needed
        out = {
            "png": dict(dpi=300),
            "svg": dict(),
            "tiff": dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}),
            "pdf": dict(),
        }
        for ext, kw in out.items():
            path = Path(image_dir) / f"{ext}_images" / f"{filename}.{ext}"
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, bbox_inches="tight", **kw)

    return fig, bins
