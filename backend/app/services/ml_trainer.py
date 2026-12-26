"""
CiRA ME - ML Training Service
Handles Anomaly Detection (PyOD), Classification (Scikit-learn), and Regression
"""

import os
import uuid
import pickle
import numpy as np
from typing import Dict, Any, Optional
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc, precision_recall_curve, average_precision_score,
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.preprocessing import label_binarize

from .feature_extractor import FeatureExtractor, _feature_sessions

# Global storage for trained models
_model_sessions: Dict[str, Dict] = {}


class MLTrainer:
    """Service for training ML models."""

    # TODO (Phase D, cross-machine training pooling)
    # ----------------------------------------------
    # Phase C ships the training-scope selector UI + metadata capture but the
    # actual data POOLING across N machines is deferred. Today each trainer
    # entry point (train_anomaly, train_classification, train_regression)
    # consumes a single windowed_session pulled from `_data_sessions`.
    # For Group / Ad-hoc scope, the frontend passes `training_scope.machine_asset_ids`
    # to /save-benchmark and we persist bindings — but the training itself
    # still ran on whatever the user pointed at through the pipeline for
    # ONE machine. Multi-machine pooling means:
    #   1. Add a `machine_asset_ids: list[int]` param to the trainer entry
    #      points (or a preceding pipeline step),
    #   2. For each id, resolve its on-disk sensor CSVs (asset_nodes.topic_path),
    #   3. Concatenate along the row axis after enforcing sensor-set /
    #      unit / sample-rate compatibility (already checked by
    #      /validate-compatibility — reuse that logic here),
    #   4. Feed the concatenated frame into windowing, then continue.
    # Blocked on Phase D's MQTT ingest router landing the on-disk layout;
    # until then, pooling would have to rely on manually-uploaded per-machine
    # datasets and there's no clean way to bind those to asset ids.

    def __init__(self, models_path: str = './models'):
        self.models_path = models_path
        os.makedirs(models_path, exist_ok=True)

    def _get_pyod_model(self, algorithm: str, hyperparameters: Dict):
        """Get PyOD model instance."""
        try:
            if algorithm == 'iforest':
                from pyod.models.iforest import IForest
                return IForest(
                    n_estimators=hyperparameters.get('n_estimators', 100),
                    contamination=hyperparameters.get('contamination', 0.1),
                    max_features=hyperparameters.get('max_features', 1.0),
                    random_state=42
                )
            elif algorithm == 'lof':
                from pyod.models.lof import LOF
                return LOF(
                    n_neighbors=hyperparameters.get('n_neighbors', 20),
                    contamination=hyperparameters.get('contamination', 0.1)
                )
            elif algorithm == 'ocsvm':
                from pyod.models.ocsvm import OCSVM
                return OCSVM(
                    kernel=hyperparameters.get('kernel', 'rbf'),
                    nu=hyperparameters.get('nu', 0.1)
                )
            elif algorithm == 'hbos':
                from pyod.models.hbos import HBOS
                return HBOS(
                    n_bins=hyperparameters.get('n_bins', 10),
                    contamination=hyperparameters.get('contamination', 0.1)
                )
            elif algorithm == 'knn':
                from pyod.models.knn import KNN
                return KNN(
                    n_neighbors=hyperparameters.get('n_neighbors', 5),
                    contamination=hyperparameters.get('contamination', 0.1)
                )
            elif algorithm == 'copod':
                from pyod.models.copod import COPOD
                return COPOD(
                    contamination=hyperparameters.get('contamination', 0.1)
                )
            elif algorithm == 'ecod':
                from pyod.models.ecod import ECOD
                return ECOD(
                    contamination=hyperparameters.get('contamination', 0.1)
                )
            elif algorithm == 'suod':
                from pyod.models.suod import SUOD
                return SUOD(
                    contamination=hyperparameters.get('contamination', 0.1)
                )
            elif algorithm == 'autoencoder':
                # AutoEncoder requires PyTorch - check if it's available
                try:
                    import torch
                    # Quick sanity check to ensure PyTorch works
                    _ = torch.tensor([1.0])
                except (ImportError, OSError) as torch_err:
                    raise RuntimeError(
                        f"AutoEncoder requires PyTorch which is unavailable or has a DLL conflict. "
                        f"Try closing other GPU applications (like AI assistants or games) and restart. "
                        f"Alternatively, use non-neural algorithms like Isolation Forest or HBOS. "
                        f"Error: {torch_err}"
                    )
                from pyod.models.auto_encoder import AutoEncoder
                return AutoEncoder(
                    hidden_neurons=hyperparameters.get('hidden_neurons', [64, 32, 32, 64]),
                    contamination=hyperparameters.get('contamination', 0.1),
                    epochs=hyperparameters.get('epochs', 100)
                )
            elif algorithm == 'deep_svdd':
                # DeepSVDD requires PyTorch - check if it's available
                try:
                    import torch
                    _ = torch.tensor([1.0])
                except (ImportError, OSError) as torch_err:
                    raise RuntimeError(
                        f"Deep SVDD requires PyTorch which is unavailable or has a DLL conflict. "
                        f"Try closing other GPU applications and restart. "
                        f"Error: {torch_err}"
                    )
                from pyod.models.deep_svdd import DeepSVDD
                return DeepSVDD(
                    n_features=hyperparameters.get('n_features', 10),
                    contamination=hyperparameters.get('contamination', 0.1)
                )
            else:
                raise ValueError(f"Unknown PyOD algorithm: {algorithm}")
        except ImportError as e:
            raise ImportError(f"PyOD library required. Install with: pip install pyod. Error: {e}")
        except OSError as e:
            # Handle DLL loading errors (PyTorch CUDA conflicts)
            raise RuntimeError(
                f"Failed to load algorithm '{algorithm}' due to a system error. "
                f"This often happens when another application is using GPU resources. "
                f"Try closing GPU-intensive applications and restart. Error: {e}"
            )

    # Classifiers that take a `class_weight='balanced'` constructor argument.
    _CLASS_WEIGHT_PARAM_ALGOS = {'rf', 'svm', 'dt', 'lr', 'lgbm'}
    # Classifiers that don't accept class_weight but DO honour sample_weight at
    # fit() time — we pass compute_sample_weight('balanced', y) for these.
    _SAMPLE_WEIGHT_ALGOS = {'gb', 'nb', 'xgb', 'hgb'}
    # Everything else (mlp, knn) supports neither; the balanced strategy falls
    # back to random over-sampling for those (handled in train_classification).

    def _get_sklearn_model(self, algorithm: str, hyperparameters: Dict,
                           class_weight=None):
        """Get Scikit-learn / gradient-boosting classifier instance.

        class_weight: pass 'balanced' to enable inverse-frequency weighting on
        estimators that support the constructor argument
        (see _CLASS_WEIGHT_PARAM_ALGOS). Ignored by others.
        """
        cw = class_weight if algorithm in self._CLASS_WEIGHT_PARAM_ALGOS else None
        if algorithm == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(
                n_estimators=hyperparameters.get('n_estimators', 100),
                max_depth=hyperparameters.get('max_depth', None),
                min_samples_split=hyperparameters.get('min_samples_split', 2),
                class_weight=cw,
                random_state=42
            )
        elif algorithm == 'xgb':
            try:
                from xgboost import XGBClassifier
                return XGBClassifier(
                    n_estimators=hyperparameters.get('n_estimators', 100),
                    max_depth=hyperparameters.get('max_depth', 6) or 6,
                    learning_rate=hyperparameters.get('learning_rate', 0.1),
                    random_state=42,
                    verbosity=0,
                    eval_metric='logloss',
                )
            except ImportError:
                raise ImportError("XGBoost required. Install with: pip install xgboost")
        elif algorithm == 'lgbm':
            try:
                from lightgbm import LGBMClassifier
                return LGBMClassifier(
                    n_estimators=hyperparameters.get('n_estimators', 100),
                    max_depth=hyperparameters.get('max_depth', -1) or -1,
                    learning_rate=hyperparameters.get('learning_rate', 0.1),
                    class_weight=cw,
                    random_state=42,
                    verbose=-1,
                )
            except ImportError:
                raise ImportError("LightGBM required. Install with: pip install lightgbm")
        elif algorithm == 'hgb':
            from sklearn.ensemble import HistGradientBoostingClassifier
            return HistGradientBoostingClassifier(
                max_iter=hyperparameters.get('n_estimators', 100),
                max_depth=hyperparameters.get('max_depth', None),
                learning_rate=hyperparameters.get('learning_rate', 0.1),
                random_state=42,
            )
        elif algorithm == 'gb':
            from sklearn.ensemble import GradientBoostingClassifier
            return GradientBoostingClassifier(
                n_estimators=hyperparameters.get('n_estimators', 100),
                learning_rate=hyperparameters.get('learning_rate', 0.1),
                max_depth=hyperparameters.get('max_depth', 3) or 3,
                random_state=42
            )
        elif algorithm == 'svm':
            from sklearn.svm import SVC
            return SVC(
                kernel=hyperparameters.get('kernel', 'rbf'),
                C=hyperparameters.get('C', 1.0),
                gamma=hyperparameters.get('gamma', 'scale'),
                probability=True,
                class_weight=cw,
                random_state=42
            )
        elif algorithm in ('mlp', 'mlp_dl'):
            from sklearn.neural_network import MLPClassifier
            # 'mlp' = classic single hidden layer; 'mlp_dl' = a deeper default
            # network with Adam, L2 regularization and early stopping. Both are
            # fully configurable from the UI and export to ONNX via skl2onnx.
            default_layers = (128, 64, 32) if algorithm == 'mlp_dl' else (100,)
            hidden = self._parse_hidden_layers(
                hyperparameters.get('hidden_layers'), default_layers
            )
            early_stop = bool(hyperparameters.get('early_stopping',
                                                  algorithm == 'mlp_dl'))
            return MLPClassifier(
                hidden_layer_sizes=hidden,
                activation=hyperparameters.get('activation', 'relu'),
                solver=hyperparameters.get('solver', 'adam'),
                alpha=hyperparameters.get('alpha', 1e-4),
                learning_rate_init=hyperparameters.get('learning_rate_init', 1e-3),
                max_iter=hyperparameters.get('max_iter', 500 if algorithm == 'mlp' else 800),
                early_stopping=early_stop,
                n_iter_no_change=hyperparameters.get('n_iter_no_change', 10),
                random_state=42
            )
        elif algorithm == 'knn':
            from sklearn.neighbors import KNeighborsClassifier
            return KNeighborsClassifier(
                n_neighbors=hyperparameters.get('n_neighbors', 5),
                weights=hyperparameters.get('weights', 'uniform')
            )
        elif algorithm == 'dt':
            from sklearn.tree import DecisionTreeClassifier
            return DecisionTreeClassifier(
                max_depth=hyperparameters.get('max_depth', None),
                min_samples_split=hyperparameters.get('min_samples_split', 2),
                class_weight=cw,
                random_state=42
            )
        elif algorithm == 'nb':
            from sklearn.naive_bayes import GaussianNB
            return GaussianNB()
        elif algorithm == 'lr':
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(
                C=hyperparameters.get('C', 1.0),
                max_iter=hyperparameters.get('max_iter', 1000),
                class_weight=cw,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown Scikit-learn algorithm: {algorithm}")

    def _get_regression_model(self, algorithm: str, hyperparameters: Dict):
        """Get regression model instance."""
        if algorithm == 'knn_reg':
            from sklearn.neighbors import KNeighborsRegressor
            n_neighbors = hyperparameters.get('n_neighbors', 5)
            # Will be clamped to n_samples in train_regression if needed
            return KNeighborsRegressor(
                n_neighbors=n_neighbors,
                weights=hyperparameters.get('weights', 'uniform')
            )
        elif algorithm == 'dt_reg':
            from sklearn.tree import DecisionTreeRegressor
            return DecisionTreeRegressor(
                max_depth=hyperparameters.get('max_depth', None),
                min_samples_split=hyperparameters.get('min_samples_split', 2),
                random_state=42
            )
        elif algorithm == 'rf_reg':
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(
                n_estimators=hyperparameters.get('n_estimators', 100),
                max_depth=hyperparameters.get('max_depth', None),
                min_samples_split=hyperparameters.get('min_samples_split', 2),
                random_state=42
            )
        elif algorithm == 'xgb_reg':
            try:
                from xgboost import XGBRegressor
                return XGBRegressor(
                    n_estimators=hyperparameters.get('n_estimators', 100),
                    max_depth=hyperparameters.get('max_depth', 6),
                    learning_rate=hyperparameters.get('learning_rate', 0.1),
                    random_state=42,
                    verbosity=0
                )
            except ImportError:
                raise ImportError("XGBoost required. Install with: pip install xgboost")
        elif algorithm == 'lgbm_reg':
            try:
                from lightgbm import LGBMRegressor
                return LGBMRegressor(
                    n_estimators=hyperparameters.get('n_estimators', 100),
                    max_depth=hyperparameters.get('max_depth', -1),
                    learning_rate=hyperparameters.get('learning_rate', 0.1),
                    random_state=42,
                    verbose=-1
                )
            except ImportError:
                raise ImportError("LightGBM required. Install with: pip install lightgbm")
        elif algorithm == 'svr':
            from sklearn.svm import SVR
            return SVR(
                kernel=hyperparameters.get('kernel', 'rbf'),
                C=hyperparameters.get('C', 1.0),
                epsilon=hyperparameters.get('epsilon', 0.1)
            )
        else:
            raise ValueError(f"Unknown regression algorithm: {algorithm}")

    def train_anomaly(
        self,
        feature_session_id: str,
        algorithm: str,
        hyperparameters: Dict = None,
        project_id: Optional[int] = None,
        user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """Train an anomaly detection model using proper category-based splitting."""
        hyperparameters = hyperparameters or {}

        # Get feature data with categories
        X, y, categories = FeatureExtractor.get_features_for_training(feature_session_id)

        # Use category-based split if available
        split_method = 'category'
        if categories is not None:
            train_mask = np.isin(categories, ['training', 'train'])
            test_mask = np.isin(categories, ['testing', 'test'])

            if np.sum(train_mask) > 0:
                X_train = X[train_mask]
                X_test = X[test_mask] if np.sum(test_mask) > 0 else None
                y_train = y[train_mask] if y is not None else None
                y_test = y[test_mask] if y is not None and np.sum(test_mask) > 0 else None
            else:
                # No training category found, use all data
                X_train = X
                X_test = None
                y_train = y
                y_test = None
                split_method = 'all_data'
        else:
            X_train = X
            X_test = None
            y_train = y
            y_test = None
            split_method = 'all_data'

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        # Get model
        model = self._get_pyod_model(algorithm, hyperparameters)

        # Train on training data only
        model.fit(X_train_scaled)

        # Get predictions and scores on training data
        y_pred_train = model.labels_
        decision_scores_train = model.decision_scores_

        # Calculate metrics
        metrics = {
            'contamination': hyperparameters.get('contamination', 0.1),
            'anomalies_detected': int(np.sum(y_pred_train)),
            'total_samples': len(y_pred_train),
            'anomaly_ratio': float(np.sum(y_pred_train) / len(y_pred_train)),
            'decision_score_mean': float(np.mean(decision_scores_train)),
            'decision_score_std': float(np.std(decision_scores_train)),
            'threshold': float(model.threshold_),
            'split_method': split_method,
            'train_samples': len(X_train)
        }

        # Evaluate on test set if available
        if X_test is not None and len(X_test) > 0:
            X_test_scaled = scaler.transform(X_test)
            y_pred_test = model.predict(X_test_scaled)
            decision_scores_test = model.decision_function(X_test_scaled)
            metrics['test_samples'] = len(X_test)
            metrics['test_anomalies_detected'] = int(np.sum(y_pred_test))

            # If we have ground truth test labels
            if y_test is not None and len(y_test) > 0:
                # Convert labels to binary (0=normal, 1=anomaly)
                # Handle various label formats
                y_test_arr = np.array(y_test)
                if y_test_arr.dtype == np.object_ or y_test_arr.dtype.kind in ['U', 'S']:
                    # String labels - check for anomaly indicators
                    y_binary = np.array([
                        1 if str(l).lower() in ['anomaly', 'abnormal', 'fault', 'failure', 'attack', 'malicious', '1', 'true', 'yes', 'bad']
                        else 0
                        for l in y_test_arr
                    ])
                else:
                    # Numeric labels - assume non-zero is anomaly
                    y_binary = (y_test_arr != 0).astype(int)

                # Only calculate metrics if we have both classes
                if len(np.unique(y_binary)) == 2:
                    # Basic metrics
                    metrics.update({
                        'accuracy': float(accuracy_score(y_binary, y_pred_test)),
                        'precision': float(precision_score(y_binary, y_pred_test, zero_division=0)),
                        'recall': float(recall_score(y_binary, y_pred_test, zero_division=0)),
                        'f1': float(f1_score(y_binary, y_pred_test, zero_division=0))
                    })

                    # Confusion matrix with labels
                    cm = confusion_matrix(y_binary, y_pred_test)
                    metrics['confusion_matrix'] = cm.tolist()
                    metrics['confusion_matrix_labels'] = ['Normal', 'Anomaly']
                    metrics['classes'] = ['Normal', 'Anomaly']

                    # TP/TN/FP/FN breakdown
                    tn, fp, fn, tp = cm.ravel()
                    metrics['tp'] = int(tp)
                    metrics['tn'] = int(tn)
                    metrics['fp'] = int(fp)
                    metrics['fn'] = int(fn)
                    # Also use long names for frontend compatibility
                    metrics['true_positives'] = int(tp)
                    metrics['true_negatives'] = int(tn)
                    metrics['false_positives'] = int(fp)
                    metrics['false_negatives'] = int(fn)

                    # Per-class metrics
                    metrics['per_class_metrics'] = [
                        {
                            'class': 'Normal',
                            'precision': float(tn / (tn + fn)) if (tn + fn) > 0 else 0,
                            'recall': float(tn / (tn + fp)) if (tn + fp) > 0 else 0,
                            'support': int(tn + fp)
                        },
                        {
                            'class': 'Anomaly',
                            'precision': float(precision_score(y_binary, y_pred_test, zero_division=0)),
                            'recall': float(recall_score(y_binary, y_pred_test, zero_division=0)),
                            'support': int(tp + fn)
                        }
                    ]

                    # ROC curve
                    try:
                        fpr, tpr, _ = roc_curve(y_binary, decision_scores_test)
                        metrics['auc_roc'] = float(roc_auc_score(y_binary, decision_scores_test))
                        metrics['roc_auc'] = metrics['auc_roc']  # Alias for frontend
                        # Downsample curve points (max 100 points)
                        if len(fpr) > 100:
                            indices = np.linspace(0, len(fpr) - 1, 100, dtype=int)
                            fpr = fpr[indices]
                            tpr = tpr[indices]
                        metrics['roc_curve'] = {
                            'fpr': fpr.tolist(),
                            'tpr': tpr.tolist()
                        }
                    except ValueError:
                        pass

                    # PR curve
                    try:
                        precision_curve, recall_curve, _ = precision_recall_curve(y_binary, decision_scores_test)
                        metrics['auc_pr'] = float(average_precision_score(y_binary, decision_scores_test))
                        # Downsample curve points
                        if len(precision_curve) > 100:
                            indices = np.linspace(0, len(precision_curve) - 1, 100, dtype=int)
                            precision_curve = precision_curve[indices]
                            recall_curve = recall_curve[indices]
                        metrics['pr_curve'] = {
                            'precision': precision_curve.tolist(),
                            'recall': recall_curve.tolist()
                        }
                    except ValueError:
                        pass
                else:
                    # Test labels don't have both classes
                    unique_labels = np.unique(y_binary)
                    metrics['metrics_info'] = f'Cannot calculate accuracy metrics - test data has only {len(unique_labels)} class(es). Need both normal and anomaly samples.'

        elif y_train is not None and len(y_train) > 0:
            # Fallback: evaluate on training data if no test set
            # Convert labels to binary (0=normal, 1=anomaly)
            y_train_arr = np.array(y_train)
            if y_train_arr.dtype == np.object_ or y_train_arr.dtype.kind in ['U', 'S']:
                # String labels - check for anomaly indicators
                y_binary = np.array([
                    1 if str(l).lower() in ['anomaly', 'abnormal', 'fault', 'failure', 'attack', 'malicious', '1', 'true', 'yes', 'bad']
                    else 0
                    for l in y_train_arr
                ])
            else:
                # Numeric labels - assume non-zero is anomaly
                y_binary = (y_train_arr != 0).astype(int)

            # Only calculate if we have both classes
            if len(np.unique(y_binary)) == 2:
                # Basic metrics
                metrics.update({
                    'accuracy': float(accuracy_score(y_binary, y_pred_train)),
                    'precision': float(precision_score(y_binary, y_pred_train, zero_division=0)),
                    'recall': float(recall_score(y_binary, y_pred_train, zero_division=0)),
                    'f1': float(f1_score(y_binary, y_pred_train, zero_division=0))
                })

                # Confusion matrix with labels
                cm = confusion_matrix(y_binary, y_pred_train)
                metrics['confusion_matrix'] = cm.tolist()
                metrics['confusion_matrix_labels'] = ['Normal', 'Anomaly']
                metrics['classes'] = ['Normal', 'Anomaly']

                # TP/TN/FP/FN breakdown
                tn, fp, fn, tp = cm.ravel()
                metrics['tp'] = int(tp)
                metrics['tn'] = int(tn)
                metrics['fp'] = int(fp)
                metrics['fn'] = int(fn)
                # Also use long names for frontend compatibility
                metrics['true_positives'] = int(tp)
                metrics['true_negatives'] = int(tn)
                metrics['false_positives'] = int(fp)
                metrics['false_negatives'] = int(fn)

                # Per-class metrics
                metrics['per_class_metrics'] = [
                    {
                        'class': 'Normal',
                        'precision': float(tn / (tn + fn)) if (tn + fn) > 0 else 0,
                        'recall': float(tn / (tn + fp)) if (tn + fp) > 0 else 0,
                        'support': int(tn + fp)
                    },
                    {
                        'class': 'Anomaly',
                        'precision': float(precision_score(y_binary, y_pred_train, zero_division=0)),
                        'recall': float(recall_score(y_binary, y_pred_train, zero_division=0)),
                        'support': int(tp + fn)
                    }
                ]

                # ROC curve
                try:
                    fpr, tpr, _ = roc_curve(y_binary, decision_scores_train)
                    metrics['auc_roc'] = float(roc_auc_score(y_binary, decision_scores_train))
                    metrics['roc_auc'] = metrics['auc_roc']  # Alias for frontend
                    # Downsample curve points
                    if len(fpr) > 100:
                        indices = np.linspace(0, len(fpr) - 1, 100, dtype=int)
                        fpr = fpr[indices]
                        tpr = tpr[indices]
                    metrics['roc_curve'] = {
                        'fpr': fpr.tolist(),
                        'tpr': tpr.tolist()
                    }
                except ValueError:
                    pass

                # PR curve
                try:
                    precision_curve, recall_curve, _ = precision_recall_curve(y_binary, decision_scores_train)
                    metrics['auc_pr'] = float(average_precision_score(y_binary, decision_scores_train))
                    # Downsample curve points
                    if len(precision_curve) > 100:
                        indices = np.linspace(0, len(precision_curve) - 1, 100, dtype=int)
                        precision_curve = precision_curve[indices]
                        recall_curve = recall_curve[indices]
                    metrics['pr_curve'] = {
                        'precision': precision_curve.tolist(),
                        'recall': recall_curve.tolist()
                    }
                except ValueError:
                    pass
            else:
                # Labels don't have both classes - can't calculate supervised metrics
                unique_labels = np.unique(y_binary)
                metrics['metrics_info'] = f'Cannot calculate accuracy metrics - training data has only {len(unique_labels)} class(es). Anomaly detection requires labeled test data with both normal and anomaly samples.'

        # If no labels available at all
        if y_train is None or len(y_train) == 0:
            if X_test is None:
                metrics['metrics_info'] = 'No labeled data available. Model trained using unsupervised anomaly detection. To see accuracy metrics, provide labeled test data.'

        # Generate session ID and save model
        training_session_id = str(uuid.uuid4())
        model_path = os.path.join(self.models_path, f"{training_session_id}.pkl")

        # Retrieve feature names for pipeline replay
        _feat_session = _feature_sessions.get(feature_session_id, {})
        _feat_names = _feat_session.get('feature_names', [])

        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': model,
                'scaler': scaler,
                'algorithm': algorithm,
                'mode': 'anomaly',
                'hyperparameters': hyperparameters,
                'feature_session_id': feature_session_id,
                'feature_names': _feat_names,
            }, f)

        # Store in session
        _model_sessions[training_session_id] = {
            'model': model,
            'scaler': scaler,
            'algorithm': algorithm,
            'mode': 'anomaly',
            'metrics': metrics,
            'model_path': model_path,
            'hyperparameters': hyperparameters,
            'created_at': datetime.utcnow().isoformat()
        }

        return {
            'training_session_id': training_session_id,
            'algorithm': algorithm,
            'mode': 'anomaly',
            'metrics': metrics,
            'model_path': model_path
        }

    @staticmethod
    def _parse_hidden_layers(value, default):
        """Coerce a hidden-layers spec into a tuple of positive ints.

        Accepts a list/tuple ([128,64]), a comma/x-separated string
        ("128,64,32" or "128x64"), or None (→ default). Invalid/empty → default.
        """
        if value is None or value == '':
            return tuple(default)
        try:
            if isinstance(value, (list, tuple)):
                parts = list(value)
            else:
                parts = str(value).replace('x', ',').replace(' ', '').split(',')
            layers = tuple(int(p) for p in parts if str(p).strip() != '' and int(p) > 0)
            return layers or tuple(default)
        except (ValueError, TypeError):
            return tuple(default)

    @staticmethod
    def _class_distribution(y) -> Dict[str, int]:
        """Return {class_label: count} for a label array."""
        vals, counts = np.unique(y, return_counts=True)
        return {str(v): int(c) for v, c in zip(vals, counts)}

    @staticmethod
    def _imbalance_ratio(dist: Dict[str, int]) -> float:
        """Majority/minority count ratio (1.0 == perfectly balanced)."""
        counts = [c for c in dist.values() if c > 0]
        if not counts:
            return 1.0
        return float(max(counts) / max(1, min(counts)))

    def _apply_imbalance_strategy(self, strategy, algorithm,
                                  X_train, y_train):
        """Apply a class-imbalance strategy to the TRAINING split only.

        Returns (X_res, y_res, fit_kwargs, class_weight_arg, info). The test
        split is never touched, so reported metrics stay honest.

        - 'class_weight' : no resampling. Either a constructor class_weight
          (for estimators that support it), or sample_weight at fit time, or —
          for estimators that support neither (mlp/knn) — an automatic fallback
          to random over-sampling (recorded in info['note']).
        - 'smote' / 'oversample' / 'undersample' : resample via imbalanced-learn.
        """
        before = self._class_distribution(y_train)
        info = {
            'strategy': strategy,
            'before': before,
            'imbalance_ratio_before': round(self._imbalance_ratio(before), 3),
            'after': before,
            'imbalance_ratio_after': round(self._imbalance_ratio(before), 3),
            'note': None,
        }
        fit_kwargs: Dict[str, Any] = {}
        class_weight_arg = None

        if not strategy or strategy == 'none':
            return X_train, y_train, fit_kwargs, class_weight_arg, info

        n_classes = len(before)
        if n_classes < 2:
            info['note'] = 'Only one class present — imbalance handling skipped.'
            return X_train, y_train, fit_kwargs, class_weight_arg, info

        if strategy == 'class_weight':
            if algorithm in self._CLASS_WEIGHT_PARAM_ALGOS:
                class_weight_arg = 'balanced'
                info['note'] = "Applied class_weight='balanced' (no resampling)."
                return X_train, y_train, fit_kwargs, class_weight_arg, info
            if algorithm in self._SAMPLE_WEIGHT_ALGOS:
                from sklearn.utils.class_weight import compute_sample_weight
                fit_kwargs['sample_weight'] = compute_sample_weight('balanced', y_train)
                info['note'] = 'Applied balanced sample weights at fit time (no resampling).'
                return X_train, y_train, fit_kwargs, class_weight_arg, info
            # mlp / knn: neither supported → fall back to random over-sampling.
            info['note'] = (f"'{algorithm}' supports neither class weighting nor "
                            "sample weights; fell back to random over-sampling.")
            strategy = 'oversample'

        # Resampling strategies (need imbalanced-learn).
        try:
            if strategy == 'smote':
                from imblearn.over_sampling import SMOTE
                # SMOTE needs k_neighbors < smallest class count.
                min_count = min(before.values())
                k = max(1, min(5, min_count - 1))
                sampler = SMOTE(random_state=42, k_neighbors=k)
            elif strategy == 'oversample':
                from imblearn.over_sampling import RandomOverSampler
                sampler = RandomOverSampler(random_state=42)
            elif strategy == 'undersample':
                from imblearn.under_sampling import RandomUnderSampler
                sampler = RandomUnderSampler(random_state=42)
            else:
                info['note'] = f"Unknown imbalance strategy '{strategy}' — ignored."
                return X_train, y_train, fit_kwargs, class_weight_arg, info
        except ImportError:
            raise ImportError(
                "imbalanced-learn is required for SMOTE/over/under-sampling. "
                "Install it with: pip install imbalanced-learn"
            )

        try:
            X_res, y_res = sampler.fit_resample(X_train, y_train)
        except Exception as e:
            # Degenerate cases (e.g. SMOTE with a tiny minority class) shouldn't
            # abort training — report and train on the original split.
            info['note'] = (info.get('note') or '') + \
                f" Resampling failed ({e}); trained on original split."
            return X_train, y_train, fit_kwargs, class_weight_arg, info

        after = self._class_distribution(y_res)
        info['after'] = after
        info['imbalance_ratio_after'] = round(self._imbalance_ratio(after), 3)
        if not info['note']:
            info['note'] = (f"Resampled training split with {strategy}: "
                            f"{sum(before.values())} → {sum(after.values())} samples.")
        return X_res, y_res, fit_kwargs, class_weight_arg, info

    def train_classification(
        self,
        feature_session_id: str,
        algorithm: str,
        hyperparameters: Dict = None,
        test_size: float = 0.2,
        project_id: Optional[int] = None,
        user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """Train a classification model using proper category-based splitting.

        If the dataset has a 'category' column (training/testing), uses that
        for the train/test split instead of random splitting. This prevents
        data leakage from overlapping windows.
        """
        hyperparameters = hyperparameters or {}

        # Get feature data with categories
        X, y, categories = FeatureExtractor.get_features_for_training(feature_session_id)

        if y is None:
            raise ValueError("Labels required for classification training")

        # Use category-based split if available
        split_method = 'category'
        if categories is not None:
            train_mask = np.isin(categories, ['training', 'train'])
            test_mask = np.isin(categories, ['testing', 'test'])

            if np.sum(train_mask) > 0 and np.sum(test_mask) > 0:
                X_train, X_test = X[train_mask], X[test_mask]
                y_train, y_test = y[train_mask], y[test_mask]
            else:
                # Fallback to random split if categories don't have both train/test
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )
                split_method = 'random'
        else:
            # No categories - use random split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            split_method = 'random'

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Class-imbalance handling (training split ONLY — test split untouched
        # so metrics stay honest). strategy ∈ none|class_weight|smote|
        # oversample|undersample. See _apply_imbalance_strategy.
        imbalance_strategy = hyperparameters.get('imbalance_strategy', 'none')
        X_train_fit, y_train_fit, fit_kwargs, class_weight_arg, imbalance_info = \
            self._apply_imbalance_strategy(
                imbalance_strategy, algorithm, X_train_scaled, y_train
            )

        # Get model
        model = self._get_sklearn_model(
            algorithm, hyperparameters, class_weight=class_weight_arg
        )

        # XGBoost's sklearn API requires contiguous integer targets (0..n-1) and
        # predicts those same integers. To keep xgb indistinguishable from the
        # other classifiers downstream, we LabelEncode here and persist a
        # label_inverse_map; every consumer (ME-LAB / App Builder decode block,
        # in-process predict(), the edge inference script) maps integers back to
        # the original labels via that map. Other classifiers keep native string
        # labels and store no map.
        label_encoder = None
        label_inverse_map = None
        label_encoder_classes = None
        if algorithm == 'xgb':
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            y_train_fit = label_encoder.fit_transform(y_train_fit)
            label_encoder_classes = [str(c) for c in label_encoder.classes_]
            label_inverse_map = {i: str(c) for i, c in enumerate(label_encoder.classes_)}

        # Train (sample_weight passed only when the strategy produced it)
        try:
            model.fit(X_train_fit, y_train_fit, **fit_kwargs)
        except TypeError:
            # Estimator doesn't accept the fit kwargs (e.g. sample_weight) —
            # retrain without them rather than fail.
            model.fit(X_train_fit, y_train_fit)
            if fit_kwargs:
                imbalance_info['note'] = (imbalance_info.get('note') or '') + \
                    ' (estimator ignored sample_weight)'

        # Predict (decode integer predictions back to original labels for xgb so
        # all metrics below operate on the same label space as y_test).
        y_pred = model.predict(X_test_scaled)
        if label_encoder is not None:
            y_pred = label_encoder.inverse_transform(np.asarray(y_pred).astype(int))

        # Calculate metrics
        classes = np.unique(y)
        is_binary = len(classes) == 2

        # Basic metrics
        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'balanced_accuracy': float(balanced_accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
            'f1': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
            'f1_macro': float(f1_score(y_test, y_pred, average='macro', zero_division=0)),
            'precision_macro': float(precision_score(y_test, y_pred, average='macro', zero_division=0)),
            'recall_macro': float(recall_score(y_test, y_pred, average='macro', zero_division=0)),
            'train_samples': len(X_train_fit),
            'test_samples': len(X_test),
            'split_method': split_method,
            'imbalance': imbalance_info,
        }

        # Convert classes to list safely
        class_list = classes.tolist() if hasattr(classes, 'tolist') else list(classes)
        class_labels = [str(c) for c in class_list]
        metrics['classes'] = class_list

        # Confusion matrix with labels (use all classes so shape is consistent)
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        metrics['confusion_matrix'] = cm.tolist()
        metrics['confusion_matrix_labels'] = class_labels

        # TP/TN/FP/FN breakdown (for binary classification or per-class)
        if is_binary:
            # Binary case - direct TP/TN/FP/FN
            tn, fp, fn, tp = cm.ravel()
            metrics['tp'] = int(tp)
            metrics['tn'] = int(tn)
            metrics['fp'] = int(fp)
            metrics['fn'] = int(fn)
            # Also use long names for frontend compatibility
            metrics['true_positives'] = int(tp)
            metrics['true_negatives'] = int(tn)
            metrics['false_positives'] = int(fp)
            metrics['false_negatives'] = int(fn)
        else:
            # Multiclass - compute per class
            per_class_metrics = []
            for i, cls in enumerate(class_labels):
                # One-vs-rest approach
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                tn = cm.sum() - tp - fn - fp
                per_class_metrics.append({
                    'class': cls,
                    'tp': int(tp),
                    'tn': int(tn),
                    'fp': int(fp),
                    'fn': int(fn)
                })
            metrics['per_class_breakdown'] = per_class_metrics
            # Also provide totals
            metrics['tp'] = int(np.trace(cm))
            metrics['fn'] = int(cm.sum() - np.trace(cm))

        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        metrics['classification_report'] = report

        # Per-class metrics for display
        per_class = []
        for cls in class_list:
            cls_str = str(cls)
            if cls_str in report:
                per_class.append({
                    'class': cls_str,
                    'precision': float(report[cls_str].get('precision', 0)),
                    'recall': float(report[cls_str].get('recall', 0)),
                    'f1': float(report[cls_str].get('f1-score', 0)),
                    'support': int(report[cls_str].get('support', 0))
                })
        metrics['per_class_metrics'] = per_class

        # ROC and PR curves
        if hasattr(model, 'predict_proba'):
            try:
                y_proba = model.predict_proba(X_test_scaled)

                if is_binary:
                    # Binary classification ROC curve
                    y_proba_pos = y_proba[:, 1]
                    # Convert labels to binary
                    y_test_binary = (y_test == classes[1]).astype(int)

                    # ROC curve
                    fpr, tpr, thresholds = roc_curve(y_test_binary, y_proba_pos)
                    metrics['auc_roc'] = float(roc_auc_score(y_test_binary, y_proba_pos))
                    metrics['roc_auc'] = metrics['auc_roc']  # Alias for frontend
                    # Downsample curve points for UI (max 100 points)
                    if len(fpr) > 100:
                        indices = np.linspace(0, len(fpr) - 1, 100, dtype=int)
                        fpr = fpr[indices]
                        tpr = tpr[indices]
                    metrics['roc_curve'] = {
                        'fpr': fpr.tolist(),
                        'tpr': tpr.tolist()
                    }

                    # PR curve
                    precision_curve, recall_curve, _ = precision_recall_curve(y_test_binary, y_proba_pos)
                    metrics['auc_pr'] = float(average_precision_score(y_test_binary, y_proba_pos))
                    # Downsample curve points
                    if len(precision_curve) > 100:
                        indices = np.linspace(0, len(precision_curve) - 1, 100, dtype=int)
                        precision_curve = precision_curve[indices]
                        recall_curve = recall_curve[indices]
                    metrics['pr_curve'] = {
                        'precision': precision_curve.tolist(),
                        'recall': recall_curve.tolist()
                    }
                else:
                    # Multiclass - compute macro-averaged ROC
                    # CRITICAL: Use model.classes_ for binarization to match y_proba column order
                    # model.predict_proba returns probabilities in order of model.classes_, NOT np.unique(y)
                    # For xgb the model reports integer classes (0..n-1); its proba
                    # columns align with label_encoder.classes_, so substitute the
                    # decoded string labels to match the (string) y_test.
                    if label_encoder is not None:
                        model_classes = [str(c) for c in label_encoder.classes_]
                    else:
                        model_classes = model.classes_.tolist() if hasattr(model.classes_, 'tolist') else list(model.classes_)

                    # Debug: Check for class ordering mismatch
                    print(f"[ML DEBUG] class_list (from np.unique): {class_list}")
                    print(f"[ML DEBUG] model.classes_: {model_classes}")
                    print(f"[ML DEBUG] y_proba shape: {y_proba.shape}")
                    print(f"[ML DEBUG] y_proba row sums (should be ~1): {y_proba.sum(axis=1)[:5]}")

                    # Binarize using MODEL's class order (not sorted unique)
                    y_test_bin = label_binarize(y_test, classes=model_classes)
                    if y_test_bin.shape[1] == 1:
                        # This can happen with 2 classes
                        y_test_bin = np.hstack([1 - y_test_bin, y_test_bin])

                    print(f"[ML DEBUG] y_test_bin shape: {y_test_bin.shape}")
                    print(f"[ML DEBUG] y_test unique values: {np.unique(y_test)}")

                    # Compute ROC curve per class and average
                    all_fpr = np.linspace(0, 1, 100)
                    mean_tpr = np.zeros_like(all_fpr)
                    valid_classes = 0

                    for i in range(len(model_classes)):
                        if i < y_proba.shape[1] and i < y_test_bin.shape[1]:
                            # Skip classes with no positive samples in test set
                            n_positive = int(y_test_bin[:, i].sum())
                            if n_positive == 0:
                                print(f"[ML DEBUG] Class {i} ({model_classes[i]}): skipped (0 samples in test set)")
                                continue
                            fpr_i, tpr_i, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
                            class_auc = auc(fpr_i, tpr_i)
                            if np.isnan(class_auc):
                                print(f"[ML DEBUG] Class {i} ({model_classes[i]}): skipped (NaN AUC)")
                                continue
                            print(f"[ML DEBUG] Class {i} ({model_classes[i]}): AUC={class_auc:.4f}, samples={n_positive}")
                            mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
                            valid_classes += 1

                    if valid_classes > 0:
                        mean_tpr /= valid_classes
                    else:
                        # No valid classes — use diagonal (random classifier)
                        mean_tpr = all_fpr.copy()

                    # Replace any remaining NaN with 0
                    mean_tpr = np.nan_to_num(mean_tpr, nan=0.0)

                    print(f"[ML DEBUG] mean_tpr range: [{mean_tpr.min():.4f}, {mean_tpr.max():.4f}]")

                    metrics['roc_curve'] = {
                        'fpr': all_fpr.tolist(),
                        'tpr': mean_tpr.tolist()
                    }

                    try:
                        # IMPORTANT: Pass labels parameter so sklearn knows y_proba column order
                        metrics['auc_roc'] = float(roc_auc_score(
                            y_test, y_proba,
                            multi_class='ovr',
                            average='weighted',
                            labels=model_classes  # Tell sklearn the column order matches model.classes_
                        ))
                        metrics['roc_auc'] = metrics['auc_roc']  # Alias for frontend
                        print(f"[ML DEBUG] Final ROC-AUC (sklearn ovr weighted): {metrics['auc_roc']:.4f}")
                    except ValueError as e:
                        print(f"[ML DEBUG] sklearn roc_auc_score failed: {e}")
                        # Fallback: compute from the averaged curve
                        metrics['roc_auc'] = float(auc(all_fpr, mean_tpr))
                        metrics['auc_roc'] = metrics['roc_auc']
                        print(f"[ML DEBUG] Fallback ROC-AUC from curve: {metrics['roc_auc']:.4f}")

            except Exception as e:
                # Log but don't fail if curve computation fails
                print(f"Warning: Could not compute ROC/PR curves: {e}")

        # Feature importance (if available)
        if hasattr(model, 'feature_importances_'):
            feature_session = _feature_sessions.get(feature_session_id)
            if feature_session:
                feature_names = feature_session.get('feature_names', [])
                importances = model.feature_importances_
                metrics['feature_importance'] = dict(zip(feature_names, importances.tolist()))

        # Sanitize NaN/Inf values to prevent JSON serialization issues
        import math
        def _sanitize(v):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return 0.0
            if isinstance(v, dict):
                return {k: _sanitize(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_sanitize(item) for item in v]
            return v
        metrics = _sanitize(metrics)

        # Generate session ID and save model
        training_session_id = str(uuid.uuid4())
        model_path = os.path.join(self.models_path, f"{training_session_id}.pkl")

        # Retrieve feature names for pipeline replay
        _feat_session = _feature_sessions.get(feature_session_id, {})
        _feat_names = _feat_session.get('feature_names', [])

        _classes_list = classes.tolist() if hasattr(classes, 'tolist') else list(classes)
        # Label-decode metadata (only populated for integer-predicting models
        # like xgb). Consumers decode via label_inverse_map; absent → the model
        # already predicts original labels.
        _label_meta = {}
        if label_inverse_map is not None:
            _label_meta['label_inverse_map'] = label_inverse_map
            _label_meta['label_encoder_classes'] = label_encoder_classes

        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': model,
                'scaler': scaler,
                'algorithm': algorithm,
                'mode': 'classification',
                'hyperparameters': hyperparameters,
                'classes': _classes_list,
                'feature_session_id': feature_session_id,
                'feature_names': _feat_names,
                **_label_meta,
            }, f)

        # Store in session
        _model_sessions[training_session_id] = {
            'model': model,
            'scaler': scaler,
            'algorithm': algorithm,
            'mode': 'classification',
            'metrics': metrics,
            'model_path': model_path,
            'hyperparameters': hyperparameters,
            'classes': _classes_list,
            'created_at': datetime.utcnow().isoformat(),
            **_label_meta,
        }

        return {
            'training_session_id': training_session_id,
            'algorithm': algorithm,
            'mode': 'classification',
            'metrics': metrics,
            'model_path': model_path
        }

    def train_regression(
        self,
        feature_session_id: str,
        algorithm: str,
        hyperparameters: Dict = None,
        test_size: float = 0.2,
        target_column: str = None,
        project_id: Optional[int] = None,
        user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """Train a regression model.

        For regression, the labels (y) must be continuous numeric values.
        The target_column specifies which sensor column to predict.
        """
        hyperparameters = hyperparameters or {}

        # Get feature data with categories
        X, y, categories = FeatureExtractor.get_features_for_training(feature_session_id)

        if y is None:
            raise ValueError("Target values required for regression training. "
                             "Ensure your dataset has a numeric target/label column.")

        # Convert labels to float for regression
        try:
            y = np.array(y, dtype=np.float64)
        except (ValueError, TypeError):
            raise ValueError("Regression requires numeric target values. "
                             "Labels must be continuous numbers, not categories.")

        # Use category-based split if available
        split_method = 'category'
        if categories is not None:
            train_mask = np.isin(categories, ['training', 'train'])
            test_mask = np.isin(categories, ['testing', 'test'])

            if np.sum(train_mask) > 0 and np.sum(test_mask) > 0:
                X_train, X_test = X[train_mask], X[test_mask]
                y_train, y_test = y[train_mask], y[test_mask]
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42
                )
                split_method = 'random'
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            split_method = 'random'

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Get model (clamp KNN n_neighbors to training set size)
        model = self._get_regression_model(algorithm, hyperparameters)
        if algorithm == 'knn_reg' and hasattr(model, 'n_neighbors'):
            model.n_neighbors = min(model.n_neighbors, len(X_train))

        # Train
        model.fit(X_train_scaled, y_train)

        # Predict
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)

        # Calculate regression metrics
        # R² requires >1 test sample; with 1 sample SS_tot=0 → R²=0
        if len(y_test) > 1:
            r2_test = float(r2_score(y_test, y_pred_test))
        else:
            r2_test = None  # Undefined for single sample

        if len(y_train) > 1:
            r2_train = float(r2_score(y_train, y_pred_train))
        else:
            r2_train = None

        metrics = {
            'mse': float(mean_squared_error(y_test, y_pred_test)),
            'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
            'mae': float(mean_absolute_error(y_test, y_pred_test)),
            'r2': r2_test,
            'train_r2': r2_train,
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'split_method': split_method,
            'target_mean': float(np.mean(y)),
            'target_std': float(np.std(y)),
            'target_min': float(np.min(y)),
            'target_max': float(np.max(y)),
        }

        if len(y_test) <= 1:
            metrics['metrics_info'] = (
                f'R² is unreliable with only {len(y_test)} test sample(s). '
                f'Record more data for meaningful evaluation.'
            )

        # MAPE (handle zero values)
        try:
            non_zero_mask = y_test != 0
            if np.any(non_zero_mask):
                metrics['mape'] = float(mean_absolute_percentage_error(
                    y_test[non_zero_mask], y_pred_test[non_zero_mask]
                ))
        except Exception:
            pass

        # Prediction vs actual scatter data (downsample for UI)
        max_points = 200
        if len(y_test) > max_points:
            indices = np.linspace(0, len(y_test) - 1, max_points, dtype=int)
            scatter_actual = y_test[indices]
            scatter_pred = y_pred_test[indices]
        else:
            scatter_actual = y_test
            scatter_pred = y_pred_test

        metrics['scatter_data'] = {
            'actual': scatter_actual.tolist(),
            'predicted': scatter_pred.tolist()
        }

        # Time-series overlay: actual vs predicted in ORIGINAL order
        # Reconstruct original order for proper visualization of interleaved/random splits
        max_ts_points = 300

        # Build combined arrays in original data order
        total_len = len(y)
        all_actual = np.full(total_len, np.nan)
        all_predicted = np.full(total_len, np.nan)
        is_test = np.zeros(total_len, dtype=bool)

        # Place train data back at original positions
        train_indices = np.where(train_mask)[0] if categories is not None and np.sum(train_mask) > 0 else np.arange(len(y_train))
        test_indices = np.where(test_mask)[0] if categories is not None and np.sum(test_mask) > 0 else np.arange(len(y_train), len(y_train) + len(y_test))
        print(f"[MLTrainer] Chart: total={total_len}, train_indices={train_indices[:5]}...{train_indices[-3:]}, test_indices={test_indices[:5]}...{test_indices[-3:]}")

        for i, orig_idx in enumerate(train_indices):
            if orig_idx < total_len:
                all_actual[orig_idx] = y_train[i]
                all_predicted[orig_idx] = y_pred_train[i]
        for i, orig_idx in enumerate(test_indices):
            if orig_idx < total_len:
                all_actual[orig_idx] = y_test[i]
                all_predicted[orig_idx] = y_pred_test[i]
                is_test[orig_idx] = True

        # Downsample if too many points
        if total_len > max_ts_points:
            sample_idx = np.linspace(0, total_len - 1, max_ts_points, dtype=int)
            all_actual = all_actual[sample_idx]
            all_predicted = all_predicted[sample_idx]
            is_test = is_test[sample_idx]

        # Also keep separate train/test arrays for backward compatibility
        ts_test_actual = y_test.tolist()
        ts_test_pred = y_pred_test.tolist()
        ts_train_actual = y_train.tolist()
        ts_train_pred = y_pred_train.tolist()
        if len(ts_test_actual) > max_ts_points:
            idx = np.linspace(0, len(ts_test_actual) - 1, max_ts_points, dtype=int)
            ts_test_actual = [ts_test_actual[i] for i in idx]
            ts_test_pred = [ts_test_pred[i] for i in idx]
        if len(ts_train_actual) > max_ts_points:
            idx = np.linspace(0, len(ts_train_actual) - 1, max_ts_points, dtype=int)
            ts_train_actual = [ts_train_actual[i] for i in idx]
            ts_train_pred = [ts_train_pred[i] for i in idx]

        metrics['timeseries_data'] = {
            'train_actual': ts_train_actual,
            'train_predicted': ts_train_pred,
            'test_actual': ts_test_actual,
            'test_predicted': ts_test_pred,
            # New: original-order data with test mask for interleaved/random visualization
            'all_actual': [float(v) if not np.isnan(v) else None for v in all_actual],
            'all_predicted': [float(v) if not np.isnan(v) else None for v in all_predicted],
            'is_test': is_test.tolist(),
        }
        metrics['split_method'] = split_method

        # Residual distribution
        residuals = y_pred_test - y_test
        metrics['residuals'] = {
            'mean': float(np.mean(residuals)),
            'std': float(np.std(residuals)),
            'min': float(np.min(residuals)),
            'max': float(np.max(residuals)),
        }

        # Feature importance (if available)
        if hasattr(model, 'feature_importances_'):
            feature_session = _feature_sessions.get(feature_session_id)
            if feature_session:
                feature_names = feature_session.get('feature_names', [])
                importances = model.feature_importances_
                metrics['feature_importance'] = dict(zip(feature_names, importances.tolist()))

        # Sanitize NaN/Inf
        import math
        def _sanitize(v):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return 0.0
            if isinstance(v, dict):
                return {k: _sanitize(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_sanitize(item) for item in v]
            return v
        metrics = _sanitize(metrics)

        # Generate session ID and save model
        training_session_id = str(uuid.uuid4())
        model_path = os.path.join(self.models_path, f"{training_session_id}.pkl")

        _feat_session = _feature_sessions.get(feature_session_id, {})
        _feat_names = _feat_session.get('feature_names', [])

        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': model,
                'scaler': scaler,
                'algorithm': algorithm,
                'mode': 'regression',
                'hyperparameters': hyperparameters,
                'feature_session_id': feature_session_id,
                'feature_names': _feat_names,
                'target_column': target_column,
            }, f)

        # Store in session
        _model_sessions[training_session_id] = {
            'model': model,
            'scaler': scaler,
            'algorithm': algorithm,
            'mode': 'regression',
            'metrics': metrics,
            'model_path': model_path,
            'hyperparameters': hyperparameters,
            'target_column': target_column,
            'created_at': datetime.utcnow().isoformat()
        }

        return {
            'training_session_id': training_session_id,
            'algorithm': algorithm,
            'mode': 'regression',
            'metrics': metrics,
            'model_path': model_path
        }

    def train_regression_compare(
        self,
        feature_session_id: str,
        algorithms: list,
        hyperparameters: Dict = None,
        test_size: float = 0.2,
        target_column: str = None,
        project_id: Optional[int] = None,
        user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """Train multiple regression algorithms and compare."""
        hyperparameters = hyperparameters or {}
        results = []
        errors = []

        for algorithm in algorithms:
            try:
                result = self.train_regression(
                    feature_session_id,
                    algorithm,
                    hyperparameters.copy(),
                    test_size=test_size,
                    target_column=target_column,
                    project_id=project_id,
                    user_id=user_id
                )
                results.append({
                    'algorithm': algorithm,
                    'algorithm_name': self._get_algorithm_name(algorithm, 'regression'),
                    'training_session_id': result['training_session_id'],
                    'metrics': result['metrics'],
                    'status': 'success'
                })
            except Exception as e:
                errors.append({
                    'algorithm': algorithm,
                    'algorithm_name': self._get_algorithm_name(algorithm, 'regression'),
                    'error': str(e),
                    'status': 'failed'
                })

        comparison = self._build_comparison_table(results, 'regression')

        return {
            'mode': 'regression',
            'total_algorithms': len(algorithms),
            'successful': len(results),
            'failed': len(errors),
            'results': results,
            'errors': errors,
            'comparison': comparison,
            'best_algorithm': self._get_best_algorithm(results, 'regression')
        }

    def predict(self, training_session_id: str, feature_session_id: str) -> Dict[str, Any]:
        """Make predictions using a trained model."""
        session = _model_sessions.get(training_session_id)
        if not session:
            raise ValueError(f"Training session not found: {training_session_id}")

        model = session['model']
        scaler = session['scaler']
        mode = session['mode']

        # Get feature data
        X, _, _ = FeatureExtractor.get_features_for_training(feature_session_id)
        X_scaled = scaler.transform(X)

        if mode == 'anomaly':
            predictions = model.predict(X_scaled)
            scores = model.decision_function(X_scaled)
            return {
                'predictions': predictions.tolist(),
                'decision_scores': scores.tolist(),
                'anomaly_count': int(np.sum(predictions)),
                'total_samples': len(predictions)
            }
        elif mode == 'regression':
            predictions = model.predict(X_scaled)
            return {
                'predictions': predictions.tolist(),
                'total_samples': len(predictions),
                'prediction_mean': float(np.mean(predictions)),
                'prediction_std': float(np.std(predictions)),
            }
        else:
            predictions = model.predict(X_scaled)
            # Decode integer predictions to original labels when the model was
            # trained with a label encoder (xgb). No-op for native-label models.
            inv_map = session.get('label_inverse_map')
            if inv_map:
                inv_map = {int(k): str(v) for k, v in inv_map.items()}
                predictions = np.array(
                    [inv_map.get(int(p), p) for p in np.asarray(predictions)]
                )
            result = {
                'predictions': predictions.tolist(),
                'total_samples': len(predictions)
            }

            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(X_scaled)
                result['probabilities'] = probabilities.tolist()

            return result

    def get_metrics(self, training_session_id: str) -> Dict[str, Any]:
        """Get metrics for a training session."""
        session = _model_sessions.get(training_session_id)
        if not session:
            raise ValueError(f"Training session not found: {training_session_id}")

        return {
            'training_session_id': training_session_id,
            'algorithm': session['algorithm'],
            'mode': session['mode'],
            'metrics': session['metrics'],
            'hyperparameters': session.get('hyperparameters', {}),
            'created_at': session.get('created_at')
        }

    def export_model(self, training_session_id: str, export_format: str = 'pickle') -> Dict[str, Any]:
        """Export a trained model."""
        session = _model_sessions.get(training_session_id)
        if not session:
            raise ValueError(f"Training session not found: {training_session_id}")

        model_path = session['model_path']

        if export_format == 'pickle':
            return {
                'format': 'pickle',
                'path': model_path,
                'message': 'Model already saved as pickle'
            }
        elif export_format == 'joblib':
            import joblib
            joblib_path = model_path.replace('.pkl', '.joblib')
            joblib.dump({
                'model': session['model'],
                'scaler': session['scaler']
            }, joblib_path)
            return {
                'format': 'joblib',
                'path': joblib_path,
                'message': 'Model exported as joblib'
            }
        elif export_format == 'onnx':
            # ONNX export requires skl2onnx
            try:
                from skl2onnx import convert_sklearn
                from skl2onnx.common.data_types import FloatTensorType

                model = session['model']
                feature_session = _feature_sessions.get(session.get('feature_session_id', ''))
                n_features = len(feature_session.get('feature_names', [])) if feature_session else 10

                initial_type = [('float_input', FloatTensorType([None, n_features]))]
                onnx_model = convert_sklearn(model, initial_types=initial_type)

                onnx_path = model_path.replace('.pkl', '.onnx')
                with open(onnx_path, 'wb') as f:
                    f.write(onnx_model.SerializeToString())

                return {
                    'format': 'onnx',
                    'path': onnx_path,
                    'message': 'Model exported as ONNX'
                }
            except ImportError:
                raise ImportError("skl2onnx required for ONNX export. Install with: pip install skl2onnx")
        else:
            raise ValueError(f"Unsupported export format: {export_format}")

    def train_anomaly_compare(
        self,
        feature_session_id: str,
        algorithms: list,
        hyperparameters: Dict = None,
        project_id: Optional[int] = None,
        user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Train multiple anomaly detection algorithms and compare their performance.

        Args:
            feature_session_id: Session ID containing extracted features
            algorithms: List of algorithm IDs to train (e.g., ['iforest', 'lof', 'hbos'])
            hyperparameters: Dict of hyperparameters (applied to all algorithms)
            project_id: Optional project ID
            user_id: Optional user ID

        Returns:
            Comparison results with metrics for each algorithm
        """
        hyperparameters = hyperparameters or {}
        results = []
        errors = []

        for algorithm in algorithms:
            try:
                result = self.train_anomaly(
                    feature_session_id,
                    algorithm,
                    hyperparameters.copy(),
                    project_id=project_id,
                    user_id=user_id
                )
                results.append({
                    'algorithm': algorithm,
                    'algorithm_name': self._get_algorithm_name(algorithm, 'anomaly'),
                    'training_session_id': result['training_session_id'],
                    'metrics': result['metrics'],
                    'status': 'success'
                })
            except Exception as e:
                errors.append({
                    'algorithm': algorithm,
                    'algorithm_name': self._get_algorithm_name(algorithm, 'anomaly'),
                    'error': str(e),
                    'status': 'failed'
                })

        # Build comparison table
        comparison = self._build_comparison_table(results, 'anomaly')

        return {
            'mode': 'anomaly',
            'total_algorithms': len(algorithms),
            'successful': len(results),
            'failed': len(errors),
            'results': results,
            'errors': errors,
            'comparison': comparison,
            'best_algorithm': self._get_best_algorithm(results, 'anomaly')
        }

    def train_classification_compare(
        self,
        feature_session_id: str,
        algorithms: list,
        hyperparameters: Dict = None,
        test_size: float = 0.2,
        project_id: Optional[int] = None,
        user_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Train multiple classification algorithms and compare their performance.

        Args:
            feature_session_id: Session ID containing extracted features
            algorithms: List of algorithm IDs to train (e.g., ['rf', 'gb', 'svm'])
            hyperparameters: Dict of hyperparameters (applied to all algorithms)
            test_size: Fraction of data to use for testing
            project_id: Optional project ID
            user_id: Optional user ID

        Returns:
            Comparison results with metrics for each algorithm
        """
        hyperparameters = hyperparameters or {}
        results = []
        errors = []

        for algorithm in algorithms:
            try:
                result = self.train_classification(
                    feature_session_id,
                    algorithm,
                    hyperparameters.copy(),
                    test_size=test_size,
                    project_id=project_id,
                    user_id=user_id
                )
                results.append({
                    'algorithm': algorithm,
                    'algorithm_name': self._get_algorithm_name(algorithm, 'classification'),
                    'training_session_id': result['training_session_id'],
                    'metrics': result['metrics'],
                    'status': 'success'
                })
            except Exception as e:
                errors.append({
                    'algorithm': algorithm,
                    'algorithm_name': self._get_algorithm_name(algorithm, 'classification'),
                    'error': str(e),
                    'status': 'failed'
                })

        # Build comparison table
        comparison = self._build_comparison_table(results, 'classification')

        return {
            'mode': 'classification',
            'total_algorithms': len(algorithms),
            'successful': len(results),
            'failed': len(errors),
            'results': results,
            'errors': errors,
            'comparison': comparison,
            'best_algorithm': self._get_best_algorithm(results, 'classification')
        }

    def _get_algorithm_name(self, algorithm_id: str, mode: str) -> str:
        """Get human-readable algorithm name."""
        anomaly_names = {
            'iforest': 'Isolation Forest',
            'lof': 'Local Outlier Factor',
            'ocsvm': 'One-Class SVM',
            'hbos': 'HBOS',
            'knn': 'KNN',
            'copod': 'COPOD',
            'ecod': 'ECOD',
            'suod': 'SUOD',
            'autoencoder': 'AutoEncoder',
            'deep_svdd': 'Deep SVDD'
        }
        classification_names = {
            'rf': 'Random Forest',
            'xgb': 'XGBoost',
            'lgbm': 'LightGBM',
            'hgb': 'Histogram Gradient Boosting',
            'gb': 'Gradient Boosting',
            'svm': 'Support Vector Machine',
            'mlp': 'Multi-Layer Perceptron',
            'mlp_dl': 'Deep Neural Network (MLP)',
            'knn': 'K-Nearest Neighbors',
            'dt': 'Decision Tree',
            'nb': 'Naive Bayes',
            'lr': 'Logistic Regression'
        }
        regression_names = {
            'knn_reg': 'KNN Regressor',
            'dt_reg': 'Decision Tree Regressor',
            'rf_reg': 'Random Forest Regressor',
            'xgb_reg': 'XGBoost Regressor',
            'lgbm_reg': 'LightGBM Regressor',
            'svr': 'Support Vector Regressor',
        }
        if mode == 'anomaly':
            names = anomaly_names
        elif mode == 'regression':
            names = regression_names
        else:
            names = classification_names
        return names.get(algorithm_id, algorithm_id)

    def _build_comparison_table(self, results: list, mode: str) -> Dict[str, Any]:
        """Build a comparison table from training results."""
        if not results:
            return {'headers': [], 'rows': []}

        # Define metrics to compare
        if mode == 'regression':
            metric_keys = ['r2', 'rmse', 'mae', 'mape']
        elif mode == 'anomaly':
            metric_keys = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        else:
            # Classification: include balanced accuracy + macro-F1 so imbalanced
            # performance is visible alongside the (optimistic) weighted scores.
            metric_keys = ['accuracy', 'balanced_accuracy', 'precision', 'recall',
                           'f1', 'f1_macro', 'roc_auc']

        headers = ['Algorithm'] + [k.replace('_', ' ').title() for k in metric_keys]
        rows = []

        for r in results:
            metrics = r.get('metrics', {})
            row = {
                'algorithm': r['algorithm'],
                'algorithm_name': r['algorithm_name'],
                'values': {}
            }
            for key in metric_keys:
                value = metrics.get(key)
                if value is not None:
                    row['values'][key] = round(float(value), 4) if isinstance(value, (int, float)) else value
                else:
                    row['values'][key] = None
            rows.append(row)

        # Sort by best metric (R² for regression, F1 for others)
        if mode == 'regression':
            rows.sort(key=lambda x: x['values'].get('r2') or 0, reverse=True)
        else:
            rows.sort(key=lambda x: x['values'].get('f1') or x['values'].get('accuracy') or 0, reverse=True)

        return {
            'headers': headers,
            'metric_keys': metric_keys,
            'rows': rows
        }

    def _get_best_algorithm(self, results: list, mode: str) -> Optional[Dict[str, Any]]:
        """Determine the best performing algorithm."""
        if not results:
            return None

        best = None
        best_score = float('-inf')

        for r in results:
            metrics = r.get('metrics', {})
            if mode == 'regression':
                # R² can be negative; None means undefined
                score = metrics.get('r2')
                if score is None:
                    score = float('-inf')
                metric_name = 'r2'
            else:
                score = metrics.get('f1') or metrics.get('accuracy') or 0
                metric_name = 'f1' if metrics.get('f1') else 'accuracy'

            if score > best_score:
                best_score = score
                best = {
                    'algorithm': r['algorithm'],
                    'algorithm_name': r['algorithm_name'],
                    'training_session_id': r['training_session_id'],
                    'score': score,
                    'metric': metric_name
                }

        return best
