"""
XGBoost预测器 - 基于XGBoost算法的彩票预测
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
import logging
import joblib
import os
from sklearn.utils.validation import check_is_fitted

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except Exception as e:
    XGBOOST_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("XGBoost不可用，不提供替代模型: %s", e)

from .base_predictor import BasePredictor, TRAINING_SCHEMA_VERSION

logger = logging.getLogger(__name__)


class XGBoostPredictor(BasePredictor):
    """
    XGBoost预测器
    使用XGBoost梯度提升算法进行彩票号码预测
    """

    def __init__(self, lottery_type: str, max_depth: int = 6, learning_rate: float = 0.1,
                 n_estimators: int = 100, random_state: int = 42):
        """
        初始化XGBoost预测器

        Args:
            lottery_type: 彩票类型
            max_depth: 树的最大深度
            learning_rate: 学习率
            n_estimators: 树的数量
            random_state: 随机种子
        """
        super().__init__(lottery_type, f"XGBoost_{lottery_type}")

        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost未安装，请先安装: pip install xgboost")

        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.random_state = random_state

        # 为每个号码位置创建独立的模型
        self.red_models = []
        self.blue_models = []

        # 模型性能指标
        self.performance_metrics = {}

        self._initialize_models()

    def _initialize_models(self):
        """Replace, rather than append to, the per-position model lists."""
        self.red_models = []
        self.blue_models = []
        # 红球模型
        for i in range(self.red_count):
            model = xgb.XGBRegressor(
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                n_estimators=self.n_estimators,
                random_state=self.random_state + i,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                objective='reg:squarederror'
            )
            self.red_models.append(model)

        # 蓝球模型
        for i in range(self.blue_count):
            model = xgb.XGBRegressor(
                max_depth=self.max_depth - 1,  # 蓝球范围较小，使用较浅的树
                learning_rate=self.learning_rate,
                n_estimators=self.n_estimators,
                random_state=self.random_state + 100 + i,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                objective='reg:squarederror'
            )
            self.blue_models.append(model)

    def prepare_features(self, history_data: List[Dict]) -> pd.DataFrame:
        """
        准备特征数据

        Args:
            history_data: 历史开奖数据

        Returns:
            特征DataFrame
        """
        try:
            # 使用基类的特征计算方法
            df = self.calculate_features(history_data)

            if df.empty:
                return df

            # 添加XGBoost特定的特征
            df = self._add_xgboost_features(df)

            # 添加滞后特征
            df = self._add_lag_features(df)

            # 添加差分特征
            df = self._add_diff_features(df)

            logger.info(f"XGBoost特征准备完成，共 {len(df)} 条记录，{len(df.columns)} 个特征")
            return df

        except Exception as e:
            logger.error(f"XGBoost特征准备失败: {e}")
            return pd.DataFrame()

    def _add_xgboost_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加XGBoost特定特征"""
        if len(df) < 2:
            return df

        # Exponential statistics use only last-observed (t) draw summaries.
        for alpha in [0.1, 0.3, 0.5]:
            df[f'prev_red_sum_ema_{alpha}'] = df['prev_red_sum'].ewm(alpha=alpha).mean()
            df[f'prev_red_mean_ema_{alpha}'] = df['prev_red_mean'].ewm(alpha=alpha).mean()
            df[f'prev_blue_sum_ema_{alpha}'] = df['prev_blue_sum'].ewm(alpha=alpha).mean()

        # 相对强弱指标 (RSI)
        for window in [5, 10, 14]:
            if len(df) >= window:
                df[f'prev_red_sum_rsi_{window}'] = self._calculate_rsi(df['prev_red_sum'], window)
                df[f'prev_red_mean_rsi_{window}'] = self._calculate_rsi(df['prev_red_mean'], window)

        # 布林带
        for window in [10, 20]:
            if len(df) >= window:
                bollinger_features = self._calculate_bollinger_bands(df['prev_red_sum'], window)
                for key, value in bollinger_features.items():
                    df[f'prev_red_sum_bollinger_{key}_{window}'] = value

        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加滞后特征"""
        lag_features = ['prev_red_sum', 'prev_red_mean', 'prev_blue_sum',
                        'prev_red_odd_count', 'prev_red_big_count']

        for feature in lag_features:
            if feature in df.columns:
                for lag in [1, 2, 3, 5]:
                    df[f'{feature}_lag_{lag}'] = df[feature].shift(lag)

        return df

    def _add_diff_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加差分特征"""
        diff_features = ['prev_red_sum', 'prev_red_mean', 'prev_blue_sum']

        for feature in diff_features:
            if feature in df.columns:
                df[f'{feature}_diff_1'] = df[feature].diff(1)
                df[f'{feature}_diff_2'] = df[feature].diff(2)

        return df

    def _calculate_rsi(self, series: pd.Series, window: int) -> pd.Series:
        """计算相对强弱指标"""
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.mask((loss == 0) & (gain == 0), 50.0)
        rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
        return rsi.replace([np.inf, -np.inf], np.nan)

    def _calculate_bollinger_bands(self, series: pd.Series, window: int) -> Dict:
        """计算布林带"""
        sma = series.rolling(window=window).mean()
        std = series.rolling(window=window).std()

        return {
            'upper': sma + (std * 2),
            'lower': sma - (std * 2),
            'middle': sma,
            'width': (std * 4) / sma.replace(0, np.nan),
            'position': ((series - sma) / (std * 2)).where(std > 0, 0.0)
        }

    def train(self, history_data: List[Dict]) -> bool:
        """Train on oldest samples and evaluate on a chronological holdout."""
        self.is_trained = False
        self.performance_metrics = {}
        self._initialize_models()
        try:
            logger.info(f"开始训练XGBoost模型，数据量: {len(history_data)}")
            df = self.prepare_features(history_data)
            if df.empty or len(df) < 15:
                raise ValueError("XGBoost训练数据不足（至少需要15条记录）")

            X, y = self.make_supervised_data(df)
            X_train, X_val, y_train, y_val = self.chronological_split(X, y)
            # Any correlation-based feature selection is train-only.
            X_train = self._remove_highly_correlated_features(X_train)
            X_val = X_val[X_train.columns]
            if X_train.empty or X_train.shape[1] == 0:
                raise ValueError("训练特征选择后为空")
            self.feature_columns = X_train.columns.tolist()
            self._assert_safe_feature_columns(self.feature_columns)
            X_train_values = X_train.to_numpy(dtype=float)
            X_val_values = X_val.to_numpy(dtype=float)

            red_scores = []
            for i in range(self.red_count):
                target_col = f'red_{i+1}'
                self.red_models[i].fit(
                    X_train_values, y_train[target_col].to_numpy(),
                    eval_set=[(X_val_values, y_val[target_col].to_numpy())],
                    verbose=False)
                val_pred = self.red_models[i].predict(X_val_values)
                score = float(np.sqrt(np.mean((y_val[target_col].to_numpy() - val_pred) ** 2)))
                if not np.isfinite(score):
                    raise ValueError("红球验证RMSE非有限值")
                red_scores.append(score)

            blue_scores = []
            for i in range(self.blue_count):
                target_col = f'blue_{i+1}'
                self.blue_models[i].fit(
                    X_train_values, y_train[target_col].to_numpy(),
                    eval_set=[(X_val_values, y_val[target_col].to_numpy())],
                    verbose=False)
                val_pred = self.blue_models[i].predict(X_val_values)
                score = float(np.sqrt(np.mean((y_val[target_col].to_numpy() - val_pred) ** 2)))
                if not np.isfinite(score):
                    raise ValueError("蓝球验证RMSE非有限值")
                blue_scores.append(score)

            if len(red_scores) != self.red_count or len(blue_scores) != self.blue_count:
                raise ValueError("并非所有号码位置均训练和评估成功")
            self.performance_metrics = {
                'red_avg_rmse': float(np.mean(red_scores)),
                'blue_avg_rmse': float(np.mean(blue_scores)),
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'feature_count': len(self.feature_columns),
                'split_method': 'chronological_tail_20_percent',
                'feature_selection_fit_samples': len(X_train),
                'feature_importance': self._get_feature_importance(),
                'training_schema_version': TRAINING_SCHEMA_VERSION
            }
            self.is_trained = True
            logger.info("XGBoost模型训练完成，红球平均RMSE %.4f，蓝球平均RMSE %.4f",
                        self.performance_metrics['red_avg_rmse'],
                        self.performance_metrics['blue_avg_rmse'])
            return True
        except Exception as e:
            self.is_trained = False
            logger.error(f"XGBoost模型训练失败: {e}")
            return False

    def _get_feature_importance(self) -> Dict:
        """获取特征重要性"""
        try:
            importance_dict = {}

            # 红球模型的特征重要性
            if self.red_models and self.feature_columns:
                red_importance = np.mean([
                    model.feature_importances_ for model in self.red_models
                ], axis=0)

                for i, feature in enumerate(self.feature_columns):
                    importance_dict[f'red_{feature}'] = float(red_importance[i])

            # 蓝球模型的特征重要性
            if self.blue_models and self.feature_columns:
                blue_importance = np.mean([
                    model.feature_importances_ for model in self.blue_models
                ], axis=0)

                for i, feature in enumerate(self.feature_columns):
                    importance_dict[f'blue_{feature}'] = float(blue_importance[i])

            return importance_dict

        except Exception as e:
            logger.warning(f"获取特征重要性失败: {e}")
            return {}

    def predict(self, recent_data: Optional[List[Dict]] = None) -> Dict:
        """Predict t+1 using only the latest already-drawn feature row."""
        try:
            if not self.is_trained:
                return self._error_result('XGBoost模型未训练')
            if not recent_data:
                return self._error_result('缺少预测所需的历史数据')
            if len(recent_data) < 20:
                return self._error_result('XGBoost推理至少需要20期已开奖数据')

            df = self.prepare_features(recent_data)
            if df.empty:
                return self._error_result('XGBoost特征准备失败')
            latest_features = self._latest_feature_row(df).to_numpy(dtype=float)

            red_predictions = []
            red_confidences = []
            for model in self.red_models:
                output = np.asarray(model.predict(latest_features), dtype=float)
                if output.shape != (1,) or not np.isfinite(output[0]):
                    return self._error_result('XGBoost红球模型输出无效')
                red_predictions.append(int(np.clip(round(output[0]), *self.red_range)))
                red_confidences.append(self._calculate_single_confidence(model, latest_features))

            blue_predictions = []
            blue_confidences = []
            for model in self.blue_models:
                output = np.asarray(model.predict(latest_features), dtype=float)
                if output.shape != (1,) or not np.isfinite(output[0]):
                    return self._error_result('XGBoost蓝球模型输出无效')
                blue_predictions.append(int(np.clip(round(output[0]), *self.blue_range)))
                blue_confidences.append(self._calculate_single_confidence(model, latest_features))

            red_predictions = self._ensure_unique_numbers(
                red_predictions, self.red_range, self.red_count)
            blue_predictions = self._ensure_unique_numbers(
                blue_predictions, self.blue_range, self.blue_count)
            if not self.validate_prediction(red_predictions, blue_predictions):
                return self._fallback_result('XGBoost预测结果验证失败')

            overall_confidence = float(np.mean(red_confidences + blue_confidences))
            result = {
                'success': True,
                **self._model_result_metadata('xgboost'),
                'model_name': self.model_name,
                'lottery_type': self.lottery_type,
                'red_balls': sorted(red_predictions),
                'blue_balls': blue_predictions,
                'confidence': round(min(1.0, max(0.0, overall_confidence)), 3),
                'prediction_time': pd.Timestamp.now().isoformat(),
                'based_on_period': df.iloc[-1]['source_period'],
                'performance_metrics': self.performance_metrics,
                'red_confidences': red_confidences,
                'blue_confidences': blue_confidences
            }
            logger.info("XGBoost预测完成: %s, %s, 启发式评分 %.3f",
                        result['red_balls'], result['blue_balls'], result['confidence'])
            return result
        except Exception as e:
            logger.error(f"XGBoost预测失败: {e}")
            return self._error_result(str(e))

    def _calculate_single_confidence(self, model, features: np.ndarray) -> float:
        """Return a tree-stability heuristic, never a win probability."""
        try:
            if not hasattr(model, 'estimators_'):
                return 0.0
            tree_predictions = []
            for stage in model.estimators_:
                trees = stage if isinstance(stage, (list, tuple)) else [stage]
                tree_predictions.extend(float(tree.predict(features)[0]) for tree in trees)
            if not tree_predictions:
                return 0.0
            stability = 1.0 / (1.0 + float(np.std(tree_predictions)))
            return round(min(1.0, max(0.0, stability)), 3)
        except Exception as e:
            logger.warning(f"单个置信度计算失败: {e}")
            return 0.0

    def _ensure_unique_numbers(self, predictions: List[int], number_range: tuple,
                              required_count: int) -> List[int]:
        """确保号码唯一性（与RandomForest相同的实现）"""
        unique_predictions = []
        used_numbers = set()

        for pred in predictions:
            if pred not in used_numbers:
                unique_predictions.append(pred)
                used_numbers.add(pred)
            else:
                candidates = sorted(range(number_range[0], number_range[1] + 1),
                                    key=lambda num: (abs(num - pred), num))
                for num in candidates:
                    if num not in used_numbers:
                        unique_predictions.append(num)
                        used_numbers.add(num)
                        break

        while len(unique_predictions) < required_count:
            candidates = [num for num in range(number_range[0], number_range[1] + 1)
                          if num not in used_numbers]
            if not candidates:
                break
            unique_predictions.append(candidates[0])
            used_numbers.add(candidates[0])

        return unique_predictions[:required_count]

    def _generate_random_numbers(self) -> tuple:
        """生成随机号码作为备选"""
        red_balls = np.random.choice(
            range(self.red_range[0], self.red_range[1] + 1),
            size=self.red_count,
            replace=False
        ).tolist()

        blue_balls = np.random.choice(
            range(self.blue_range[0], self.blue_range[1] + 1),
            size=self.blue_count,
            replace=False
        ).tolist()

        return red_balls, blue_balls

    def save_model(self, filepath: str) -> bool:
        """Atomically persist a fully trained model; untrained saves fail."""
        temporary = f"{filepath}.tmp"
        try:
            if not self.is_trained or not self.feature_columns:
                raise ValueError("不能保存未训练或特征信息不完整的模型")
            if len(self.red_models) != self.red_count or len(self.blue_models) != self.blue_count:
                raise ValueError("模型号码位置数量不完整")
            for model in self.red_models + self.blue_models:
                check_is_fitted(model)
            model_data = {
                'red_models': self.red_models,
                'blue_models': self.blue_models,
                'feature_columns': list(self.feature_columns),
                'performance_metrics': self.performance_metrics,
                'lottery_type': self.lottery_type,
                'model_name': self.model_name,
                'is_trained': True,
                'target_columns': self._target_column_names(),
                'training_schema_version': TRAINING_SCHEMA_VERSION,
                'hyperparameters': {
                    'max_depth': self.max_depth,
                    'learning_rate': self.learning_rate,
                    'n_estimators': self.n_estimators,
                    'random_state': self.random_state
                }
            }
            joblib.dump(model_data, temporary)
            os.replace(temporary, filepath)
            logger.info(f"XGBoost模型已保存到: {filepath}")
            return True
        except Exception as e:
            if os.path.exists(temporary):
                os.remove(temporary)
            logger.error(f"XGBoost模型保存失败: {e}")
            return False

    def load_model(self, filepath: str) -> bool:
        """Validate an artefact completely before replacing live state."""
        try:
            if not os.path.isfile(filepath):
                raise FileNotFoundError(filepath)
            model_data = joblib.load(filepath)
            if model_data.get('training_schema_version') != TRAINING_SCHEMA_VERSION:
                raise ValueError("旧版模型可能包含泄漏或不一致特征，拒绝加载，请重新训练")
            if model_data.get('lottery_type') != self.lottery_type:
                raise ValueError("模型彩票类型不匹配")
            if model_data.get('model_name') != self.model_name or model_data.get('is_trained') is not True:
                raise ValueError("模型标识或训练状态无效")
            red_models = model_data['red_models']
            blue_models = model_data['blue_models']
            feature_columns = model_data['feature_columns']
            target_columns = model_data.get('target_columns')
            metrics = model_data['performance_metrics']
            hyperparams = model_data.get('hyperparameters', {})
            if len(red_models) != self.red_count or len(blue_models) != self.blue_count:
                raise ValueError("模型号码位置数量不完整")
            if not isinstance(feature_columns, list) or not feature_columns:
                raise ValueError("模型特征列为空")
            if len(feature_columns) != len(set(feature_columns)):
                raise ValueError("模型特征列重复")
            self._assert_safe_feature_columns(feature_columns)
            if target_columns != self._target_column_names() or not isinstance(metrics, dict):
                raise ValueError("模型标签或性能指标无效")
            for model in red_models + blue_models:
                check_is_fitted(model)
                if int(getattr(model, 'n_features_in_', -1)) != len(feature_columns):
                    raise ValueError("模型输入特征数量不匹配")
            if not isinstance(hyperparams, dict):
                raise ValueError("模型超参数格式无效")

            self.red_models = red_models
            self.blue_models = blue_models
            self.feature_columns = list(feature_columns)
            self.performance_metrics = metrics
            self.target_columns = list(target_columns)
            self.max_depth = int(hyperparams.get('max_depth', self.max_depth))
            self.learning_rate = float(hyperparams.get('learning_rate', self.learning_rate))
            self.n_estimators = int(hyperparams.get('n_estimators', self.n_estimators))
            self.random_state = int(hyperparams.get('random_state', self.random_state))
            self.is_trained = True
            logger.info(f"XGBoost模型已加载: {filepath}")
            return True
        except Exception as e:
            logger.error(f"XGBoost模型加载失败: {e}")
            return False
