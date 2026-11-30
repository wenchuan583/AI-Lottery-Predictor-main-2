"""
高级预测器 - 集成多种先进算法的智能预测系统
支持深度学习、集成学习、强化学习等多种方法
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Any
import logging
import os
import joblib
from datetime import datetime
from collections import defaultdict, Counter
import random
from sklearn.utils.validation import check_is_fitted

try:
    from sklearn.ensemble import VotingRegressor, GradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    from sklearn.preprocessing import RobustScaler
    from sklearn.metrics import mean_squared_error
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

try:
    import optuna
    OPTUNA_AVAILABLE = True
except Exception:
    OPTUNA_AVAILABLE = False

from .base_predictor import BasePredictor, TRAINING_SCHEMA_VERSION

logger = logging.getLogger(__name__)


class AdvancedPredictor(BasePredictor):
    """
    高级预测器
    集成多种先进算法，支持自动超参数优化和在线学习
    """

    def __init__(self, lottery_type: str, enable_optimization: bool = True,
                 ensemble_size: int = 5, random_state: int = 42):
        """
        初始化高级预测器

        Args:
            lottery_type: 彩票类型
            enable_optimization: 是否启用超参数优化
            ensemble_size: 集成模型数量
            random_state: 随机种子
        """
        super().__init__(lottery_type, f"Advanced_{lottery_type}")

        if not SKLEARN_AVAILABLE:
            raise ImportError("需要安装scikit-learn: pip install scikit-learn")

        if not isinstance(ensemble_size, int) or ensemble_size < 1:
            raise ValueError("ensemble_size 必须为正整数")
        self.optimization_requested = bool(enable_optimization)
        self.enable_optimization = self.optimization_requested and OPTUNA_AVAILABLE
        self.optimization_status = (
            'enabled' if self.enable_optimization else
            'disabled_dependency_missing' if self.optimization_requested else 'disabled_by_request'
        )
        self.ensemble_size = ensemble_size
        self.random_state = random_state

        # 设置随机种子
        np.random.seed(random_state)
        random.seed(random_state)

        # 模型组件
        self.red_ensemble = None
        self.blue_ensemble = None
        self.meta_learner = None

        # 缩放器（只在时间切分后的训练分区拟合）
        self.feature_scaler = RobustScaler()
        self.gb_params = {}
        self.mlp_params = {}
        self.best_params = {}

        # Prediction audit history (not evidence of predictive accuracy).
        self.prediction_history = []

        logger.info(f"高级预测器初始化完成: {self.model_name}")

    def prepare_features(self, history_data: List[Dict]) -> pd.DataFrame:
        """
        准备高级特征
        """
        try:
            # Base features are causal and oldest-first. Do not normalize or
            # select features here: preprocessing must wait for the time split.
            base_features = self.calculate_features(history_data)
            if base_features.empty:
                return base_features
            advanced_features = self._create_advanced_features(base_features, history_data)
            logger.info(f"高级特征准备完成: {len(advanced_features)} 条记录, "
                        f"{len(advanced_features.columns)} 个特征")
            return advanced_features

        except Exception as e:
            logger.error(f"高级特征准备失败: {e}")
            return pd.DataFrame()

    def _create_advanced_features(self, base_features: pd.DataFrame,
                                history_data: List[Dict]) -> pd.DataFrame:
        """创建高级特征"""
        try:
            history_data = self._normalize_history(history_data)
            enhanced_features = base_features.copy()

            # 1. 时间序列特征
            enhanced_features = self._add_time_series_features(enhanced_features)

            # 2. 交互特征
            enhanced_features = self._add_interaction_features(enhanced_features)

            # 3. 统计特征
            enhanced_features = self._add_statistical_features(enhanced_features, history_data)

            # 4. 序列模式特征
            enhanced_features = self._add_sequence_features(enhanced_features, history_data)

            # 5. 概率特征
            enhanced_features = self._add_probability_features(enhanced_features, history_data)

            return enhanced_features

        except Exception as e:
            logger.error(f"创建高级特征失败: {e}")
            raise

    def _add_time_series_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """添加时间序列特征"""
        try:
            if len(features) < 5:
                return features

            # 滞后特征
            lag_features = ['prev_red_sum', 'prev_red_mean', 'prev_blue_sum', 'prev_red_range']
            for feature in lag_features:
                if feature in features.columns:
                    for lag in [1, 2, 3, 5]:
                        features[f'{feature}_lag_{lag}'] = features[feature].shift(lag)

            # 滑动窗口统计
            window_sizes = [3, 5, 10]
            for feature in lag_features:
                if feature in features.columns:
                    for window in window_sizes:
                        if len(features) >= window:
                            features[f'{feature}_rolling_mean_{window}'] = \
                                features[feature].rolling(window=window).mean()
                            features[f'{feature}_rolling_std_{window}'] = \
                                features[feature].rolling(window=window).std()
                            features[f'{feature}_rolling_min_{window}'] = \
                                features[feature].rolling(window=window).min()
                            features[f'{feature}_rolling_max_{window}'] = \
                                features[feature].rolling(window=window).max()

            # 差分特征
            for feature in lag_features:
                if feature in features.columns:
                    features[f'{feature}_diff_1'] = features[feature].diff(1)
                    features[f'{feature}_diff_2'] = features[feature].diff(2)

            return features

        except Exception as e:
            logger.error(f"添加时间序列特征失败: {e}")
            raise

    def _add_interaction_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """添加交互特征"""
        try:
            # 选择重要的数值特征进行交互
            numeric_cols = [col for col in features.select_dtypes(include=[np.number]).columns
                            if col not in self._target_column_names()]
            important_cols = [col for col in numeric_cols
                            if any(keyword in col for keyword in
                                 ['sum', 'mean', 'range', 'count', 'std'])][:10]

            # 创建交互特征
            for i in range(len(important_cols)):
                for j in range(i + 1, min(i + 3, len(important_cols))):  # 限制交互特征数量
                    col1, col2 = important_cols[i], important_cols[j]
                    if col1 in features.columns and col2 in features.columns:
                        # 乘积特征
                        features[f'{col1}_x_{col2}'] = features[col1] * features[col2]

                        # 比值特征（避免除零）
                        mask = features[col2] != 0
                        features[f'{col1}_div_{col2}'] = 0.0
                        features.loc[mask, f'{col1}_div_{col2}'] = \
                            features.loc[mask, col1] / features.loc[mask, col2]

            return features

        except Exception as e:
            logger.error(f"添加交互特征失败: {e}")
            raise

    def _add_statistical_features(self, features: pd.DataFrame,
                                history_data: List[Dict]) -> pd.DataFrame:
        """Add expanding-prefix statistics; no row sees a future draw."""
        try:
            history = self._normalize_history(history_data)
            if len(history) != len(features):
                raise ValueError("高级统计特征与基础特征行数不一致")
            red_counter = Counter()
            blue_counter = Counter()
            red_numbers = []
            blue_numbers = []
            names = ['global_red_entropy', 'global_blue_entropy',
                     'global_red_variance', 'global_blue_variance',
                     'most_common_red_freq', 'least_common_red_freq']
            for name in names:
                features[name] = 0.0

            for i, data in enumerate(history):
                red_balls, blue_balls = self.extract_numbers_from_data(data)
                red_counter.update(red_balls)
                blue_counter.update(blue_balls)
                red_numbers.extend(red_balls)
                blue_numbers.extend(blue_balls)
                features.at[i, 'global_red_entropy'] = self._calculate_entropy(red_numbers)
                features.at[i, 'global_blue_entropy'] = self._calculate_entropy(blue_numbers)
                features.at[i, 'global_red_variance'] = float(np.var(red_numbers))
                features.at[i, 'global_blue_variance'] = float(np.var(blue_numbers))
                if red_counter:
                    common = red_counter.most_common(5)
                    least = red_counter.most_common()[-5:]
                    features.at[i, 'most_common_red_freq'] = float(np.mean([n for _, n in common]))
                    features.at[i, 'least_common_red_freq'] = float(np.mean([n for _, n in least]))
            return features
        except Exception as e:
            logger.error(f"添加统计特征失败: {e}")
            raise

    def _add_sequence_features(self, features: pd.DataFrame,
                             history_data: List[Dict]) -> pd.DataFrame:
        """Add sequence statistics for each expanding historical prefix."""
        try:
            history = self._normalize_history(history_data)
            if len(history) != len(features):
                raise ValueError("序列特征与基础特征行数不一致")
            names = ['avg_sequence_similarity', 'max_sequence_similarity',
                     'sequence_stability', 'pattern_repetition_rate']
            for name in names:
                features[name] = 0.0
            sequences = []
            for i, data in enumerate(history):
                red_balls, _ = self.extract_numbers_from_data(data)
                sequences.append(tuple(sorted(red_balls)))
                recent = sequences[-20:]
                similarities = [len(set(recent[j]) & set(recent[j - 1]))
                                for j in range(1, len(recent))]
                if similarities:
                    features.at[i, 'avg_sequence_similarity'] = float(np.mean(similarities))
                    features.at[i, 'max_sequence_similarity'] = float(np.max(similarities))
                    features.at[i, 'sequence_stability'] = float(np.std(similarities))
                counts = Counter(recent)
                features.at[i, 'pattern_repetition_rate'] = (
                    sum(count > 1 for count in counts.values()) / len(recent))
            return features
        except Exception as e:
            logger.error(f"添加序列特征失败: {e}")
            raise

    def _add_probability_features(self, features: pd.DataFrame,
                                history_data: List[Dict]) -> pd.DataFrame:
        """Add co-occurrence statistics from prefixes ending at t only."""
        try:
            history = self._normalize_history(history_data)
            if len(history) != len(features):
                raise ValueError("概率特征与基础特征行数不一致")
            features['avg_cooccurrence_prob'] = 0.0
            features['max_cooccurrence_prob'] = 0.0
            cooccurrence = defaultdict(lambda: defaultdict(int))
            total = 0
            for i, data in enumerate(history):
                red_balls, _ = self.extract_numbers_from_data(data)
                total += 1
                for j in range(len(red_balls)):
                    for k in range(j + 1, len(red_balls)):
                        cooccurrence[red_balls[j]][red_balls[k]] += 1
                        cooccurrence[red_balls[k]][red_balls[j]] += 1
                values = [count for row in cooccurrence.values() for count in row.values()]
                if total and values:
                    features.at[i, 'avg_cooccurrence_prob'] = float(np.mean(values) / total)
                    features.at[i, 'max_cooccurrence_prob'] = float(np.max(values) / total)
            return features
        except Exception as e:
            logger.error(f"添加概率特征失败: {e}")
            raise

    def _calculate_entropy(self, numbers: List[int]) -> float:
        """计算信息熵"""
        try:
            counter = Counter(numbers)
            total = len(numbers)
            entropy = 0

            for count in counter.values():
                probability = count / total
                if probability > 0:
                    entropy -= probability * np.log2(probability)

            return entropy
        except:
            return 0.0

    def train(self, history_data: List[Dict]) -> bool:
        """
        训练高级预测模型
        """
        try:
            start_time = datetime.now()
            self.is_trained = False
            self.red_models = []
            self.blue_models = []
            self.feature_columns = []
            self.performance_metrics = {}
            self.feature_scaler = RobustScaler()
            self.gb_params = {}
            self.mlp_params = {}
            self.best_params = {}
            logger.info(f"开始训练高级预测模型，数据量: {len(history_data)}")

            # 先生成严格 t -> t+1 样本，再按时间切分；预处理只能看到训练分区。
            df = self.prepare_features(history_data)
            if df.empty:
                logger.error("高级预测器特征准备失败")
                return False
            if not self._prepare_training_data(df):
                return False
            if self.enable_optimization and not self._optimize_hyperparameters():
                logger.error("超参数优化失败，不发布训练成功的模型")
                return False
            if not self._build_ensemble_models():
                return False
            if not self._train_ensemble_models():
                return False

            self.performance_metrics['optimization_status'] = self.optimization_status
            training_time = (datetime.now() - start_time).total_seconds()
            self.update_performance_metrics(training_time=training_time)
            self.is_trained = True
            logger.info(f"高级预测模型训练完成，耗时: {training_time:.2f}秒")
            return True

        except Exception as e:
            self.is_trained = False
            logger.error(f"高级预测模型训练失败: {e}")
            return False

    def _prepare_training_data(self, df: pd.DataFrame) -> bool:
        """按时间构造训练/调参验证/最终测试分区，并仅拟合训练预处理。"""
        try:
            self.X, self.y = self.make_supervised_data(df)
            if len(self.X) < 20:
                raise ValueError("高级预测器至少需要20个完整监督样本")

            # 三个连续的时间区块；调参使用验证块，最终测试块不参与训练或调参。
            train_end = int(len(self.X) * 0.6)
            val_end = int(len(self.X) * 0.8)
            self.X_train = self.X.iloc[:train_end].copy()
            self.X_val = self.X.iloc[train_end:val_end].copy()
            self.X_test = self.X.iloc[val_end:].copy()
            self.y_train = self.y.iloc[:train_end].copy()
            self.y_val = self.y.iloc[train_end:val_end].copy()
            self.y_test = self.y.iloc[val_end:].copy()

            # 高相关特征筛选只使用最旧的训练块。
            self.X_train = self._remove_highly_correlated_features(self.X_train)
            self.feature_columns = self.X_train.columns.tolist()
            self._assert_safe_feature_columns(self.feature_columns)
            self.X_val = self.X_val[self.feature_columns]
            self.X_test = self.X_test[self.feature_columns]

            self.feature_scaler.fit(self.X_train)
            self.X_train_scaled = self.feature_scaler.transform(self.X_train)
            self.X_val_scaled = self.feature_scaler.transform(self.X_val)
            self.X_test_scaled = self.feature_scaler.transform(self.X_test)
            self.y_red_scaled = self.y_train.iloc[:, :self.red_count].to_numpy()
            self.y_blue_scaled = self.y_train.iloc[:, self.red_count:].to_numpy()
            self.performance_metrics.update({
                'split_method': 'chronological_60_20_20',
                'train_samples': len(self.X_train),
                'validation_samples': len(self.X_val),
                'test_samples': len(self.X_test),
                'preprocessing_fit_samples': len(self.X_train),
                'training_schema_version': TRAINING_SCHEMA_VERSION
            })
            logger.info(f"高级训练分区: 训练{len(self.X_train)}, "
                        f"调参验证{len(self.X_val)}, 最终测试{len(self.X_test)}")
            return True
        except Exception as e:
            logger.error(f"准备高级训练数据失败: {e}")
            return False

    def _build_ensemble_models(self) -> bool:
        """构建集成模型"""
        try:
            # 定义基础模型
            base_models = []
            mlp_config = {'max_iter': 1000}
            if not self.mlp_params:
                # Small tabular time-series partitions are better suited to
                # deterministic full-batch optimization than early-stopped Adam.
                mlp_config['solver'] = 'lbfgs'
            mlp_config.update(self.mlp_params)
            for i in range(self.ensemble_size):
                base_models.extend([
                    (f'gb_{i}', GradientBoostingRegressor(
                        random_state=self.random_state + i, **self.gb_params)),
                    (f'mlp_{i}', MLPRegressor(
                        random_state=self.random_state + i, **mlp_config)),
                    (f'gp_{i}', GaussianProcessRegressor(
                        kernel=ConstantKernel() * RBF(),
                        random_state=self.random_state + i
                    ))
                ])

            # 创建投票回归器
            self.red_models = []
            self.blue_models = []

            for i in range(self.red_count):
                red_ensemble = VotingRegressor(
                    estimators=[(f'{name}_{i}', model) for name, model in base_models],
                    n_jobs=1
                )
                self.red_models.append(red_ensemble)

            for i in range(self.blue_count):
                blue_ensemble = VotingRegressor(
                    estimators=[(f'{name}_{i}', model) for name, model in base_models],
                    n_jobs=1
                )
                self.blue_models.append(blue_ensemble)

            logger.info(f"集成模型构建完成: {len(self.red_models)}个红球模型, {len(self.blue_models)}个蓝球模型")
            return True

        except Exception as e:
            logger.error(f"构建集成模型失败: {e}")
            return False

    def _train_ensemble_models(self) -> bool:
        """在训练分区拟合模型，任何训练或最终测试失败都返回失败。"""
        try:
            expected = self.red_count + self.blue_count
            if len(self.red_models) != self.red_count or len(self.blue_models) != self.blue_count:
                raise ValueError("集成模型数量不完整")
            for i, model in enumerate(self.red_models):
                model.fit(self.X_train_scaled, self.y_red_scaled[:, i])
            for i, model in enumerate(self.blue_models):
                model.fit(self.X_train_scaled, self.y_blue_scaled[:, i])
            return self._evaluate_models()
        except Exception as e:
            logger.error(f"训练高级集成模型失败: {e}")
            return False

    def _evaluate_models(self) -> bool:
        """在未参与训练的最终时间测试块上评估，失败不视为训练成功。"""
        try:
            red_errors = []
            blue_errors = []
            red_absolute = []
            blue_absolute = []
            for i, model in enumerate(self.red_models):
                pred = np.asarray(model.predict(self.X_test_scaled), dtype=float)
                if pred.shape != (len(self.X_test_scaled),) or not np.isfinite(pred).all():
                    raise ValueError(f"红球模型{i + 1}评估输出无效")
                red_errors.extend((pred - self.y_test.iloc[:, i].to_numpy()) ** 2)
                red_absolute.extend(np.abs(pred - self.y_test.iloc[:, i].to_numpy()))
            for i, model in enumerate(self.blue_models):
                pred = np.asarray(model.predict(self.X_test_scaled), dtype=float)
                if pred.shape != (len(self.X_test_scaled),) or not np.isfinite(pred).all():
                    raise ValueError(f"蓝球模型{i + 1}评估输出无效")
                blue_errors.extend((pred - self.y_test.iloc[:, self.red_count + i].to_numpy()) ** 2)
                blue_absolute.extend(np.abs(pred - self.y_test.iloc[:, self.red_count + i].to_numpy()))
            red_mse, blue_mse = float(np.mean(red_errors)), float(np.mean(blue_errors))
            if not np.isfinite([red_mse, blue_mse]).all():
                raise ValueError("最终测试指标不是有限值")
            self.performance_metrics.update({
                'red_test_mse': red_mse,
                'blue_test_mse': blue_mse,
                'red_test_mae': float(np.mean(red_absolute)),
                'blue_test_mae': float(np.mean(blue_absolute)),
                'evaluation_split': 'chronological_final_test'
            })
            logger.info(f"高级模型最终时间测试: 红球MSE {red_mse:.4f}, "
                        f"蓝球MSE {blue_mse:.4f}")
            return True
        except Exception as e:
            logger.error(f"高级模型最终评估失败: {e}")
            return False

    def _optimize_hyperparameters(self) -> bool:
        """用时间验证块调参；不执行或执行失败时均不返回训练成功。"""
        try:
            if not OPTUNA_AVAILABLE:
                raise RuntimeError("已请求超参数优化，但Optuna未安装")

            def objective(trial):
                gb_params = {
                    'n_estimators': trial.suggest_int('gb_n_estimators', 50, 150),
                    'max_depth': trial.suggest_int('gb_max_depth', 2, 6),
                    'learning_rate': trial.suggest_float('gb_learning_rate', 0.02, 0.2)
                }
                mlp_params = {
                    'hidden_layer_sizes': (trial.suggest_int('mlp_hidden_size', 32, 128),),
                    'alpha': trial.suggest_float('mlp_alpha', 0.0001, 0.01, log=True),
                    'learning_rate_init': trial.suggest_float('mlp_lr', 0.001, 0.05, log=True)
                }
                errors = []
                for params, cls in ((gb_params, GradientBoostingRegressor),
                                    (mlp_params, MLPRegressor)):
                    model = cls(random_state=self.random_state, **params)
                    model.fit(self.X_train_scaled, self.y_red_scaled[:, 0])
                    pred = model.predict(self.X_val_scaled)
                    if not np.isfinite(pred).all():
                        raise ValueError("调参模型输出无效")
                    errors.append(mean_squared_error(self.y_val.iloc[:, 0], pred))
                score = float(np.mean(errors))
                if not np.isfinite(score):
                    raise ValueError("调参目标不是有限值")
                return score

            study = optuna.create_study(direction='minimize')
            study.optimize(objective, n_trials=20, timeout=300)
            if not study.trials or study.best_value is None or not np.isfinite(study.best_value):
                raise RuntimeError("Optuna没有产生有效结果")
            params = study.best_params
            self.gb_params = {
                'n_estimators': params['gb_n_estimators'],
                'max_depth': params['gb_max_depth'],
                'learning_rate': params['gb_learning_rate']
            }
            self.mlp_params = {
                'hidden_layer_sizes': (params['mlp_hidden_size'],),
                'alpha': params['mlp_alpha'],
                'learning_rate_init': params['mlp_lr']
            }
            self.best_params = dict(params)
            self.performance_metrics.update({
                'optimization_score': study.best_value,
                'best_params': self.best_params,
                'optimization_validation_samples': len(self.X_val)
            })
            logger.info(f"高级模型时间验证调参完成: {params}")
            return True
        except Exception as e:
            logger.error(f"高级模型超参数优化失败: {e}")
            return False

    def predict(self, recent_data: Optional[List[Dict]] = None) -> Dict:
        """只使用已开奖历史生成严格因果预测，并明确模型/回退来源。"""
        try:
            start_time = datetime.now()
            if not self.is_trained:
                return self._error_result('高级预测模型未训练', 'advanced_ensemble')
            if not recent_data:
                return self._error_result('缺少预测所需的历史数据', 'advanced_ensemble')
            if len(self._normalize_history(recent_data)) < 20:
                return self._fallback_result('高级预测至少需要20条有效历史记录')
            df = self.prepare_features(recent_data)
            if df.empty:
                return self._fallback_result('高级因果特征准备失败')

            # 不补零、不使用未来信息；训练时完全相同的列顺序。
            latest_features = self._latest_feature_row(df)
            X_pred = self.feature_scaler.transform(latest_features)
            if not np.isfinite(X_pred).all():
                return self._fallback_result('高级推理特征缩放后不是有限值')

            red_predictions, red_confidences = [], []
            blue_predictions, blue_confidences = [], []
            for i, model in enumerate(self.red_models):
                pred = model.predict(X_pred)[0]
                if not np.isfinite(pred):
                    return self._fallback_result('高级红球模型输出无效')
                red_predictions.append(int(np.clip(round(pred), *self.red_range)))
                red_confidences.append(self._calculate_prediction_confidence(model, X_pred))
            for i, model in enumerate(self.blue_models):
                pred = model.predict(X_pred)[0]
                if not np.isfinite(pred):
                    return self._fallback_result('高级蓝球模型输出无效')
                blue_predictions.append(int(np.clip(round(pred), *self.blue_range)))
                blue_confidences.append(self._calculate_prediction_confidence(model, X_pred))

            # 确定性补号只处理模型输出的位置冲突，不使用随机回退冒充模型。
            red_predictions = self._ensure_unique_numbers(red_predictions, self.red_range, self.red_count)
            blue_predictions = self._ensure_unique_numbers(blue_predictions, self.blue_range, self.blue_count)
            if not self.validate_prediction(red_predictions, blue_predictions):
                return self._fallback_result('高级预测结果验证失败')

            confidences = red_confidences + blue_confidences
            base_confidence = float(np.mean(confidences)) if confidences else 0.0
            adaptive_confidence = self.get_adaptive_confidence(base_confidence)
            prediction_time = (datetime.now() - start_time).total_seconds()
            self.update_performance_metrics(prediction_time=prediction_time)
            normalized = self._normalize_history(recent_data)
            result = {
                'success': True,
                **self._model_result_metadata('advanced_ensemble'),
                'model_name': self.model_name,
                'lottery_type': self.lottery_type,
                'red_balls': sorted(red_predictions),
                'blue_balls': blue_predictions,
                'confidence': adaptive_confidence,
                'based_on_period': normalized[-1].get('period'),
                'prediction_time': datetime.now().isoformat(),
                'performance_metrics': self.performance_metrics.copy(),
                'individual_confidences': {
                    'red': [round(float(c), 4) for c in red_confidences],
                    'blue': [round(float(c), 4) for c in blue_confidences]
                },
                'ensemble_size': self.ensemble_size,
                'prediction_method': 'advanced_ensemble'
            }
            self.prediction_history.append({
                'prediction': result,
                'timestamp': datetime.now().isoformat()
            })
            return result
        except Exception as e:
            logger.error(f"高级预测失败: {e}")
            return self._error_result(str(e), 'advanced_ensemble')

    def _calculate_prediction_confidence(self, model, X_pred: np.ndarray) -> float:
        """由集成成员分歧或GP标准差导出启发式分数，不是中奖概率。"""
        try:
            if isinstance(model, VotingRegressor):
                members = [item[1] if isinstance(item, tuple) and len(item) == 2 else item
                           for item in model.estimators_]
                predictions = np.asarray([est.predict(X_pred)[0] for est in members], dtype=float)
                if predictions.size == 0 or not np.isfinite(predictions).all():
                    return 0.0
                return float(np.clip(1.0 / (1.0 + np.var(predictions)), 0.0, 1.0))
            if isinstance(model, GaussianProcessRegressor):
                _, std = model.predict(X_pred, return_std=True)
                score = 1.0 / (1.0 + float(std[0]))
            elif hasattr(model, 'estimators_'):
                estimators = model.estimators_
                if isinstance(estimators, dict):
                    estimators = [est for group in estimators.values() for est in group]
                predictions = np.asarray([est.predict(X_pred)[0] for est in estimators])
                if not np.isfinite(predictions).all():
                    return 0.0
                score = 1.0 / (1.0 + np.var(predictions))
            else:
                return 0.0
            return float(np.clip(score, 0.0, 1.0)) if np.isfinite(score) else 0.0
        except Exception as e:
            logger.warning(f"计算高级预测置信度失败: {e}")
            return 0.0

    def _ensure_unique_numbers(self, predictions: List[int], number_range: tuple,
                              required_count: int) -> List[int]:
        """确保号码唯一性"""
        unique_predictions = []
        used_numbers = set()

        for pred in predictions:
            if pred not in used_numbers:
                unique_predictions.append(pred)
                used_numbers.add(pred)
            else:
                # 找一个未使用的号码
                for num in range(number_range[0], number_range[1] + 1):
                    if num not in used_numbers:
                        unique_predictions.append(num)
                        used_numbers.add(num)
                        break

        # 数量不足时按号码范围确定性补足，不产生随机回退。
        while len(unique_predictions) < required_count:
            for num in range(number_range[0], number_range[1] + 1):
                if num not in used_numbers:
                    unique_predictions.append(num)
                    used_numbers.add(num)
                    break
            else:
                break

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
        """Persist the fitted sklearn ensemble and train-only preprocessing."""
        temporary = f"{filepath}.tmp"
        try:
            if not self.is_trained or not self.feature_columns:
                raise ValueError("不能保存未训练或特征信息不完整的高级模型")
            if len(self.red_models) != self.red_count or len(self.blue_models) != self.blue_count:
                raise ValueError("高级模型号码位置数量不完整")
            for model in self.red_models + self.blue_models:
                check_is_fitted(model)
            check_is_fitted(self.feature_scaler)
            model_data = {
                'red_models': self.red_models,
                'blue_models': self.blue_models,
                'feature_scaler': self.feature_scaler,
                'feature_columns': list(self.feature_columns),
                'target_columns': self._target_column_names(),
                'performance_metrics': self.performance_metrics,
                'lottery_type': self.lottery_type,
                'model_name': self.model_name,
                'is_trained': True,
                'training_schema_version': TRAINING_SCHEMA_VERSION,
                'hyperparameters': {
                    'ensemble_size': self.ensemble_size,
                    'random_state': self.random_state,
                    'gb_params': self.gb_params,
                    'mlp_params': self.mlp_params,
                    'best_params': self.best_params,
                    'optimization_requested': self.optimization_requested,
                    'optimization_status': self.optimization_status
                }
            }
            joblib.dump(model_data, temporary)
            os.replace(temporary, filepath)
            return True
        except Exception as e:
            if os.path.exists(temporary):
                os.remove(temporary)
            logger.error(f"高级模型保存失败: {e}")
            return False

    def load_model(self, filepath: str) -> bool:
        """Validate the complete artefact before replacing live state."""
        try:
            if not os.path.isfile(filepath):
                raise FileNotFoundError(filepath)
            model_data = joblib.load(filepath)
            if model_data.get('training_schema_version') != TRAINING_SCHEMA_VERSION:
                raise ValueError("旧版高级模型拒绝加载，请重新训练")
            if model_data.get('lottery_type') != self.lottery_type:
                raise ValueError("模型彩票类型不匹配")
            if model_data.get('model_name') != self.model_name or model_data.get('is_trained') is not True:
                raise ValueError("模型标识或训练状态无效")
            red_models = model_data['red_models']
            blue_models = model_data['blue_models']
            scaler = model_data['feature_scaler']
            columns = model_data['feature_columns']
            metrics = model_data['performance_metrics']
            hyperparams = model_data.get('hyperparameters', {})
            if len(red_models) != self.red_count or len(blue_models) != self.blue_count:
                raise ValueError("高级模型号码位置数量不完整")
            if not isinstance(columns, list) or not columns or len(columns) != len(set(columns)):
                raise ValueError("高级模型特征列无效")
            self._assert_safe_feature_columns(columns)
            if model_data.get('target_columns') != self._target_column_names() or not isinstance(metrics, dict):
                raise ValueError("高级模型标签或性能指标无效")
            for model in red_models + blue_models:
                check_is_fitted(model)
                if int(getattr(model, 'n_features_in_', -1)) != len(columns):
                    raise ValueError("高级模型输入特征数量不匹配")
            check_is_fitted(scaler)
            if int(getattr(scaler, 'n_features_in_', -1)) != len(columns):
                raise ValueError("高级模型缩放器特征数量不匹配")
            ensemble_size = int(hyperparams.get('ensemble_size', self.ensemble_size))
            if ensemble_size < 1:
                raise ValueError("高级模型集成规模无效")

            self.red_models = red_models
            self.blue_models = blue_models
            self.feature_scaler = scaler
            self.feature_columns = list(columns)
            self.target_columns = list(model_data['target_columns'])
            self.performance_metrics = metrics
            self.ensemble_size = ensemble_size
            self.random_state = int(hyperparams.get('random_state', self.random_state))
            self.gb_params = dict(hyperparams.get('gb_params', {}))
            self.mlp_params = dict(hyperparams.get('mlp_params', {}))
            self.best_params = dict(hyperparams.get('best_params', {}))
            self.optimization_requested = bool(hyperparams.get('optimization_requested', False))
            self.optimization_status = hyperparams.get('optimization_status', 'loaded')
            self.enable_optimization = self.optimization_requested and OPTUNA_AVAILABLE
            self.is_trained = True
            return True
        except Exception as e:
            logger.error(f"高级模型加载失败: {e}")
            return False

    def online_learning_update(self, actual_results: List[int], prediction_confidence: float) -> Dict:
        """Explicitly disabled: changing fitted-estimator parameters is not learning."""
        return {
            'success': False,
            'implemented': False,
            'method': 'online_learning_disabled',
            'error': '未实现带真实结果核验的在线重训；请使用完整历史重新训练。'
        }

    def _evaluate_recent_performance(self) -> None:
        """Disabled rather than returning confidence as if it were accuracy."""
        return None

    def _adapt_model(self) -> bool:
        """Disabled; hyperparameter mutation without refitting has no learned effect."""
        return False

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        base_info = super().get_model_info()

        advanced_info = {
            'ensemble_size': self.ensemble_size,
            'optimization_enabled': self.enable_optimization,
            'optimization_status': self.optimization_status,
            'online_learning': 'disabled_not_implemented',
            'prediction_history_size': len(self.prediction_history)
        }

        base_info.update(advanced_info)
        return base_info
