"""
随机森林预测器 - 基于随机森林算法的彩票预测
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.utils.validation import check_is_fitted
import logging
import joblib
import os

from .base_predictor import BasePredictor, TRAINING_SCHEMA_VERSION

logger = logging.getLogger(__name__)


class RandomForestPredictor(BasePredictor):
    """
    随机森林预测器
    使用随机森林算法进行彩票号码预测
    """

    def __init__(self, lottery_type: str, n_estimators: int = 100, random_state: int = 42):
        """
        初始化随机森林预测器

        Args:
            lottery_type: 彩票类型
            n_estimators: 树的数量
            random_state: 随机种子
        """
        super().__init__(lottery_type, f"RandomForest_{lottery_type}")

        self.n_estimators = n_estimators
        self.random_state = random_state

        # 为每个号码位置创建独立的模型
        self.red_models = []
        self.blue_models = []

        # 特征缩放器
        self.scaler = StandardScaler()

        # 模型性能指标
        self.performance_metrics = {}

        self._initialize_models()

    def _initialize_models(self):
        """初始化模型"""
        self.red_models = []
        self.blue_models = []

        # 红球模型 (回归模型预测具体数值)
        for i in range(self.red_count):
            model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                random_state=self.random_state + i,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2
            )
            self.red_models.append(model)

        # 蓝球模型
        for i in range(self.blue_count):
            model = RandomForestRegressor(
                n_estimators=self.n_estimators,
                random_state=self.random_state + 100 + i,
                max_depth=8,
                min_samples_split=3,
                min_samples_leaf=2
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

            # 添加额外的技术特征
            df = self._add_technical_features(df)

            # 添加时间特征
            df = self._add_time_features(df)

            # 添加趋势特征
            df = self._add_trend_features(df)

            logger.info(f"特征准备完成，共 {len(df)} 条记录，{len(df.columns)} 个特征")
            return df

        except Exception as e:
            logger.error(f"特征准备失败: {e}")
            return pd.DataFrame()

    def _add_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加技术指标特征"""
        if len(df) < 2:
            return df

        # Moving statistics use the last observed draw (t), never label t+1.
        for window in [3, 5, 10]:
            if len(df) >= window:
                df[f'prev_red_sum_ma{window}'] = df['prev_red_sum'].rolling(window=window).mean()
                df[f'prev_red_mean_ma{window}'] = df['prev_red_mean'].rolling(window=window).mean()
                df[f'prev_blue_sum_ma{window}'] = df['prev_blue_sum'].rolling(window=window).mean()

        # 变化率
        df['prev_red_sum_change'] = df['prev_red_sum'].pct_change(fill_method=None)
        df['prev_red_mean_change'] = df['prev_red_mean'].pct_change(fill_method=None)
        df['prev_blue_sum_change'] = df['prev_blue_sum'].pct_change(fill_method=None)

        # 波动率 (标准差的滚动计算)
        for window in [5, 10]:
            if len(df) >= window:
                df[f'prev_red_sum_volatility{window}'] = df['prev_red_sum'].rolling(window=window).std()
                df[f'prev_red_mean_volatility{window}'] = df['prev_red_mean'].rolling(window=window).std()

        return df

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preserve next-draw calendar values, including unknown as -1."""
        return df

    def _add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加趋势特征"""
        if len(df) < 3:
            return df

        # 连续上升/下降趋势
        df['prev_red_sum_trend'] = (df['prev_red_sum'] > df['prev_red_sum'].shift(1)).astype(int)
        df['prev_red_mean_trend'] = (df['prev_red_mean'] > df['prev_red_mean'].shift(1)).astype(int)

        # 震荡指标
        for window in [3, 5]:
            if len(df) >= window:
                rolling_mean = df['prev_red_sum'].rolling(window=window).mean()
                rolling_std = df['prev_red_sum'].rolling(window=window).std()
                df[f'prev_red_sum_oscillator{window}'] = (
                    (df['prev_red_sum'] - rolling_mean) / rolling_std.where(rolling_std > 0, np.nan)
                ).fillna(0.0)

        return df

    def train(self, history_data: List[Dict]) -> bool:
        """Train on oldest samples and evaluate on a chronological holdout."""
        self.is_trained = False
        self.performance_metrics = {}
        self._initialize_models()
        try:
            logger.info(f"开始训练随机森林模型，数据量: {len(history_data)}")
            df = self.prepare_features(history_data)
            if df.empty or len(df) < 10:
                raise ValueError("训练数据不足")

            X, y = self.make_supervised_data(df)
            X_train, X_val, y_train, y_val = self.chronological_split(X, y)

            # Supervised preprocessing is fitted on the training partition only.
            X_train = self._remove_highly_correlated_features(X_train)
            X_val = X_val[X_train.columns]
            if X_train.empty or X_train.shape[1] == 0:
                raise ValueError("训练特征选择后为空")
            self.feature_columns = X_train.columns.tolist()
            self._assert_safe_feature_columns(self.feature_columns)
            self.scaler.fit(X_train)
            X_train_scaled = self.scaler.transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)

            red_scores = []
            for i in range(self.red_count):
                target_col = f'red_{i+1}'
                self.red_models[i].fit(X_train_scaled, y_train[target_col])
                val_pred = self.red_models[i].predict(X_val_scaled)
                score = float(mean_squared_error(y_val[target_col], val_pred))
                if not np.isfinite(score):
                    raise ValueError("红球验证MSE非有限值")
                red_scores.append(score)

            blue_scores = []
            for i in range(self.blue_count):
                target_col = f'blue_{i+1}'
                self.blue_models[i].fit(X_train_scaled, y_train[target_col])
                val_pred = self.blue_models[i].predict(X_val_scaled)
                score = float(mean_squared_error(y_val[target_col], val_pred))
                if not np.isfinite(score):
                    raise ValueError("蓝球验证MSE非有限值")
                blue_scores.append(score)

            if len(red_scores) != self.red_count or len(blue_scores) != self.blue_count:
                raise ValueError("并非所有号码位置均训练和评估成功")
            self.performance_metrics = {
                'red_avg_mse': float(np.mean(red_scores)),
                'blue_avg_mse': float(np.mean(blue_scores)),
                'training_samples': len(X_train),
                'validation_samples': len(X_val),
                'feature_count': len(self.feature_columns),
                'split_method': 'chronological_tail_20_percent',
                'preprocessing_fit_samples': len(X_train),
                'training_schema_version': TRAINING_SCHEMA_VERSION
            }
            self.is_trained = True
            logger.info("随机森林模型训练完成，红球平均MSE %.4f，蓝球平均MSE %.4f",
                        self.performance_metrics['red_avg_mse'],
                        self.performance_metrics['blue_avg_mse'])
            return True
        except Exception as e:
            self.is_trained = False
            logger.error(f"模型训练失败: {e}")
            return False

    def predict(self, recent_data: Optional[List[Dict]] = None) -> Dict:
        """Predict t+1 using only the latest already-drawn feature row."""
        try:
            if not self.is_trained:
                return self._error_result('模型未训练')
            if not recent_data:
                return self._error_result('缺少预测所需的历史数据')
            if len(recent_data) < 10:
                return self._error_result('随机森林推理至少需要10期已开奖数据')

            df = self.prepare_features(recent_data)
            if df.empty:
                return self._error_result('特征准备失败')
            latest_features = self._latest_feature_row(df)
            X_scaled = self.scaler.transform(latest_features)

            red_predictions = []
            for model in self.red_models:
                output = np.asarray(model.predict(X_scaled), dtype=float)
                if output.shape != (1,) or not np.isfinite(output[0]):
                    return self._error_result('随机森林红球模型输出无效')
                red_predictions.append(int(np.clip(round(output[0]), *self.red_range)))
            blue_predictions = []
            for model in self.blue_models:
                output = np.asarray(model.predict(X_scaled), dtype=float)
                if output.shape != (1,) or not np.isfinite(output[0]):
                    return self._error_result('随机森林蓝球模型输出无效')
                blue_predictions.append(int(np.clip(round(output[0]), *self.blue_range)))

            red_predictions = self._ensure_unique_numbers(
                red_predictions, self.red_range, self.red_count)
            blue_predictions = self._ensure_unique_numbers(
                blue_predictions, self.blue_range, self.blue_count)
            if not self.validate_prediction(red_predictions, blue_predictions):
                return self._fallback_result('随机森林预测结果验证失败')

            confidence = self._calculate_confidence(X_scaled)
            result = {
                'success': True,
                **self._model_result_metadata('random_forest'),
                'model_name': self.model_name,
                'lottery_type': self.lottery_type,
                'red_balls': sorted(red_predictions),
                'blue_balls': blue_predictions,
                'confidence': confidence,
                'prediction_time': pd.Timestamp.now().isoformat(),
                'based_on_period': df.iloc[-1]['source_period'],
                'performance_metrics': self.performance_metrics
            }
            logger.info("随机森林预测完成: %s, %s, 启发式评分 %.3f",
                        result['red_balls'], result['blue_balls'], confidence)
            return result
        except Exception as e:
            logger.error(f"预测失败: {e}")
            return self._error_result(str(e))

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
                # Deterministic nearest-number post-processing, not a random
                # fallback and not disguised as an independent model output.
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
            num = candidates[0]
            unique_predictions.append(num)
            used_numbers.add(num)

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

    def _calculate_confidence(self, X_scaled: np.ndarray) -> float:
        """计算预测置信度"""
        try:
            # 基于模型性能计算置信度
            red_confidence = 1 / (1 + self.performance_metrics.get('red_avg_mse', 1))
            blue_confidence = 1 / (1 + self.performance_metrics.get('blue_avg_mse', 1))

            # 综合置信度
            overall_confidence = (red_confidence + blue_confidence) / 2

            # Heuristic quality score only; it is not a win probability.
            confidence = min(1.0, max(0.0, overall_confidence))
            return round(confidence, 3)

        except Exception as e:
            logger.warning(f"置信度计算失败: {e}")
            return 0.0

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
            check_is_fitted(self.scaler)
            model_data = {
                'red_models': self.red_models,
                'blue_models': self.blue_models,
                'scaler': self.scaler,
                'feature_columns': list(self.feature_columns),
                'performance_metrics': self.performance_metrics,
                'lottery_type': self.lottery_type,
                'model_name': self.model_name,
                'is_trained': True,
                'target_columns': self._target_column_names(),
                'training_schema_version': TRAINING_SCHEMA_VERSION
            }
            joblib.dump(model_data, temporary)
            os.replace(temporary, filepath)
            logger.info(f"模型已保存到: {filepath}")
            return True
        except Exception as e:
            if os.path.exists(temporary):
                os.remove(temporary)
            logger.error(f"模型保存失败: {e}")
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
            scaler = model_data['scaler']
            feature_columns = model_data['feature_columns']
            target_columns = model_data.get('target_columns')
            metrics = model_data['performance_metrics']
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
            check_is_fitted(scaler)
            if int(getattr(scaler, 'n_features_in_', -1)) != len(feature_columns):
                raise ValueError("缩放器特征数量不匹配")

            self.red_models = red_models
            self.blue_models = blue_models
            self.scaler = scaler
            self.feature_columns = list(feature_columns)
            self.performance_metrics = metrics
            self.target_columns = list(target_columns)
            self.is_trained = True
            logger.info(f"模型已加载: {filepath}")
            return True
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            return False
