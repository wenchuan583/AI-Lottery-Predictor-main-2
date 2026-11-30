"""
LSTM预测器 - 基于LSTM神经网络的时间序列彩票预测
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
import logging
import joblib
import os

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from sklearn.preprocessing import MinMaxScaler
    TENSORFLOW_AVAILABLE = True
except Exception as e:
    TENSORFLOW_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("TensorFlow不可用，LSTM预测器不可用: %s", e)

from .base_predictor import BasePredictor, TRAINING_SCHEMA_VERSION

logger = logging.getLogger(__name__)


class LSTMPredictor(BasePredictor):
    """
    LSTM预测器
    使用长短期记忆网络进行时间序列彩票预测
    """

    def __init__(self, lottery_type: str, sequence_length: int = 20,
                 hidden_units: int = 50, num_layers: int = 2,
                 dropout_rate: float = 0.2, learning_rate: float = 0.001,
                 epochs: int = 100, batch_size: int = 32, random_state: int = 42):
        """
        初始化LSTM预测器

        Args:
            lottery_type: 彩票类型
            sequence_length: 序列长度（用多少期历史数据预测下一期）
            hidden_units: LSTM隐藏单元数
            num_layers: LSTM层数
            dropout_rate: Dropout比例
            learning_rate: 学习率
            epochs: 训练轮数
            batch_size: 批次大小
            random_state: 随机种子
        """
        super().__init__(lottery_type, f"LSTM_{lottery_type}")

        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow未安装，请先安装: pip install tensorflow")

        if not isinstance(sequence_length, int) or sequence_length < 1:
            raise ValueError("sequence_length 必须为正整数")
        if not isinstance(hidden_units, int) or hidden_units < 2:
            raise ValueError("hidden_units 必须至少为2")
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers 必须为正整数")
        self.sequence_length = sequence_length
        self.hidden_units = hidden_units
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

        # 设置随机种子
        tf.random.set_seed(random_state)
        np.random.seed(random_state)

        # 模型和数据缩放器
        self.red_model = None
        self.blue_model = None
        self.red_scaler = MinMaxScaler()
        self.blue_scaler = MinMaxScaler()

        # 模型性能指标
        self.performance_metrics = {}

        # 训练历史
        self.training_history = {}

    def prepare_features(self, history_data: List[Dict]) -> pd.DataFrame:
        """Return oldest-first observed draws used to build t -> t+1 sequences."""
        try:
            features = []
            for data in self._normalize_history(history_data):
                red_balls, blue_balls = self.extract_numbers_from_data(data)
                feature_dict = {
                    'period': data.get('period', ''),
                    'date': data.get('date', ''),
                }
                for i, num in enumerate(red_balls):
                    feature_dict[f'red_{i+1}'] = num
                for i, num in enumerate(blue_balls):
                    feature_dict[f'blue_{i+1}'] = num
                features.append(feature_dict)

            df = pd.DataFrame(features)
            logger.info(f"LSTM特征准备完成，共 {len(df)} 条记录，{len(df.columns)} 个特征")
            return df
        except Exception as e:
            logger.error(f"LSTM特征准备失败: {e}")
            return pd.DataFrame()

    def _create_sequences(self, data: np.ndarray, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        创建时间序列数据

        Args:
            data: 原始数据
            sequence_length: 序列长度

        Returns:
            (X, y) 序列数据和标签
        """
        X, y = [], []

        for i in range(sequence_length, len(data)):
            X.append(data[i-sequence_length:i])
            y.append(data[i])

        return np.array(X), np.array(y)

    def _build_model(self, input_shape: tuple, output_dim: int) -> Sequential:
        """
        构建LSTM模型

        Args:
            input_shape: 输入形状 (sequence_length, features)
            output_dim: 输出维度

        Returns:
            编译后的模型
        """
        model = Sequential()

        # 第一层LSTM
        model.add(LSTM(
            units=self.hidden_units,
            return_sequences=True if self.num_layers > 1 else False,
            input_shape=input_shape
        ))
        model.add(BatchNormalization())
        model.add(Dropout(self.dropout_rate))

        # 中间LSTM层
        for i in range(1, self.num_layers - 1):
            model.add(LSTM(
                units=self.hidden_units,
                return_sequences=True
            ))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))

        # 最后一层LSTM（如果有多层）
        if self.num_layers > 1:
            model.add(LSTM(units=self.hidden_units))
            model.add(BatchNormalization())
            model.add(Dropout(self.dropout_rate))

        # 输出层
        model.add(Dense(units=self.hidden_units // 2, activation='relu'))
        model.add(Dropout(self.dropout_rate / 2))
        model.add(Dense(units=output_dim, activation='linear'))

        # 编译模型
        optimizer = Adam(learning_rate=self.learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae']
        )

        return model

    def train(self, history_data: List[Dict]) -> bool:
        """
        训练LSTM模型

        Args:
            history_data: 历史开奖数据

        Returns:
            训练是否成功
        """
        self.is_trained = False
        self.performance_metrics = {}
        self.red_model = None
        self.blue_model = None
        self.feature_columns = []
        self.red_scaler = MinMaxScaler()
        self.blue_scaler = MinMaxScaler()
        try:
            logger.info(f"开始训练LSTM模型，数据量: {len(history_data)}")

            # 准备特征
            df = self.prepare_features(history_data)

            if df.empty or len(df) < self.sequence_length + 10:
                logger.error(f"LSTM训练数据不足（至少需要{self.sequence_length + 10}条记录）")
                return False

            # 分离红球和蓝球数据
            red_columns = [f'red_{i+1}' for i in range(self.red_count)]
            blue_columns = [f'blue_{i+1}' for i in range(self.blue_count)]

            red_data = df[red_columns].to_numpy(dtype=float)
            blue_data = df[blue_columns].to_numpy(dtype=float)

            # The final observed draw is inference-only. Exclude it from both
            # training and validation labels, then split before fitting scalers.
            supervised_count = len(df) - 1
            val_size = max(1, supervised_count // 5)
            split_at = supervised_count - val_size
            train_sequence_count = split_at - self.sequence_length
            if train_sequence_count < 5 or val_size < 1:
                logger.error("按时间切分后的序列数据不足")
                return False
            self.red_scaler.fit(red_data[:split_at])
            self.blue_scaler.fit(blue_data[:split_at])
            red_data_scaled = self.red_scaler.transform(red_data[:supervised_count])
            blue_data_scaled = self.blue_scaler.transform(blue_data[:supervised_count])
            X_red, y_red = self._create_sequences(red_data_scaled, self.sequence_length)
            X_blue, y_blue = self._create_sequences(blue_data_scaled, self.sequence_length)

            # 训练红球模型
            logger.info("训练红球LSTM模型...")
            self.red_model = self._build_model(
                input_shape=(self.sequence_length, self.red_count),
                output_dim=self.red_count
            )

            def make_callbacks():
                return [
                    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
                    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
                ]

            # Sequences are split oldest-first without shuffling.
            X_red_train, X_red_val = X_red[:train_sequence_count], X_red[train_sequence_count:]
            y_red_train, y_red_val = y_red[:train_sequence_count], y_red[train_sequence_count:]

            red_history = self.red_model.fit(
                X_red_train, y_red_train,
                validation_data=(X_red_val, y_red_val),
                epochs=self.epochs,
                batch_size=self.batch_size,
                callbacks=make_callbacks(),
                verbose=0
            )

            # 训练蓝球模型
            logger.info("训练蓝球LSTM模型...")
            self.blue_model = self._build_model(
                input_shape=(self.sequence_length, self.blue_count),
                output_dim=self.blue_count
            )

            X_blue_train, X_blue_val = X_blue[:train_sequence_count], X_blue[train_sequence_count:]
            y_blue_train, y_blue_val = y_blue[:train_sequence_count], y_blue[train_sequence_count:]

            blue_history = self.blue_model.fit(
                X_blue_train, y_blue_train,
                validation_data=(X_blue_val, y_blue_val),
                epochs=self.epochs,
                batch_size=self.batch_size,
                callbacks=make_callbacks(),
                verbose=0
            )

            # 保存训练历史
            self.training_history = {
                'red_loss': red_history.history['loss'],
                'red_val_loss': red_history.history['val_loss'],
                'blue_loss': blue_history.history['loss'],
                'blue_val_loss': blue_history.history['val_loss']
            }

            # 评估模型
            red_val_loss = float(min(red_history.history['val_loss']))
            blue_val_loss = float(min(blue_history.history['val_loss']))
            if not np.isfinite(red_val_loss) or not np.isfinite(blue_val_loss):
                raise ValueError("LSTM验证损失非有限值")

            self.feature_columns = red_columns + blue_columns
            self.target_columns = self._target_column_names()
            self.performance_metrics = {
                'red_val_loss': red_val_loss,
                'blue_val_loss': blue_val_loss,
                'red_epochs_trained': len(red_history.history['loss']),
                'blue_epochs_trained': len(blue_history.history['loss']),
                'training_samples': len(X_red_train),
                'validation_samples': len(X_red_val),
                'sequence_length': self.sequence_length,
                'split_method': 'chronological_tail_20_percent',
                'preprocessing_fit_samples': split_at,
                'training_schema_version': TRAINING_SCHEMA_VERSION
            }

            self.is_trained = True
            logger.info(f"LSTM模型训练完成，红球验证损失: {red_val_loss:.4f}, "
                       f"蓝球验证损失: {blue_val_loss:.4f}")

            return True

        except Exception as e:
            logger.error(f"LSTM模型训练失败: {e}")
            return False

    def predict(self, recent_data: Optional[List[Dict]] = None) -> Dict:
        """
        进行LSTM预测

        Args:
            recent_data: 最近的历史数据

        Returns:
            预测结果字典
        """
        try:
            if not self.is_trained or self.red_model is None or self.blue_model is None:
                return self._error_result('LSTM模型未训练')

            if not recent_data or len(recent_data) < self.sequence_length:
                return self._error_result(f'LSTM预测需要至少{self.sequence_length}期历史数据')

            # 准备预测特征
            df = self.prepare_features(recent_data)

            if df.empty or len(df) < self.sequence_length:
                return self._error_result('LSTM特征准备失败或数据不足')

            # 获取最后sequence_length期的数据
            red_columns = [f'red_{i+1}' for i in range(self.red_count)]
            blue_columns = [f'blue_{i+1}' for i in range(self.blue_count)]

            red_sequence = df[red_columns].iloc[-self.sequence_length:].values
            blue_sequence = df[blue_columns].iloc[-self.sequence_length:].values

            # 数据标准化
            red_sequence_scaled = self.red_scaler.transform(red_sequence)
            blue_sequence_scaled = self.blue_scaler.transform(blue_sequence)

            # 重塑为LSTM输入格式
            X_red = red_sequence_scaled.reshape(1, self.sequence_length, self.red_count)
            X_blue = blue_sequence_scaled.reshape(1, self.sequence_length, self.blue_count)

            # 进行预测
            red_pred_scaled = np.asarray(self.red_model.predict(X_red, verbose=0), dtype=float)
            blue_pred_scaled = np.asarray(self.blue_model.predict(X_blue, verbose=0), dtype=float)
            if (red_pred_scaled.shape != (1, self.red_count) or
                    blue_pred_scaled.shape != (1, self.blue_count) or
                    not np.isfinite(red_pred_scaled).all() or
                    not np.isfinite(blue_pred_scaled).all()):
                return self._error_result('LSTM模型输出无效')

            # 反标准化
            red_pred = self.red_scaler.inverse_transform(red_pred_scaled)[0]
            blue_pred = self.blue_scaler.inverse_transform(blue_pred_scaled)[0]

            # 处理预测结果
            red_predictions = []
            for pred in red_pred:
                pred = max(self.red_range[0], min(self.red_range[1], round(pred)))
                red_predictions.append(int(pred))

            blue_predictions = []
            for pred in blue_pred:
                pred = max(self.blue_range[0], min(self.blue_range[1], round(pred)))
                blue_predictions.append(int(pred))

            # 确保号码唯一性
            red_predictions = self._ensure_unique_numbers(
                red_predictions, self.red_range, self.red_count
            )
            blue_predictions = self._ensure_unique_numbers(
                blue_predictions, self.blue_range, self.blue_count
            )

            # 验证预测结果
            if not self.validate_prediction(red_predictions, blue_predictions):
                return self._fallback_result('LSTM预测结果验证失败')

            # 计算置信度
            confidence = self._calculate_confidence(red_pred_scaled, blue_pred_scaled)

            result = {
                'success': True,
                **self._model_result_metadata('lstm'),
                'model_name': self.model_name,
                'lottery_type': self.lottery_type,
                'red_balls': sorted(red_predictions),
                'blue_balls': blue_predictions,
                'confidence': confidence,
                'prediction_time': pd.Timestamp.now().isoformat(),
                'based_on_period': df.iloc[-1]['period'],
                'performance_metrics': self.performance_metrics,
                'sequence_used': self.sequence_length
            }

            logger.info(f"LSTM预测完成: 红球 {result['red_balls']}, 蓝球 {result['blue_balls']}, "
                       f"置信度 {confidence:.3f}")

            return result

        except Exception as e:
            logger.error(f"LSTM预测失败: {e}")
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

    def _calculate_confidence(self, red_pred_scaled: np.ndarray,
                            blue_pred_scaled: np.ndarray) -> float:
        """计算LSTM预测置信度"""
        try:
            # 基于预测结果的方差计算置信度
            red_variance = np.var(red_pred_scaled)
            blue_variance = np.var(blue_pred_scaled)

            # 方差越小，置信度越高
            red_confidence = 1 / (1 + red_variance)
            blue_confidence = 1 / (1 + blue_variance)

            # 综合置信度
            overall_confidence = (red_confidence + blue_confidence) / 2

            # 基于训练损失调整置信度
            if 'red_val_loss' in self.performance_metrics:
                loss_factor = 1 / (1 + self.performance_metrics['red_val_loss'] +
                                 self.performance_metrics['blue_val_loss'])
                overall_confidence = (overall_confidence + loss_factor) / 2

            return round(min(1.0, max(0.0, overall_confidence)), 3)

        except Exception as e:
            logger.warning(f"LSTM置信度计算失败: {e}")
            return 0.0

    def save_model(self, filepath: str) -> bool:
        """Persist the network, scalers and metadata as one validated bundle."""
        directory = os.path.dirname(os.path.abspath(filepath))
        basename = os.path.basename(filepath)
        red_path = os.path.join(directory, f"{basename}_red_model.h5")
        blue_path = os.path.join(directory, f"{basename}_blue_model.h5")
        red_temp = f"{red_path}.tmp.h5"
        blue_temp = f"{blue_path}.tmp.h5"
        metadata_temp = f"{filepath}.tmp"
        try:
            if not self.is_trained or self.red_model is None or self.blue_model is None:
                raise ValueError("不能保存未训练或文件不完整的LSTM模型")
            os.makedirs(directory, exist_ok=True)
            self.red_model.save(red_temp)
            self.blue_model.save(blue_temp)
            model_data = {
                'red_scaler': self.red_scaler,
                'blue_scaler': self.blue_scaler,
                'performance_metrics': self.performance_metrics,
                'training_history': self.training_history,
                'lottery_type': self.lottery_type,
                'model_name': self.model_name,
                'is_trained': True,
                'feature_columns': self._target_column_names(),
                'target_columns': self._target_column_names(),
                'training_schema_version': TRAINING_SCHEMA_VERSION,
                'hyperparameters': {
                    'sequence_length': self.sequence_length,
                    'hidden_units': self.hidden_units,
                    'num_layers': self.num_layers,
                    'dropout_rate': self.dropout_rate,
                    'learning_rate': self.learning_rate,
                    'epochs': self.epochs,
                    'batch_size': self.batch_size,
                    'random_state': self.random_state
                },
                'model_paths': {
                    'red_model': os.path.basename(red_path),
                    'blue_model': os.path.basename(blue_path)
                }
            }
            joblib.dump(model_data, metadata_temp)
            os.replace(red_temp, red_path)
            os.replace(blue_temp, blue_path)
            os.replace(metadata_temp, filepath)
            logger.info(f"LSTM模型已保存到: {filepath}")
            return True
        except Exception as e:
            for path in (red_temp, blue_temp, metadata_temp):
                if os.path.exists(path):
                    os.remove(path)
            logger.error(f"LSTM模型保存失败: {e}")
            return False

    def load_model(self, filepath: str) -> bool:
        """Load and validate every sidecar before publishing the model."""
        try:
            from sklearn.utils.validation import check_is_fitted
            if not os.path.isfile(filepath):
                raise FileNotFoundError(filepath)
            model_data = joblib.load(filepath)
            if model_data.get('training_schema_version') != TRAINING_SCHEMA_VERSION:
                raise ValueError("旧版LSTM模型可能包含泄漏缩放，拒绝加载，请重新训练")
            if model_data.get('lottery_type') != self.lottery_type:
                raise ValueError("模型彩票类型不匹配")
            if model_data.get('model_name') != self.model_name or model_data.get('is_trained') is not True:
                raise ValueError("模型标识或训练状态无效")
            directory = os.path.dirname(os.path.abspath(filepath))
            red_path = os.path.join(directory, os.path.basename(model_data['model_paths']['red_model']))
            blue_path = os.path.join(directory, os.path.basename(model_data['model_paths']['blue_model']))
            if not os.path.isfile(red_path) or not os.path.isfile(blue_path):
                raise ValueError("LSTM模型文件不完整")
            red_model = load_model(red_path)
            blue_model = load_model(blue_path)
            red_scaler = model_data['red_scaler']
            blue_scaler = model_data['blue_scaler']
            hyperparams = model_data.get('hyperparameters', {})
            sequence_length = int(hyperparams.get('sequence_length', self.sequence_length))
            if sequence_length < 1:
                raise ValueError("LSTM序列长度无效")
            if red_model.input_shape != (None, sequence_length, self.red_count):
                raise ValueError("LSTM红球模型输入形状不匹配")
            if blue_model.input_shape != (None, sequence_length, self.blue_count):
                raise ValueError("LSTM蓝球模型输入形状不匹配")
            if tuple(red_model.output_shape) != (None, self.red_count):
                raise ValueError("LSTM红球模型输出形状不匹配")
            if tuple(blue_model.output_shape) != (None, self.blue_count):
                raise ValueError("LSTM蓝球模型输出形状不匹配")
            check_is_fitted(red_scaler)
            check_is_fitted(blue_scaler)
            if red_scaler.n_features_in_ != self.red_count or blue_scaler.n_features_in_ != self.blue_count:
                raise ValueError("LSTM缩放器特征数量不匹配")
            if model_data.get('feature_columns') != self._target_column_names():
                raise ValueError("LSTM特征列无效")
            if model_data.get('target_columns') != self._target_column_names():
                raise ValueError("LSTM标签列无效")
            if not isinstance(model_data.get('performance_metrics'), dict):
                raise ValueError("LSTM性能指标无效")

            self.red_model = red_model
            self.blue_model = blue_model
            self.red_scaler = red_scaler
            self.blue_scaler = blue_scaler
            self.performance_metrics = model_data['performance_metrics']
            self.training_history = model_data['training_history']
            self.feature_columns = list(model_data['feature_columns'])
            self.target_columns = list(model_data['target_columns'])
            self.sequence_length = sequence_length
            self.hidden_units = int(hyperparams.get('hidden_units', self.hidden_units))
            self.num_layers = int(hyperparams.get('num_layers', self.num_layers))
            self.dropout_rate = float(hyperparams.get('dropout_rate', self.dropout_rate))
            self.learning_rate = float(hyperparams.get('learning_rate', self.learning_rate))
            self.epochs = int(hyperparams.get('epochs', self.epochs))
            self.batch_size = int(hyperparams.get('batch_size', self.batch_size))
            self.random_state = int(hyperparams.get('random_state', self.random_state))
            self.is_trained = True
            logger.info(f"LSTM模型已加载: {filepath}")
            return True
        except Exception as e:
            logger.error(f"LSTM模型加载失败: {e}")
            return False
