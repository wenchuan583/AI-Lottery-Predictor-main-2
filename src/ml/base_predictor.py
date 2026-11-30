"""
基础预测器 - 所有预测模型的基类
增强版本：支持特征缓存、性能监控和自适应优化
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
import hashlib
import json
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
import time

logger = logging.getLogger(__name__)

# Schema 3 rejects all earlier artefacts, including models trained with the
# inconsistent window-relative sequence feature.
TRAINING_SCHEMA_VERSION = 3
METADATA_COLUMNS = {
    'period', 'date', 'source_period', 'source_date', 'target_period', 'target_date'
}
TARGET_DERIVED_FEATURE_PATTERN = re.compile(
    r'^(?:(?:target|next|future|current|label)_)?(?:red|blue)_'
    r'(?:sum|mean|std|range|odd_count|even_count|big_count|small_count|'
    r'consecutive_count|hot_count|cold_count)(?:_|$)'
)


def sort_history_data(history_data: List[Dict]) -> List[Dict]:
    """Return history oldest-first without mutating the caller's list.

    Numeric lottery periods are preferred when available (also works for
    five-digit DLT periods). Otherwise ISO draw dates are used. Records that
    cannot be ordered are placed last and must be rejected by model validation.
    """
    records = list(history_data or [])

    def period_number(data):
        value = str(data.get('period', '')).strip()
        return int(value) if value.isdigit() else None

    def date_timestamp(data):
        try:
            value = data.get('date') or data.get('draw_date')
            if value is None or str(value).strip() == '':
                return None
            parsed = pd.Timestamp(value)
            return None if pd.isna(parsed) else parsed.value
        except Exception:
            return None

    periods = [period_number(data) for data in records]
    dates = [date_timestamp(data) for data in records]
    use_periods = bool(records) and all(value is not None for value in periods)
    use_dates = bool(records) and all(value is not None for value in dates)

    def key(item):
        index, data = item
        period = periods[index]
        date = dates[index]
        if use_periods:
            return (0, period, date if date is not None else 0, index)
        if use_dates:
            return (0, date, period if period is not None else 0, index)
        if period is not None:
            return (0, period, date if date is not None else 0, index)
        if date is not None:
            return (1, date, 0, index)
        return (2, 0, 0, str(data.get('period', '')))

    return [data for _, data in sorted(enumerate(records), key=key)]


class BasePredictor(ABC):
    """
    预测器基类，定义所有预测模型的通用接口
    """

    def __init__(self, lottery_type: str, model_name: str):
        """
        初始化预测器

        Args:
            lottery_type: 彩票类型 ('双色球' 或 '大乐透')
            model_name: 模型名称
        """
        self.lottery_type = lottery_type
        self.model_name = model_name
        self.is_trained = False
        self.feature_columns = []
        self.target_columns = []

        # 性能优化配置
        self.feature_cache = {}  # 特征缓存
        self.cache_max_size = 50
        self.performance_metrics = {
            'training_time': 0,
            'prediction_time': 0,
            'accuracy_history': [],
            'last_updated': None
        }

        # 自适应配置
        self.adaptive_threshold = 0.1  # 自适应阈值
        self.min_confidence = 0.0
        self.feature_importance_cache = {}

        # 设置彩票规则
        self._setup_lottery_rules()

    def _setup_lottery_rules(self):
        """设置彩票规则"""
        if self.lottery_type == '双色球':
            self.red_range = (1, 33)
            self.blue_range = (1, 16)
            self.red_count = 6
            self.blue_count = 1
        elif self.lottery_type == '大乐透':
            self.red_range = (1, 35)
            self.blue_range = (1, 12)
            self.red_count = 5
            self.blue_count = 2
        else:
            raise ValueError(f"不支持的彩票类型: {self.lottery_type}")

    @abstractmethod
    def prepare_features(self, history_data: List[Dict]) -> pd.DataFrame:
        """
        准备特征数据

        Args:
            history_data: 历史开奖数据

        Returns:
            特征DataFrame
        """
        pass

    @abstractmethod
    def train(self, history_data: List[Dict]) -> bool:
        """
        训练模型

        Args:
            history_data: 历史开奖数据

        Returns:
            训练是否成功
        """
        pass

    @abstractmethod
    def predict(self, recent_data: Optional[List[Dict]] = None) -> Dict:
        """
        进行预测

        Args:
            recent_data: 最近的历史数据（可选）

        Returns:
            预测结果字典
        """
        pass

    def extract_numbers_from_data(self, data: Dict) -> Tuple[List[int], List[int]]:
        """
        从开奖数据中提取号码

        Args:
            data: 开奖数据字典

        Returns:
            (红球号码列表, 蓝球号码列表)
        """
        try:
            if 'numbers' in data:
                numbers = data['numbers']
            elif 'numbers_data' in data:
                numbers = data['numbers_data']
            else:
                raise ValueError("数据中未找到开奖号码")

            if self.lottery_type == '双色球':
                red_balls = numbers.get('red_balls', numbers.get('red', []))
                blue_balls = numbers.get('blue_balls', numbers.get('blue', []))
            else:  # 大乐透
                red_balls = numbers.get('front_area', numbers.get('front', []))
                blue_balls = numbers.get('back_area', numbers.get('back', []))

            # Ball positions must be stable across records; lottery balls are
            # sets, so use canonical ascending positions.
            red_balls = sorted(int(num) for num in red_balls)
            blue_balls = sorted(int(num) for num in blue_balls)
            return red_balls, blue_balls

        except Exception as e:
            logger.error(f"提取号码失败: {e}")
            return [], []

    def validate_prediction(self, red_balls: List[int], blue_balls: List[int]) -> bool:
        """
        验证预测结果是否符合彩票规则

        Args:
            red_balls: 红球号码
            blue_balls: 蓝球号码

        Returns:
            是否有效
        """
        # 检查红球
        if len(red_balls) != self.red_count:
            return False
        if not all(self.red_range[0] <= num <= self.red_range[1] for num in red_balls):
            return False
        if len(set(red_balls)) != len(red_balls):  # 检查重复
            return False

        # 检查蓝球
        if len(blue_balls) != self.blue_count:
            return False
        if not all(self.blue_range[0] <= num <= self.blue_range[1] for num in blue_balls):
            return False
        if len(set(blue_balls)) != len(blue_balls):  # 检查重复
            return False

        return True

    def _normalize_history(self, history_data: List[Dict]) -> List[Dict]:
        """Validate, de-duplicate and chronologically order draw records."""
        ordered = sort_history_data(history_data)
        normalized = []
        seen_draws = set()
        seen_periods = {}
        all_periods = all(str(data.get('period', '')).strip().isdigit() for data in ordered)
        all_dates = all(
            not pd.isna(pd.to_datetime(data.get('date') or data.get('draw_date'), errors='coerce'))
            for data in ordered
        )
        if ordered and not (all_periods or all_dates):
            raise ValueError("历史记录必须具有统一且可解析的期号或日期顺序")

        for data in ordered:
            period = str(data.get('period', '')).strip()
            date = str(data.get('date') or data.get('draw_date') or '').strip()
            if not period and not date:
                raise ValueError("开奖记录缺少可排序的期号或日期")
            red_balls, blue_balls = self.extract_numbers_from_data(data)
            if not self.validate_prediction(red_balls, blue_balls):
                raise ValueError(f"无效开奖记录: {period or date}")

            signature = (period, date, tuple(red_balls), tuple(blue_balls))
            if signature in seen_draws:
                continue
            if period and period in seen_periods:
                if seen_periods[period] != signature[2:]:
                    raise ValueError(f"同一期号存在冲突开奖数据: {period}")
                continue
            if period:
                seen_periods[period] = signature[2:]

            record = dict(data)
            record['period'] = period
            record['date'] = date
            normalized.append(record)

        return normalized

    def calculate_features(self, history_data: List[Dict]) -> pd.DataFrame:
        """Build causal features at t and labels for the next draw t+1.

        A row may only use draws up to its ``source_period``. The ``red_*``
        and ``blue_*`` columns are labels copied from t+1, never input
        features. The final row has no label and is used for inference.
        """
        history = self._normalize_history(history_data)
        rows = []
        red_freq = {num: 0 for num in range(self.red_range[0], self.red_range[1] + 1)}
        blue_freq = {num: 0 for num in range(self.blue_range[0], self.blue_range[1] + 1)}

        for i, data in enumerate(history):
            red_balls, blue_balls = self.extract_numbers_from_data(data)
            for num in red_balls:
                red_freq[num] += 1
            for num in blue_balls:
                blue_freq[num] += 1

            next_data = history[i + 1] if i + 1 < len(history) else None
            target_date = next_data.get('date', '') if next_data else ''
            feature_dict = {
                'period': next_data.get('period', '') if next_data else '',
                'date': target_date,
                'source_period': data.get('period', ''),
                'source_date': data.get('date', ''),
                'target_period': next_data.get('period', '') if next_data else '',
                'target_date': target_date,
                'history_count': i + 1,
            }

            # Last observed draw, explicitly named as historical (t) data.
            for j, num in enumerate(red_balls):
                feature_dict[f'prev_red_{j+1}'] = num
            for j, num in enumerate(blue_balls):
                feature_dict[f'prev_blue_{j+1}'] = num
            for name, value in self._calculate_statistical_features(red_balls, blue_balls).items():
                feature_dict[f'prev_{name}'] = value

            # Expanding frequencies use only draws 1..t.
            for num, count in red_freq.items():
                feature_dict[f'red_frequency_{num}'] = count / (i + 1)
            for num, count in blue_freq.items():
                feature_dict[f'blue_frequency_{num}'] = count / (i + 1)

            red_expected = (i + 1) * self.red_count / len(red_freq)
            blue_expected = (i + 1) * self.blue_count / len(blue_freq)
            feature_dict['history_red_hot_count'] = sum(count > red_expected for count in red_freq.values())
            feature_dict['history_red_cold_count'] = sum(count < red_expected for count in red_freq.values())
            feature_dict['history_blue_hot_count'] = sum(count > blue_expected for count in blue_freq.values())
            feature_dict['history_blue_cold_count'] = sum(count < blue_expected for count in blue_freq.values())
            feature_dict['red_avg_frequency'] = float(np.mean(list(red_freq.values())))
            feature_dict['blue_avg_frequency'] = float(np.mean(list(blue_freq.values())))

            # Calendar information belongs to the scheduled next draw and is
            # known before its numbers are drawn.
            parsed_date = pd.to_datetime(target_date, errors='coerce')
            feature_dict['weekday'] = parsed_date.day_of_week if not pd.isna(parsed_date) else -1
            feature_dict['month'] = parsed_date.month if not pd.isna(parsed_date) else -1
            feature_dict['quarter'] = parsed_date.quarter if not pd.isna(parsed_date) else -1
            feature_dict['is_weekend'] = int(feature_dict['weekday'] >= 5)

            if i > 0:
                previous_date = pd.to_datetime(history[i - 1].get('date', ''), errors='coerce')
                source_date = pd.to_datetime(data.get('date', ''), errors='coerce')
                feature_dict['days_since_previous_draw'] = (
                    (source_date - previous_date).days
                    if not pd.isna(source_date) and not pd.isna(previous_date) else -1
                )
            else:
                feature_dict['days_since_previous_draw'] = -1

            # Strict t -> t+1 supervision labels.
            if next_data:
                next_red, next_blue = self.extract_numbers_from_data(next_data)
                for j, num in enumerate(next_red):
                    feature_dict[f'red_{j+1}'] = num
                for j, num in enumerate(next_blue):
                    feature_dict[f'blue_{j+1}'] = num
            else:
                for j in range(self.red_count):
                    feature_dict[f'red_{j+1}'] = np.nan
                for j in range(self.blue_count):
                    feature_dict[f'blue_{j+1}'] = np.nan

            rows.append(feature_dict)

        return pd.DataFrame(rows)

    def _calculate_statistical_features(self, red_balls: List[int], blue_balls: List[int]) -> Dict:
        """计算统计特征"""
        features = {}

        # 红球统计
        features['red_sum'] = sum(red_balls)
        features['red_mean'] = np.mean(red_balls)
        features['red_std'] = np.std(red_balls)
        features['red_range'] = max(red_balls) - min(red_balls)
        features['red_odd_count'] = sum(1 for num in red_balls if num % 2 == 1)
        features['red_even_count'] = sum(1 for num in red_balls if num % 2 == 0)

        # 大小比例 (以中位数为界)
        red_mid = (self.red_range[0] + self.red_range[1]) // 2
        features['red_big_count'] = sum(1 for num in red_balls if num > red_mid)
        features['red_small_count'] = sum(1 for num in red_balls if num <= red_mid)

        # 连号统计
        sorted_reds = sorted(red_balls)
        consecutive_count = 0
        for i in range(len(sorted_reds) - 1):
            if sorted_reds[i+1] - sorted_reds[i] == 1:
                consecutive_count += 1
        features['red_consecutive_count'] = consecutive_count

        # 蓝球统计
        features['blue_sum'] = sum(blue_balls)
        features['blue_mean'] = np.mean(blue_balls)
        if len(blue_balls) > 1:
            features['blue_std'] = np.std(blue_balls)
            features['blue_range'] = max(blue_balls) - min(blue_balls)
        else:
            features['blue_std'] = 0
            features['blue_range'] = 0

        return features

    def _calculate_frequency_features(self, red_balls: List[int], blue_balls: List[int],
                                    history_data: List[Dict]) -> Dict:
        """Compute frequencies from past draws only.

        The ball arguments remain for API compatibility but are deliberately
        not inspected; inspecting the target draw would leak its numbers.
        """
        del red_balls, blue_balls
        features = {}
        red_freq = {num: 0 for num in range(self.red_range[0], self.red_range[1] + 1)}
        blue_freq = {num: 0 for num in range(self.blue_range[0], self.blue_range[1] + 1)}
        history = self._normalize_history(history_data)

        for data in history:
            hist_red, hist_blue = self.extract_numbers_from_data(data)
            for num in hist_red:
                red_freq[num] += 1
            for num in hist_blue:
                blue_freq[num] += 1

        features['red_avg_freq'] = float(np.mean(list(red_freq.values())))
        features['blue_avg_freq'] = float(np.mean(list(blue_freq.values())))

        # 冷热号特征
        total_periods = len(history)
        if total_periods > 0:
            red_avg_appear = total_periods * self.red_count / (self.red_range[1] - self.red_range[0] + 1)
            blue_avg_appear = total_periods * self.blue_count / (self.blue_range[1] - self.blue_range[0] + 1)

            features['history_red_hot_count'] = sum(count > red_avg_appear for count in red_freq.values())
            features['history_red_cold_count'] = sum(count < red_avg_appear for count in red_freq.values())
            features['history_blue_hot_count'] = sum(count > blue_avg_appear for count in blue_freq.values())
            features['history_blue_cold_count'] = sum(count < blue_avg_appear for count in blue_freq.values())

        return features

    def _target_column_names(self) -> List[str]:
        return ([f'red_{i+1}' for i in range(self.red_count)] +
                [f'blue_{i+1}' for i in range(self.blue_count)])

    def _assert_safe_feature_columns(self, feature_columns: List[str]) -> None:
        forbidden = METADATA_COLUMNS | set(self._target_column_names())
        unsafe = [col for col in feature_columns
                  if col in forbidden or TARGET_DERIVED_FEATURE_PATTERN.match(col)]
        if unsafe:
            raise ValueError(f"特征包含目标列或当期开奖派生列: {unsafe}")

    def make_supervised_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split a causal feature frame into finite X and next-draw labels y."""
        if df.empty:
            raise ValueError("特征数据为空")
        target_columns = self._target_column_names()
        missing_targets = [col for col in target_columns if col not in df.columns]
        if missing_targets:
            raise ValueError(f"缺少下一期标签列: {missing_targets}")

        feature_columns = [col for col in df.columns
                           if col not in METADATA_COLUMNS and col not in target_columns]
        self._assert_safe_feature_columns(feature_columns)
        X = df[feature_columns].apply(pd.to_numeric, errors='coerce')
        y = df[target_columns].apply(pd.to_numeric, errors='coerce')
        valid = y.notna().all(axis=1) & np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
        X = X.loc[valid].reset_index(drop=True)
        y = y.loc[valid].reset_index(drop=True)
        if X.empty:
            raise ValueError("没有完整的 t -> t+1 监督训练样本")
        self.target_columns = target_columns
        return X, y

    @staticmethod
    def chronological_split(X: pd.DataFrame, y: pd.DataFrame,
                            validation_fraction: float = 0.2,
                            min_train: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame,
                                                        pd.DataFrame, pd.DataFrame]:
        """Split a time series oldest-first; no shuffling is performed."""
        if not 0 < validation_fraction < 1:
            raise ValueError("validation_fraction 必须在 (0, 1) 内")
        if len(X) != len(y):
            raise ValueError("特征和标签行数不一致")
        val_size = max(1, int(len(X) * validation_fraction))
        split_at = len(X) - val_size
        if split_at < min_train:
            raise ValueError("按时间切分后的训练数据不足")
        return (X.iloc[:split_at].copy(), X.iloc[split_at:].copy(),
                y.iloc[:split_at].copy(), y.iloc[split_at:].copy())

    def _latest_feature_row(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_columns:
            raise ValueError("模型没有训练时的特征列信息")
        missing = [col for col in self.feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"推理特征缺失: {missing}")
        latest = df[self.feature_columns].iloc[-1:].apply(pd.to_numeric, errors='coerce')
        if not np.isfinite(latest.to_numpy(dtype=float)).all():
            raise ValueError("最新一期推理特征包含缺失或非有限值")
        return latest

    def _model_result_metadata(self, method: str) -> Dict:
        return {
            'method': method,
            'model_prediction': True,
            'is_fallback': False,
            'confidence_semantics': 'heuristic_model_score_not_win_probability',
            'disclaimer': '彩票开奖具有随机性，模型输出不保证中奖。'
        }

    def _error_result(self, error: str, method: str = 'model_error') -> Dict:
        return {
            'success': False,
            'error': error,
            'method': method,
            'model_prediction': False,
            'is_fallback': False,
            'model_name': self.model_name,
            'confidence': None,
            'confidence_semantics': 'not_applicable_error'
        }

    def _fallback_result(self, error: str) -> Dict:
        """Return an explicitly failed random fallback, never a model success."""
        red_balls, blue_balls = self._generate_random_numbers()
        return {
            'success': False,
            'error': error,
            'method': 'random_fallback',
            'model_prediction': False,
            'is_fallback': True,
            'model_name': 'RandomFallback',
            'requested_model': self.model_name,
            'lottery_type': self.lottery_type,
            'red_balls': sorted(int(num) for num in red_balls),
            'blue_balls': sorted(int(num) for num in blue_balls),
            'confidence': None,
            'confidence_semantics': 'not_applicable_random_fallback',
            'prediction_time': datetime.now().isoformat(),
            'disclaimer': '随机补号不是模型预测，不保证中奖。'
        }

    def get_cache_key(self, data: Any) -> str:
        """Generate an order-sensitive, deterministic cache key."""
        try:
            data_str = json.dumps(data, ensure_ascii=False, sort_keys=True, default=str)
            return hashlib.md5(data_str.encode()).hexdigest()[:16]
        except Exception:
            return hashlib.md5(str(data).encode()).hexdigest()[:16]

    def cache_features(self, cache_key: str, features: pd.DataFrame):
        """缓存特征数据"""
        try:
            if len(self.feature_cache) >= self.cache_max_size:
                # 删除最旧的缓存
                oldest_key = min(self.feature_cache.keys(),
                               key=lambda k: self.feature_cache[k]['timestamp'])
                del self.feature_cache[oldest_key]

            self.feature_cache[cache_key] = {
                'features': features.copy(),
                'timestamp': time.time()
            }
        except Exception as e:
            logger.warning(f"缓存特征失败: {e}")

    def get_cached_features(self, cache_key: str, max_age: int = 3600) -> Optional[pd.DataFrame]:
        """获取缓存的特征数据"""
        try:
            if cache_key in self.feature_cache:
                cached_data = self.feature_cache[cache_key]
                if time.time() - cached_data['timestamp'] <= max_age:
                    return cached_data['features'].copy()
                else:
                    # 过期的缓存，删除
                    del self.feature_cache[cache_key]
        except Exception as e:
            logger.warning(f"获取缓存特征失败: {e}")

        return None

    def update_performance_metrics(self, training_time: float = None,
                                 prediction_time: float = None,
                                 accuracy: float = None):
        """更新性能指标"""
        try:
            if training_time is not None:
                self.performance_metrics['training_time'] = training_time

            if prediction_time is not None:
                self.performance_metrics['prediction_time'] = prediction_time

            if accuracy is not None:
                self.performance_metrics['accuracy_history'].append({
                    'accuracy': accuracy,
                    'timestamp': datetime.now().isoformat()
                })
                # 保持历史记录不超过100条
                if len(self.performance_metrics['accuracy_history']) > 100:
                    self.performance_metrics['accuracy_history'] = \
                        self.performance_metrics['accuracy_history'][-100:]

            self.performance_metrics['last_updated'] = datetime.now().isoformat()

        except Exception as e:
            logger.warning(f"更新性能指标失败: {e}")

    def get_adaptive_confidence(self, base_confidence: float) -> float:
        """Adjust a heuristic score without imposing a fake confidence floor."""
        try:
            base_confidence = float(base_confidence)
            if not np.isfinite(base_confidence):
                return 0.0
            recent_accuracies = [
                item['accuracy'] for item in
                self.performance_metrics.get('accuracy_history', [])[-10:]
            ]
            if not recent_accuracies:
                return round(min(1.0, max(0.0, base_confidence)), 3)

            avg_accuracy = float(np.mean(recent_accuracies))
            trend = float(np.mean(np.diff(recent_accuracies))) if len(recent_accuracies) > 1 else 0.0
            adjusted = base_confidence * avg_accuracy + trend * 0.5
            return round(min(1.0, max(0.0, adjusted)), 3)
        except Exception as e:
            logger.warning(f"自适应置信度计算失败: {e}")
            return 0.0

    def optimize_features(self, features: pd.DataFrame, target: pd.Series = None) -> pd.DataFrame:
        """Optimize a caller-supplied training partition.

        Time-series callers must split chronology before invoking this method;
        it deliberately has no knowledge of a validation or test partition.
        """
        try:
            if features.empty:
                return features

            # 移除高相关性特征
            optimized_features = self._remove_highly_correlated_features(features)

            # 特征标准化
            optimized_features = self._normalize_features(optimized_features)

            # 如果有目标变量，进行特征选择
            if target is not None and len(target) == len(optimized_features):
                optimized_features = self._select_important_features(optimized_features, target)

            return optimized_features

        except Exception as e:
            logger.warning(f"特征优化失败: {e}")
            return features

    def _remove_highly_correlated_features(self, features: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
        """移除高相关性特征"""
        try:
            numeric_features = features.select_dtypes(include=[np.number])
            if numeric_features.empty:
                return features

            corr_matrix = numeric_features.corr().abs()
            upper_triangle = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )

            # 找到高相关性的特征对
            high_corr_pairs = [
                column for column in upper_triangle.columns
                if any(upper_triangle[column] > threshold)
            ]

            # 移除高相关性特征
            features_to_keep = [col for col in features.columns if col not in high_corr_pairs]

            if features_to_keep:
                return features[features_to_keep]
            else:
                return features

        except Exception as e:
            logger.warning(f"移除高相关性特征失败: {e}")
            return features

    def _normalize_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """特征标准化"""
        try:
            numeric_features = features.select_dtypes(include=[np.number])
            if numeric_features.empty:
                return features

            # 使用Z-score标准化
            normalized = features.copy()
            for col in numeric_features.columns:
                if features[col].std() > 0:  # 避免除零错误
                    normalized[col] = (features[col] - features[col].mean()) / features[col].std()

            return normalized

        except Exception as e:
            logger.warning(f"特征标准化失败: {e}")
            return features

    def _select_important_features(self, features: pd.DataFrame, target: pd.Series, top_k: int = 20) -> pd.DataFrame:
        """选择重要特征"""
        try:
            from sklearn.feature_selection import SelectKBest, f_regression

            numeric_features = features.select_dtypes(include=[np.number])
            if numeric_features.empty or len(numeric_features.columns) <= top_k:
                return features

            selector = SelectKBest(score_func=f_regression, k=min(top_k, len(numeric_features.columns)))
            selector.fit(numeric_features, target)

            selected_features = numeric_features.columns[selector.get_support()].tolist()
            non_numeric_features = [col for col in features.columns if col not in numeric_features.columns]

            all_selected = selected_features + non_numeric_features
            return features[all_selected]

        except Exception as e:
            logger.warning(f"特征选择失败: {e}")
            return features

    def parallel_predict(self, data_batches: List[List[Dict]]) -> List[Dict]:
        """并行预测多个数据批次"""
        try:
            with ThreadPoolExecutor(max_workers=min(4, len(data_batches))) as executor:
                futures = [executor.submit(self.predict, batch) for batch in data_batches]
                results = [future.result() for future in futures]
            return results
        except Exception as e:
            logger.error(f"并行预测失败: {e}")
            return [self.predict(batch) for batch in data_batches]

    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            'model_name': self.model_name,
            'lottery_type': self.lottery_type,
            'is_trained': self.is_trained,
            'feature_count': len(self.feature_columns),
            'performance_metrics': self.performance_metrics,
            'cache_size': len(self.feature_cache),
            'training_schema_version': TRAINING_SCHEMA_VERSION,
            'created_at': datetime.now().isoformat()
        }
