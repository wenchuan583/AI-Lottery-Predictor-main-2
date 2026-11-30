"""
模型管理器 - 统一管理真实机器学习模型及其持久化
"""

import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base_predictor import BasePredictor, TRAINING_SCHEMA_VERSION, sort_history_data
from .random_forest_predictor import RandomForestPredictor

logger = logging.getLogger(__name__)

# Optional dependencies are advertised only when their modules import fully.
try:
    from .xgboost_predictor import XGBoostPredictor, XGBOOST_AVAILABLE
except Exception as e:
    XGBoostPredictor = None
    XGBOOST_AVAILABLE = False
    logger.warning("XGBoost不可用: %s", e)

try:
    from .lstm_predictor import LSTMPredictor, TENSORFLOW_AVAILABLE
    LSTM_AVAILABLE = TENSORFLOW_AVAILABLE
except Exception as e:
    LSTMPredictor = None
    LSTM_AVAILABLE = False
    logger.warning("LSTM不可用: %s", e)

try:
    from .advanced_predictor import AdvancedPredictor, OPTUNA_AVAILABLE, SKLEARN_AVAILABLE
    ADVANCED_AVAILABLE = SKLEARN_AVAILABLE
    ADVANCED_OPTIMIZATION_AVAILABLE = OPTUNA_AVAILABLE
except Exception as e:
    AdvancedPredictor = None
    ADVANCED_AVAILABLE = False
    ADVANCED_OPTIMIZATION_AVAILABLE = False
    logger.warning("高级模型不可用: %s", e)


class ModelManager:
    """Create, train, combine and persist supported predictors."""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = os.path.abspath(models_dir)
        self.models: Dict[str, BasePredictor] = {}
        self.model_configs: Dict[str, Dict] = {}
        os.makedirs(self.models_dir, exist_ok=True)

        self.supported_models = {'RandomForest': RandomForestPredictor}
        if XGBOOST_AVAILABLE:
            self.supported_models['XGBoost'] = XGBoostPredictor
        if LSTM_AVAILABLE:
            self.supported_models['LSTM'] = LSTMPredictor
        if ADVANCED_AVAILABLE:
            self.supported_models['Advanced'] = AdvancedPredictor
        logger.info("模型管理器初始化完成，支持的模型: %s", list(self.supported_models))

    def dependency_status(self) -> Dict[str, bool]:
        """Report actual import-level capabilities, not desired features."""
        return {
            'RandomForest': True,
            'XGBoost': XGBOOST_AVAILABLE,
            'LSTM': LSTM_AVAILABLE,
            'Advanced': ADVANCED_AVAILABLE,
            'AdvancedHyperparameterOptimization': ADVANCED_OPTIMIZATION_AVAILABLE,
        }

    def auto_select_model(self, lottery_type: str, history_data: List[Dict]) -> str:
        """Choose only among importable implementations using valid data size."""
        try:
            data_size = len(sort_history_data(history_data))
            if data_size < 50 or not XGBOOST_AVAILABLE:
                return 'RandomForest'
            if data_size < 200 or not ADVANCED_AVAILABLE:
                return 'XGBoost'
            return 'Advanced'
        except Exception as e:
            logger.warning("自动模型选择失败: %s", e)
            return 'RandomForest'

    def create_model(self, model_type: str, lottery_type: str, **kwargs) -> Optional[BasePredictor]:
        try:
            if model_type not in self.supported_models:
                logger.error("不支持的模型类型: %s", model_type)
                return None
            if lottery_type not in ['双色球', '大乐透']:
                logger.error("不支持的彩票类型: %s", lottery_type)
                return None
            # Auto-created Advanced models must not claim unavailable Optuna
            # optimization. An explicit request is retained and reported by the model.
            if model_type == 'Advanced' and 'enable_optimization' not in kwargs:
                kwargs['enable_optimization'] = ADVANCED_OPTIMIZATION_AVAILABLE
            model = self.supported_models[model_type](lottery_type, **kwargs)
            model_key = f"{model_type}_{lottery_type}"
            self.models[model_key] = model
            self.model_configs[model_key] = {
                'model_type': model_type,
                'lottery_type': lottery_type,
                'parameters': kwargs,
                'created_at': datetime.now().isoformat(),
                'trained': False,
            }
            return model
        except Exception as e:
            logger.error("模型创建失败: %s", e)
            return None

    def train_model(self, model_key: str, history_data: List[Dict]) -> bool:
        try:
            if model_key not in self.models:
                logger.error("模型不存在: %s", model_key)
                return False
            model = self.models[model_key]
            self.model_configs[model_key]['trained'] = False
            model.is_trained = False
            ordered_history = sort_history_data(history_data)
            success = model.train(ordered_history)
            if success and model.is_trained:
                self.model_configs[model_key].update({
                    'trained': True,
                    'trained_at': datetime.now().isoformat(),
                    'training_data_size': len(ordered_history),
                })
                logger.info("模型训练成功: %s", model_key)
                return True
            model.is_trained = False
            logger.error("模型训练失败: %s", model_key)
            return False
        except Exception as e:
            if model_key in self.models:
                self.models[model_key].is_trained = False
            if model_key in self.model_configs:
                self.model_configs[model_key]['trained'] = False
            logger.error("模型训练异常: %s", e)
            return False

    def predict_with_model(self, model_key: str, recent_data: List[Dict]) -> Dict:
        try:
            if model_key not in self.models:
                return self._manager_error_result(f'模型不存在: {model_key}', model_key)
            model = self.models[model_key]
            if not model.is_trained:
                return self._manager_error_result(f'模型未训练: {model_key}', model_key)
            result = model.predict(sort_history_data(recent_data))
            if not isinstance(result, dict):
                return self._manager_error_result('模型返回格式无效', model_key)
            result = dict(result)
            result['model_key'] = model_key
            return result
        except Exception as e:
            logger.error("模型预测失败: %s", e)
            return self._manager_error_result(str(e), model_key)

    def _manager_error_result(self, error: str, model_key: str) -> Dict:
        return {
            'success': False,
            'error': error,
            'method': 'model_manager_error',
            'model_prediction': False,
            'is_fallback': False,
            'model_name': None,
            'requested_model': model_key,
            'model_key': model_key,
            'confidence': None,
            'confidence_semantics': 'not_applicable_error',
        }

    @staticmethod
    def _rules(lottery_type: str) -> Tuple[Tuple[int, int], Tuple[int, int], int, int]:
        if lottery_type == '双色球':
            return (1, 33), (1, 16), 6, 1
        if lottery_type == '大乐透':
            return (1, 35), (1, 12), 5, 2
        raise ValueError(f"不支持的彩票类型: {lottery_type}")

    def _collect_predictions(self, lottery_type: str, history_data: List[Dict]):
        ordered_history = sort_history_data(history_data)
        red_range, blue_range, red_count, blue_count = self._rules(lottery_type)
        predictions, confidences, failures = {}, {}, {}
        for model_key, model in self.models.items():
            if self.model_configs.get(model_key, {}).get('lottery_type') != lottery_type:
                continue
            if not model.is_trained:
                continue
            result = self.predict_with_model(model_key, ordered_history)
            if not (result.get('success') is True and result.get('model_prediction') is True
                    and not result.get('is_fallback')):
                failures[model_key] = result
                continue
            red = result.get('red_balls')
            blue = result.get('blue_balls')
            valid = (isinstance(red, list) and isinstance(blue, list)
                     and len(red) == red_count and len(blue) == blue_count
                     and all(isinstance(n, (int, np.integer)) and not isinstance(n, bool) for n in red + blue)
                     and len(set(red)) == red_count and len(set(blue)) == blue_count
                     and all(red_range[0] <= n <= red_range[1] for n in red)
                     and all(blue_range[0] <= n <= blue_range[1] for n in blue))
            if not valid:
                failures[model_key] = self._manager_error_result('模型返回无效号码组合', model_key)
                continue
            confidence = result.get('confidence')
            if (isinstance(confidence, (int, float, np.number))
                    and not isinstance(confidence, bool) and np.isfinite(confidence)):
                confidences[model_key] = float(np.clip(confidence, 0.0, 1.0))
            else:
                confidences[model_key] = None
            predictions[model_key] = result
        return predictions, confidences, failures

    @staticmethod
    def _normalize_weights(weights: Optional[Dict[str, float]], model_keys: List[str]) -> Dict[str, float]:
        if weights is None:
            weights = {key: 1.0 for key in model_keys}
        if not isinstance(weights, dict):
            raise ValueError("集成权重必须为字典")
        unknown = set(weights) - set(model_keys)
        if unknown:
            raise ValueError(f"集成权重包含未知模型: {sorted(unknown)}")
        checked = {}
        for key in model_keys:
            value = weights.get(key, 0.0)
            if (not isinstance(value, (int, float, np.number)) or isinstance(value, bool)
                    or not np.isfinite(value) or value < 0):
                raise ValueError(f"模型权重无效: {key}")
            checked[key] = float(value)
        total = sum(checked.values())
        if total <= 0:
            raise ValueError("有效集成权重为零")
        return {key: value / total for key, value in checked.items()}

    def _combine_model_predictions(self, lottery_type: str, predictions: Dict,
                                   confidences: Dict, failures: Dict,
                                   weights: Dict[str, float], method: str) -> Dict:
        red_range, blue_range, red_count, blue_count = self._rules(lottery_type)
        red_votes, blue_votes = {}, {}
        for model_key, prediction in predictions.items():
            weight = weights[model_key]
            for number in prediction['red_balls']:
                red_votes[number] = red_votes.get(number, 0.0) + weight
            for number in prediction['blue_balls']:
                blue_votes[number] = blue_votes.get(number, 0.0) + weight

        def select(votes, count, number_range):
            ranked = sorted(votes.items(), key=lambda item: (-item[1], item[0]))
            selected = [number for number, _ in ranked[:count]]
            filled = []
            for number in range(number_range[0], number_range[1] + 1):
                if len(selected) >= count:
                    break
                if number not in selected:
                    selected.append(number)
                    filled.append(number)
            return selected, filled, dict(ranked)

        red, red_filled, red_votes = select(red_votes, red_count, red_range)
        blue, blue_filled, blue_votes = select(blue_votes, blue_count, blue_range)
        scored = [key for key in predictions if confidences.get(key) is not None]
        if scored:
            denominator = sum(weights[key] for key in scored)
            confidence = (sum(weights[key] * confidences[key] for key in scored) / denominator
                          if denominator > 0 else None)
        else:
            confidence = None
        return {
            'success': True,
            'method': method,
            'model_prediction': True,
            'is_fallback': False,
            'model_name': f'{method}_{lottery_type}',
            'lottery_type': lottery_type,
            'red_balls': sorted(red),
            'blue_balls': sorted(blue),
            'confidence': confidence,
            'confidence_semantics': 'weighted_heuristic_model_score_not_win_probability',
            'disclaimer': '彩票开奖具有随机性，模型集成输出不保证中奖。',
            'prediction_time': datetime.now().isoformat(),
            'models_used': list(predictions),
            'individual_predictions': predictions,
            'failed_predictions': failures,
            'red_votes': red_votes,
            'blue_votes': blue_votes,
            'deterministic_fill': {'red': red_filled, 'blue': blue_filled},
            'postprocessing': 'weighted_vote_then_deterministic_fill',
        }

    def ensemble_predict(self, lottery_type: str, recent_data: List[Dict],
                         weights: Optional[Dict[str, float]] = None) -> Dict:
        """Vote using exactly the requested model weights; no random fallback."""
        try:
            predictions, confidences, failures = self._collect_predictions(lottery_type, recent_data)
            if not predictions:
                return self._manager_error_result('没有可用的真实模型预测', 'Ensemble')
            normalized = self._normalize_weights(weights, list(predictions))
            result = self._combine_model_predictions(
                lottery_type, predictions, confidences, failures, normalized, 'weighted_model_ensemble')
            result['model_weights'] = normalized
            return result
        except Exception as e:
            logger.error("集成预测失败: %s", e)
            return self._manager_error_result(str(e), 'Ensemble')

    def _calculate_performance_score(self, metrics: Dict,
                                     lottery_type: str = '双色球') -> Optional[float]:
        """Derive a quality heuristic only from measured holdout errors."""
        if not isinstance(metrics, dict):
            return None
        red_range, blue_range, _, _ = self._rules(lottery_type)
        red_span = max(1, red_range[1] - red_range[0])
        blue_span = max(1, blue_range[1] - blue_range[0])
        normalized_errors = []
        for red_key, blue_key, squared in (
            ('red_avg_mse', 'blue_avg_mse', True),
            ('red_test_mse', 'blue_test_mse', True),
            ('red_avg_rmse', 'blue_avg_rmse', False),
        ):
            red_error, blue_error = metrics.get(red_key), metrics.get(blue_key)
            if (isinstance(red_error, (int, float)) and isinstance(blue_error, (int, float))
                    and np.isfinite([red_error, blue_error]).all()
                    and red_error >= 0 and blue_error >= 0):
                if squared:
                    red_error, blue_error = np.sqrt(red_error), np.sqrt(blue_error)
                normalized_errors = [float(red_error) / red_span, float(blue_error) / blue_span]
                break
        if not normalized_errors:
            return None
        return float(1.0 / (1.0 + np.mean(normalized_errors)))

    def _calculate_adaptive_weights(self, confidences: Dict[str, Optional[float]],
                                    performance_scores: Dict[str, Optional[float]],
                                    model_keys: List[str], lottery_type: str = '双色球') -> Dict[str, float]:
        weights = {}
        for key in model_keys:
            confidence = confidences.get(key)
            quality = performance_scores.get(key)
            if quality is None and not isinstance(quality, (int, float)):
                # Compute from the actual member metrics when no score was supplied.
                model = self.models.get(key)
                quality = self._calculate_performance_score(
                    getattr(model, 'performance_metrics', {}), lottery_type)
            if confidence is not None and quality is not None:
                weight = 0.7 * confidence + 0.3 * quality
            elif confidence is not None:
                weight = confidence
            elif quality is not None:
                weight = quality
            else:
                weight = 0.0
            weights[key] = max(0.0, float(weight)) if np.isfinite(weight) else 0.0
        return weights

    def smart_ensemble_predict(self, lottery_type: str, recent_data: List[Dict],
                               adaptive_weights: bool = True) -> Dict:
        """Adaptive weighting uses model scores and measured holdout errors only."""
        try:
            predictions, confidences, failures = self._collect_predictions(lottery_type, recent_data)
            if not predictions:
                return self._manager_error_result('没有可用的真实模型预测', 'SmartEnsemble')
            if adaptive_weights:
                scores = {key: self._calculate_performance_score(
                    getattr(self.models[key], 'performance_metrics', {}), lottery_type)
                    for key in predictions}
                weights = self._calculate_adaptive_weights(confidences, scores, list(predictions), lottery_type)
            else:
                weights = {key: 1.0 for key in predictions}
            normalized = self._normalize_weights(weights, list(predictions))
            result = self._combine_model_predictions(
                lottery_type, predictions, confidences, failures, normalized, 'adaptive_model_ensemble')
            result.update({
                'adaptive_weights': adaptive_weights,
                'model_weights': normalized,
                'performance_scores': scores if adaptive_weights else {},
            })
            return result
        except Exception as e:
            logger.error("智能集成预测失败: %s", e)
            return self._manager_error_result(str(e), 'SmartEnsemble')

    def save_model(self, model_key: str) -> bool:
        try:
            if model_key not in self.models:
                return False
            model = self.models[model_key]
            if not model.is_trained:
                logger.error("不能保存未训练模型: %s", model_key)
                return False
            filepath = os.path.join(self.models_dir, f"{model_key}.pkl")
            if not model.save_model(filepath):
                return False
            config = dict(self.model_configs[model_key])
            config['trained'] = True
            config['training_schema_version'] = TRAINING_SCHEMA_VERSION
            config_path = os.path.join(self.models_dir, f"{model_key}_config.json")
            temporary = f"{config_path}.tmp"
            with open(temporary, 'w', encoding='utf-8') as handle:
                json.dump(config, handle, ensure_ascii=False, indent=2)
            os.replace(temporary, config_path)
            self.model_configs[model_key] = config
            return True
        except Exception as e:
            logger.error("模型保存失败: %s", e)
            return False

    def load_model(self, model_key: str) -> bool:
        """Load into a temporary instance so a bad file cannot replace a good model."""
        try:
            filepath = os.path.join(self.models_dir, f"{model_key}.pkl")
            config_path = os.path.join(self.models_dir, f"{model_key}_config.json")
            if not os.path.isfile(filepath) or not os.path.isfile(config_path):
                return False
            with open(config_path, 'r', encoding='utf-8') as handle:
                config = json.load(handle)
            model_type = config['model_type']
            lottery_type = config['lottery_type']
            if model_type not in self.supported_models or f"{model_type}_{lottery_type}" != model_key:
                raise ValueError("模型配置与文件键不匹配")
            parameters = config.get('parameters', {})
            if not isinstance(parameters, dict):
                raise ValueError("模型参数格式无效")
            model = self.supported_models[model_type](lottery_type, **parameters)
            if not model.load_model(filepath) or not model.is_trained:
                raise ValueError("模型文件验证或加载失败")
            config['trained'] = True
            self.models[model_key] = model
            self.model_configs[model_key] = config
            return True
        except Exception as e:
            logger.error("模型加载失败: %s", e)
            return False

    def list_models(self) -> Dict[str, Dict]:
        result = {}
        for model_key, config in self.model_configs.items():
            model = self.models.get(model_key)
            status = {
                'model_type': config['model_type'],
                'lottery_type': config['lottery_type'],
                'created_at': config['created_at'],
                'trained': bool(config.get('trained') and model and model.is_trained),
                'loaded': model is not None,
                'is_trained': bool(model and model.is_trained),
            }
            for key in ('trained_at', 'training_data_size'):
                if key in config:
                    status[key] = config[key]
            if model is not None:
                status['performance_metrics'] = getattr(model, 'performance_metrics', {})
            result[model_key] = status
        return result

    def delete_model(self, model_key: str) -> bool:
        try:
            self.models.pop(model_key, None)
            self.model_configs.pop(model_key, None)
            filepath = os.path.join(self.models_dir, f"{model_key}.pkl")
            paths = [
                filepath,
                os.path.join(self.models_dir, f"{model_key}_config.json"),
                os.path.join(self.models_dir, f"{model_key}.pkl_red_model.h5"),
                os.path.join(self.models_dir, f"{model_key}.pkl_blue_model.h5"),
                os.path.join(self.models_dir, f"{model_key}_red_model.h5"),
                os.path.join(self.models_dir, f"{model_key}_blue_model.h5"),
            ]
            for path in paths:
                if os.path.isfile(path):
                    os.remove(path)
            return True
        except Exception as e:
            logger.error("模型删除失败: %s", e)
            return False

    def get_model(self, model_key: str) -> Optional[BasePredictor]:
        return self.models.get(model_key)

    def auto_load_models(self) -> int:
        loaded_count = 0
        try:
            for filename in sorted(os.listdir(self.models_dir)):
                if filename.endswith('_config.json'):
                    model_key = filename[:-len('_config.json')]
                    if self.load_model(model_key):
                        loaded_count += 1
        except Exception as e:
            logger.error("自动加载模型失败: %s", e)
        logger.info("自动加载完成，成功加载 %s 个模型", loaded_count)
        return loaded_count
