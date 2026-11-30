"""
号码推荐引擎 - 真实模型输出与明确标记的启发式随机策略
"""

import logging
import math
import random
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .base_predictor import sort_history_data
from .model_manager import ModelManager

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """Combine model predictions with explicitly uncalibrated sampling strategies."""

    def __init__(self, lottery_type: str, model_manager: Optional[ModelManager] = None):
        self.lottery_type = lottery_type
        self.model_manager = model_manager if model_manager is not None else ModelManager()
        if lottery_type == '双色球':
            self.red_range, self.blue_range, self.red_count, self.blue_count = (1, 33), (1, 16), 6, 1
        elif lottery_type == '大乐透':
            self.red_range, self.blue_range, self.red_count, self.blue_count = (1, 35), (1, 12), 5, 2
        else:
            raise ValueError(f"不支持的彩票类型: {lottery_type}")
        self.strategies = {
            'frequency_based': {'weight': 0.25, 'enabled': True},
            'pattern_based': {'weight': 0.20, 'enabled': True},
            'ml_ensemble': {'weight': 0.30, 'enabled': True},
            'trend_following': {'weight': 0.15, 'enabled': True},
            'anti_trend': {'weight': 0.10, 'enabled': True},
        }

    def _extract_numbers(self, data: Dict) -> Tuple[List[int], List[int]]:
        numbers = data.get('numbers', data.get('numbers_data', {}))
        if not isinstance(numbers, dict):
            return [], []
        if self.lottery_type == '双色球':
            red = numbers.get('red_balls', numbers.get('red', []))
            blue = numbers.get('blue_balls', numbers.get('blue', []))
        else:
            red = numbers.get('front_area', numbers.get('front', []))
            blue = numbers.get('back_area', numbers.get('back', []))
        if isinstance(red, str):
            red = red.replace('，', ',').split(',')
        if isinstance(blue, str):
            blue = blue.replace('，', ',').split(',')
        try:
            return sorted(int(n) for n in red), sorted(int(n) for n in blue)
        except (TypeError, ValueError):
            return [], []

    def _valid_numbers(self, red: List[int], blue: List[int]) -> bool:
        return (len(red) == self.red_count and len(blue) == self.blue_count
                and len(set(red)) == self.red_count and len(set(blue)) == self.blue_count
                and all(self.red_range[0] <= n <= self.red_range[1] for n in red)
                and all(self.blue_range[0] <= n <= self.blue_range[1] for n in blue))

    def _normalize_history(self, history_data: List[Dict]) -> List[Dict]:
        ordered = sort_history_data(history_data)
        all_periods = all(str(data.get('period', '')).strip().isdigit() for data in ordered)
        all_dates = all(not pd.isna(pd.to_datetime(
            data.get('date') or data.get('draw_date'), errors='coerce')) for data in ordered)
        if ordered and not (all_periods or all_dates):
            raise ValueError("历史记录必须具有统一且可解析的期号或日期顺序")
        normalized, seen_periods = [], {}
        for data in ordered:
            period = str(data.get('period', '')).strip()
            date = str(data.get('date') or data.get('draw_date') or '').strip()
            if not period and not date:
                raise ValueError("开奖记录缺少期号或日期")
            red, blue = self._extract_numbers(data)
            if not self._valid_numbers(red, blue):
                raise ValueError(f"无效开奖记录: {period or date}")
            if period and period in seen_periods:
                if seen_periods[period] != (tuple(red), tuple(blue)):
                    raise ValueError(f"同一期号存在冲突开奖数据: {period}")
                continue
            if period:
                seen_periods[period] = (tuple(red), tuple(blue))
            record = dict(data)
            record.update({'period': period, 'date': date})
            normalized.append(record)
        return normalized

    @staticmethod
    def _heuristic_recommendation(red: List[int], blue: List[int], kind: str,
                                  strategy: str, **extra) -> Dict:
        result = {
            'red_balls': sorted(int(n) for n in red),
            'blue_balls': sorted(int(n) for n in blue),
            'type': kind,
            'strategy': strategy,
            'method': 'heuristic_random_sampling',
            'sampling': 'random',
            'model_prediction': False,
            'is_fallback': False,
            'confidence': None,
            'confidence_semantics': 'uncalibrated_heuristic_not_win_probability',
        }
        result.update(extra)
        return result

    @staticmethod
    def _sample(candidates: List[int], count: int) -> Optional[List[int]]:
        unique = list(dict.fromkeys(candidates))
        return random.sample(unique, count) if len(unique) >= count else None

    def generate_recommendations(self, history_data: List[Dict],
                                 num_recommendations: int = 5,
                                 strategy_weights: Optional[Dict] = None) -> Dict:
        try:
            if (not isinstance(num_recommendations, int) or isinstance(num_recommendations, bool)
                    or not 1 <= num_recommendations <= 100):
                raise ValueError("推荐数量必须为1到100之间的整数")
            history = self._normalize_history(history_data)
            if len(history) < 10:
                return {'success': False, 'error': '历史数据不足，无法生成推荐', 'recommendations': []}
            if strategy_weights is not None and not self.update_strategy_weights(strategy_weights):
                raise ValueError("策略权重无效")

            strategy_details = {}
            for name, config in self.strategies.items():
                if not config['enabled']:
                    strategy_details[name] = {'strategy': name, 'enabled': False,
                                              'status': 'disabled', 'recommendations': []}
                    continue
                strategy_method = getattr(self, f'_{name}_strategy')
                strategy_details[name] = strategy_method(history)

            recommendations = self._combine_strategies(strategy_details, num_recommendations)
            if not recommendations:
                return {
                    'success': False,
                    'error': '所有已启用策略均未产生有效推荐',
                    'recommendations': [],
                    'strategy_details': strategy_details,
                }
            return {
                'success': True,
                'method': 'multi_strategy_heuristic',
                'model_prediction': any(r.get('model_prediction') is True for r in recommendations),
                'is_fallback': False,
                'confidence': None,
                'confidence_semantics': 'mixed_uncalibrated_strategies_not_win_probability',
                'lottery_type': self.lottery_type,
                'recommendations': recommendations,
                'strategy_details': strategy_details,
                'risk_assessment': self._assess_risk(recommendations, history),
                'confidence_scores': self._calculate_confidence(recommendations, strategy_details, history),
                'strategy_weights': {k: v['weight'] for k, v in self.strategies.items() if v['enabled']},
                'generation_time': datetime.now().isoformat(),
                'data_period': len(history),
                'disclaimer': '启发式策略未经概率校准，不保证中奖。',
            }
        except Exception as e:
            logger.error("推荐生成失败: %s", e)
            return {'success': False, 'error': str(e), 'recommendations': [],
                    'method': 'recommendation_error', 'confidence': None}

    def _frequency_based_strategy(self, history_data: List[Dict]) -> Dict:
        red_freq, blue_freq = Counter(), Counter()
        for data in history_data[-50:]:
            red, blue = self._extract_numbers(data)
            red_freq.update(red)
            blue_freq.update(blue)
        rank = lambda freq: sorted(freq, key=lambda n: (-freq[n], n))
        hot_red, hot_blue = rank(red_freq)[:15], rank(blue_freq)[:8]
        all_red = list(range(self.red_range[0], self.red_range[1] + 1))
        all_blue = list(range(self.blue_range[0], self.blue_range[1] + 1))
        cold_red = [n for n in all_red if red_freq[n] == 0] + rank(red_freq)
        cold_blue = [n for n in all_blue if blue_freq[n] == 0] + rank(blue_freq)
        cold_red, cold_blue = list(dict.fromkeys(cold_red)), list(dict.fromkeys(cold_blue))
        recommendations = []
        red, blue = self._sample(hot_red[:12], self.red_count), self._sample(hot_blue[:6], self.blue_count)
        if red and blue:
            recommendations.append(self._heuristic_recommendation(red, blue, 'hot_numbers', 'frequency_based'))
        red, blue = self._sample(cold_red[:16], self.red_count), self._sample(cold_blue[:8], self.blue_count)
        if red and blue:
            recommendations.append(self._heuristic_recommendation(red, blue, 'cold_numbers', 'frequency_based'))
        hot_part = min(3, self.red_count // 2)
        red = self._sample(hot_red[:8], hot_part)
        cold_part = self._sample([n for n in cold_red if n not in hot_red], self.red_count - hot_part)
        blue = self._sample(list(dict.fromkeys(hot_blue[:4] + cold_blue[:4])), self.blue_count)
        if red and cold_part and blue:
            recommendations.append(self._heuristic_recommendation(
                red + cold_part, blue, 'mixed_frequency', 'frequency_based'))
        return {'strategy': 'frequency_based', 'recommendations': recommendations,
                'hot_red_numbers': hot_red, 'hot_blue_numbers': hot_blue,
                'cold_red_numbers': cold_red[:10], 'cold_blue_numbers': cold_blue[:5]}

    def _pattern_based_strategy(self, history_data: List[Dict]) -> Dict:
        intervals, sums = [], []
        for data in history_data[-30:]:
            red, _ = self._extract_numbers(data)
            intervals.extend(b - a for a, b in zip(red, red[1:]))
            sums.append(sum(red))
        interval_freq = Counter(intervals)
        common_intervals = [n for n, _ in sorted(interval_freq.items(), key=lambda item: (-item[1], item[0]))[:5]]
        sum_mean = float(np.mean(sums)) if sums else 100.0
        sum_std = float(np.std(sums)) if sums else 20.0
        recommendations = []
        for _ in range(2):
            red = [random.randint(self.red_range[0], self.red_range[0] + 10)]
            for _ in range(200):
                if len(red) >= self.red_count:
                    break
                interval = random.choice(common_intervals) if common_intervals else random.randint(1, 5)
                candidate = red[-1] + interval
                if candidate > self.red_range[1] or candidate in red:
                    available = [n for n in range(self.red_range[0], self.red_range[1] + 1) if n not in red]
                    candidate = random.choice(available)
                red.append(candidate)
            fill = self._sample([n for n in range(self.red_range[0], self.red_range[1] + 1) if n not in red],
                                self.red_count - len(red))
            blue = self._sample(list(range(self.blue_range[0], self.blue_range[1] + 1)), self.blue_count)
            if fill is not None and blue:
                recommendations.append(self._heuristic_recommendation(
                    red + fill, blue, 'interval_pattern', 'pattern_based'))
        target_sum = int(round(random.normalvariate(sum_mean, sum_std)))
        red = self._generate_sum_based_combination(target_sum)
        blue = self._sample(list(range(self.blue_range[0], self.blue_range[1] + 1)), self.blue_count)
        if red and blue:
            recommendations.append(self._heuristic_recommendation(
                red, blue, 'sum_pattern', 'pattern_based', target_sum=sum(red)))
        return {'strategy': 'pattern_based', 'recommendations': recommendations,
                'common_intervals': common_intervals,
                'sum_statistics': {'mean': round(sum_mean, 2), 'std': round(sum_std, 2)}}

    def _ml_ensemble_strategy(self, history_data: List[Dict]) -> Dict:
        ensemble_result = self.model_manager.ensemble_predict(self.lottery_type, history_data)
        recommendations = []
        if (ensemble_result.get('success') is True and ensemble_result.get('model_prediction') is True
                and not ensemble_result.get('is_fallback')):
            recommendations.append({
                'red_balls': ensemble_result['red_balls'], 'blue_balls': ensemble_result['blue_balls'],
                'type': 'ml_ensemble', 'method': ensemble_result.get('method', 'weighted_model_ensemble'),
                'model_prediction': True, 'is_fallback': False,
                'model_name': ensemble_result.get('model_name'), 'confidence': ensemble_result.get('confidence'),
                'confidence_semantics': ensemble_result.get(
                    'confidence_semantics', 'heuristic_model_score_not_win_probability'),
                'models_used': ensemble_result.get('models_used', []), 'source_result': ensemble_result,
            })
            for model_key, prediction in list(ensemble_result.get('individual_predictions', {}).items())[:2]:
                if (prediction.get('success') is True and prediction.get('model_prediction') is True
                        and not prediction.get('is_fallback')):
                    recommendations.append({
                        'red_balls': prediction['red_balls'], 'blue_balls': prediction['blue_balls'],
                        'type': f'ml_model_{model_key}', 'method': prediction.get('method', 'model_prediction'),
                        'model_prediction': True, 'is_fallback': False, 'model_name': prediction.get('model_name'),
                        'confidence': prediction.get('confidence'),
                        'confidence_semantics': prediction.get(
                            'confidence_semantics', 'heuristic_model_score_not_win_probability'),
                        'source_model': model_key, 'source_result': prediction,
                    })
        if not recommendations:
            return {
                'strategy': 'ml_ensemble', 'success': False, 'status': 'unavailable_no_real_model',
                'recommendations': [], 'ensemble_details': ensemble_result,
                'error': '没有已训练且可用的真实模型；不生成冒充ML的随机回退。',
            }
        return {'strategy': 'ml_ensemble', 'success': True, 'status': 'available',
                'recommendations': recommendations, 'ensemble_details': ensemble_result}

    def _trend_following_strategy(self, history_data: List[Dict]) -> Dict:
        recent = history_data[-min(20, len(history_data)):]
        red_trends, blue_trends = Counter(), Counter()
        for i, data in enumerate(recent):
            weight = (i + 1) / len(recent)
            red, blue = self._extract_numbers(data)
            for number in red:
                red_trends[number] += weight
            for number in blue:
                blue_trends[number] += weight
        rank = lambda freq: sorted(freq, key=lambda n: (-freq[n], n))
        trending_red, trending_blue = rank(red_trends)[:12], rank(blue_trends)[:6]
        recommendations = []
        red, blue = self._sample(trending_red[:8], self.red_count), self._sample(trending_blue[:4], self.blue_count)
        if red and blue:
            recommendations.append(self._heuristic_recommendation(red, blue, 'strong_trend', 'trend_following'))
        red, blue = self._sample(trending_red[4:12], self.red_count), self._sample(trending_blue[2:6], self.blue_count)
        if red and blue:
            recommendations.append(self._heuristic_recommendation(red, blue, 'medium_trend', 'trend_following'))
        return {'strategy': 'trend_following', 'recommendations': recommendations,
                'trending_red_numbers': trending_red, 'trending_blue_numbers': trending_blue}

    def _anti_trend_strategy(self, history_data: List[Dict]) -> Dict:
        red_freq, blue_freq = Counter(), Counter()
        for data in history_data[-min(15, len(history_data)):]:
            red, blue = self._extract_numbers(data)
            red_freq.update(red)
            blue_freq.update(blue)
        all_red = list(range(self.red_range[0], self.red_range[1] + 1))
        all_blue = list(range(self.blue_range[0], self.blue_range[1] + 1))
        low_red = sorted((n for n in all_red if red_freq[n] <= 1), key=lambda n: (red_freq[n], n))
        low_blue = sorted((n for n in all_blue if blue_freq[n] <= 1), key=lambda n: (blue_freq[n], n))
        recommendations = []
        red, blue = self._sample(low_red[:15], self.red_count), self._sample(low_blue[:8], self.blue_count)
        if red and blue:
            recommendations.append(self._heuristic_recommendation(red, blue, 'anti_trend', 'anti_trend'))
        return {'strategy': 'anti_trend', 'recommendations': recommendations,
                'low_frequency_red': low_red[:10], 'low_frequency_blue': low_blue[:5]}

    def _combine_strategies(self, strategy_recommendations: Dict,
                            num_recommendations: int) -> List[Dict]:
        candidates = []
        for name, result in strategy_recommendations.items():
            for rec in result.get('recommendations', []):
                red, blue = rec.get('red_balls'), rec.get('blue_balls')
                if not isinstance(red, list) or not isinstance(blue, list) or not self._valid_numbers(red, blue):
                    continue
                item = dict(rec)
                item['strategy'] = name
                item['weight'] = self.strategies[name]['weight']
                if name != 'ml_ensemble':
                    item.update({'method': 'heuristic_random_sampling', 'sampling': 'random',
                                 'model_prediction': False, 'is_fallback': False, 'confidence': None,
                                 'confidence_semantics': 'uncalibrated_heuristic_not_win_probability'})
                candidates.append(item)
        candidates.sort(key=lambda rec: (
            rec.get('confidence') if isinstance(rec.get('confidence'), (int, float)) else 0.0),
            reverse=True)
        final, seen = [], set()
        for rec in candidates:
            key = (tuple(sorted(rec['red_balls'])), tuple(sorted(rec['blue_balls'])))
            if key not in seen:
                seen.add(key)
                final.append(rec)
                if len(final) >= num_recommendations:
                    break
        # Insufficient strategy output is returned as-is; never loop randomly
        # until an arbitrary requested count is reached.
        return final

    def _assess_risk(self, recommendations: List[Dict], history_data: List[Dict]) -> Dict:
        scores = []
        history_keys = []
        for data in history_data[-100:]:
            red, blue = self._extract_numbers(data)
            history_keys.append((tuple(red), tuple(blue)))
        for rec in recommendations:
            red, blue = rec['red_balls'], rec['blue_balls']
            score = 0.0
            if (tuple(sorted(red)), tuple(sorted(blue))) in history_keys:
                score += 0.8
            elif any(len(set(red) & set(h_red)) >= self.red_count - 1 and set(blue) == set(h_blue)
                     for h_red, h_blue in history_keys):
                score += 0.3
            consecutive = sum(b == a + 1 for a, b in zip(red, red[1:]))
            if consecutive >= 3:
                score += 0.2
            if max(red) - min(red) < (self.red_range[1] - self.red_range[0]) * 0.3:
                score += 0.2
            odd = sum(n % 2 for n in red)
            if odd in (0, len(red)):
                score += 0.1
            scores.append(min(1.0, score))
        return {
            'individual_risks': scores,
            'average_risk': round(float(np.mean(scores)), 3) if scores else None,
            'high_risk_count': sum(score > 0.6 for score in scores),
            'risk_categories': {
                'low': sum(score <= 0.3 for score in scores),
                'medium': sum(0.3 < score <= 0.6 for score in scores),
                'high': sum(score > 0.6 for score in scores),
            },
            'risk_semantics': 'combination_similarity_and_shape_heuristic_not_loss_probability',
        }

    def _calculate_confidence(self, final_recommendations: List[Dict],
                              strategy_recommendations: Dict, history_data: List[Dict]) -> List[Optional[float]]:
        scores = []
        for rec in final_recommendations:
            confidence = rec.get('confidence')
            if (rec.get('model_prediction') is True and isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool) and np.isfinite(confidence)):
                scores.append(round(float(np.clip(confidence, 0.0, 1.0)), 3))
            else:
                scores.append(None)
        return scores

    def _generate_sum_based_combination(self, target_sum: int) -> Optional[List[int]]:
        minimum = sum(range(self.red_range[0], self.red_range[0] + self.red_count))
        maximum = sum(range(self.red_range[1] - self.red_count + 1, self.red_range[1] + 1))
        target_sum = max(minimum, min(maximum, int(target_sum)))
        red, remaining_sum, remaining_count = [], target_sum, self.red_count
        for _ in range(self.red_count):
            if remaining_count == 1:
                if self.red_range[0] <= remaining_sum <= self.red_range[1] and remaining_sum not in red:
                    red.append(remaining_sum)
                break
            min_remaining = sum(range(self.red_range[0], self.red_range[0] + remaining_count - 1))
            max_remaining = sum(range(self.red_range[1] - remaining_count + 2, self.red_range[1] + 1))
            low = max(self.red_range[0], remaining_sum - max_remaining)
            high = min(self.red_range[1], remaining_sum - min_remaining)
            available = [n for n in range(low, high + 1) if n not in red]
            if not available:
                return None
            selected = random.choice(available)
            red.append(selected)
            remaining_sum -= selected
            remaining_count -= 1
        return sorted(red) if len(red) == self.red_count and sum(red) == target_sum else None

    def update_strategy_weights(self, new_weights: Dict[str, float]) -> bool:
        if not isinstance(new_weights, dict) or not new_weights:
            return False
        if set(new_weights) - set(self.strategies):
            return False
        for value in new_weights.values():
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value < 0):
                return False
        combined = {name: config['weight'] for name, config in self.strategies.items()}
        combined.update(new_weights)
        total = sum(combined.values())
        if total <= 0:
            return False
        for name in combined:
            self.strategies[name]['weight'] = combined[name] / total
        return True

    def get_strategy_performance(self, history_data: List[Dict],
                                 verification_data: List[Dict]) -> Dict:
        """No walk-forward backtest exists; do not fabricate strategy accuracy."""
        return {
            'success': False,
            'implemented': False,
            'method': 'strategy_performance_disabled',
            'error': '策略回测未实现；请提供逐期预测与真实开奖结果后再评估。',
            'performance': None,
        }
