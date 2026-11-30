"""
AI彩票预测系统 - 预测准确率统计模块
用于记录、分析和评估预测效果的统计工具
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
try:
    from core.database_manager import DatabaseManager
except ImportError:
    from ..core.database_manager import DatabaseManager
import logging

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """预测结果数据类"""
    prediction_id: int
    lottery_type: str
    model_name: str
    predicted_numbers: List[Union[str, int]]
    predicted_period: str
    prediction_date: datetime
    actual_numbers: Optional[List[Union[str, int]]] = None
    verification_date: Optional[datetime] = None
    hit_count: int = 0
    accuracy_score: float = 0.0
    is_verified: bool = False


class PredictionStatistics:
    """预测统计分析类"""

    def __init__(self, db_manager: DatabaseManager = None):
        """
        初始化预测统计模块

        Args:
            db_manager: 数据库管理器实例
        """
        self.db_manager = db_manager or DatabaseManager()

        # 定义彩票规则
        self.lottery_rules = {
            "双色球": {
                "red_count": 6,
                "blue_count": 1,
                "red_range": (1, 33),
                "blue_range": (1, 16),
                "max_score": 7  # 6红球 + 1蓝球
            },
            "大乐透": {
                "front_count": 5,
                "back_count": 2,
                "front_range": (1, 35),
                "back_range": (1, 12),
                "max_score": 7  # 5前区 + 2后区
            }
        }

    def _normalise_numbers(self, values: List[Union[str, int]], lottery_type: str) -> List[int]:
        rules = self.lottery_rules.get(lottery_type)
        if rules is None:
            raise ValueError(f"不支持的彩票类型: {lottery_type}")
        if not isinstance(values, (list, tuple)) or len(values) != 7:
            raise ValueError("预测和实际开奖号码必须恰好包含 7 个号码")
        normalised = []
        for value in values:
            if isinstance(value, bool):
                raise ValueError("号码不能是布尔值")
            if isinstance(value, int):
                number = value
            elif isinstance(value, str) and value.strip().isdigit():
                number = int(value.strip())
            else:
                raise ValueError(f"无效号码: {value!r}")
            normalised.append(number)
        main_count = rules.get('red_count', rules.get('front_count'))
        extra_count = rules.get('blue_count', rules.get('back_count'))
        main = normalised[:main_count]
        extra = normalised[main_count:main_count + extra_count]
        if len(set(main)) != main_count or len(set(extra)) != extra_count:
            raise ValueError("同一区域内的号码不能重复")
        for number in main:
            if not rules.get('red_range', rules.get('front_range'))[0] <= number <= rules.get('red_range', rules.get('front_range'))[1]:
                raise ValueError(f"主区号码超出范围: {number}")
        for number in extra:
            if not rules.get('blue_range', rules.get('back_range'))[0] <= number <= rules.get('blue_range', rules.get('back_range'))[1]:
                raise ValueError(f"附加区号码超出范围: {number}")
        return normalised

    def record_prediction(self, lottery_type: str, model_name: str,
                         predicted_numbers: List[Union[str, int]],
                         predicted_period: str, prediction_id: int = None) -> int:
        """
        记录预测结果

        Args:
            lottery_type: 彩票类型
            model_name: AI模型名称
            predicted_numbers: 预测号码
            predicted_period: 预测期号
            prediction_id: 预测记录ID（可选）

        Returns:
            预测记录ID
        """
        try:
            predicted_numbers = self._normalise_numbers(predicted_numbers, lottery_type)
            # 保存到预测验证表
            if not prediction_id:
                # 如果没有提供prediction_id，需要先保存预测记录
                prediction_id = self._save_prediction_record(
                    lottery_type, model_name, predicted_numbers, predicted_period
                )

            self.db_manager.save_prediction_verification(
                prediction_id=prediction_id,
                lottery_type=lottery_type,
                predicted_period=predicted_period,
                predicted_numbers=predicted_numbers
            )

            logger.info(f"记录预测: {lottery_type} {predicted_period} - 模型: {model_name}")
            return prediction_id

        except Exception as e:
            logger.error(f"记录预测失败: {e}")
            raise

    def verify_prediction(self, prediction_id: int, actual_numbers: List[Union[str, int]],
                         verification_date: datetime = None) -> Dict:
        """
        验证预测结果

        Args:
            prediction_id: 预测记录ID
            actual_numbers: 实际开奖号码
            verification_date: 验证日期

        Returns:
            验证结果统计
        """
        try:
            # 获取预测记录
            prediction = self._get_prediction_record(prediction_id)
            if not prediction:
                raise ValueError(f"未找到预测记录: {prediction_id}")

            predicted_numbers = self._normalise_numbers(
                prediction['predicted_numbers'], prediction['lottery_type']
            )
            actual_numbers = self._normalise_numbers(actual_numbers, prediction['lottery_type'])
            if 'verification_status' not in prediction:
                self.db_manager.save_prediction_verification(
                    prediction_id=prediction_id,
                    lottery_type=prediction['lottery_type'],
                    predicted_period=prediction['target_period'],
                    predicted_numbers=predicted_numbers
                )

            # 计算命中情况
            hit_analysis = self.calculate_hit_analysis(
                predicted_numbers, actual_numbers, prediction['lottery_type']
            )

            # 计算带区域权重的号码命中评分
            accuracy_score = self.calculate_accuracy_score(
                hit_analysis, prediction['lottery_type']
            )

            # 更新验证记录
            verification_date = verification_date or datetime.now()
            self._update_verification_record(
                prediction_id, actual_numbers, hit_analysis['total_hits'],
                accuracy_score, verification_date
            )

            result = {
                'prediction_id': prediction_id,
                'lottery_type': prediction['lottery_type'],
                'predicted_numbers': predicted_numbers,
                'actual_numbers': actual_numbers,
                'hit_analysis': hit_analysis,
                'weighted_hit_score': accuracy_score,
                'score_semantics': 'weighted_number_hit_score_not_win_probability',
                'verification_date': verification_date.isoformat()
            }

            logger.info(f"验证完成: 预测ID {prediction_id}, 命中 {hit_analysis['total_hits']} 个号码")
            return result

        except Exception as e:
            logger.error(f"验证预测失败: {e}")
            raise

    def calculate_hit_analysis(self, predicted: List[Union[str, int]],
                             actual: List[Union[str, int]],
                             lottery_type: str) -> Dict:
        """
        计算命中分析

        Args:
            predicted: 预测号码
            actual: 实际号码
            lottery_type: 彩票类型

        Returns:
            命中分析结果
        """
        # 转换为字符串格式进行比较
        predicted = self._normalise_numbers(predicted, lottery_type)
        actual = self._normalise_numbers(actual, lottery_type)
        predicted_str = [str(number) for number in predicted]
        actual_str = [str(number) for number in actual]

        if lottery_type == "双色球":
            return self._analyze_ssq_hits(predicted_str, actual_str)
        return self._analyze_dlt_hits(predicted_str, actual_str)

    def _analyze_ssq_hits(self, predicted: List[str], actual: List[str]) -> Dict:
        """分析双色球命中情况"""
        predicted_red = predicted[:6]
        actual_red = actual[:6]
        red_hit_numbers = sorted(set(predicted_red) & set(actual_red), key=int)
        red_hits = len(red_hit_numbers)

        predicted_blue = predicted[6]
        actual_blue = actual[6]
        blue_hits = 1 if predicted_blue == actual_blue else 0
        blue_hit_numbers = [predicted_blue] if blue_hits else []

        miss_numbers = [number for number in predicted if number not in actual]

        return {
            'red_hits': red_hits,
            'blue_hits': blue_hits,
            'total_hits': red_hits + blue_hits,
            'red_hit_numbers': red_hit_numbers,
            'blue_hit_numbers': blue_hit_numbers,
            'miss_numbers': miss_numbers,
            'hit_rate': round((red_hits + blue_hits) / 7 * 100, 2)
        }

    def _analyze_dlt_hits(self, predicted: List[str], actual: List[str]) -> Dict:
        """分析大乐透命中情况"""
        predicted_front = predicted[:5]
        actual_front = actual[:5]
        front_hit_numbers = sorted(set(predicted_front) & set(actual_front), key=int)
        front_hits = len(front_hit_numbers)

        predicted_back = predicted[5:7]
        actual_back = actual[5:7]
        back_hit_numbers = sorted(set(predicted_back) & set(actual_back), key=int)
        back_hits = len(back_hit_numbers)

        miss_numbers = [number for number in predicted if number not in actual]

        return {
            'front_hits': front_hits,
            'back_hits': back_hits,
            'total_hits': front_hits + back_hits,
            'front_hit_numbers': front_hit_numbers,
            'back_hit_numbers': back_hit_numbers,
            'miss_numbers': miss_numbers,
            'hit_rate': round((front_hits + back_hits) / 7 * 100, 2)
        }

    def calculate_accuracy_score(self, hit_analysis: Dict, lottery_type: str) -> float:
        """计算带区域权重的号码命中评分（0-100，不是中奖概率）。"""
        rules = self.lottery_rules.get(lottery_type)
        if rules is None:
            raise ValueError(f"不支持的彩票类型: {lottery_type}")
        if not isinstance(hit_analysis, dict):
            raise ValueError("命中分析必须是字典")

        def validated_hits(key: str, maximum: int) -> int:
            value = hit_analysis.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
                raise ValueError(f"无效命中数: {key}={value!r}")
            return value

        if lottery_type == "双色球":
            red_hits = validated_hits('red_hits', 6)
            blue_hits = validated_hits('blue_hits', 1)
            total_hits = validated_hits('total_hits', 7)
            if total_hits != red_hits + blue_hits:
                raise ValueError("总命中数与分区命中数不一致")
            weighted_score = (red_hits / 6 * 80) + (blue_hits * 20)
        else:
            front_hits = validated_hits('front_hits', 5)
            back_hits = validated_hits('back_hits', 2)
            total_hits = validated_hits('total_hits', 7)
            if total_hits != front_hits + back_hits:
                raise ValueError("总命中数与分区命中数不一致")
            weighted_score = (front_hits / 5 * 70) + (back_hits / 2 * 30)

        return round(weighted_score, 2)

    def get_model_performance(self, model_name: str = None,
                            lottery_type: str = None,
                            days: int = 30) -> Dict:
        """
        获取模型性能统计

        Args:
            model_name: 模型名称（可选）
            lottery_type: 彩票类型（可选）
            days: 统计天数

        Returns:
            模型性能统计
        """
        if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
            raise ValueError("统计天数必须是正整数")
        if lottery_type is not None and lottery_type not in self.lottery_rules:
            raise ValueError(f"不支持的彩票类型: {lottery_type}")
        try:
            # 构建查询条件
            where_conditions = ["pv.verification_status = 'verified'"]
            params = []

            if model_name:
                # 需要联接prediction_records表
                where_conditions.append("pr.model_name = ?")
                params.append(model_name)

            if lottery_type:
                where_conditions.append("pv.lottery_type = ?")
                params.append(lottery_type)

            # 时间范围
            start_date = (datetime.now() - timedelta(days=days)).isoformat()
            where_conditions.append("pv.created_at >= ?")
            params.append(start_date)

            # 如果需要模型信息，使用联接查询
            if model_name:
                base_query = """
                    SELECT pv.*, pr.model_name
                    FROM prediction_verification pv
                    JOIN prediction_records pr ON pv.prediction_id = pr.id
                """
            else:
                base_query = """
                    SELECT pv.* FROM prediction_verification pv
                """

            if where_conditions:
                where_clause = " WHERE " + " AND ".join(where_conditions)
                query = base_query + where_clause
            else:
                query = base_query

            # 执行查询
            conn = self.db_manager.get_connection()
            try:
                cursor = conn.execute(query, params)
                records = [dict(row) for row in cursor]
            finally:
                conn.close()

            if not records:
                return {
                    'total_predictions': 0,
                    'avg_accuracy': None,
                    'max_accuracy': None,
                    'min_accuracy': None,
                    'avg_hits': None,
                    'max_hits': None,
                    'hit_distribution': {},
                    'performance_trend': [],
                    'success_rate': None,
                'hit_3_plus_rate': None,
                'success_rate_semantics': 'share_of_predictions_with_at_least_3_number_hits_not_win_rate',
                'score_semantics': 'weighted_number_hit_score_not_win_probability',
                    'has_data': False,
                    'message': '暂无已验证的预测记录'
                }

            # 统计分析
            total_predictions = len(records)
            accuracy_scores = [r.get('accuracy_score', 0) or 0 for r in records]
            hit_counts = [r.get('hit_count', 0) or 0 for r in records]

            # 命中分布
            hit_distribution = {}
            for hit_count in hit_counts:
                hit_distribution[hit_count] = hit_distribution.get(hit_count, 0) + 1

            # 性能趋势（按时间排序）
            records.sort(key=lambda x: x.get('created_at', ''))
            performance_trend = []
            window_size = max(1, len(records) // 10)  # 分为10个时间窗口

            for i in range(0, len(records), window_size):
                window = records[i:i + window_size]
                window_avg = np.mean([r.get('accuracy_score', 0) or 0 for r in window])
                window_hits = np.mean([r.get('hit_count', 0) or 0 for r in window])
                performance_trend.append({
                    'period': f"{i//window_size + 1}",
                    'avg_accuracy': round(window_avg, 2),
                    'avg_hits': round(window_hits, 2),
                    'sample_count': len(window)
                })

            hit_3_plus_rate = len([x for x in hit_counts if x >= 3]) / total_predictions * 100
            return {
                'total_predictions': total_predictions,
                'avg_accuracy': round(np.mean(accuracy_scores) if accuracy_scores else 0, 2),
                'avg_weighted_hit_score': round(np.mean(accuracy_scores) if accuracy_scores else 0, 2),
                'max_accuracy': round(np.max(accuracy_scores) if accuracy_scores else 0, 2),
                'min_accuracy': round(np.min(accuracy_scores) if accuracy_scores else 0, 2),
                'avg_hits': round(np.mean(hit_counts) if hit_counts else 0, 2),
                'max_hits': int(np.max(hit_counts)) if hit_counts else 0,
                'hit_distribution': hit_distribution,
                'performance_trend': performance_trend,
                'success_rate': round(hit_3_plus_rate, 2),
                'hit_3_plus_rate': round(hit_3_plus_rate, 2),
                'success_rate_semantics': 'share_of_predictions_with_at_least_3_number_hits_not_win_rate',
                'score_semantics': 'weighted_number_hit_score_not_win_probability',
                'has_data': True
            }

        except Exception as e:
            logger.error(f"获取模型性能统计失败: {e}")
            raise

    def get_comprehensive_statistics(self, days: int = 30,
                                     model_name: str = None,
                                     lottery_type: str = None) -> Dict:
        """获取综合统计信息；数据库异常直接向上抛出。"""
        if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
            raise ValueError("统计天数必须是正整数")
        if lottery_type is not None and lottery_type not in self.lottery_rules:
            raise ValueError(f"不支持的彩票类型: {lottery_type}")

        overall_stats = self.db_manager.get_prediction_accuracy_stats(
            lottery_type=lottery_type, days=days, model_name=model_name
        )
        if overall_stats.get('error'):
            raise RuntimeError(overall_stats['error'])

        by_lottery_type = {}
        for current_type in ([lottery_type] if lottery_type else ["双色球", "大乐透"]):
            lottery_stats = self.db_manager.get_prediction_accuracy_stats(
                lottery_type=current_type, days=days, model_name=model_name
            )
            if lottery_stats.get('error'):
                raise RuntimeError(lottery_stats['error'])
            by_lottery_type[current_type] = lottery_stats

        return {
            'filters': {'days': days, 'model_name': model_name, 'lottery_type': lottery_type},
            'overall': overall_stats,
            'by_lottery_type': by_lottery_type,
            'by_model': self._get_model_comparison_stats(days, model_name, lottery_type),
            'prediction_trend': self._get_prediction_trend(days, model_name, lottery_type),
            'hot_numbers_performance': self._get_hot_numbers_performance(days, model_name, lottery_type),
            'score_semantics': 'weighted_number_hit_score_not_win_probability'
        }

    def _get_model_comparison_stats(self, days: int,
                                    model_name: str = None,
                                    lottery_type: str = None) -> Dict:
        """获取模型对比统计"""
        conn = self.db_manager.get_connection()
        try:
            start_date = (datetime.now() - timedelta(days=days)).isoformat()
            conditions = [
                "pv.verification_status = 'verified'",
                "pv.created_at >= ?"
            ]
            params = [start_date]
            if model_name:
                conditions.append("pr.model_name = ?")
                params.append(model_name)
            if lottery_type:
                conditions.append("pv.lottery_type = ?")
                params.append(lottery_type)
            cursor = conn.execute(f'''
                SELECT pr.model_name,
                       COUNT(*) as prediction_count,
                       AVG(pv.accuracy_score) as avg_accuracy,
                       AVG(pv.hit_count) as avg_hits,
                       MAX(pv.hit_count) as max_hits
                FROM prediction_verification pv
                JOIN prediction_records pr ON pv.prediction_id = pr.id
                WHERE {' AND '.join(conditions)}
                GROUP BY pr.model_name
                ORDER BY avg_accuracy DESC
            ''', params)

            return {
                row['model_name']: {
                    'prediction_count': row['prediction_count'],
                    'avg_weighted_hit_score': round(row['avg_accuracy'] or 0, 2),
                    'avg_hits': round(row['avg_hits'] or 0, 2),
                    'max_hits': row['max_hits'] or 0
                }
                for row in cursor
            }
        finally:
            conn.close()

    def _get_prediction_trend(self, days: int,
                              model_name: str = None,
                              lottery_type: str = None) -> List[Dict]:
        """获取预测趋势"""
        conn = self.db_manager.get_connection()
        try:
            start_date = (datetime.now() - timedelta(days=days)).isoformat()
            conditions = [
                "pv.verification_status = 'verified'",
                "pv.created_at >= ?"
            ]
            params = [start_date]
            from_clause = "prediction_verification pv"
            if model_name:
                from_clause += " JOIN prediction_records pr ON pv.prediction_id = pr.id"
                conditions.append("pr.model_name = ?")
                params.append(model_name)
            if lottery_type:
                conditions.append("pv.lottery_type = ?")
                params.append(lottery_type)
            cursor = conn.execute(f'''
                SELECT DATE(pv.created_at) as prediction_date,
                       COUNT(*) as daily_predictions,
                       AVG(pv.accuracy_score) as daily_avg_weighted_hit_score,
                       AVG(pv.hit_count) as daily_avg_hits
                FROM {from_clause}
                WHERE {' AND '.join(conditions)}
                GROUP BY DATE(pv.created_at)
                ORDER BY prediction_date
            ''', params)

            return [
                {
                    'date': row['prediction_date'],
                    'predictions': row['daily_predictions'],
                    'avg_weighted_hit_score': round(row['daily_avg_weighted_hit_score'] or 0, 2),
                    'avg_hits': round(row['daily_avg_hits'] or 0, 2)
                }
                for row in cursor
            ]
        finally:
            conn.close()

    def _get_hot_numbers_performance(self, days: int,
                                     model_name: str = None,
                                     lottery_type: str = None) -> Dict:
        """统计已验证预测中各号码的选择次数和实际命中次数。"""
        conn = self.db_manager.get_connection()
        try:
            conditions = [
                "pv.verification_status = 'verified'",
                "pv.created_at >= ?",
                "pv.actual_numbers IS NOT NULL"
            ]
            params = [(datetime.now() - timedelta(days=days)).isoformat()]
            from_clause = "prediction_verification pv"
            if model_name:
                from_clause += " JOIN prediction_records pr ON pv.prediction_id = pr.id"
                conditions.append("pr.model_name = ?")
                params.append(model_name)
            if lottery_type:
                conditions.append("pv.lottery_type = ?")
                params.append(lottery_type)
            rows = conn.execute(f'''
                SELECT pv.prediction_id, pv.lottery_type,
                       pv.predicted_numbers, pv.actual_numbers
                FROM {from_clause}
                WHERE {' AND '.join(conditions)}
                ORDER BY pv.prediction_id
            ''', params).fetchall()
        finally:
            conn.close()

        counters = {}
        regions = {}
        for lottery_type, rules in self.lottery_rules.items():
            is_ssq = lottery_type == "双色球"
            regions[lottery_type] = {
                'red' if is_ssq else 'front': rules.get('red_range', rules.get('front_range')),
                'blue' if is_ssq else 'back': rules.get('blue_range', rules.get('back_range'))
            }
            counters[lottery_type] = {
                region: {
                    number: {'predicted_count': 0, 'hit_count': 0}
                    for number in range(bounds[0], bounds[1] + 1)
                }
                for region, bounds in regions[lottery_type].items()
            }

        for row in rows:
            lottery_type = row['lottery_type']
            try:
                predicted = self._normalise_numbers(
                    json.loads(row['predicted_numbers']), lottery_type
                )
                actual = self._normalise_numbers(
                    json.loads(row['actual_numbers']), lottery_type
                )
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"已验证预测 {row['prediction_id']} 的号码数据无效: {exc}"
                ) from exc

            main_key = 'red' if lottery_type == "双色球" else 'front'
            extra_key = 'blue' if lottery_type == "双色球" else 'back'
            main_count = 6 if main_key == 'red' else 5
            predicted_regions = {
                main_key: set(predicted[:main_count]),
                extra_key: set(predicted[main_count:])
            }
            actual_regions = {
                main_key: set(actual[:main_count]),
                extra_key: set(actual[main_count:])
            }
            for region, numbers in predicted_regions.items():
                for number in numbers:
                    counter = counters[lottery_type][region][number]
                    counter['predicted_count'] += 1
                    if number in actual_regions[region]:
                        counter['hit_count'] += 1

        for lottery_counters in counters.values():
            for number_stats in lottery_counters.values():
                for stats in number_stats.values():
                    stats['hit_rate'] = (
                        round(stats['hit_count'] / stats['predicted_count'] * 100, 2)
                        if stats['predicted_count'] else None
                    )

        hot_numbers = {}
        cold_numbers = {}
        for lottery_type, lottery_counters in counters.items():
            hot_numbers[lottery_type] = {}
            cold_numbers[lottery_type] = {}
            for region, number_stats in lottery_counters.items():
                ordered = sorted(
                    number_stats.items(),
                    key=lambda item: (-item[1]['predicted_count'], item[0])
                )
                hot_numbers[lottery_type][region] = [
                    {'number': number, **stats}
                    for number, stats in ordered[:5]
                ]
                cold_numbers[lottery_type][region] = [
                    {'number': number, **stats}
                    for number, stats in sorted(
                        number_stats.items(),
                        key=lambda item: (item[1]['predicted_count'], item[0])
                    )[:5]
                ]

        return {
            'verified_prediction_count': len(rows),
            'has_data': bool(rows),
            'hot_numbers': hot_numbers,
            'cold_numbers': cold_numbers,
            'number_statistics': counters,
            'analysis_note': '热门/冷门指已验证预测中选择次数最多/最少的号码，不是开奖冷热或中奖概率。',
            'hit_rate_semantics': 'hit_count_per_predicted_selection_not_win_probability'
        }

    def generate_performance_report(self, model_name: str = None,
                                  lottery_type: str = None,
                                  days: int = 30) -> str:
        """
        生成性能报告

        Args:
            model_name: 模型名称
            lottery_type: 彩票类型
            days: 统计天数

        Returns:
            性能报告文本
        """
        try:
            # 获取性能数据
            performance = self.get_model_performance(model_name, lottery_type, days)

            if not performance or performance.get('total_predictions', 0) == 0:
                return "📊 暂无可用的预测数据进行分析"

            # 生成报告
            report = f"""
📊 AI彩票预测性能分析报告
{'='*50}

🎯 基本信息:
• 分析模型: {model_name or '全部模型'}
• 彩票类型: {lottery_type or '全部类型'}
• 统计周期: 最近{days}天
• 报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

📈 预测统计:
• 预测总数: {performance['total_predictions']}
• 平均加权号码命中评分: {performance['avg_weighted_hit_score']:.2f}/100
• 最高加权号码命中评分: {performance['max_accuracy']:.2f}/100
• 最低加权号码命中评分: {performance['min_accuracy']:.2f}/100
• 平均命中数: {performance['avg_hits']:.2f}个
• 最高命中数: {performance['max_hits']}个
• 至少命中3个号码的预测占比: {performance['hit_3_plus_rate']:.2f}%
• 评分说明: 按号码命中数量及区域权重计算，不是中奖概率或投资回报率。

🎲 命中分布:
"""

            # 添加命中分布
            hit_dist = performance.get('hit_distribution', {})
            for hits, count in sorted(hit_dist.items()):
                percentage = (count / performance['total_predictions']) * 100
                report += f"• 命中{hits}个: {count}次 ({percentage:.1f}%)\n"

            # 添加性能趋势
            trend = performance.get('performance_trend', [])
            if trend:
                report += f"\n📊 性能趋势:\n"
                for period_data in trend:
                    report += f"• 阶段{period_data['period']}: 加权号码命中评分{period_data['avg_accuracy']:.2f}/100, "
                    report += f"平均命中{period_data['avg_hits']:.2f}个 (样本{period_data['sample_count']}个)\n"

            report += "\n统计口径与限制:\n"
            report += "• 仅统计验证状态为 verified 的预测记录。\n"
            report += "• 命中3个及以上不等于中奖，也不代表预测策略有效。\n"
            report += "• 样本较少或验证记录选择偏差可能使指标失真。\n"
            report += "• 彩票开奖相互独立，历史命中表现不能保证未来结果。\n"

            report += "\n分析建议:\n"
            report += "• 检查预测记录与开奖号码是否完整、按时间正确对应。\n"
            report += "• 同时查看样本量、命中分布和分区命中数，不只看单一评分。\n"
            report += "• 使用按时间划分的样本外验证，避免用训练集表现代替未来表现。\n"

            report += f"\n⚠️ 免责声明:\n"
            report += "本报告仅供参考分析，彩票具有随机性，无法保证预测准确性。\n"
            report += "请理性对待预测结果，量力而行。\n"

            return report

        except Exception as e:
            logger.error(f"生成性能报告失败: {e}")
            raise

    def _save_prediction_record(self, lottery_type: str, model_name: str,
                              predicted_numbers: List, predicted_period: str) -> int:
        """保存预测记录到prediction_records表"""
        conn = self.db_manager.get_connection()
        try:
            cursor = conn.execute('''
                INSERT INTO prediction_records
                (lottery_type, model_name, prediction_type, prediction_data, numbers_data, target_period)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                lottery_type,
                model_name,
                'first',
                f"预测期号: {predicted_period}",
                json.dumps(predicted_numbers, ensure_ascii=False),
                predicted_period
            ))

            prediction_id = cursor.lastrowid
            conn.commit()
            return prediction_id

        except Exception as e:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _get_prediction_record(self, prediction_id: int) -> Optional[Dict]:
        """获取预测记录"""
        conn = self.db_manager.get_connection()
        try:
            # 首先尝试从prediction_verification表获取
            cursor = conn.execute('''
                SELECT pv.*, pr.model_name
                FROM prediction_verification pv
                LEFT JOIN prediction_records pr ON pv.prediction_id = pr.id
                WHERE pv.prediction_id = ?
            ''', (prediction_id,))

            row = cursor.fetchone()
            if row:
                record = dict(row)
                # 解析预测号码
                if record['predicted_numbers']:
                    record['predicted_numbers'] = json.loads(record['predicted_numbers'])
                return record

            # 如果没有找到，尝试从prediction_records表获取
            cursor = conn.execute('''
                SELECT *, id as prediction_id FROM prediction_records WHERE id = ?
            ''', (prediction_id,))

            row = cursor.fetchone()
            if row:
                record = dict(row)
                # 解析号码数据
                if record.get('numbers_data'):
                    record['predicted_numbers'] = json.loads(record['numbers_data'])
                else:
                    record['predicted_numbers'] = []
                return record

            return None

        finally:
            conn.close()

    def _update_verification_record(self, prediction_id: int, actual_numbers: List,
                                  hit_count: int, accuracy_score: float,
                                  verification_date: datetime):
        """更新验证记录"""
        conn = self.db_manager.get_connection()
        try:
            actual_json = json.dumps(actual_numbers, ensure_ascii=False)

            cursor = conn.execute('''
                UPDATE prediction_verification
                SET actual_numbers = ?, hit_count = ?, accuracy_score = ?,
                    verification_status = 'verified', verification_date = ?
                WHERE prediction_id = ?
            ''', (actual_json, hit_count, accuracy_score,
                  verification_date.isoformat(), prediction_id))
            if cursor.rowcount != 1:
                conn.rollback()
                raise ValueError(f"预测验证记录不存在或不是唯一记录: {prediction_id}")
            conn.commit()

        except Exception as e:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _safe_filename_component(value: str) -> str:
        component = re.sub(r'[^\w\-]+', '_', str(value or 'all'), flags=re.UNICODE).strip('._')
        return component or 'all'

    def _export_path(self, extension: str, model_name: str, days: int) -> Path:
        output_dir = Path("statistics_export").resolve()
        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = (
            f"prediction_stats_{self._safe_filename_component(model_name)}_"
            f"{days}days_{timestamp}.{extension}"
        )
        return output_dir / filename

    def export_statistics_data(self, output_format: str = 'json',
                               model_name: str = None, days: int = 30) -> str:
        """
        导出统计数据

        Args:
            output_format: 输出格式 ('json', 'csv', 'excel')
            model_name: 模型名称
            days: 统计天数

        Returns:
            导出文件路径
        """
        try:
            # 获取统计数据
            stats_data = self.get_comprehensive_statistics(days, model_name=model_name)

            if output_format == 'json':
                return self._export_to_json(stats_data, model_name, days)
            elif output_format == 'csv':
                return self._export_to_csv(stats_data, model_name, days)
            elif output_format == 'excel':
                return self._export_to_excel(stats_data, model_name, days)
            else:
                raise ValueError(f"不支持的导出格式: {output_format}")

        except Exception as e:
            logger.error(f"导出统计数据失败: {e}")
            raise

    def _export_to_json(self, data: Dict, model_name: str, days: int) -> str:
        """导出为JSON格式"""
        filepath = self._export_path('json', model_name, days)
        with open(filepath, 'w', encoding='utf-8') as file:
            json.dump(data, file, ensure_ascii=False, indent=2, default=str)
        return str(filepath)

    def _export_to_csv(self, data: Dict, model_name: str, days: int) -> str:
        """导出为CSV格式"""
        filepath = self._export_path('csv', model_name, days)
        columns = [
            'lottery_type', 'model_name', 'total_predictions',
            'avg_hits', 'avg_weighted_hit_score'
        ]
        rows = []
        for stats in data.get('by_lottery_type', {}).values():
            for lottery_type, lottery_stats in stats.get('by_lottery_type', {}).items():
                rows.append({
                    'lottery_type': lottery_type,
                    'model_name': model_name or 'all',
                    'total_predictions': lottery_stats.get('count', 0),
                    'avg_hits': lottery_stats.get('avg_hits', 0),
                    'avg_weighted_hit_score': lottery_stats.get(
                        'avg_weighted_hit_score', lottery_stats.get('avg_accuracy', 0)
                    )
                })
        pd.DataFrame(rows, columns=columns).to_csv(
            filepath, index=False, encoding='utf-8-sig'
        )
        return str(filepath)

    def _export_to_excel(self, data: Dict, model_name: str, days: int) -> str:
        """导出为Excel格式"""
        filepath = self._export_path('xlsx', model_name, days)
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            summary = {
                'model_name': model_name or 'all',
                'days': days,
                'score_semantics': data.get('score_semantics'),
                'has_verified_data': data.get('overall', {}).get('has_data', False)
            }
            pd.DataFrame([summary]).to_excel(
                writer, sheet_name='统计说明', index=False
            )

            model_data = data.get('by_model', {})
            if model_data:
                pd.DataFrame.from_dict(model_data, orient='index').to_excel(
                    writer, sheet_name='模型对比', index=True
                )

            trend_data = data.get('prediction_trend', [])
            if trend_data:
                pd.DataFrame(trend_data).to_excel(
                    writer, sheet_name='预测趋势', index=False
                )

            hot_data = data.get('hot_numbers_performance', {})
            number_rows = []
            for lottery_type, regions in hot_data.get('number_statistics', {}).items():
                for region, number_stats in regions.items():
                    for number, stats in number_stats.items():
                        number_rows.append({
                            'lottery_type': lottery_type,
                            'region': region,
                            'number': number,
                            **stats
                        })
            pd.DataFrame(number_rows).to_excel(
                writer, sheet_name='号码命中统计', index=False
            )
        return str(filepath)


# 使用示例
if __name__ == "__main__":
    # 创建统计实例
    stats = PredictionStatistics()

    # 示例：记录预测
    prediction_id = stats.record_prediction(
        lottery_type="双色球",
        model_name="deepseek-chat",
        predicted_numbers=["01", "05", "12", "23", "28", "33", "07"],
        predicted_period="2024001"
    )

    # 示例：验证预测
    verification_result = stats.verify_prediction(
        prediction_id=prediction_id,
        actual_numbers=["02", "05", "15", "23", "29", "31", "07"]
    )

    print("验证结果:", verification_result)

    # 示例：获取性能统计
    performance = stats.get_model_performance("deepseek-chat", "双色球", 30)
    print("模型性能:", performance)

    # 示例：生成报告
    report = stats.generate_performance_report("deepseek-chat", "双色球", 30)
    print("性能报告:")
    print(report)
