"""
实时处理器 - 整合数据获取、分析和通知功能
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
import threading
import json
import os

try:
    from realtime.data_fetcher import DataFetcher
    from realtime.scheduler import TaskScheduler, get_global_scheduler
    from core.database_manager import DatabaseManager
    from ml.model_manager import ModelManager
except ImportError:
    # 回退到相对导入
    from .data_fetcher import DataFetcher
    from .scheduler import TaskScheduler, get_global_scheduler
    from ..core.database_manager import DatabaseManager
    from ..ml.model_manager import ModelManager
try:
    from ml.recommendation_engine import RecommendationEngine
except ImportError:
    from ..ml.recommendation_engine import RecommendationEngine

logger = logging.getLogger(__name__)


class RealtimeProcessor:
    """
    实时处理器
    负责协调数据获取、分析处理和结果通知
    """

    def __init__(self, db_manager: Optional[DatabaseManager] = None,
                 model_manager: Optional[ModelManager] = None,
                 scheduler: Optional[TaskScheduler] = None):
        """
        初始化实时处理器

        Args:
            db_manager: 数据库管理器
            model_manager: 模型管理器
            scheduler: 任务调度器
        """
        self.db_manager = db_manager or DatabaseManager()
        self.model_manager = model_manager or ModelManager()
        self.scheduler = scheduler or get_global_scheduler()
        self.data_fetcher = DataFetcher()

        # 推荐引擎
        self.recommendation_engines = {
            '双色球': RecommendationEngine('双色球', self.model_manager),
            '大乐透': RecommendationEngine('大乐透', self.model_manager)
        }

        # 配置
        self.config = {
            'auto_fetch_enabled': True,
            'auto_analysis_enabled': True,
            'auto_prediction_enabled': True,
            'fetch_interval_hours': 2,
            'analysis_interval_hours': 6,
            'prediction_interval_hours': 12,
            'notification_enabled': True,
            'max_data_age_hours': 48
        }

        # 回调函数
        self.callbacks = {
            'new_data': [],
            'analysis_complete': [],
            'prediction_complete': [],
            'error_occurred': []
        }

        # 状态跟踪
        self.status = {
            'last_fetch': {},
            'last_analysis': {},
            'last_prediction': {},
            'running': False
        }

        # 线程锁
        self.lock = threading.Lock()

        logger.info("实时处理器初始化完成")

    def start(self) -> bool:
        """启动实时处理器，注册或初始检查失败时返回 False。"""
        try:
            with self.lock:
                if self.status['running']:
                    logger.warning("实时处理器已经在运行")
                    return False
                self.status['running'] = True

            if not self.scheduler.running:
                self.scheduler.start()
            self._register_scheduled_tasks()
            self._initial_data_check()
            logger.info("实时处理器已启动")
            return True
        except Exception as e:
            logger.error(f"启动实时处理器失败: {e}")
            with self.lock:
                self.status['running'] = False
            try:
                self._cancel_scheduled_tasks()
            except Exception as cleanup_error:
                logger.error(f"清理启动失败时注册的任务失败: {cleanup_error}")
            self._trigger_callbacks('error_occurred', {
                'error': str(e), 'operation': 'start'
            })
            return False

    def stop(self) -> bool:
        """取消相关任务并等待在途实例结束，不误报停止成功。"""
        try:
            task_ids = self._cancel_scheduled_tasks()
            if not task_ids:
                raise RuntimeError("未取得可等待的实时任务，无法确认停止")
            if not self.scheduler.wait_for_tasks(task_ids):
                logger.error("停止超时，仍有实时任务在运行")
                return False
            with self.lock:
                self.status['running'] = False
            logger.info("实时处理器已停止")
            return True
        except Exception as e:
            logger.error(f"停止实时处理器失败: {e}")
            return False

    def register_callback(self, event_type: str, callback: Callable):
        """
        注册回调函数

        Args:
            event_type: 事件类型 ('new_data', 'analysis_complete', 'prediction_complete', 'error_occurred')
            callback: 回调函数
        """
        if event_type in self.callbacks:
            self.callbacks[event_type].append(callback)
            logger.info(f"已注册 {event_type} 事件回调")
        else:
            logger.warning(f"未知事件类型: {event_type}")

    def update_config(self, new_config: Dict):
        """更新配置"""
        try:
            with self.lock:
                self.config.update(new_config)

            # 重新注册任务前等待旧实例结束，避免同一处理器并发运行。
            if self.status['running']:
                task_ids = self._cancel_scheduled_tasks()
                if not self.scheduler.wait_for_tasks(task_ids):
                    raise RuntimeError("旧任务尚未结束，无法更新调度配置")
                self._register_scheduled_tasks()

            logger.info("配置已更新")
            return True

        except Exception as e:
            logger.error(f"更新配置失败: {e}")
            return False

    def get_status(self) -> Dict:
        """获取处理器状态"""
        with self.lock:
            return {
                'running': self.status['running'],
                'last_fetch': self.status['last_fetch'].copy(),
                'last_analysis': self.status['last_analysis'].copy(),
                'last_prediction': self.status['last_prediction'].copy(),
                'config': self.config.copy(),
                'data_fetcher_cache': self.data_fetcher.get_cache_status()
            }

    def force_fetch_data(self, lottery_type: str, periods: int = 10) -> bool:
        """
        强制获取数据

        Args:
            lottery_type: 彩票类型
            periods: 获取期数

        Returns:
            是否成功
        """
        try:
            logger.info(f"强制获取{lottery_type}数据...")

            new_data = self.data_fetcher.get_latest_data(lottery_type, periods)
            if not new_data or self._is_stale_or_demo(new_data):
                logger.warning("强制获取%s数据失败: 无新鲜真实数据", lottery_type)
                self._trigger_callbacks('error_occurred', {
                    'error': 'no_fresh_real_data', 'operation': 'force_fetch_data',
                    'lottery_type': lottery_type
                })
                return False

            if new_data:
                success = self._process_new_data(lottery_type, new_data)
                if success:
                    with self.lock:
                        self.status['last_fetch'][lottery_type] = datetime.now().isoformat()

                    self._trigger_callbacks('new_data', {
                        'lottery_type': lottery_type,
                        'data_count': len(new_data),
                        'latest_period': new_data[0].get('period', '') if new_data else ''
                    })

                    return True

            return False

        except Exception as e:
            logger.error(f"强制获取数据失败: {e}")
            self._trigger_callbacks('error_occurred', {
                'error': str(e),
                'operation': 'force_fetch_data'
            })
            return False

    def force_fetch_all_data(self, lottery_type: str, max_periods: int = 2000) -> bool:
        """
        强制获取全部历史数据

        Args:
            lottery_type: 彩票类型
            max_periods: 最大获取期数

        Returns:
            是否成功
        """
        try:
            logger.info(f"开始强制获取{lottery_type}全部历史数据...")

            all_data = self.data_fetcher.get_all_historical_data(lottery_type, max_periods)
            if not all_data or self._is_stale_or_demo(all_data):
                logger.warning("强制获取%s历史数据失败: 无新鲜真实数据", lottery_type)
                self._trigger_callbacks('error_occurred', {
                    'error': 'no_fresh_real_data', 'operation': 'force_fetch_all_data',
                    'lottery_type': lottery_type
                })
                return False

            if all_data:
                success = self._process_new_data(lottery_type, all_data)
                if success:
                    with self.lock:
                        self.status['last_fetch'][lottery_type] = datetime.now().isoformat()

                    self._trigger_callbacks('new_data', {
                        'lottery_type': lottery_type,
                        'data_count': len(all_data),
                        'latest_period': all_data[0].get('period', '') if all_data else '',
                        'fetch_type': 'all_historical'
                    })

                    logger.info(f"成功获取并处理{len(all_data)}期{lottery_type}历史数据")
                    return True

            return False

        except Exception as e:
            logger.error(f"强制获取全部数据失败: {e}")
            self._trigger_callbacks('error_occurred', {
                'error': str(e),
                'operation': 'force_fetch_all_data'
            })
            return False

    def auto_sync_all_data(self, lottery_types: List[str] = None) -> Dict[str, bool]:
        """
        自动同步所有彩票类型的全部数据

        Args:
            lottery_types: 彩票类型列表，默认为所有支持的类型

        Returns:
            各彩票类型的同步结果
        """
        if lottery_types is None:
            lottery_types = ['双色球', '大乐透']

        results = {}

        for lottery_type in lottery_types:
            try:
                logger.info(f"开始同步{lottery_type}全部数据...")

                # 自动更新只刷新缓存；必须再走严格校验和数据库写入后才能报告成功。
                self.data_fetcher.auto_update_data(lottery_type, 1)  # 1小时检查间隔
                success = self.force_fetch_data(lottery_type, 50)

                results[lottery_type] = success

                if success:
                    logger.info(f"{lottery_type}数据同步成功")
                else:
                    logger.warning(f"{lottery_type}数据同步失败")

            except Exception as e:
                logger.error(f"同步{lottery_type}数据时发生异常: {e}")
                results[lottery_type] = False

        return results

    def force_analysis(self, lottery_type: str) -> bool:
        """
        强制执行分析

        Args:
            lottery_type: 彩票类型

        Returns:
            是否成功
        """
        try:
            logger.info(f"强制分析{lottery_type}数据...")

            result = self._perform_analysis(lottery_type)

            if result and result.get('success'):
                with self.lock:
                    self.status['last_analysis'][lottery_type] = datetime.now().isoformat()

                self._trigger_callbacks('analysis_complete', {
                    'lottery_type': lottery_type,
                    'analysis_result': result
                })

                return True

            failures = result.get('errors', {}) if isinstance(result, dict) else {}
            self._trigger_callbacks('error_occurred', {
                'error': 'analysis_failed', 'operation': 'force_analysis',
                'lottery_type': lottery_type, 'failures': failures
            })
            return False

        except Exception as e:
            logger.error(f"强制分析失败: {e}")
            self._trigger_callbacks('error_occurred', {
                'error': str(e),
                'operation': 'force_analysis'
            })
            return False

    def force_prediction(self, lottery_type: str) -> Optional[Dict]:
        """
        强制生成预测

        Args:
            lottery_type: 彩票类型

        Returns:
            预测结果
        """
        try:
            logger.info(f"强制生成{lottery_type}预测...")

            result = self._generate_predictions(lottery_type)

            if result and result.get('success'):
                with self.lock:
                    self.status['last_prediction'][lottery_type] = datetime.now().isoformat()

                self._trigger_callbacks('prediction_complete', {
                    'lottery_type': lottery_type,
                    'prediction_result': result
                })

                return result

            return None

        except Exception as e:
            logger.error(f"强制预测失败: {e}")
            self._trigger_callbacks('error_occurred', {
                'error': str(e),
                'operation': 'force_prediction'
            })
            return None

    def get_latest_results(self, lottery_type: str) -> Dict:
        """获取最新的分析和预测结果"""
        conn = None
        try:
            conn = self.db_manager.get_connection()

            # 获取最新的分析结果
            cursor = conn.execute('''
                SELECT * FROM analysis_results
                WHERE lottery_type = ?
                ORDER BY created_at DESC
                LIMIT 1
            ''', (lottery_type,))

            analysis_row = cursor.fetchone()
            latest_analysis = dict(analysis_row) if analysis_row else None

            # 获取最新的预测结果
            cursor = conn.execute('''
                SELECT * FROM prediction_records
                WHERE lottery_type = ?
                ORDER BY created_at DESC
                LIMIT 1
            ''', (lottery_type,))

            prediction_row = cursor.fetchone()
            latest_prediction = dict(prediction_row) if prediction_row else None

            return {
                'analysis': latest_analysis,
                'prediction': latest_prediction,
                'last_fetch': self.status['last_fetch'].get(lottery_type),
                'last_analysis': self.status['last_analysis'].get(lottery_type),
                'last_prediction': self.status['last_prediction'].get(lottery_type)
            }

        except Exception as e:
            logger.error(f"获取最新结果失败: {e}")
            return {}
        finally:
            if conn is not None:
                conn.close()

    def _add_scheduled_task(self, task_id: str, name: str, func: Callable,
                            interval_seconds: int, args: tuple = ()) -> None:
        if not self.scheduler.add_recurring_task(
            task_id=task_id, name=name, func=func,
            interval_seconds=interval_seconds, args=args,
        ):
            raise RuntimeError(f"无法注册定时任务: {task_id}")

    def _register_scheduled_tasks(self):
        """注册定时任务，任何注册失败都向上传播。"""
        try:
            # 数据获取任务
            if self.config['auto_fetch_enabled']:
                for lottery_type in ['双色球', '大乐透']:
                    self._add_scheduled_task(
                        task_id=f"fetch_data_{lottery_type}",
                        name=f"自动获取{lottery_type}数据",
                        func=self._scheduled_fetch_data,
                        interval_seconds=self.config['fetch_interval_hours'] * 3600,
                        args=(lottery_type,)
                    )

            # 数据分析任务
            if self.config['auto_analysis_enabled']:
                for lottery_type in ['双色球', '大乐透']:
                    self._add_scheduled_task(
                        task_id=f"analysis_{lottery_type}",
                        name=f"自动分析{lottery_type}数据",
                        func=self._scheduled_analysis,
                        interval_seconds=self.config['analysis_interval_hours'] * 3600,
                        args=(lottery_type,)
                    )

            # 预测生成任务
            if self.config['auto_prediction_enabled']:
                for lottery_type in ['双色球', '大乐透']:
                    self._add_scheduled_task(
                        task_id=f"prediction_{lottery_type}",
                        name=f"自动生成{lottery_type}预测",
                        func=self._scheduled_prediction,
                        interval_seconds=self.config['prediction_interval_hours'] * 3600,
                        args=(lottery_type,)
                    )

            # 清理任务
            self._add_scheduled_task(
                task_id="cleanup_old_data",
                name="清理旧数据",
                func=self._cleanup_old_data,
                interval_seconds=24 * 3600  # 每天执行一次
            )

            logger.info("定时任务已注册")

        except Exception as e:
            logger.error(f"注册定时任务失败: {e}")
            raise

    def _cancel_scheduled_tasks(self):
        """取消定时任务；取消异常必须传播，不能伪装成空任务列表。"""
        task_ids = [
            "fetch_data_双色球", "fetch_data_大乐透",
            "analysis_双色球", "analysis_大乐透",
            "prediction_双色球", "prediction_大乐透",
            "cleanup_old_data"
        ]

        for task_id in task_ids:
            self.scheduler.cancel_task(task_id)

        logger.info("定时任务已取消")
        return task_ids

    def _initial_data_check(self):
        """初始数据检查"""
        try:
            for lottery_type in ['双色球', '大乐透']:
                # 检查数据新鲜度
                if not self.data_fetcher.is_cache_valid(lottery_type, self.config['max_data_age_hours']):
                    logger.info(f"{lottery_type}数据过期，开始获取新数据...")
                    self.force_fetch_data(lottery_type)

        except Exception as e:
            logger.error(f"初始数据检查失败: {e}")

    def _scheduled_fetch_data(self, lottery_type: str) -> bool:
        """定时数据获取任务，失败不更新状态或发送成功通知。"""
        return self.force_fetch_data(lottery_type, 5)

    def _scheduled_analysis(self, lottery_type: str) -> bool:
        """定时数据分析任务。"""
        return self.force_analysis(lottery_type)

    def _scheduled_prediction(self, lottery_type: str) -> bool:
        """定时预测生成任务。"""
        return self.force_prediction(lottery_type) is not None

    @staticmethod
    def _is_stale_or_demo(data: List[Dict]) -> bool:
        """拒绝过期缓存及任何演示/模拟记录。"""
        if getattr(data, 'stale', False):
            return True
        return any(
            item.get('stale') or item.get('is_demo') or item.get('demo')
            or item.get('source') in {'demo', 'simulator', 'data_simulator'}
            for item in data if isinstance(item, dict)
        )

    def _process_new_data(self, lottery_type: str, new_data: List[Dict]) -> bool:
        """严格校验并逐条保存，任何坏记录或保存异常都明确返回失败。"""
        try:
            if not new_data or self._is_stale_or_demo(new_data):
                raise ValueError("数据为空、过期或属于演示数据")
            code = DataFetcher._lottery_code(lottery_type)
            validated = []
            periods = set()
            for item in new_data:
                record = DataFetcher._normalise_record(item, code)
                if not record or not record.get('date'):
                    raise ValueError(f"开奖数据不完整或格式无效: {item}")
                if record['period'] in periods:
                    raise ValueError(f"重复期号: {record['period']}")
                periods.add(record['period'])
                validated.append(record)

            # 数据库批量接口会静默跳过坏记录，这里使用会抛异常的逐条接口。
            for record in validated:
                self.db_manager.save_lottery_history(
                    lottery_type, record['period'], record['date'], record['numbers']
                )
            logger.info("已严格保存%s条%s数据", len(validated), lottery_type)
            return True
        except Exception as e:
            logger.error(f"处理新数据失败: {e}")
            self._trigger_callbacks('error_occurred', {
                'error': str(e), 'operation': 'process_new_data',
                'lottery_type': lottery_type
            })
            return False

    def _perform_analysis(self, lottery_type: str) -> Dict:
        """逐项执行并持久化分析；至少一项真实成功才报告完成。"""
        try:
            history_data = self.db_manager.get_lottery_history(lottery_type, limit=100)
            if not history_data:
                return {
                    'success': False,
                    'results': {},
                    'errors': {'history': '没有历史数据可供分析'},
                }

            try:
                from analysis.advanced_analysis import AdvancedAnalysis
            except ImportError:
                from ..analysis.advanced_analysis import AdvancedAnalysis

            analyzer = AdvancedAnalysis(lottery_type)
            analysis_specs = (
                ('correlation', analyzer.correlation_analysis),
                ('seasonality', analyzer.seasonality_detection),
                ('anomaly', analyzer.anomaly_detection),
                ('pattern', analyzer.pattern_recognition),
                ('clustering', analyzer.clustering_analysis),
            )
            analysis_results = {}
            errors = {}
            for analysis_type, analyze in analysis_specs:
                try:
                    result = analyze(history_data)
                    if not isinstance(result, dict) or not result:
                        raise ValueError("分析结果为空或格式无效")
                    if result.get('error'):
                        raise RuntimeError(str(result['error']))
                    self.db_manager.save_analysis_result(
                        lottery_type, analysis_type, "最近100期", result
                    )
                    analysis_results[analysis_type] = result
                except Exception as exc:
                    errors[analysis_type] = str(exc)
                    logger.error("%s %s分析失败: %s", lottery_type, analysis_type, exc)

            return {
                'success': bool(analysis_results),
                'results': analysis_results,
                'errors': errors,
            }
        except Exception as exc:
            logger.error("执行分析失败: %s", exc)
            return {'success': False, 'results': {}, 'errors': {'analysis': str(exc)}}

    def _generate_predictions(self, lottery_type: str) -> Optional[Dict]:
        """生成预测"""
        try:
            # DatabaseManager 的实际公开接口是 get_lottery_history。
            history_data = self.db_manager.get_lottery_history(lottery_type, limit=100)
            if not history_data:
                logger.warning(f"{lottery_type}没有历史数据可供预测")
                return None
            # RecommendationEngine 使用 date 字段，数据库返回的是 draw_date。
            history_data = [
                {**item, 'date': item.get('date') or item.get('draw_date')}
                for item in history_data
            ]

            recommendation_engine = self.recommendation_engines[lottery_type]
            result = recommendation_engine.generate_recommendations(
                history_data, num_recommendations=5
            )
            if not result.get('success'):
                return result

            # 这些推荐未经概率校准，不能把启发式分数包装成统计置信度。
            result['method'] = 'heuristic'
            result['confidence'] = None
            result['confidence_scores'] = []
            for recommendation in result.get('recommendations', []):
                recommendation['method'] = 'heuristic'
                recommendation['confidence'] = None

            for i, recommendation in enumerate(result.get('recommendations', [])):
                prediction_data = {
                    'red_balls': recommendation['red_balls'],
                    'blue_balls': recommendation['blue_balls'],
                    'confidence': None,
                    'method': 'heuristic',
                    'strategy': recommendation.get('strategy', 'unknown'),
                    'type': recommendation.get('type', 'recommendation')
                }
                self._save_heuristic_prediction(
                    lottery_type,
                    f"RecommendationEngine_{lottery_type}",
                    f"heuristic_recommendation_{i + 1}",
                    prediction_data,
                    [recommendation['red_balls'], recommendation['blue_balls']],
                )
            return result

        except Exception as e:
            logger.error(f"生成预测失败: {e}")
            return None

    def _save_heuristic_prediction(self, lottery_type: str, model_name: str,
                                   prediction_type: str, prediction_data: Dict,
                                   numbers_data: List) -> int:
        """优先使用数据库公开接口，并兼容不提供 connection.lastrowid 的环境。"""
        prediction_json = json.dumps(prediction_data, ensure_ascii=False)
        try:
            return self.db_manager.save_prediction_record(
                lottery_type, model_name, prediction_type,
                prediction_json, numbers_data,
            )
        except AttributeError as exc:
            # DatabaseManager 的公开接口在部分 Python 版本提交后才读取
            # connection.lastrowid。不能修改 core，因此仅对该已知缺陷做等效回退。
            if 'lastrowid' not in str(exc):
                raise

        conn = self.db_manager.get_connection()
        try:
            cursor = conn.execute(
                '''INSERT INTO prediction_records
                   (lottery_type, model_name, prediction_type, prediction_data,
                    numbers_data, target_period)
                   VALUES (?, ?, ?, ?, ?, NULL)''',
                (lottery_type, model_name, prediction_type, prediction_json,
                 json.dumps(numbers_data, ensure_ascii=False)),
            )
            record_id = cursor.lastrowid
            conn.commit()
            return record_id
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _cleanup_old_data(self):
        """清理旧数据"""
        try:
            logger.info("开始清理旧数据...")

            # 清理过期的分析结果
            cutoff_time = datetime.now() - timedelta(days=30)

            conn = self.db_manager.get_connection()

            # 删除过期的分析结果
            cursor = conn.execute('''
                DELETE FROM analysis_results
                WHERE created_at < ? OR (expires_at IS NOT NULL AND expires_at < ?)
            ''', (cutoff_time.isoformat(), datetime.now().isoformat()))

            deleted_analysis = cursor.rowcount

            # 清理调度器的已完成任务
            self.scheduler.cleanup_completed_tasks(max_age_hours=48)

            conn.commit()
            logger.info(f"清理完成：删除了{deleted_analysis}条过期分析结果")

        except Exception as e:
            logger.error(f"清理旧数据失败: {e}")
            return False
        finally:
            if 'conn' in locals():
                conn.close()
        return True

    def _trigger_callbacks(self, event_type: str, data: Dict):
        """触发回调函数"""
        try:
            for callback in tuple(self.callbacks.get(event_type, [])):
                try:
                    callback(data)
                except Exception as e:
                    logger.error(f"回调函数执行失败: {e}")

        except Exception as e:
            logger.error(f"触发回调失败: {e}")

    def export_status_report(self, filepath: str) -> bool:
        """导出状态报告"""
        try:
            report = {
                'export_time': datetime.now().isoformat(),
                'processor_status': self.get_status(),
                'scheduler_stats': self.scheduler.get_statistics(),
                'latest_results': {}
            }

            # 获取各彩票类型的最新结果
            for lottery_type in ['双色球', '大乐透']:
                report['latest_results'][lottery_type] = self.get_latest_results(lottery_type)

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

            logger.info(f"状态报告已导出到: {filepath}")
            return True

        except Exception as e:
            logger.error(f"导出状态报告失败: {e}")
            return False
