"""
AI彩票预测系统 - 增强版主界面
集成了数据可视化、预测统计、自动分析等新功能
"""

import sys
import json
import re
from datetime import datetime
import logging
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QTextEdit, QPushButton,
    QVBoxLayout, QHBoxLayout, QMessageBox, QComboBox, QLineEdit, QCompleter,
    QFrame, QGroupBox, QProgressBar, QSplitter, QSizePolicy, QSpacerItem,
    QTabWidget, QMenuBar, QMenu, QAction, QStatusBar, QToolBar, QFileDialog,
    QCheckBox, QSpinBox, QSlider, QGridLayout, QScrollArea, QDialog,
    QDialogButtonBox, QFormLayout
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QSettings
from PyQt5.QtGui import QFont, QPalette, QColor, QPixmap, QIcon, QKeySequence

# 导入原有模块
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from core.database_adapter import DatabaseAdapter
except ImportError:
    from database_adapter import DatabaseAdapter

# 导入新功能模块
try:
    from gui.chart_widgets import ChartsMainWidget
    from analysis.prediction_statistics import PredictionStatistics
    from analysis.lottery_analysis import LotteryAnalysis
    from utils.data_export import DataExporter
    from analysis.lottery_visualization import LotteryVisualization
    from ml.model_manager import ModelManager
    from ml.recommendation_engine import RecommendationEngine
    from realtime.data_fetcher import DataFetcher
    from core.database_manager import DatabaseManager
except ImportError:
    # 回退到其他导入方式
    import importlib.util
    import os

    # 添加上级目录到路径
    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if parent_dir not in sys.path:
        sys.path.append(parent_dir)

    # 直接导入
    from chart_widgets import ChartsMainWidget
    from analysis.prediction_statistics import PredictionStatistics
    from analysis.lottery_analysis import LotteryAnalysis
    from utils.data_export import DataExporter
    from analysis.lottery_visualization import LotteryVisualization
    from ml.model_manager import ModelManager
    from ml.recommendation_engine import RecommendationEngine
    from realtime.data_fetcher import DataFetcher
    from core.database_manager import DatabaseManager

# 导入原有的控件类
try:
    from gui.llm_predictor_gui import SearchableComboBox, StyledButton, SecondaryButton
except ImportError:
    from llm_predictor_gui import SearchableComboBox, StyledButton, SecondaryButton

logger = logging.getLogger(__name__)


def parse_period_count(text: str) -> int:
    match = re.search(r'\d+', text)
    if not match:
        raise ValueError(f"无法解析期数范围: {text}")
    return int(match.group())


class PredictionThread(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, lottery_type, model_name, periods=100, secondary=False):
        super().__init__()
        self.lottery_type = lottery_type
        self.model_name = model_name
        self.periods = periods
        self.secondary = secondary

    def run(self):
        db_manager = None
        try:
            self.progress.emit(10, "读取本地开奖历史...")
            db_manager = DatabaseManager()
            history = db_manager.get_lottery_history(self.lottery_type, self.periods)
            history = sorted(history, key=lambda item: str(item.get('period', '')))
            if len(history) < 10:
                raise ValueError("本地历史数据不足10期，请先在历史数据页刷新真实开奖数据")

            self.progress.emit(30, "训练所选机器学习模型...")
            manager = ModelManager()
            model_type = self.model_name
            if model_type == "自动选择":
                model_type = manager.auto_select_model(self.lottery_type, history)
            if model_type not in manager.supported_models:
                raise ValueError(f"当前环境不支持模型: {model_type}")
            model = manager.create_model(model_type, self.lottery_type)
            if model is None:
                raise ValueError(f"无法创建模型: {model_type}")
            model_key = f"{model_type}_{self.lottery_type}"
            if not manager.train_model(model_key, history):
                raise ValueError("模型训练失败，未生成预测")

            self.progress.emit(70, "执行模型推理..." if not self.secondary else "生成多策略推荐...")
            if self.secondary:
                engine = RecommendationEngine(self.lottery_type, manager)
                result = engine.generate_recommendations(history, num_recommendations=5)
            else:
                result = manager.predict_with_model(model_key, history)

            if not result.get('success'):
                raise ValueError(result.get('error', '预测失败'))
            recommendations = result.get('recommendations') or [{
                'red_balls': result.get('red_balls', []),
                'blue_balls': result.get('blue_balls', []),
                'type': result.get('method', model_type),
                'confidence': result.get('confidence')
            }]
            if not recommendations:
                raise ValueError("模型未返回有效号码组合")

            result.update({
                'model_name': model_type,
                'lottery_type': self.lottery_type,
                'history_count': len(history),
                'recommendations': recommendations,
                'prediction_type': 'second' if self.secondary else 'first'
            })
            self.progress.emit(90, "保存真实预测记录...")
            for recommendation in recommendations:
                numbers = db_manager._validate_and_normalize_numbers(
                    self.lottery_type, self._normalize_recommendation(recommendation)
                )
                db_manager.save_prediction_record(
                    lottery_type=self.lottery_type,
                    model_name=model_type,
                    prediction_type=result['prediction_type'],
                    prediction_data=json.dumps(result, ensure_ascii=False, default=str),
                    numbers_data=numbers,
                    target_period=result.get('target_period')
                )
            self.progress.emit(100, "预测完成")
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if db_manager is not None:
                db_manager.close()

    def _normalize_recommendation(self, recommendation):
        numbers = {
            'red_balls': recommendation.get('red_balls', []),
            'blue_balls': recommendation.get('blue_balls', []),
            'front_area': recommendation.get('front_area', recommendation.get('front', [])),
            'back_area': recommendation.get('back_area', recommendation.get('back', []))
        }
        if self.lottery_type == '双色球':
            return {
                'red_balls': numbers['red_balls'],
                'blue_balls': numbers['blue_balls']
            }
        return {
            'front_area': numbers['front_area'] or numbers['red_balls'],
            'back_area': numbers['back_area'] or numbers['blue_balls']
        }


class HistoryRefreshThread(QThread):
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, lottery_type, periods, force=False, timeout=10, cache_ttl_hours=24):
        super().__init__()
        self.lottery_type = lottery_type
        self.periods = periods
        self.force = force
        self.timeout = timeout
        self.cache_ttl_hours = cache_ttl_hours

    def run(self):
        fetcher = None
        db_manager = None
        try:
            self.progress.emit(10, "请求真实开奖数据...")
            fetcher = DataFetcher(timeout=self.timeout, cache_ttl_hours=self.cache_ttl_hours)
            if self.force:
                fetcher.clear_cache(self.lottery_type)
            data = fetcher.get_latest_data(self.lottery_type, periods=self.periods)
            if not data:
                raise ValueError("远程数据源和本地缓存均未返回有效开奖数据")

            self.progress.emit(60, "校验并写入数据库...")
            db_manager = DatabaseManager()
            valid_rows = []
            for row in data:
                try:
                    numbers = db_manager._validate_and_normalize_numbers(
                        self.lottery_type, row.get('numbers', {})
                    )
                    if not row.get('period') or not row.get('date'):
                        raise ValueError("期号或开奖日期缺失")
                    valid_rows.append({**row, 'numbers': numbers})
                except (TypeError, ValueError) as exc:
                    logger.warning("跳过无效开奖数据 %s: %s", row.get('period'), exc)
            if not valid_rows:
                raise ValueError("数据源返回的记录均未通过开奖号码校验")
            db_manager.save_lottery_history_batch(self.lottery_type, valid_rows)
            history = db_manager.get_lottery_history(self.lottery_type, self.periods)
            stale = bool(getattr(data, 'stale', any(bool(row.get('stale')) for row in data)))
            self.progress.emit(100, "历史数据更新完成")
            self.finished.emit({
                'fetched_count': len(valid_rows),
                'history': history,
                'stale': stale,
                'source': getattr(data, 'source', data[0].get('source', '未知'))
            })
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if fetcher is not None:
                fetcher.close()
            if db_manager is not None:
                db_manager.close()


class AnalysisThread(QThread):
    """数据分析后台线程"""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, lottery_type, period_range, analysis_type='comprehensive', force_refresh=False):
        super().__init__()
        self.lottery_type = lottery_type
        self.period_range = period_range
        self.analysis_type = analysis_type
        self.force_refresh = force_refresh
        self.analysis = LotteryAnalysis()

    def run(self):
        try:
            self.progress.emit(10, "开始数据分析...")

            if self.analysis_type == 'comprehensive':
                self.progress.emit(30, "执行综合分析...")
                result = self.analysis.comprehensive_analysis(
                    self.lottery_type, self.period_range, force_refresh=self.force_refresh
                )

            elif self.analysis_type == 'report':
                self.progress.emit(30, "生成分析报告...")
                report = self.analysis.generate_analysis_report(self.lottery_type, self.period_range)
                result = {'report': report}
            else:
                raise ValueError(f"不支持的分析类型: {self.analysis_type}")

            if not isinstance(result, dict) or result.get('error'):
                raise ValueError(result.get('error', '分析未返回有效结果') if isinstance(result, dict) else '分析结果格式无效')
            if self.analysis_type == 'report' and not result.get('report'):
                raise ValueError("分析报告为空")

            self.progress.emit(100, "分析完成")
            self.finished.emit(result)

        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.analysis.db_manager.close()


class StatisticsThread(QThread):
    """统计分析后台线程"""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, days=30, model_name=None, lottery_type=None):
        super().__init__()
        self.days = days
        self.model_name = model_name
        self.lottery_type = lottery_type
        self.statistics = PredictionStatistics()

    def run(self):
        try:
            self.progress.emit(20, "获取统计数据...")
            result = self.statistics.get_comprehensive_statistics(
                self.days, model_name=self.model_name, lottery_type=self.lottery_type
            )

            self.progress.emit(60, "生成性能报告...")
            report = self.statistics.generate_performance_report(
                model_name=self.model_name,
                lottery_type=self.lottery_type,
                days=self.days
            )
            result['report'] = report
            if not isinstance(report, str) or not report.strip():
                raise ValueError("统计性能报告为空")

            self.progress.emit(100, "统计完成")
            self.finished.emit(result)

        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.statistics.db_manager.close()


class ExportThread(QThread):
    """数据导出后台线程"""
    finished = pyqtSignal(str)
    error = pyqtSignal(str)
    progress = pyqtSignal(int, str)

    def __init__(self, export_type, export_format, **kwargs):
        super().__init__()
        self.export_type = export_type
        self.export_format = export_format
        self.kwargs = kwargs
        self.exporter = DataExporter()

    def run(self):
        try:
            self.progress.emit(20, "准备导出数据...")

            if self.export_type == 'prediction':
                self.progress.emit(50, "导出预测数据...")
                filepath = self.exporter.export_prediction_data(
                    export_format=self.export_format,
                    **self.kwargs
                )
            elif self.export_type == 'analysis':
                self.progress.emit(50, "导出分析报告...")
                filepath = self.exporter.export_analysis_report(
                    export_format=self.export_format,
                    **self.kwargs
                )
            elif self.export_type == 'comprehensive':
                self.progress.emit(50, "导出综合报告...")
                filepath = self.exporter.export_comprehensive_report(**self.kwargs)
            else:
                raise ValueError(f"不支持的导出类型: {self.export_type}")

            if not isinstance(filepath, str) or not os.path.isfile(filepath) or os.path.getsize(filepath) == 0:
                raise ValueError("导出未生成有效文件")
            self.progress.emit(100, "导出完成")
            self.finished.emit(filepath)

        except Exception as e:
            self.error.emit(str(e))


class EnhancedPredictorWindow(QMainWindow):
    """增强版预测窗口"""

    def __init__(self):
        super().__init__()

        # 初始化设置
        self.settings = QSettings('LotteryPredictor', 'EnhancedVersion')

        # 初始化变量
        self.available_models = []
        self.model_manager = ModelManager()
        self.workers = []
        self.is_predicting = False
        self.is_secondary_predicting = False
        self.first_prediction_result = None
        self.first_prediction_numbers = []
        self.first_prediction_lottery_type = None
        self._closing = False

        # 初始化核心模块
        self.db_adapter = DatabaseAdapter()
        self.statistics = PredictionStatistics()
        self.analysis = LotteryAnalysis()
        self.exporter = DataExporter()
        self.visualization = LotteryVisualization()

        # 初始化UI
        self.setWindowTitle("🎯 AI彩票预测分析系统 - 增强版")
        self.setWindowIcon(self.create_icon())
        self.setMinimumSize(1400, 900)

        self.init_ui()
        self.create_menu_bar()
        self.create_toolbar()
        self.create_status_bar()
        self.load_models()
        self.load_settings()
        self.load_local_history()

        # 设置样式
        self.setStyleSheet(self.get_main_stylesheet())

    def create_icon(self):
        """创建应用图标"""
        pixmap = QPixmap(32, 32)
        pixmap.fill(QColor(52, 152, 219))
        return QIcon(pixmap)

    def init_ui(self):
        """初始化用户界面"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 主布局
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        # 创建主要的分割器
        main_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(main_splitter)

        # 左侧控制面板
        left_panel = self.create_left_panel()
        main_splitter.addWidget(left_panel)

        # 右侧主要内容区域
        right_panel = self.create_right_panel()
        main_splitter.addWidget(right_panel)

        # 设置分割器比例 (左侧:右侧 = 1:3)
        main_splitter.setSizes([350, 1050])

    def create_left_panel(self):
        """创建左侧控制面板"""
        panel = QFrame()
        panel.setFrameStyle(QFrame.StyledPanel)
        panel.setMaximumWidth(400)
        panel.setMinimumWidth(300)

        layout = QVBoxLayout(panel)
        layout.setSpacing(15)

        # 预测设置组
        prediction_group = self.create_prediction_group()
        layout.addWidget(prediction_group)

        # 分析设置组
        analysis_group = self.create_analysis_group()
        layout.addWidget(analysis_group)

        # 导出设置组
        export_group = self.create_export_group()
        layout.addWidget(export_group)

        # 系统信息组
        system_group = self.create_system_group()
        layout.addWidget(system_group)

        # 添加弹性空间
        layout.addStretch()

        return panel

    def create_prediction_group(self):
        """创建预测设置组"""
        group = QGroupBox("🎯 AI预测设置")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 2px solid #3498db;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #3498db;
            }
        """)

        layout = QVBoxLayout(group)

        # 模型选择
        layout.addWidget(QLabel("AI模型:"))
        self.model_combo = SearchableComboBox()
        layout.addWidget(self.model_combo)

        # 彩票类型
        layout.addWidget(QLabel("彩票类型:"))
        self.lottery_type_combo = QComboBox()
        self.lottery_type_combo.addItems(["双色球", "大乐透"])
        self.lottery_type_combo.currentTextChanged.connect(self.on_lottery_type_changed)
        layout.addWidget(self.lottery_type_combo)

        # 预测按钮组
        button_layout = QHBoxLayout()

        self.predict_button = StyledButton("🚀 开始预测")
        self.predict_button.clicked.connect(self.do_predict)
        button_layout.addWidget(self.predict_button)

        self.secondary_predict_button = SecondaryButton("🎯 二次预测")
        self.secondary_predict_button.clicked.connect(self.do_secondary_predict)
        self.secondary_predict_button.setEnabled(False)
        button_layout.addWidget(self.secondary_predict_button)

        layout.addLayout(button_layout)

        # 预测进度条
        self.prediction_progress = QProgressBar()
        self.prediction_progress.setVisible(False)
        layout.addWidget(self.prediction_progress)

        return group

    def create_analysis_group(self):
        """创建分析设置组"""
        group = QGroupBox("📊 数据分析设置")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 2px solid #e74c3c;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #e74c3c;
            }
        """)

        layout = QVBoxLayout(group)

        # 分析期数
        layout.addWidget(QLabel("分析期数:"))
        self.analysis_period_combo = QComboBox()
        self.analysis_period_combo.addItems(["最近50期", "最近100期", "最近200期", "最近500期"])
        self.analysis_period_combo.setCurrentText("最近100期")
        layout.addWidget(self.analysis_period_combo)

        # 强制刷新选项
        self.force_refresh_check = QCheckBox("强制刷新分析")
        layout.addWidget(self.force_refresh_check)

        # 分析按钮组
        analysis_button_layout = QHBoxLayout()

        self.start_analysis_button = StyledButton("🔍 开始分析")
        self.start_analysis_button.clicked.connect(self.start_comprehensive_analysis)
        analysis_button_layout.addWidget(self.start_analysis_button)

        self.view_report_button = StyledButton("📋 查看报告")
        self.view_report_button.clicked.connect(self.view_analysis_report)
        analysis_button_layout.addWidget(self.view_report_button)

        layout.addLayout(analysis_button_layout)

        # 分析进度条
        self.analysis_progress = QProgressBar()
        self.analysis_progress.setVisible(False)
        layout.addWidget(self.analysis_progress)

        return group

    def create_export_group(self):
        """创建导出设置组"""
        group = QGroupBox("💾 数据导出设置")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 2px solid #27ae60;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #27ae60;
            }
        """)

        layout = QVBoxLayout(group)

        # 导出格式
        layout.addWidget(QLabel("导出格式:"))
        self.export_format_combo = QComboBox()
        self.export_format_combo.addItems(["Excel", "PDF", "HTML", "JSON"])
        layout.addWidget(self.export_format_combo)

        # 导出内容
        layout.addWidget(QLabel("导出内容:"))
        self.export_content_combo = QComboBox()
        self.export_content_combo.addItems(["预测数据", "分析报告", "综合报告"])
        self.export_content_combo.currentTextChanged.connect(self.update_export_formats)
        layout.addWidget(self.export_content_combo)

        # 统计天数（用于预测数据导出）
        layout.addWidget(QLabel("统计天数:"))
        self.export_days_spin = QSpinBox()
        self.export_days_spin.setRange(7, 365)
        self.export_days_spin.setValue(30)
        layout.addWidget(self.export_days_spin)

        # 导出按钮
        self.export_button = StyledButton("📤 导出数据")
        self.export_button.clicked.connect(self.export_data)
        layout.addWidget(self.export_button)

        # 导出进度条
        self.export_progress = QProgressBar()
        self.export_progress.setVisible(False)
        layout.addWidget(self.export_progress)

        return group

    def create_system_group(self):
        """创建系统信息组"""
        group = QGroupBox("⚙️ 系统信息")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 2px solid #9b59b6;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #9b59b6;
            }
        """)

        layout = QVBoxLayout(group)

        # 数据库信息
        self.db_info_label = QLabel("数据库: 加载中...")
        self.db_info_label.setStyleSheet("font-size: 12px; color: #7f8c8d;")
        layout.addWidget(self.db_info_label)

        # 缓存状态
        self.cache_status_label = QLabel("缓存: 检查中...")
        self.cache_status_label.setStyleSheet("font-size: 12px; color: #7f8c8d;")
        layout.addWidget(self.cache_status_label)

        # 系统按钮组
        system_button_layout = QHBoxLayout()

        self.refresh_system_button = QPushButton("🔄")
        self.refresh_system_button.setMaximumWidth(40)
        self.refresh_system_button.clicked.connect(self.refresh_system_info)
        self.refresh_system_button.setToolTip("刷新系统信息")
        system_button_layout.addWidget(self.refresh_system_button)

        self.settings_button = QPushButton("⚙️")
        self.settings_button.setMaximumWidth(40)
        self.settings_button.clicked.connect(self.open_settings)
        self.settings_button.setToolTip("打开设置")
        system_button_layout.addWidget(self.settings_button)

        system_button_layout.addStretch()
        layout.addLayout(system_button_layout)

        # 定时更新系统信息
        self.system_timer = QTimer()
        self.system_timer.timeout.connect(self.refresh_system_info)
        self.system_timer.start(30000)  # 30秒更新一次

        # 初始加载
        QTimer.singleShot(1000, self.refresh_system_info)

        return group

    def create_right_panel(self):
        """创建右侧主要内容区域"""
        # 创建标签页控件
        self.main_tabs = QTabWidget()
        self.main_tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #bdc3c7;
                border-radius: 8px;
                background: #ffffff;
            }
            QTabBar::tab {
                background: #ecf0f1;
                border: 1px solid #bdc3c7;
                padding: 10px 20px;
                margin-right: 2px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background: #3498db;
                color: white;
            }
            QTabBar::tab:hover {
                background: #74b9ff;
                color: white;
            }
        """)

        # 预测结果标签页
        self.prediction_tab = self.create_prediction_tab()
        self.main_tabs.addTab(self.prediction_tab, "🎲 预测结果")

        # 数据可视化标签页
        self.charts_widget = ChartsMainWidget()
        self.main_tabs.addTab(self.charts_widget, "📊 数据可视化")

        # 统计分析标签页
        self.statistics_tab = self.create_statistics_tab()
        self.main_tabs.addTab(self.statistics_tab, "📈 统计分析")

        # 历史数据标签页
        self.history_tab = self.create_history_tab()
        self.main_tabs.addTab(self.history_tab, "📋 历史数据")

        return self.main_tabs

    def create_prediction_tab(self):
        """创建预测结果标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # 创建预测结果的子标签页
        prediction_tabs = QTabWidget()

        # 第一次预测结果
        self.first_result_widget = QTextEdit()
        self.first_result_widget.setReadOnly(True)
        self.first_result_widget.setPlaceholderText(
            "第一次预测结果将在这里显示...\n\n💡 使用说明:\n"
            "1. 在左侧选择AI模型和彩票类型\n"
            "2. 点击'开始预测'按钮\n"
            "3. 等待AI分析完成\n"
            "4. 完成后可生成独立二次推荐"
        )
        prediction_tabs.addTab(self.first_result_widget, "🎯 第一次预测")

        # 二次预测结果
        self.second_result_widget = QTextEdit()
        self.second_result_widget.setReadOnly(True)
        self.second_result_widget.setPlaceholderText(
            "二次预测结果将在这里显示...\n\n💡 使用说明:\n"
            "1. 先完成第一次预测\n"
            "2. 点击'二次预测'按钮\n"
            "3. 基于真实历史数据生成多策略推荐\n"
            "4. 推荐不会提高中奖概率"
        )
        prediction_tabs.addTab(self.second_result_widget, "🔥 二次预测")

        # 预测历史
        self.prediction_history_widget = QTextEdit()
        self.prediction_history_widget.setReadOnly(True)
        self.prediction_history_widget.setPlaceholderText("预测历史记录将在这里显示...")
        prediction_tabs.addTab(self.prediction_history_widget, "📚 预测历史")

        layout.addWidget(prediction_tabs)

        # 添加预测控制栏
        control_layout = QHBoxLayout()

        self.load_history_button = QPushButton("📚 加载历史")
        self.load_history_button.clicked.connect(self.load_prediction_history)
        control_layout.addWidget(self.load_history_button)

        self.clear_results_button = QPushButton("🗑️ 清空结果")
        self.clear_results_button.clicked.connect(self.clear_prediction_results)
        control_layout.addWidget(self.clear_results_button)

        self.save_prediction_button = QPushButton("💾 保存预测")
        self.save_prediction_button.clicked.connect(self.save_current_prediction)
        control_layout.addWidget(self.save_prediction_button)

        control_layout.addStretch()
        layout.addLayout(control_layout)

        return tab

    def create_statistics_tab(self):
        """创建统计分析标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # 统计控制面板
        control_panel = QGroupBox("📊 统计分析控制")
        control_layout = QHBoxLayout(control_panel)

        control_layout.addWidget(QLabel("统计天数:"))
        self.stats_days_spin = QSpinBox()
        self.stats_days_spin.setRange(7, 365)
        self.stats_days_spin.setValue(30)
        control_layout.addWidget(self.stats_days_spin)

        control_layout.addWidget(QLabel("模型筛选:"))
        self.stats_model_combo = QComboBox()
        self.stats_model_combo.addItems(["全部模型"])
        control_layout.addWidget(self.stats_model_combo)

        self.refresh_stats_button = StyledButton("🔄 更新统计")
        self.refresh_stats_button.clicked.connect(self.refresh_statistics)
        control_layout.addWidget(self.refresh_stats_button)

        control_layout.addStretch()
        layout.addWidget(control_panel)

        # 统计结果显示区域
        self.statistics_progress = QProgressBar()
        self.statistics_progress.setVisible(False)
        layout.addWidget(self.statistics_progress)

        self.statistics_result_widget = QTextEdit()
        self.statistics_result_widget.setReadOnly(True)
        self.statistics_result_widget.setPlaceholderText(
            "统计分析结果将在这里显示...\n\n💡 功能说明:\n"
            "• 已验证预测号码命中统计\n"
            "• 模型性能对比\n"
            "• 命中率分析\n"
            "• 趋势图表\n\n"
            "点击'更新统计'开始分析"
        )
        layout.addWidget(self.statistics_result_widget)

        return tab

    def create_history_tab(self):
        """创建历史数据标签页"""
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # 历史数据控制面板
        control_panel = QGroupBox("📋 历史数据管理")
        control_layout = QHBoxLayout(control_panel)

        control_layout.addWidget(QLabel("彩票类型:"))
        self.history_lottery_combo = QComboBox()
        self.history_lottery_combo.addItems(["双色球", "大乐透"])
        control_layout.addWidget(self.history_lottery_combo)

        control_layout.addWidget(QLabel("期数范围:"))
        self.history_period_combo = QComboBox()
        self.history_period_combo.addItems(["最近50期", "最近100期", "最近200期", "最近500期"])
        self.history_period_combo.setCurrentText("最近100期")
        self.history_lottery_combo.currentTextChanged.connect(lambda _: self.load_local_history())
        self.history_period_combo.currentTextChanged.connect(lambda _: self.load_local_history())
        control_layout.addWidget(self.history_period_combo)

        self.refresh_history_button = StyledButton("🔄 刷新数据")
        self.refresh_history_button.clicked.connect(self.refresh_history_data)
        control_layout.addWidget(self.refresh_history_button)

        self.force_refresh_history_button = StyledButton("🔄 强制更新")
        self.force_refresh_history_button.clicked.connect(self.force_refresh_history)
        control_layout.addWidget(self.force_refresh_history_button)

        control_layout.addStretch()
        layout.addWidget(control_panel)

        # 历史数据进度条
        self.history_progress = QProgressBar()
        self.history_progress.setVisible(False)
        layout.addWidget(self.history_progress)

        # 历史数据显示区域
        self.history_data_widget = QTextEdit()
        self.history_data_widget.setReadOnly(True)
        self.history_data_widget.setPlaceholderText(
            "历史开奖数据将在这里显示...\n\n💡 数据来源:\n"
            "• 双色球: 中国福利彩票官网\n"
            "• 大乐透: 中国体育彩票官网\n"
            "• 远程不可用时仅显示明确标记的本地缓存\n"
            "• 支持手动刷新和强制更新\n\n"
            "选择彩票类型和期数范围，然后点击'刷新数据'"
        )
        layout.addWidget(self.history_data_widget)

        return tab

    def create_menu_bar(self):
        """创建菜单栏"""
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu('文件(&F)')

        # 导出子菜单
        export_menu = file_menu.addMenu('导出数据')

        export_excel_action = QAction('导出Excel', self)
        export_excel_action.triggered.connect(lambda: self.quick_export('excel'))
        export_menu.addAction(export_excel_action)

        export_pdf_action = QAction('导出PDF', self)
        export_pdf_action.triggered.connect(lambda: self.quick_export('pdf'))
        export_menu.addAction(export_pdf_action)

        export_html_action = QAction('导出HTML', self)
        export_html_action.triggered.connect(lambda: self.quick_export('html'))
        export_menu.addAction(export_html_action)

        file_menu.addSeparator()

        exit_action = QAction('退出', self)
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 工具菜单
        tools_menu = menubar.addMenu('工具(&T)')

        clear_cache_action = QAction('清理缓存', self)
        clear_cache_action.triggered.connect(self.clear_cache)
        tools_menu.addAction(clear_cache_action)

        backup_db_action = QAction('备份数据库', self)
        backup_db_action.triggered.connect(self.backup_database)
        tools_menu.addAction(backup_db_action)

        tools_menu.addSeparator()

        settings_action = QAction('设置', self)
        settings_action.triggered.connect(self.open_settings)
        tools_menu.addAction(settings_action)

        # 帮助菜单
        help_menu = menubar.addMenu('帮助(&H)')

        about_action = QAction('关于', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        help_action = QAction('使用帮助', self)
        help_action.triggered.connect(self.show_help)
        help_menu.addAction(help_action)

    def create_toolbar(self):
        """创建工具栏"""
        toolbar = self.addToolBar('主工具栏')
        toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)

        # 预测相关按钮
        predict_action = QAction('🚀 开始预测', self)
        predict_action.triggered.connect(self.do_predict)
        toolbar.addAction(predict_action)

        analyze_action = QAction('🔍 数据分析', self)
        analyze_action.triggered.connect(self.start_comprehensive_analysis)
        toolbar.addAction(analyze_action)

        toolbar.addSeparator()

        # 导出相关按钮
        export_action = QAction('📤 导出数据', self)
        export_action.triggered.connect(self.export_data)
        toolbar.addAction(export_action)

        # 刷新按钮
        refresh_action = QAction('🔄 刷新', self)
        refresh_action.triggered.connect(self.refresh_all_data)
        toolbar.addAction(refresh_action)

        toolbar.addSeparator()

        # 设置按钮
        settings_action = QAction('⚙️ 设置', self)
        settings_action.triggered.connect(self.open_settings)
        toolbar.addAction(settings_action)

    def create_status_bar(self):
        """创建状态栏"""
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        # 主状态标签
        self.status_label = QLabel("就绪 - 欢迎使用AI彩票预测分析系统增强版")
        self.status_bar.addWidget(self.status_label)

        # 数据库状态
        self.db_status_label = QLabel("数据库: 连接中...")
        self.status_bar.addPermanentWidget(self.db_status_label)

        # 版本信息
        version_label = QLabel("v2.0 Enhanced")
        self.status_bar.addPermanentWidget(version_label)

    def get_main_stylesheet(self):
        """获取主要样式表"""
        return """
            QMainWindow {
                background-color: #ecf0f1;
            }
            QTextEdit {
                border: 2px solid #bdc3c7;
                border-radius: 8px;
                padding: 10px;
                background: #ffffff;
                font-family: 'Microsoft YaHei', 'Consolas', monospace;
                font-size: 14px;
                line-height: 1.6;
            }
            QComboBox {
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                padding: 6px;
                background: #ffffff;
                min-height: 20px;
            }
            QComboBox:focus {
                border-color: #3498db;
            }
            QSpinBox {
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                padding: 6px;
                background: #ffffff;
                min-height: 20px;
            }
            QSpinBox:focus {
                border-color: #3498db;
            }
            QProgressBar {
                border: 2px solid #bdc3c7;
                border-radius: 8px;
                text-align: center;
                background: #ecf0f1;
                color: #2c3e50;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #3498db, stop:1 #2980b9);
                border-radius: 6px;
            }
        """

    def load_models(self):
        """加载当前环境实际可用的本地模型。"""
        self.model_combo.clear()
        self.stats_model_combo.clear()
        self.available_models = ["自动选择"] + sorted(self.model_manager.supported_models)
        self.model_combo.addItems(self.available_models)
        self.stats_model_combo.addItems(["全部模型"] + sorted(self.model_manager.supported_models))

    def load_settings(self):
        """加载设置"""
        try:
            # 恢复窗口状态
            geometry = self.settings.value('geometry')
            if geometry:
                self.restoreGeometry(geometry)

            state = self.settings.value('windowState')
            if state:
                self.restoreState(state)

            # 恢复用户选择
            lottery_type = self.settings.value('lottery_type', '双色球')
            self.lottery_type_combo.setCurrentText(lottery_type)

            model = self.settings.value('model', '')
            if model and model in self.available_models:
                self.model_combo.setCurrentText(model)

        except Exception as e:
            print(f"加载设置失败: {e}")

    def save_settings(self):
        """保存设置"""
        try:
            self.settings.setValue('geometry', self.saveGeometry())
            self.settings.setValue('windowState', self.saveState())
            self.settings.setValue('lottery_type', self.lottery_type_combo.currentText())
            self.settings.setValue('model', self.model_combo.currentText())
        except Exception as e:
            print(f"保存设置失败: {e}")

    def refresh_system_info(self):
        """刷新系统信息"""
        if self._closing:
            return
        try:
            # 获取数据库信息
            db_info = self.db_adapter.get_database_info()

            cache_count = db_info.get('cache_count', 0)
            prediction_count = db_info.get('prediction_count', 0)
            db_size = db_info.get('db_size_formatted', 'N/A')

            self.db_info_label.setText(f"数据库: {prediction_count}条预测, {db_size}")
            self.cache_status_label.setText(f"缓存: {cache_count}条记录")
            self.db_status_label.setText("数据库: 已连接")

        except Exception as e:
            self.db_info_label.setText("数据库: 连接失败")
            self.cache_status_label.setText("缓存: 无法访问")
            self.db_status_label.setText("数据库: 连接错误")
            print(f"刷新系统信息失败: {e}")

    def on_lottery_type_changed(self):
        """彩票类型变更处理"""
        lottery_type = self.lottery_type_combo.currentText()
        self.history_lottery_combo.setCurrentText(lottery_type)
        if self.first_prediction_lottery_type not in (None, lottery_type):
            self.secondary_predict_button.setEnabled(False)
        self.status_label.setText(f"当前彩票类型: {lottery_type}")

    def _start_prediction(self, secondary=False):
        if secondary:
            current_lottery_type = self.lottery_type_combo.currentText()
            if (not self.first_prediction_numbers
                    or self.first_prediction_lottery_type != current_lottery_type):
                QMessageBox.warning(self, "警告", "请先完成当前彩票类型的第一次预测！")
                return
            if self.is_secondary_predicting:
                return
        elif self.is_predicting:
            return

        periods = int(self.settings.value('prediction_periods', 100))
        worker = PredictionThread(
            self.lottery_type_combo.currentText(),
            self.model_combo.currentText(),
            periods=periods,
            secondary=secondary
        )
        self.prediction_worker = worker
        self.workers.append(worker)
        worker.progress.connect(self.on_prediction_progress)
        worker.finished.connect(self.secondary_prediction_completed if secondary else self.prediction_completed)
        worker.error.connect(self.secondary_prediction_failed if secondary else self.prediction_failed)

        self.is_secondary_predicting = secondary
        self.is_predicting = not secondary
        self.predict_button.setEnabled(False)
        self.secondary_predict_button.setEnabled(False)
        self.prediction_progress.setVisible(True)
        self.prediction_progress.setRange(0, 100)
        self.status_label.setText("🔄 正在生成多策略推荐..." if secondary else "🔄 正在训练模型并执行真实预测...")
        worker.start()

    def do_predict(self):
        """执行真实本地模型预测。"""
        self._start_prediction()

    def on_prediction_progress(self, value, message):
        self.prediction_progress.setValue(value)
        self.status_label.setText(f"🔄 {message}")

    @staticmethod
    def _format_combination(recommendation):
        main = recommendation.get('red_balls') or recommendation.get('front_area') or []
        extra = recommendation.get('blue_balls') or recommendation.get('back_area') or []
        return '-'.join(f"{number:02d}" for number in main) + '+' + '-'.join(
            f"{number:02d}" for number in extra
        )

    def prediction_completed(self, result):
        """显示真实模型推理结果。"""
        try:
            lottery_type = result['lottery_type']
            recommendations = result['recommendations']
            self.first_prediction_numbers = [
                list(rec.get('red_balls') or rec.get('front_area') or []) +
                list(rec.get('blue_balls') or rec.get('back_area') or [])
                for rec in recommendations
            ]
            method = result.get('method', 'machine_learning')
            confidence = result.get('confidence')
            confidence_text = f"{confidence:.3f}" if isinstance(confidence, (int, float)) else "不适用"
            lines = [
                "🎯 真实模型预测结果", "=" * 50,
                f"🤖 使用模型: {result['model_name']}",
                f"🎲 彩票类型: {lottery_type}",
                f"⏰ 预测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"📚 训练与推理历史: {result['history_count']}期",
                f"🔬 推理方法: {method}",
                f"📊 启发式质量评分（非中奖概率）: {confidence_text}",
                "", "📊 预测号码组合:"
            ]
            lines.extend(
                f"第{index}组: {self._format_combination(rec)}"
                for index, rec in enumerate(recommendations, 1)
            )
            lines.extend([
                "", "⚠️ 风险提示:",
                "彩票开奖具有随机性，历史模式和模型评分不能保证未来中奖。",
                "本结果仅供学习和研究，请理性投注。"
            ])
            self.first_prediction_lottery_type = lottery_type
            self.first_result_widget.setPlainText("\n".join(lines))
            self.main_tabs.setCurrentIndex(0)
            self.secondary_predict_button.setEnabled(True)
            self.status_label.setText("✅ 真实模型预测完成")
        except Exception as exc:
            self.prediction_failed(str(exc))
        finally:
            self.is_predicting = False
            self.predict_button.setEnabled(True)
            self.prediction_progress.setVisible(False)

    def prediction_failed(self, error_msg):
        """预测失败处理"""
        QMessageBox.critical(self, "预测失败", f"预测过程中出现错误:\n{error_msg}")
        self.status_label.setText("❌ 预测失败")
        self.first_result_widget.setPlainText(f"预测失败：{error_msg}")
        self.first_prediction_result = None
        self.first_prediction_numbers = []
        self.first_prediction_lottery_type = None
        self.secondary_predict_button.setEnabled(False)
        self.is_predicting = False
        self.predict_button.setEnabled(True)
        self.prediction_progress.setVisible(False)

    def do_secondary_predict(self):
        """执行真实多策略推荐。"""
        self._start_prediction(secondary=True)

    def secondary_prediction_completed(self, result):
        """显示真实推荐引擎结果。"""
        try:
            recommendations = result['recommendations']
            lines = [
                "🎯 多策略推荐结果", "=" * 50,
                f"🤖 使用模型: {result['model_name']}",
                f"🎲 彩票类型: {result['lottery_type']}",
                f"⏰ 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"📚 分析历史: {result['history_count']}期",
                "", "📊 推荐组合:"
            ]
            for index, rec in enumerate(recommendations, 1):
                lines.append(
                    f"第{index}组: {self._format_combination(rec)} "
                    f"[策略: {rec.get('strategy', rec.get('type', '未知'))}]"
                )
            risk = result.get('risk_assessment', {})
            if risk and 'error' not in risk:
                lines.extend([
                    "", f"组合分布风险评分: {risk.get('average_risk', '不适用')}",
                    f"高风险组合数: {risk.get('high_risk_count', '不适用')}"
                ])
            lines.extend([
                "", "⚠️ 策略权重和风险评分不代表中奖概率。",
                "彩票开奖具有随机性，请理性投彩。"
            ])
            self.second_result_widget.setPlainText("\n".join(lines))
            self.main_tabs.setCurrentIndex(0)
            self.status_label.setText("✅ 多策略推荐完成")
        except Exception as exc:
            self.secondary_prediction_failed(str(exc))
        finally:
            self.is_secondary_predicting = False
            self.secondary_predict_button.setEnabled(True)
            self.prediction_progress.setVisible(False)

    def secondary_prediction_failed(self, error_msg):
        QMessageBox.critical(self, "二次预测失败", f"推荐生成失败:\n{error_msg}")
        self.second_result_widget.setPlainText(f"推荐失败：{error_msg}")
        self.status_label.setText("❌ 二次预测失败")
        self.is_secondary_predicting = False
        self.secondary_predict_button.setEnabled(bool(self.first_prediction_numbers))
        self.prediction_progress.setVisible(False)

    def start_comprehensive_analysis(self):
        """开始综合分析"""
        lottery_type = self.lottery_type_combo.currentText()
        period_range = self.analysis_period_combo.currentText()

        self.start_analysis_button.setEnabled(False)
        self.analysis_progress.setVisible(True)
        self.analysis_progress.setRange(0, 100)
        self.status_label.setText("🔍 正在进行综合数据分析...")

        # 启动分析线程
        self.analysis_thread = AnalysisThread(
            lottery_type, period_range, 'comprehensive', self.force_refresh_check.isChecked()
        )
        self.workers.append(self.analysis_thread)
        self.analysis_thread.progress.connect(self.on_analysis_progress)
        self.analysis_thread.finished.connect(self.on_analysis_finished)
        self.analysis_thread.error.connect(self.on_analysis_error)
        self.analysis_thread.start()

    def on_analysis_progress(self, value, message):
        """分析进度更新"""
        self.analysis_progress.setValue(value)
        self.status_label.setText(f"🔍 {message}")

    def on_analysis_finished(self, result):
        """分析完成"""
        try:
            # 切换到数据可视化标签页显示结果
            self.main_tabs.setCurrentIndex(1)

            # 触发图表更新
            if hasattr(self.charts_widget, 'refresh_all_charts'):
                self.charts_widget.refresh_all_charts()

            self.status_label.setText("✅ 综合分析完成！请查看数据可视化标签页")
            QMessageBox.information(self, "分析完成", "综合数据分析已完成！\n请查看数据可视化标签页中的分析结果。")

        except Exception as e:
            self.on_analysis_error(str(e))
        finally:
            self.start_analysis_button.setEnabled(True)
            self.analysis_progress.setVisible(False)

    def on_analysis_error(self, error_msg):
        """分析错误处理"""
        QMessageBox.warning(self, "分析失败", f"数据分析失败:\n{error_msg}")
        self.status_label.setText("❌ 数据分析失败")
        self.start_analysis_button.setEnabled(True)
        self.analysis_progress.setVisible(False)

    def view_analysis_report(self):
        """查看分析报告"""
        lottery_type = self.lottery_type_combo.currentText()
        period_range = self.analysis_period_combo.currentText()

        self.view_report_button.setEnabled(False)
        self.analysis_progress.setVisible(True)
        self.analysis_progress.setRange(0, 100)
        self.status_label.setText("📋 正在生成分析报告...")

        # 启动报告生成线程
        self.report_thread = AnalysisThread(lottery_type, period_range, 'report')
        self.workers.append(self.report_thread)
        self.report_thread.progress.connect(self.on_analysis_progress)
        self.report_thread.finished.connect(self.on_report_finished)
        self.report_thread.error.connect(self.on_report_error)
        self.report_thread.start()

    def on_report_finished(self, result):
        """报告生成完成"""
        try:
            report_text = result.get('report')
            if not isinstance(report_text, str) or not report_text.strip():
                raise ValueError("分析报告为空")

            # 创建报告显示窗口
            report_window = QWidget()
            report_window.setWindowTitle(f"{self.lottery_type_combo.currentText()}分析报告")
            report_window.setMinimumSize(800, 600)

            layout = QVBoxLayout(report_window)

            report_display = QTextEdit()
            report_display.setReadOnly(True)
            report_display.setPlainText(report_text)
            layout.addWidget(report_display)

            # 按钮组
            button_layout = QHBoxLayout()

            save_button = QPushButton("💾 保存报告")
            save_button.clicked.connect(lambda: self.save_report(report_text))
            button_layout.addWidget(save_button)

            close_button = QPushButton("❌ 关闭")
            close_button.clicked.connect(report_window.close)
            button_layout.addWidget(close_button)

            button_layout.addStretch()
            layout.addLayout(button_layout)

            report_window.show()

            self.status_label.setText("✅ 分析报告已生成")

        except Exception as e:
            self.on_report_error(str(e))
        finally:
            self.view_report_button.setEnabled(True)
            self.analysis_progress.setVisible(False)

    def on_report_error(self, error_msg):
        """报告生成错误"""
        QMessageBox.warning(self, "报告生成失败", f"生成分析报告失败:\n{error_msg}")
        self.status_label.setText("❌ 报告生成失败")
        self.view_report_button.setEnabled(True)
        self.analysis_progress.setVisible(False)

    def save_report(self, report_text):
        """保存报告"""
        try:
            filename, _ = QFileDialog.getSaveFileName(
                self, "保存分析报告",
                f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                "文本文件 (*.txt);;所有文件 (*)"
            )

            if filename:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(report_text)
                QMessageBox.information(self, "保存成功", f"报告已保存到:\n{filename}")

        except Exception as e:
            QMessageBox.warning(self, "保存失败", f"保存报告失败:\n{str(e)}")

    def update_export_formats(self):
        current = self.export_format_combo.currentText()
        self.export_format_combo.clear()
        formats = ["PDF"] if self.export_content_combo.currentText() == "综合报告" else ["Excel", "PDF", "HTML", "JSON"]
        self.export_format_combo.addItems(formats)
        if current in formats:
            self.export_format_combo.setCurrentText(current)

    def export_data(self):
        """导出数据"""
        if hasattr(self, 'export_thread') and self.export_thread.isRunning():
            return
        export_format = self.export_format_combo.currentText().lower()
        export_content = self.export_content_combo.currentText()
        lottery_type = self.lottery_type_combo.currentText()

        self.export_button.setEnabled(False)
        self.export_progress.setVisible(True)
        self.export_progress.setRange(0, 100)
        self.status_label.setText("📤 正在导出数据...")

        if export_content == "预测数据":
            export_type = 'prediction'
            export_params = {
                'lottery_type': lottery_type,
                'model_name': None if self.model_combo.currentText() == "自动选择" else self.model_combo.currentText(),
                'days': self.export_days_spin.value()
            }
        elif export_content == "分析报告":
            export_type = 'analysis'
            export_params = {
                'lottery_type': lottery_type,
                'period_range': self.analysis_period_combo.currentText(),
                'include_charts': True
            }
        elif export_content == "综合报告":
            if export_format != 'pdf':
                QMessageBox.warning(self, "格式不支持", "综合报告当前仅支持 PDF 格式。")
                self.export_button.setEnabled(True)
                self.export_progress.setVisible(False)
                return
            export_type = 'comprehensive'
            export_params = {
                'lottery_type': lottery_type,
                'model_name': None if self.model_combo.currentText() == "自动选择" else self.model_combo.currentText(),
                'period_range': self.analysis_period_combo.currentText(),
                'days': self.export_days_spin.value()
            }
        else:
            raise ValueError(f"不支持的导出内容: {export_content}")

        # 启动导出线程
        self.export_thread = ExportThread(export_type, export_format, **export_params)
        self.workers.append(self.export_thread)
        self.export_thread.progress.connect(self.on_export_progress)
        self.export_thread.finished.connect(self.on_export_finished)
        self.export_thread.error.connect(self.on_export_error)
        self.export_thread.start()

    def on_export_progress(self, value, message):
        """导出进度更新"""
        self.export_progress.setValue(value)
        self.status_label.setText(f"📤 {message}")

    def on_export_finished(self, filepath):
        """导出完成"""
        try:
            QMessageBox.information(self, "导出成功", f"数据已成功导出到:\n{filepath}")
            self.status_label.setText("✅ 数据导出完成")

        except Exception as e:
            self.on_export_error(str(e))
        finally:
            self.export_button.setEnabled(True)
            self.export_progress.setVisible(False)

    def on_export_error(self, error_msg):
        """导出错误处理"""
        QMessageBox.warning(self, "导出失败", f"数据导出失败:\n{error_msg}")
        self.status_label.setText("❌ 数据导出失败")
        self.export_button.setEnabled(True)
        self.export_progress.setVisible(False)

    def quick_export(self, format_type):
        """快速导出"""
        self.export_format_combo.setCurrentText(format_type.upper())
        self.export_data()

    def refresh_statistics(self):
        """刷新统计数据"""
        days = self.stats_days_spin.value()

        self.refresh_stats_button.setEnabled(False)
        self.statistics_progress.setVisible(True)
        self.statistics_progress.setRange(0, 100)
        self.status_label.setText("📊 正在更新统计数据...")

        # 启动统计线程
        self.stats_thread = StatisticsThread(
            days,
            model_name=None if self.stats_model_combo.currentText() == "全部模型" else self.stats_model_combo.currentText(),
            lottery_type=self.lottery_type_combo.currentText()
        )
        self.workers.append(self.stats_thread)
        self.stats_thread.progress.connect(self.on_stats_progress)
        self.stats_thread.finished.connect(self.on_stats_finished)
        self.stats_thread.error.connect(self.on_stats_error)
        self.stats_thread.start()

    def on_stats_progress(self, value, message):
        """统计进度更新"""
        self.statistics_progress.setValue(value)
        self.status_label.setText(f"📊 {message}")

    def on_stats_finished(self, result):
        """统计完成"""
        try:
            report = result.get('report', '统计数据生成失败')
            self.statistics_result_widget.setPlainText(report)

            # 切换到统计分析标签页
            self.main_tabs.setCurrentIndex(2)

            self.status_label.setText("✅ 统计数据更新完成")

        except Exception as e:
            self.on_stats_error(str(e))
        finally:
            self.refresh_stats_button.setEnabled(True)
            self.statistics_progress.setVisible(False)

    def on_stats_error(self, error_msg):
        """统计错误处理"""
        QMessageBox.warning(self, "统计失败", f"统计数据更新失败:\n{error_msg}")
        self.status_label.setText("❌ 统计数据更新失败")
        self.refresh_stats_button.setEnabled(True)
        self.statistics_progress.setVisible(False)

    def load_prediction_history(self):
        """加载预测历史"""
        try:
            history = self.db_adapter.get_prediction_history()

            if not history:
                self.prediction_history_widget.setPlainText("暂无预测历史记录")
                return

            history_text = "📚 预测历史记录\n" + "="*50 + "\n\n"

            for i, record in enumerate(history[:20], 1):  # 只显示最近20条
                history_text += f"记录 {i}:\n"
                history_text += f"• ID: {record.get('id', 'N/A')}\n"
                history_text += f"• 彩票类型: {record.get('lottery_type', 'N/A')}\n"
                history_text += f"• 模型: {record.get('model_name', 'N/A')}\n"
                history_text += f"• 类型: {record.get('prediction_type', 'N/A')}\n"
                history_text += f"• 时间: {record.get('created_at', 'N/A')}\n"
                history_text += "-" * 40 + "\n"

            self.prediction_history_widget.setPlainText(history_text)
            self.status_label.setText(f"✅ 已加载 {len(history)} 条预测历史")

        except Exception as e:
            QMessageBox.warning(self, "加载失败", f"加载预测历史失败:\n{str(e)}")

    def clear_prediction_results(self):
        """清空预测结果"""
        reply = QMessageBox.question(
            self, "确认清空",
            "确定要清空所有预测结果吗？\n此操作不可恢复。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            self.first_result_widget.clear()
            self.second_result_widget.clear()
            self.prediction_history_widget.clear()
            self.first_prediction_numbers = []
            self.first_prediction_result = None
            self.first_prediction_lottery_type = None
            self.secondary_predict_button.setEnabled(False)
            self.status_label.setText("🗑️ 预测结果已清空")

    def save_current_prediction(self):
        """保存当前预测"""
        if not self.first_result_widget.toPlainText():
            QMessageBox.warning(self, "无内容", "当前没有可保存的预测结果")
            return

        try:
            filename, _ = QFileDialog.getSaveFileName(
                self, "保存预测结果",
                f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                "文本文件 (*.txt);;所有文件 (*)"
            )

            if filename:
                content = f"第一次预测结果:\n{self.first_result_widget.toPlainText()}\n\n"

                if self.second_result_widget.toPlainText():
                    content += f"二次预测结果:\n{self.second_result_widget.toPlainText()}"

                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(content)

                QMessageBox.information(self, "保存成功", f"预测结果已保存到:\n{filename}")
                self.status_label.setText("💾 预测结果已保存")

        except Exception as e:
            QMessageBox.warning(self, "保存失败", f"保存预测结果失败:\n{str(e)}")

    def _display_history(self, history, stale=False, source=None):
        if not history:
            self.history_data_widget.setPlainText("本地暂无历史开奖数据，请点击“刷新数据”从真实数据源获取。")
            return
        lines = ["📋 历史开奖数据", "=" * 50]
        if source:
            lines.append(f"数据来源: {source}" + ("（缓存已过期）" if stale else ""))
        for row in history:
            combo = self._format_combination({'red_balls': row['numbers'].get('red_balls', []),
                                              'blue_balls': row['numbers'].get('blue_balls', []),
                                              'front_area': row['numbers'].get('front_area', []),
                                              'back_area': row['numbers'].get('back_area', [])})
            lines.append(f"{row['period']}  {row['draw_date']}  {combo}")
        self.history_data_widget.setPlainText("\n".join(lines))

    def load_local_history(self):
        """启动时只读取本地真实历史，不阻塞界面请求网络。"""
        try:
            lottery_type = self.history_lottery_combo.currentText()
            periods = parse_period_count(self.history_period_combo.currentText())
            history = self.db_adapter.db_manager.get_lottery_history(lottery_type, periods)
            self._display_history(history, source="本地数据库")
        except Exception as exc:
            self.history_data_widget.setPlainText(f"读取本地历史失败：{exc}")

    def refresh_history_data(self, force=False):
        """从真实数据源刷新开奖历史。"""
        if hasattr(self, 'history_worker') and self.history_worker.isRunning():
            return
        lottery_type = self.history_lottery_combo.currentText()
        periods = parse_period_count(self.history_period_combo.currentText())
        worker = HistoryRefreshThread(
            lottery_type,
            periods,
            force=force,
            timeout=int(self.settings.value('fetch_timeout', 10)),
            cache_ttl_hours=float(self.settings.value('cache_ttl_hours', 24))
        )
        self.history_worker = worker
        self.workers.append(worker)
        worker.progress.connect(self.on_history_progress)
        worker.finished.connect(self.on_history_finished)
        worker.error.connect(self.on_history_error)
        self.refresh_history_button.setEnabled(False)
        self.force_refresh_history_button.setEnabled(False)
        self.history_progress.setVisible(True)
        self.history_progress.setRange(0, 100)
        self.status_label.setText("🔄 正在获取真实开奖数据...")
        worker.start()

    def force_refresh_history(self):
        self.refresh_history_data(force=True)

    def on_history_progress(self, value, message):
        self.history_progress.setValue(value)
        self.status_label.setText(f"🔄 {message}")

    def on_history_finished(self, result):
        self._display_history(result['history'], result['stale'], result['source'])
        self.status_label.setText(
            f"⚠️ 已载入 {len(result['history'])} 条本地历史；远程不可用，显示过期缓存"
            if result['stale'] else f"✅ 已更新 {result['fetched_count']} 期真实开奖数据"
        )
        if result['stale']:
            QMessageBox.warning(self, "数据源不可用", "远程开奖数据源当前不可用，显示的是过期缓存，不能视为刷新成功。")
        self.refresh_history_button.setEnabled(True)
        self.force_refresh_history_button.setEnabled(True)
        self.history_progress.setVisible(False)
        self.refresh_system_info()

    def on_history_error(self, error_msg):
        QMessageBox.warning(self, "刷新失败", f"获取真实开奖数据失败:\n{error_msg}")
        self.status_label.setText("❌ 历史数据刷新失败")
        self.refresh_history_button.setEnabled(True)
        self.force_refresh_history_button.setEnabled(True)
        self.history_progress.setVisible(False)

    def refresh_all_data(self):
        """刷新所有数据"""
        self.refresh_system_info()
        self.refresh_history_data()

    def clear_cache(self):
        """清理缓存"""
        reply = QMessageBox.question(
            self, "确认清理",
            "确定要清理所有缓存数据吗？\n这将删除所有缓存的历史数据。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            try:
                self.db_adapter.clean_old_data()
                QMessageBox.information(self, "清理完成", "缓存数据已清理完成")
                self.refresh_system_info()
                self.status_label.setText("🗑️ 缓存已清理")
            except Exception as e:
                QMessageBox.warning(self, "清理失败", f"清理缓存失败:\n{str(e)}")

    def backup_database(self):
        """备份数据库"""
        try:
            backup_file = self.db_adapter.backup_database()
            QMessageBox.information(self, "备份完成", f"数据库已备份到:\n{backup_file}")
            self.status_label.setText("💾 数据库备份完成")
        except Exception as e:
            QMessageBox.warning(self, "备份失败", f"数据库备份失败:\n{str(e)}")

    def open_settings(self):
        """编辑实际生效的预测与数据刷新参数。"""
        dialog = QDialog(self)
        dialog.setWindowTitle("设置")
        form = QFormLayout(dialog)

        periods_spin = QSpinBox()
        periods_spin.setRange(10, 1000)
        periods_spin.setValue(int(self.settings.value('prediction_periods', 100)))
        form.addRow("预测使用历史期数", periods_spin)

        timeout_spin = QSpinBox()
        timeout_spin.setRange(1, 120)
        timeout_spin.setValue(int(self.settings.value('fetch_timeout', 10)))
        form.addRow("网络请求超时（秒）", timeout_spin)

        ttl_spin = QSpinBox()
        ttl_spin.setRange(1, 720)
        ttl_spin.setValue(int(self.settings.value('cache_ttl_hours', 24)))
        form.addRow("数据缓存有效期（小时）", ttl_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)

        if dialog.exec_() == QDialog.Accepted:
            self.settings.setValue('prediction_periods', periods_spin.value())
            self.settings.setValue('fetch_timeout', timeout_spin.value())
            self.settings.setValue('cache_ttl_hours', ttl_spin.value())
            self.settings.sync()
            self.status_label.setText("✅ 设置已保存")

    def show_about(self):
        """显示关于对话框"""
        about_text = """
        🎯 AI彩票预测分析系统 - 增强版

        版本: v2.0 Enhanced

        新增功能:
        • 📊 数据可视化图表
        • 📈 已验证预测号码命中统计
        • 🔍 自动数据分析
        • 💾 多格式数据导出
        • 🗄️ SQLite数据库存储

        技术栈:
        • Python + PyQt5
        • matplotlib + seaborn
        • pandas + numpy
        • SQLite + reportlab

        ⚠️ 免责声明:
        本软件仅供学习和研究使用，
        彩票具有随机性，请理性投注。
        """
        QMessageBox.about(self, "关于", about_text)

    def show_help(self):
        """显示帮助信息"""
        help_text = """
        📖 使用帮助

        🎯 预测功能:
        1. 选择AI模型和彩票类型
        2. 点击"开始预测"进行分析
        3. 完成后可生成独立二次推荐

        📊 数据分析:
        1. 设置分析期数范围
        2. 点击"开始分析"进行综合分析
        3. 查看可视化图表和统计结果

        💾 数据导出:
        1. 选择导出格式和内容类型
        2. 设置相关参数
        3. 点击"导出数据"生成文件

        📈 统计分析:
        1. 设置统计天数
        2. 选择模型筛选条件
        3. 查看号码命中统计和性能报告

        💡 小贴士:
        • 定期备份数据库
        • 清理过期缓存
        • 理性使用预测结果
        """
        QMessageBox.information(self, "使用帮助", help_text)

    def closeEvent(self, event):
        """关闭事件处理"""
        try:
            self._closing = True
            self.system_timer.stop()
            # 保存设置
            self.save_settings()

            # 等待后台任务释放数据库和网络资源
            running_workers = [worker for worker in self.workers if worker.isRunning()]
            for worker in running_workers:
                worker.requestInterruption()
            for worker in running_workers:
                if not worker.wait(2000):
                    QMessageBox.warning(
                        self, "后台任务仍在运行",
                        "请等待当前预测、分析或数据刷新完成后再关闭程序。"
                    )
                    event.ignore()
                    self._closing = False
                    self.system_timer.start(30000)
                    return
            self.workers.clear()
            if hasattr(self, 'charts_widget'):
                self.charts_widget.wait_for_workers()

            # 关闭数据库连接
            if hasattr(self, 'db_adapter') and self.db_adapter:
                self.db_adapter.close()
            if hasattr(self, 'statistics') and self.statistics:
                self.statistics.db_manager.close()
            if hasattr(self, 'analysis') and self.analysis:
                self.analysis.db_manager.close()

            event.accept()

        except Exception as e:
            print(f"关闭程序时出错: {e}")
            event.accept()


def main():
    """主函数"""
    try:
        app = QApplication(sys.argv)
        app.setStyle('Fusion')

        # 设置应用信息
        app.setApplicationName("AI彩票预测分析系统")
        app.setApplicationVersion("2.0 Enhanced")
        app.setOrganizationName("LotteryPredictor")

        # 创建主窗口
        window = EnhancedPredictorWindow()
        window.show()

        sys.exit(app.exec_())

    except Exception as e:
        print(f"程序启动失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
