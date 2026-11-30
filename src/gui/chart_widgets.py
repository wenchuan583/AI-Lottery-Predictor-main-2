"""
AI彩票预测系统 - PyQt5图表组件
提供可嵌入PyQt5界面的matplotlib图表组件
"""

import os
import sys
import matplotlib

if os.environ.get('QT_QPA_PLATFORM') == 'offscreen':
    matplotlib.use('Agg')
else:
    matplotlib.use('Qt5Agg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import seaborn as sns
from typing import Dict, List, Optional, Any
from datetime import datetime
import json
import re

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QSplitter, QTabWidget, QFrame, QScrollArea, QSizePolicy, QGroupBox,
    QProgressBar, QMessageBox, QFileDialog, QCheckBox, QSpinBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QPalette, QColor

# 添加路径
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

if __package__ and __package__.startswith('src.'):
    from ..analysis.lottery_visualization import LotteryVisualization
    from ..analysis.prediction_statistics import PredictionStatistics
    from ..analysis.lottery_analysis import LotteryAnalysis
    from ..core.database_adapter import DatabaseAdapter
    from ..ml.model_manager import ModelManager
else:
    from analysis.lottery_visualization import LotteryVisualization
    from analysis.prediction_statistics import PredictionStatistics
    from analysis.lottery_analysis import LotteryAnalysis
    from core.database_adapter import DatabaseAdapter
    from ml.model_manager import ModelManager

sns.set_style("whitegrid")
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei',
    'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans'
]
plt.rcParams['axes.unicode_minus'] = False


class MatplotlibCanvas(FigureCanvas):
    """matplotlib画布基类"""

    def __init__(self, figure=None, parent=None):
        if figure is None:
            self.figure = Figure(figsize=(12, 8), dpi=100)
        else:
            self.figure = figure

        super().__init__(self.figure)
        self.setParent(parent)

        # 设置画布属性
        FigureCanvas.setSizePolicy(self, QSizePolicy.Expanding, QSizePolicy.Expanding)
        FigureCanvas.updateGeometry(self)

        # 设置背景色
        self.figure.patch.set_facecolor('white')

    def clear_figure(self):
        """清空图表"""
        self.figure.clear()
        self.draw()


def replace_canvas(widget, old_canvas, old_toolbar, figure):
    """完整接管新Figure，避免复制时丢失图像、填色和子图布局。"""
    layout = widget.layout()
    toolbar_index = layout.indexOf(old_toolbar)
    layout.removeWidget(old_toolbar)
    layout.removeWidget(old_canvas)
    old_toolbar.deleteLater()
    old_canvas.deleteLater()
    plt.close(old_canvas.figure)
    canvas = MatplotlibCanvas(figure, widget)
    toolbar = NavigationToolbar(canvas, widget)
    layout.insertWidget(toolbar_index, toolbar)
    layout.insertWidget(toolbar_index + 1, canvas)
    canvas.draw_idle()
    return canvas, toolbar


def show_chart_error(widget, message):
    widget.canvas.figure.clear()
    axis = widget.canvas.figure.add_subplot(111)
    axis.text(0.5, 0.5, message, ha='center', va='center', transform=axis.transAxes, wrap=True)
    axis.axis('off')
    widget.canvas.draw_idle()


class ChartUpdateThread(QThread):
    """图表更新线程"""
    finished = pyqtSignal(object)  # 完成信号，传递结果
    error = pyqtSignal(str)       # 错误信号
    progress = pyqtSignal(int)    # 进度信号

    def __init__(self, chart_type, data_params, parent=None):
        super().__init__(parent)
        self.chart_type = chart_type
        self.data_params = data_params
        self.visualization = LotteryVisualization()
        self.statistics = PredictionStatistics()
        self.analysis = LotteryAnalysis()

    def run(self):
        """运行线程"""
        try:
            self.progress.emit(10)

            if self.chart_type == 'frequency':
                result = self._create_frequency_chart()
            elif self.chart_type == 'trend':
                result = self._create_trend_chart()
            elif self.chart_type == 'accuracy':
                result = self._create_accuracy_chart()
            elif self.chart_type == 'analysis':
                result = self._create_analysis_chart()
            else:
                raise ValueError(f"不支持的图表类型: {self.chart_type}")

            if result is None:
                raise ValueError("图表生成失败")
            self.progress.emit(100)
            self.finished.emit(result)

        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.statistics.db_manager.close()
            self.analysis.db_manager.close()

    @staticmethod
    def _period_count(text):
        match = re.search(r'\d+', text)
        if not match:
            raise ValueError(f"无法解析期数: {text}")
        return int(match.group())

    def _history(self, lottery_type, count):
        history = self.analysis.db_manager.get_lottery_history(lottery_type, count)
        if not history:
            raise ValueError("本地暂无历史开奖数据，请先刷新真实数据")
        return self.analysis._to_legacy_history(history, lottery_type)

    def _create_frequency_chart(self):
        """使用真实历史数据创建频率图表。"""
        self.progress.emit(30)
        lottery_type = self.data_params.get('lottery_type', '双色球')
        periods = self._period_count(self.data_params.get('period_range', '最近100期'))
        chart_type = self.data_params.get('chart_type', 'bar')
        history = self._history(lottery_type, periods)
        frequency = self.analysis._analyze_frequency(history, lottery_type)
        if frequency.get('error'):
            raise ValueError(frequency['error'])

        if lottery_type == '双色球':
            frequency_data = {
                'red_balls': {str(key): value for key, value in frequency.get('red_frequency', {}).items()},
                'blue_balls': {str(key): value for key, value in frequency.get('blue_frequency', {}).items()}
            }
        else:
            frequency_data = {
                'front_balls': {str(key): value for key, value in frequency.get('front_frequency', {}).items()},
                'back_balls': {str(key): value for key, value in frequency.get('back_frequency', {}).items()}
            }
        self.progress.emit(70)
        return self.visualization.create_number_frequency_chart(frequency_data, lottery_type, chart_type)

    def _create_trend_chart(self):
        """使用数据库中的真实开奖序列创建走势图。"""
        self.progress.emit(30)
        lottery_type = self.data_params.get('lottery_type', '双色球')
        trend_type = self.data_params.get('trend_type', 'frequency')
        history = self._history(lottery_type, self.data_params.get('period_count', 100))
        history = list(reversed(history))
        self.progress.emit(70)
        return self.visualization.create_trend_chart(history, lottery_type, trend_type)

    def _create_accuracy_chart(self):
        """只绘制已验证预测的统计结果。"""
        self.progress.emit(30)
        days = self.data_params.get('days', 30)
        model = self.data_params.get('model')
        lottery_type = self.data_params.get('lottery_type')
        if model == '全部模型':
            model = None
        if lottery_type == '全部类型':
            lottery_type = None
        accuracy_data = self.analysis.db_manager.get_prediction_accuracy_stats(
            lottery_type=lottery_type, days=days, model_name=model
        )
        if accuracy_data.get('error'):
            raise ValueError(accuracy_data['error'])
        if not accuracy_data.get('has_data'):
            raise ValueError("暂无已验证的预测记录")
        self.progress.emit(70)
        return self.visualization.create_prediction_accuracy_chart(accuracy_data)

    def _create_analysis_chart(self):
        """把真实综合分析结果适配到可视化组件。"""
        self.progress.emit(30)
        lottery_type = self.data_params.get('lottery_type', '双色球')
        period_range = self.data_params.get('period_range', '最近100期')
        result = self.analysis.comprehensive_analysis(
            lottery_type, period_range,
            force_refresh=self.data_params.get('force_refresh', False)
        )
        if result.get('error'):
            raise ValueError(result['error'])

        history = self._history(lottery_type, self._period_count(period_range))
        hot_cold = result.get('hot_cold', {})
        hot = hot_cold.get('hot', {})
        cold = hot_cold.get('cold', {})
        region = 'red' if lottery_type == '双色球' else 'front'

        missing = result.get('missing', {})
        missing_values = list((missing.get('current_red_missing') or missing.get('current_front_missing') or {}).values())
        missing_bins = {
            'range_0_5': sum(0 <= value <= 5 for value in missing_values),
            'range_6_10': sum(6 <= value <= 10 for value in missing_values),
            'range_11_20': sum(11 <= value <= 20 for value in missing_values),
            'range_20_plus': sum(value > 20 for value in missing_values)
        }

        main_numbers = []
        for record in history:
            numbers = record['numbers']
            values = numbers.get('red' if lottery_type == '双色球' else 'front', '')
            main_numbers.extend(int(value) for value in values.split(',') if value.strip().isdigit())
        odd_count = sum(value % 2 for value in main_numbers)
        midpoint = 16 if lottery_type == '双色球' else 17
        big_count = sum(value > midpoint for value in main_numbers)

        span_data = {
            'span_0_10': sum(count for value, count in result.get('span', {}).get('span_distribution', {}).items() if int(value) <= 10),
            'span_11_20': sum(count for value, count in result.get('span', {}).get('span_distribution', {}).items() if 11 <= int(value) <= 20),
            'span_21_30': sum(count for value, count in result.get('span', {}).get('span_distribution', {}).items() if 21 <= int(value) <= 30),
            'span_30_plus': sum(count for value, count in result.get('span', {}).get('span_distribution', {}).items() if int(value) > 30)
        }
        analysis_data = {
            'hot_cold': {
                'hot': list(hot.get(region, [])),
                'cold': list(cold.get(region, []))
            },
            'missing': missing_bins,
            'odd_even': {'odd_count': odd_count, 'even_count': len(main_numbers) - odd_count},
            'big_small': {'big_count': big_count, 'small_count': len(main_numbers) - big_count},
            'sum_analysis': {'recent_sums': result.get('sum_analysis', {}).get('recent_sums', [])},
            'span': span_data,
            'consecutive': result.get('consecutive', {}),
            'repeat': result.get('repeat', {}),
            'scores': result.get('scores', {})
        }
        self.progress.emit(70)
        return self.visualization.create_comprehensive_analysis_chart(analysis_data)


class FrequencyChartWidget(QWidget):
    """频率图表组件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.db_adapter = DatabaseAdapter()
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()

        # 控制面板
        control_panel = self.create_control_panel()
        layout.addWidget(control_panel)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # 图表画布
        self.canvas = MatplotlibCanvas()
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self.setLayout(layout)

    def create_control_panel(self):
        """创建控制面板"""
        panel = QGroupBox("频率分析设置")
        layout = QHBoxLayout()

        # 彩票类型选择
        layout.addWidget(QLabel("彩票类型:"))
        self.lottery_type_combo = QComboBox()
        self.lottery_type_combo.addItems(["双色球", "大乐透"])
        layout.addWidget(self.lottery_type_combo)

        # 期数选择
        layout.addWidget(QLabel("期数范围:"))
        self.period_combo = QComboBox()
        self.period_combo.addItems(["最近50期", "最近100期", "最近200期", "最近500期"])
        self.period_combo.setCurrentText("最近100期")
        layout.addWidget(self.period_combo)

        # 图表类型选择
        layout.addWidget(QLabel("图表类型:"))
        self.chart_type_combo = QComboBox()
        self.chart_type_combo.addItems(["条形图", "热力图"])
        layout.addWidget(self.chart_type_combo)

        # 更新按钮
        self.update_button = QPushButton("🔄 更新图表")
        self.update_button.clicked.connect(self.update_chart)
        layout.addWidget(self.update_button)

        # 导出按钮
        self.export_button = QPushButton("💾 导出图表")
        self.export_button.clicked.connect(self.export_chart)
        layout.addWidget(self.export_button)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def update_chart(self):
        """更新图表"""
        try:
            self.update_button.setEnabled(False)
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 100)

            # 获取参数
            lottery_type = self.lottery_type_combo.currentText()
            period_range = self.period_combo.currentText()
            chart_type = 'bar' if self.chart_type_combo.currentText() == '条形图' else 'heatmap'

            # 启动更新线程
            self.update_thread = ChartUpdateThread(
                'frequency',
                {
                    'lottery_type': lottery_type,
                    'period_range': period_range,
                    'chart_type': chart_type
                }
            )

            self.update_thread.progress.connect(self.progress_bar.setValue)
            self.update_thread.finished.connect(self.on_chart_updated)
            self.update_thread.error.connect(self.on_update_error)
            self.update_thread.start()

        except Exception as e:
            self.on_update_error(str(e))

    def on_chart_updated(self, figure):
        """图表更新完成"""
        try:
            self.canvas, self.toolbar = replace_canvas(self, self.canvas, self.toolbar, figure)
        except Exception as e:
            self.on_update_error(f"更新图表显示失败: {str(e)}")
        finally:
            self.progress_bar.setVisible(False)
            self.update_button.setEnabled(True)

    def on_update_error(self, error_msg):
        """更新错误处理"""
        show_chart_error(self, f"图表更新失败：{error_msg}")
        QMessageBox.warning(self, "更新失败", f"图表更新失败:\n{error_msg}")
        self.progress_bar.setVisible(False)
        self.update_button.setEnabled(True)

    def export_chart(self):
        """导出图表"""
        try:
            filename, _ = QFileDialog.getSaveFileName(
                self, "导出图表",
                f"frequency_chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                "PNG文件 (*.png);;PDF文件 (*.pdf);;SVG文件 (*.svg)"
            )

            if filename:
                self.canvas.figure.savefig(filename, dpi=300, bbox_inches='tight')
                QMessageBox.information(self, "导出成功", f"图表已导出到:\n{filename}")

        except Exception as e:
            QMessageBox.warning(self, "导出失败", f"图表导出失败:\n{str(e)}")


class TrendChartWidget(QWidget):
    """趋势图表组件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()

        # 控制面板
        control_panel = self.create_control_panel()
        layout.addWidget(control_panel)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # 图表画布
        self.canvas = MatplotlibCanvas()
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self.setLayout(layout)

    def create_control_panel(self):
        """创建控制面板"""
        panel = QGroupBox("走势分析设置")
        layout = QHBoxLayout()

        # 彩票类型选择
        layout.addWidget(QLabel("彩票类型:"))
        self.lottery_type_combo = QComboBox()
        self.lottery_type_combo.addItems(["双色球", "大乐透"])
        layout.addWidget(self.lottery_type_combo)

        # 趋势类型选择
        layout.addWidget(QLabel("趋势类型:"))
        self.trend_type_combo = QComboBox()
        self.trend_type_combo.addItems(["频率走势", "和值走势", "形态走势"])
        layout.addWidget(self.trend_type_combo)

        # 期数设置
        layout.addWidget(QLabel("显示期数:"))
        self.period_spin = QSpinBox()
        self.period_spin.setRange(20, 500)
        self.period_spin.setValue(100)
        layout.addWidget(self.period_spin)

        # 更新按钮
        self.update_button = QPushButton("🔄 更新图表")
        self.update_button.clicked.connect(self.update_chart)
        layout.addWidget(self.update_button)

        # 导出按钮
        self.export_button = QPushButton("💾 导出图表")
        self.export_button.clicked.connect(self.export_chart)
        layout.addWidget(self.export_button)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def update_chart(self):
        """更新图表"""
        try:
            self.update_button.setEnabled(False)
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 100)

            # 获取参数
            lottery_type = self.lottery_type_combo.currentText()
            trend_type_map = {
                "频率走势": "frequency",
                "和值走势": "sum",
                "形态走势": "pattern"
            }
            trend_type = trend_type_map[self.trend_type_combo.currentText()]

            # 启动更新线程
            self.update_thread = ChartUpdateThread(
                'trend',
                {
                    'lottery_type': lottery_type,
                    'trend_type': trend_type,
                    'period_count': self.period_spin.value()
                }
            )

            self.update_thread.progress.connect(self.progress_bar.setValue)
            self.update_thread.finished.connect(self.on_chart_updated)
            self.update_thread.error.connect(self.on_update_error)
            self.update_thread.start()

        except Exception as e:
            self.on_update_error(str(e))

    def on_chart_updated(self, figure):
        """图表更新完成"""
        try:
            self.canvas, self.toolbar = replace_canvas(self, self.canvas, self.toolbar, figure)
        except Exception as e:
            self.on_update_error(f"更新图表显示失败: {str(e)}")
        finally:
            self.progress_bar.setVisible(False)
            self.update_button.setEnabled(True)

    def on_update_error(self, error_msg):
        """更新错误处理"""
        show_chart_error(self, f"图表更新失败：{error_msg}")
        QMessageBox.warning(self, "更新失败", f"图表更新失败:\n{error_msg}")
        self.progress_bar.setVisible(False)
        self.update_button.setEnabled(True)

    def export_chart(self):
        """导出图表"""
        try:
            filename, _ = QFileDialog.getSaveFileName(
                self, "导出图表",
                f"trend_chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                "PNG文件 (*.png);;PDF文件 (*.pdf);;SVG文件 (*.svg)"
            )

            if filename:
                self.canvas.figure.savefig(filename, dpi=300, bbox_inches='tight')
                QMessageBox.information(self, "导出成功", f"图表已导出到:\n{filename}")

        except Exception as e:
            QMessageBox.warning(self, "导出失败", f"图表导出失败:\n{str(e)}")


class AccuracyChartWidget(QWidget):
    """准确率图表组件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()

        # 控制面板
        control_panel = self.create_control_panel()
        layout.addWidget(control_panel)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # 图表画布
        self.canvas = MatplotlibCanvas()
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self.setLayout(layout)

    def create_control_panel(self):
        """创建控制面板"""
        panel = QGroupBox("已验证预测号码命中统计（非中奖概率）")
        layout = QHBoxLayout()

        # 统计天数
        layout.addWidget(QLabel("统计天数:"))
        self.days_spin = QSpinBox()
        self.days_spin.setRange(7, 365)
        self.days_spin.setValue(30)
        layout.addWidget(self.days_spin)

        # 模型筛选
        layout.addWidget(QLabel("AI模型:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(["全部模型"] + sorted(ModelManager().supported_models))
        layout.addWidget(self.model_combo)

        # 彩票类型筛选
        layout.addWidget(QLabel("彩票类型:"))
        self.lottery_filter_combo = QComboBox()
        self.lottery_filter_combo.addItems(["全部类型", "双色球", "大乐透"])
        layout.addWidget(self.lottery_filter_combo)

        # 更新按钮
        self.update_button = QPushButton("🔄 更新统计")
        self.update_button.clicked.connect(self.update_chart)
        layout.addWidget(self.update_button)

        # 导出按钮
        self.export_button = QPushButton("💾 导出报告")
        self.export_button.clicked.connect(self.export_report)
        layout.addWidget(self.export_button)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def update_chart(self):
        """更新图表"""
        try:
            self.update_button.setEnabled(False)
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 100)

            # 启动更新线程
            self.update_thread = ChartUpdateThread(
                'accuracy',
                {
                    'days': self.days_spin.value(),
                    'model': self.model_combo.currentText(),
                    'lottery_type': self.lottery_filter_combo.currentText()
                }
            )

            self.update_thread.progress.connect(self.progress_bar.setValue)
            self.update_thread.finished.connect(self.on_chart_updated)
            self.update_thread.error.connect(self.on_update_error)
            self.update_thread.start()

        except Exception as e:
            self.on_update_error(str(e))

    def on_chart_updated(self, figure):
        """图表更新完成"""
        try:
            self.canvas, self.toolbar = replace_canvas(self, self.canvas, self.toolbar, figure)
        except Exception as e:
            self.on_update_error(f"更新图表显示失败: {str(e)}")
        finally:
            self.progress_bar.setVisible(False)
            self.update_button.setEnabled(True)

    def on_update_error(self, error_msg):
        """统计更新错误"""
        show_chart_error(self, f"统计更新失败：{error_msg}")
        QMessageBox.warning(self, "更新失败", f"统计更新失败:\n{error_msg}")
        self.progress_bar.setVisible(False)
        self.update_button.setEnabled(True)

    def export_report(self):
        """导出报告"""
        try:
            filename, _ = QFileDialog.getSaveFileName(
                self, "导出号码命中统计报告",
                f"accuracy_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                "PDF文件 (*.pdf)"
            )

            if filename:
                if filename.endswith('.pdf'):
                    self.canvas.figure.savefig(filename, dpi=300, bbox_inches='tight')
                else:
                    raise ValueError("请选择 PDF 文件")

                QMessageBox.information(self, "导出成功", f"报告已导出到:\n{filename}")

        except Exception as e:
            QMessageBox.warning(self, "导出失败", f"报告导出失败:\n{str(e)}")


class AnalysisChartWidget(QWidget):
    """综合分析图表组件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()

        # 控制面板
        control_panel = self.create_control_panel()
        layout.addWidget(control_panel)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # 图表画布
        self.canvas = MatplotlibCanvas()
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

        self.setLayout(layout)

    def create_control_panel(self):
        """创建控制面板"""
        panel = QGroupBox("综合分析设置")
        layout = QHBoxLayout()

        # 彩票类型选择
        layout.addWidget(QLabel("彩票类型:"))
        self.lottery_type_combo = QComboBox()
        self.lottery_type_combo.addItems(["双色球", "大乐透"])
        layout.addWidget(self.lottery_type_combo)

        # 分析期数
        layout.addWidget(QLabel("分析期数:"))
        self.period_combo = QComboBox()
        self.period_combo.addItems(["最近50期", "最近100期", "最近200期", "最近500期"])
        self.period_combo.setCurrentText("最近100期")
        layout.addWidget(self.period_combo)

        # 强制刷新
        self.force_refresh_check = QCheckBox("强制刷新")
        layout.addWidget(self.force_refresh_check)

        # 开始分析按钮
        self.analyze_button = QPushButton("🔍 开始分析")
        self.analyze_button.clicked.connect(self.start_analysis)
        layout.addWidget(self.analyze_button)

        # 导出按钮
        self.export_button = QPushButton("💾 导出分析")
        self.export_button.clicked.connect(self.export_analysis)
        layout.addWidget(self.export_button)

        layout.addStretch()
        panel.setLayout(layout)
        return panel

    def start_analysis(self):
        """开始综合分析"""
        try:
            self.analyze_button.setEnabled(False)
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 100)

            # 启动分析线程
            self.update_thread = ChartUpdateThread(
                'analysis',
                {
                    'lottery_type': self.lottery_type_combo.currentText(),
                    'period_range': self.period_combo.currentText(),
                    'force_refresh': self.force_refresh_check.isChecked()
                }
            )

            self.update_thread.progress.connect(self.progress_bar.setValue)
            self.update_thread.finished.connect(self.on_analysis_completed)
            self.update_thread.error.connect(self.on_analysis_error)
            self.update_thread.start()

        except Exception as e:
            self.on_analysis_error(str(e))

    def on_analysis_completed(self, figure):
        """分析完成"""
        try:
            self.canvas, self.toolbar = replace_canvas(self, self.canvas, self.toolbar, figure)
        except Exception as e:
            self.on_analysis_error(f"显示分析结果失败: {str(e)}")
        finally:
            self.progress_bar.setVisible(False)
            self.analyze_button.setEnabled(True)

    def on_analysis_error(self, error_msg):
        """分析错误处理"""
        show_chart_error(self, f"综合分析失败：{error_msg}")
        QMessageBox.warning(self, "分析失败", f"综合分析失败:\n{error_msg}")
        self.progress_bar.setVisible(False)
        self.analyze_button.setEnabled(True)

    def export_analysis(self):
        """导出分析结果"""
        try:
            filename, _ = QFileDialog.getSaveFileName(
                self, "导出综合分析",
                f"comprehensive_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                "PNG文件 (*.png);;PDF文件 (*.pdf)"
            )

            if filename:
                if filename.endswith(('.png', '.pdf')):
                    self.canvas.figure.savefig(filename, dpi=300, bbox_inches='tight')
                else:
                    raise ValueError("请选择 PNG 或 PDF 文件")

                QMessageBox.information(self, "导出成功", f"分析结果已导出到:\n{filename}")

        except Exception as e:
            QMessageBox.warning(self, "导出失败", f"分析导出失败:\n{str(e)}")


class ChartsMainWidget(QWidget):
    """图表主组件（集成所有图表标签页）"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout()

        # 创建标题
        title_label = QLabel("📊 数据可视化分析中心")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        title_label.setStyleSheet("""
            QLabel {
                color: #2c3e50;
                padding: 10px;
                background: #ecf0f1;
                border-radius: 8px;
                margin-bottom: 10px;
            }
        """)
        layout.addWidget(title_label)

        # 创建标签页
        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                background: #ffffff;
            }
            QTabBar::tab {
                background: #ecf0f1;
                border: 1px solid #bdc3c7;
                padding: 8px 16px;
                margin-right: 2px;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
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

        # 添加各种图表标签页
        self.frequency_widget = FrequencyChartWidget()
        self.trend_widget = TrendChartWidget()
        self.accuracy_widget = AccuracyChartWidget()
        self.analysis_widget = AnalysisChartWidget()

        self.tab_widget.addTab(self.frequency_widget, "📊 频率分析")
        self.tab_widget.addTab(self.trend_widget, "📈 走势分析")
        self.tab_widget.addTab(self.accuracy_widget, "🎯 号码命中统计")
        self.tab_widget.addTab(self.analysis_widget, "🔍 综合分析")

        layout.addWidget(self.tab_widget)

        # 添加状态栏
        status_layout = QHBoxLayout()
        self.status_label = QLabel("就绪 - 选择标签页开始数据分析")
        self.status_label.setStyleSheet("""
            QLabel {
                color: #7f8c8d;
                padding: 5px;
                font-size: 12px;
            }
        """)
        status_layout.addWidget(self.status_label)
        status_layout.addStretch()

        # 添加刷新所有按钮
        refresh_all_button = QPushButton("🔄 刷新所有图表")
        refresh_all_button.clicked.connect(self.refresh_all_charts)
        refresh_all_button.setStyleSheet("""
            QPushButton {
                background: #27ae60;
                color: white;
                border: none;
                padding: 5px 15px;
                border-radius: 3px;
                font-weight: bold;
            }
            QPushButton:hover {
                background: #2ecc71;
            }
        """)
        status_layout.addWidget(refresh_all_button)

        layout.addLayout(status_layout)
        self.setLayout(layout)

    def refresh_all_charts(self):
        """刷新全部图表。"""
        try:
            self.frequency_widget.update_chart()
            self.trend_widget.update_chart()
            self.accuracy_widget.update_chart()
            self.analysis_widget.start_analysis()
            self.status_label.setText("正在使用本地真实数据刷新全部图表...")
        except Exception as e:
            QMessageBox.warning(self, "刷新失败", f"刷新图表失败:\n{str(e)}")

    def wait_for_workers(self):
        for widget in (
            self.frequency_widget, self.trend_widget,
            self.accuracy_widget, self.analysis_widget
        ):
            worker = getattr(widget, 'update_thread', None)
            if worker is not None and worker.isRunning():
                worker.wait()
        self.frequency_widget.db_adapter.close()


# 使用示例和测试
if __name__ == "__main__":
    from PyQt5.QtWidgets import QApplication

    app = QApplication(sys.argv)

    # 创建主窗口
    main_widget = ChartsMainWidget()
    main_widget.setWindowTitle("AI彩票预测系统 - 数据可视化")
    main_widget.resize(1400, 900)
    main_widget.show()

    sys.exit(app.exec_())
