"""
智能推荐引导系统
提供智能化的用户引导和推荐功能
"""

import sys
import json
import time
from typing import Dict, List, Optional, Callable, Any, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import logging

logger = logging.getLogger(__name__)

from PyQt5.QtWidgets import (
    QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFrame, QScrollArea, QTextEdit, QProgressBar, QApplication,
    QGraphicsDropShadowEffect, QSizePolicy, QSpacerItem, QButtonGroup, QMessageBox
)
from PyQt5.QtCore import (
    Qt, QTimer, QPropertyAnimation, QEasingCurve, QRect, QSize,
    QPoint, pyqtSignal, QThread, QObject, QEvent
)
from PyQt5.QtGui import (
    QFont, QColor, QPalette, QPainter, QBrush, QLinearGradient,
    QPen, QPixmap, QIcon, QFontMetrics, QPainterPath
)


class GuidanceType(Enum):
    """引导类型"""
    WELCOME = "welcome"           # 欢迎引导
    FEATURE_INTRO = "feature"     # 功能介绍
    QUICK_START = "quick_start"   # 快速开始
    TIPS = "tips"                 # 使用技巧
    RECOMMENDATION = "recommendation"  # 智能推荐
    TUTORIAL = "tutorial"         # 教程指导
    HELP = "help"                # 帮助信息


class GuidancePriority(Enum):
    """引导优先级"""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class GuidanceItem:
    """引导项"""
    id: str
    title: str
    content: str
    guidance_type: GuidanceType
    priority: GuidancePriority
    target_widget: Optional[str] = None  # 目标控件名称
    action_text: Optional[str] = None    # 操作按钮文本
    action_callback: Optional[Callable] = None  # 操作回调
    conditions: Optional[Dict[str, Any]] = None  # 显示条件
    icon: Optional[str] = None
    auto_dismiss: bool = False
    dismiss_delay: int = 5000  # 自动消失延迟(毫秒)

    def should_show(self, context: Dict[str, Any]) -> bool:
        """检查是否应该显示"""
        if not self.conditions:
            return True

        for key, expected_value in self.conditions.items():
            if key not in context or context[key] != expected_value:
                return False

        return True


class GuidanceCard(QFrame):
    """引导卡片"""

    actionClicked = pyqtSignal(str)  # 发送引导项ID
    dismissed = pyqtSignal(str)      # 发送引导项ID

    def __init__(self, guidance_item: GuidanceItem):
        super().__init__()
        self.guidance_item = guidance_item
        self._dismissed = False
        self.setup_ui()
        self.setup_style()
        self.setup_auto_dismiss()

    def setup_ui(self):
        """设置界面"""
        self.setFrameStyle(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # 标题栏
        header_layout = QHBoxLayout()

        # 标题
        title_label = QLabel(self.guidance_item.title)
        title_label.setFont(QFont("Segoe UI", 12, QFont.Bold))
        title_label.setStyleSheet("color: #2c3e50;")
        header_layout.addWidget(title_label)

        header_layout.addStretch()

        # 关闭按钮
        close_btn = QPushButton("×")
        close_btn.setFixedSize(24, 24)
        close_btn.setFont(QFont("Arial", 14, QFont.Bold))
        close_btn.setStyleSheet("""
            QPushButton {
                background: transparent;
                border: none;
                color: #7f8c8d;
                border-radius: 12px;
            }
            QPushButton:hover {
                background: #ecf0f1;
                color: #2c3e50;
            }
        """)
        close_btn.clicked.connect(self.dismiss)
        header_layout.addWidget(close_btn)

        layout.addLayout(header_layout)

        # 内容
        content_label = QLabel(self.guidance_item.content)
        content_label.setFont(QFont("Segoe UI", 10))
        content_label.setStyleSheet("color: #34495e; line-height: 1.4;")
        content_label.setWordWrap(True)
        layout.addWidget(content_label)

        # 操作按钮
        if self.guidance_item.action_text:
            button_layout = QHBoxLayout()
            button_layout.addStretch()

            action_btn = QPushButton(self.guidance_item.action_text)
            self.action_button = action_btn
            has_callback = callable(self.guidance_item.action_callback)
            action_btn.setEnabled(has_callback)
            if not has_callback:
                action_btn.setToolTip("此操作尚未配置可用处理程序")
            action_btn.setFont(QFont("Segoe UI", 9, QFont.Bold))
            action_btn.setStyleSheet("""
                QPushButton {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #3498db, stop:1 #2980b9);
                    border: none;
                    border-radius: 6px;
                    color: white;
                    padding: 8px 16px;
                }
                QPushButton:hover {
                    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                        stop:0 #5dade2, stop:1 #3498db);
                }
                QPushButton:pressed {
                    background: #2471a3;
                }
            """)
            action_btn.clicked.connect(self.on_action_clicked)
            button_layout.addWidget(action_btn)

            layout.addLayout(button_layout)

    def setup_style(self):
        """设置样式"""
        # 根据类型设置不同的边框颜色
        type_colors = {
            GuidanceType.WELCOME: "#e74c3c",
            GuidanceType.FEATURE_INTRO: "#3498db",
            GuidanceType.QUICK_START: "#2ecc71",
            GuidanceType.TIPS: "#f39c12",
            GuidanceType.RECOMMENDATION: "#9b59b6",
            GuidanceType.TUTORIAL: "#1abc9c",
            GuidanceType.HELP: "#95a5a6"
        }

        border_color = type_colors.get(self.guidance_item.guidance_type, "#bdc3c7")

        self.setStyleSheet(f"""
            GuidanceCard {{
                background-color: white;
                border-left: 4px solid {border_color};
                border-radius: 8px;
            }}
        """)

        # 添加阴影效果
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(15)
        shadow.setColor(QColor(0, 0, 0, 30))
        shadow.setOffset(0, 3)
        self.setGraphicsEffect(shadow)

    def setup_auto_dismiss(self):
        """设置自动消失"""
        if self.guidance_item.auto_dismiss:
            self.dismiss_timer = QTimer()
            self.dismiss_timer.timeout.connect(self.dismiss)
            self.dismiss_timer.start(self.guidance_item.dismiss_delay)

    def on_action_clicked(self):
        """操作按钮点击；没有真实处理程序时不发送成功信号。"""
        if not callable(self.guidance_item.action_callback):
            return
        self.guidance_item.action_callback()
        self.actionClicked.emit(self.guidance_item.id)
        self.dismiss()

    def dismiss(self):
        """关闭引导；重复关闭事件不会重复通知。"""
        if self._dismissed:
            return
        self._dismissed = True
        if hasattr(self, 'dismiss_timer'):
            self.dismiss_timer.stop()
        if hasattr(self, 'fade_in_animation'):
            self.fade_in_animation.stop()

        # 先启动淡出，再通知面板，避免面板在动画创建前删除卡片。
        self.fade_animation = QPropertyAnimation(self, b"windowOpacity")
        self.fade_animation.setDuration(300)
        self.fade_animation.setStartValue(1.0)
        self.fade_animation.setEndValue(0.0)
        self.fade_animation.finished.connect(self.deleteLater)
        self.fade_animation.start()
        self.dismissed.emit(self.guidance_item.id)


class SmartRecommendationWidget(QWidget):
    """由真实数据源驱动的推荐控件；未配置数据源时禁用。"""

    def __init__(self, recommendation_provider: Optional[Callable[[Dict], List[Dict]]] = None,
                 demo: bool = False):
        super().__init__()
        self.recommendations = []
        self.recommendation_provider = recommendation_provider
        self.demo = demo
        self.user_behavior = {}
        self.action_handlers = {}
        self.setup_ui()

    def setup_ui(self):
        """设置界面"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        title = QLabel("使用推荐（演示）" if self.demo else "使用推荐")
        title.setFont(QFont("Segoe UI", 14, QFont.Bold))
        title.setStyleSheet("color: #2c3e50; margin-bottom: 10px;")
        layout.addWidget(title)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.recommendations_container = QVBoxLayout()
        layout.addLayout(self.recommendations_container)

        self.refresh_button = QPushButton("刷新推荐")
        self.refresh_button.clicked.connect(self.generate_recommendations)
        layout.addWidget(self.refresh_button)
        layout.addStretch()
        self.generate_recommendations()

    def generate_recommendations(self) -> List[Dict[str, Any]]:
        """从已配置的数据源生成推荐；异常和缺失能力均明确显示。"""
        self.clear_recommendations()
        if self.demo:
            recommendations = [{
                'title': '[演示] 功能提示',
                'content': '这是固定演示内容，不来自真实用户行为，也不会写入数据库或缓存。',
                'priority': 'low'
            }]
        elif self.recommendation_provider is None:
            self.status_label.setText("未配置推荐数据源，个性化推荐已禁用。")
            self.refresh_button.setEnabled(False)
            return []
        else:
            try:
                recommendations = self.recommendation_provider(dict(self.user_behavior))
            except Exception as exc:
                logger.exception("推荐生成失败")
                self.status_label.setText(f"推荐生成失败：{exc}")
                return []

        if not isinstance(recommendations, list):
            self.status_label.setText("推荐数据源返回了无效格式，未生成推荐。")
            return []
        valid_recommendations = []
        for recommendation in recommendations:
            if (not isinstance(recommendation, dict)
                    or not isinstance(recommendation.get('title'), str)
                    or not isinstance(recommendation.get('content'), str)):
                self.status_label.setText("推荐数据包含无效条目，未生成推荐。")
                return []
            valid_recommendations.append(recommendation)

        for recommendation in valid_recommendations:
            self.add_recommendation_item(recommendation)
        self.status_label.setText(
            f"已生成 {len(valid_recommendations)} 条推荐" if valid_recommendations
            else "当前没有符合条件的推荐。"
        )
        return valid_recommendations

    def set_recommendation_provider(self, provider: Optional[Callable[[Dict], List[Dict]]]):
        """配置真实推荐数据源。"""
        if provider is not None and not callable(provider):
            raise TypeError("recommendation_provider必须是可调用对象")
        self.recommendation_provider = provider
        self.refresh_button.setEnabled(provider is not None or self.demo)
        self.generate_recommendations()

    def set_user_behavior(self, behavior: Dict[str, Any]):
        """更新用于推荐的真实行为记录。"""
        self.user_behavior = dict(behavior)

    def register_action_handler(self, action_key: str, callback: Callable):
        """注册推荐操作；没有处理程序的操作保持禁用。"""
        if not callable(callback):
            raise TypeError("action callback必须是可调用对象")
        self.action_handlers[action_key] = callback

    def add_recommendation_item(self, recommendation: Dict[str, Any]):
        """添加推荐项"""
        item_widget = QFrame()
        item_widget.setFrameStyle(QFrame.StyledPanel)
        priority_colors = {"high": "#e74c3c", "medium": "#f39c12", "low": "#95a5a6"}
        border_color = priority_colors.get(recommendation.get("priority", "low"), "#95a5a6")
        item_widget.setStyleSheet(f"""
            QFrame {{
                background: white;
                border-left: 3px solid {border_color};
                border-radius: 6px;
                margin: 2px 0px;
            }}
        """)

        layout = QVBoxLayout(item_widget)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        title_label = QLabel(recommendation["title"])
        title_label.setFont(QFont("Segoe UI", 10, QFont.Bold))
        layout.addWidget(title_label)
        content_label = QLabel(recommendation["content"])
        content_label.setFont(QFont("Segoe UI", 9))
        content_label.setWordWrap(True)
        layout.addWidget(content_label)

        action_key = recommendation.get('action_key')
        callback = recommendation.get('callback') or self.action_handlers.get(action_key)
        if recommendation.get('action'):
            action_btn = QPushButton(recommendation['action'])
            action_btn.setEnabled(callable(callback))
            if not callable(callback):
                action_btn.setToolTip("此操作尚未配置可用处理程序")
            else:
                action_btn.clicked.connect(lambda checked=False, cb=callback: cb())
            layout.addWidget(action_btn)

        self.recommendations_container.addWidget(item_widget)
        self.recommendations.append(item_widget)

    def _darken_color(self, color: str) -> str:
        """使颜色变暗"""
        color_map = {"#e74c3c": "#c0392b", "#f39c12": "#d68910", "#95a5a6": "#7f8c8d"}
        return color_map.get(color, color)

    def clear_recommendations(self):
        """清除所有推荐"""
        for widget in self.recommendations:
            self.recommendations_container.removeWidget(widget)
            widget.deleteLater()
        self.recommendations.clear()


class GuidancePanel(QScrollArea):
    """引导面板"""

    guidanceActionTriggered = pyqtSignal(str, str)  # guidance_id, action

    def __init__(self):
        super().__init__()
        self.guidance_items = []
        self.active_cards = {}
        self.user_context = {}
        self.setup_ui()
        self.load_default_guidance()

    def setup_ui(self):
        """设置界面"""
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # 主容器
        self.container = QWidget()
        self.container_layout = QVBoxLayout(self.container)
        self.container_layout.setContentsMargins(0, 0, 0, 0)
        self.container_layout.setSpacing(12)

        self.setWidget(self.container)

        # 设置样式
        self.setStyleSheet("""
            QScrollArea {
                background: #f8f9fa;
                border: none;
            }
            QScrollBar:vertical {
                background: #ecf0f1;
                width: 8px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #bdc3c7;
                border-radius: 4px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #95a5a6;
            }
        """)

    def load_default_guidance(self):
        """加载默认引导"""
        default_guidance = [
            GuidanceItem(
                id="welcome",
                title="🎉 欢迎使用AI彩票预测系统",
                content="欢迎来到全新升级的AI彩票预测分析系统！我们为您准备了强大的分析工具和智能预测功能。",
                guidance_type=GuidanceType.WELCOME,
                priority=GuidancePriority.HIGH,
                action_text="开始探索",
                auto_dismiss=False
            ),
            GuidanceItem(
                id="quick_start",
                title="🚀 快速开始指南",
                content="点击左侧菜单开始数据分析，或使用顶部的快速预测功能立即获得智能推荐。",
                guidance_type=GuidanceType.QUICK_START,
                priority=GuidancePriority.HIGH,
                action_text="查看教程"
            ),
            GuidanceItem(
                id="new_features",
                title="✨ 新功能介绍",
                content="本次更新增加了GPU加速、智能缓存、响应式界面等功能，大幅提升了系统性能和用户体验。",
                guidance_type=GuidanceType.FEATURE_INTRO,
                priority=GuidancePriority.MEDIUM,
                action_text="了解详情"
            ),
            GuidanceItem(
                id="performance_tip",
                title="⚡ 性能优化建议",
                content="建议启用GPU加速和智能缓存功能以获得最佳性能体验。您可以在设置中进行配置。",
                guidance_type=GuidanceType.TIPS,
                priority=GuidancePriority.MEDIUM,
                action_text="去设置",
                conditions={"gpu_available": True}
            ),
            GuidanceItem(
                id="data_backup",
                title="💾 数据备份提醒",
                content="为了保护您的重要数据，建议定期备份分析结果和配置信息。",
                guidance_type=GuidanceType.TIPS,
                priority=GuidancePriority.LOW,
                action_text="立即备份",
                auto_dismiss=True,
                dismiss_delay=8000
            )
        ]

        for guidance in default_guidance:
            self.add_guidance_item(guidance)

        # 更新显示
        self.update_guidance_display()

    def add_guidance_item(self, guidance_item: GuidanceItem):
        """添加引导项"""
        self.guidance_items.append(guidance_item)

    def set_action_handler(self, guidance_id: str, callback: Callable):
        """为已有引导配置真实操作处理函数。"""
        if not callable(callback):
            raise TypeError("guidance callback必须是可调用对象")
        for item in self.guidance_items:
            if item.id == guidance_id:
                item.action_callback = callback
                card = self.active_cards.get(guidance_id)
                if card is not None and hasattr(card, 'action_button'):
                    card.action_button.setEnabled(True)
                    card.action_button.setToolTip("")
                return
        raise KeyError(f"引导项不存在: {guidance_id}")

    def remove_guidance_item(self, guidance_id: str):
        """移除引导项"""
        self.guidance_items = [
            item for item in self.guidance_items
            if item.id != guidance_id
        ]

        if guidance_id in self.active_cards:
            card = self.active_cards.pop(guidance_id)
            if card._dismissed:
                return
            card._dismissed = True
            if hasattr(card, 'dismiss_timer'):
                card.dismiss_timer.stop()
            if hasattr(card, 'fade_animation'):
                card.fade_animation.stop()
            card.deleteLater()

    def update_user_context(self, context: Dict[str, Any]):
        """更新用户上下文"""
        self.user_context.update(context)
        self.update_guidance_display()

    def update_guidance_display(self):
        """更新引导显示"""
        # 按优先级排序
        sorted_items = sorted(
            self.guidance_items,
            key=lambda x: (x.priority.value, x.guidance_type.value),
            reverse=True
        )

        # 上下文变化后，移除已经不符合条件的卡片，但保留引导定义。
        items_by_id = {item.id: item for item in self.guidance_items}
        for guidance_id, card in list(self.active_cards.items()):
            item = items_by_id.get(guidance_id)
            if item is None or not item.should_show(self.user_context):
                self.active_cards.pop(guidance_id, None)
                if hasattr(card, 'dismiss_timer'):
                    card.dismiss_timer.stop()
                if hasattr(card, 'fade_in_animation'):
                    card.fade_in_animation.stop()
                card._dismissed = True
                card.deleteLater()

        for guidance_item in sorted_items:
            if guidance_item.should_show(self.user_context):
                if guidance_item.id not in self.active_cards:
                    self.show_guidance_card(guidance_item)

    def show_guidance_card(self, guidance_item: GuidanceItem):
        """显示引导卡片"""
        card = GuidanceCard(guidance_item)
        card.actionClicked.connect(self.on_guidance_action)
        card.dismissed.connect(self.on_guidance_dismissed)

        self.container_layout.addWidget(card)
        self.active_cards[guidance_item.id] = card

        # 入场动画
        card.setWindowOpacity(0)
        card.show()

        card.fade_in_animation = QPropertyAnimation(card, b"windowOpacity")
        card.fade_in_animation.setDuration(400)
        card.fade_in_animation.setStartValue(0)
        card.fade_in_animation.setEndValue(1)
        card.fade_in_animation.setEasingCurve(QEasingCurve.OutCubic)
        card.fade_in_animation.start()

    def on_guidance_action(self, guidance_id: str):
        """引导操作处理"""
        self.guidanceActionTriggered.emit(guidance_id, "action")
        self.remove_guidance_item(guidance_id)

    def on_guidance_dismissed(self, guidance_id: str):
        """引导关闭处理"""
        self.guidanceActionTriggered.emit(guidance_id, "dismiss")
        self.remove_guidance_item(guidance_id)


class SmartGuidanceSystem(QObject):
    """智能引导系统"""

    settingsRequested = pyqtSignal()

    def __init__(self, recommendation_provider: Optional[Callable[[Dict], List[Dict]]] = None,
                 demo: bool = False):
        super().__init__()
        self.user_behavior = {}
        self.guidance_panel = GuidancePanel()
        self.recommendation_widget = SmartRecommendationWidget(recommendation_provider, demo)
        self.setup_connections()

    def setup_connections(self):
        """设置连接和真实操作处理函数。"""
        self.guidance_panel.guidanceActionTriggered.connect(self.handle_guidance_action)
        self.guidance_panel.set_action_handler('welcome', self.show_welcome_tutorial)
        self.guidance_panel.set_action_handler('quick_start', self.show_quick_start_guide)
        self.guidance_panel.set_action_handler('performance_tip', self.open_settings_page)

    def get_guidance_panel(self) -> GuidancePanel:
        """获取引导面板"""
        return self.guidance_panel

    def get_recommendation_widget(self) -> SmartRecommendationWidget:
        """获取推荐控件"""
        return self.recommendation_widget

    def set_recommendation_provider(self, provider: Callable[[Dict], List[Dict]]):
        """配置推荐数据源。"""
        self.recommendation_widget.set_recommendation_provider(provider)

    def track_user_behavior(self, action: str, context: Dict[str, Any] = None):
        """跟踪用户行为"""
        timestamp = time.time()

        if action not in self.user_behavior:
            self.user_behavior[action] = []

        self.user_behavior[action].append({
            'timestamp': timestamp,
            'context': context or {}
        })
        self.recommendation_widget.set_user_behavior(self.user_behavior)
        if self.recommendation_widget.recommendation_provider is not None:
            self.recommendation_widget.generate_recommendations()

        # 基于行为生成新的引导
        self.generate_contextual_guidance(action, context or {})

    def generate_contextual_guidance(self, action: str, context: Dict[str, Any]):
        """生成上下文相关的引导"""
        # 根据用户行为生成智能引导
        if action == "model_training_completed":
            accuracy = context.get('accuracy')
            accuracy_text = (
                f"验证号码命中率：{accuracy}%" if isinstance(accuracy, (int, float))
                and not isinstance(accuracy, bool) and 0 <= accuracy <= 100
                else "未提供有效验证指标"
            )
            guidance = GuidanceItem(
                id=f"training_success_{int(time.time())}",
                title="🎉 模型训练完成",
                content=f"您的{context.get('model_type', '模型')}训练已完成！{accuracy_text}；该指标不代表中奖概率。",
                guidance_type=GuidanceType.RECOMMENDATION,
                priority=GuidancePriority.HIGH,
                action_text="查看结果",
                auto_dismiss=True,
                dismiss_delay=6000
            )
            self.guidance_panel.add_guidance_item(guidance)

        elif action == "prediction_low_confidence":
            guidance = GuidanceItem(
                id=f"low_confidence_{int(time.time())}",
                title="⚠️ 模型启发式评分较低",
                content="该评分仅用于比较模型输出，不代表中奖概率；增加训练数据或调整模型也无法保证预测开奖结果。",
                guidance_type=GuidanceType.TIPS,
                priority=GuidancePriority.MEDIUM,
                action_text="优化模型"
            )
            self.guidance_panel.add_guidance_item(guidance)

        elif action == "first_time_user":
            guidance = GuidanceItem(
                id="first_time_tutorial",
                title="👋 新用户引导",
                content="看起来您是第一次使用我们的系统！让我们为您介绍主要功能和使用方法。",
                guidance_type=GuidanceType.TUTORIAL,
                priority=GuidancePriority.CRITICAL,
                action_text="开始教程"
            )
            self.guidance_panel.add_guidance_item(guidance)

        # 更新显示
        self.guidance_panel.update_guidance_display()

    def handle_guidance_action(self, guidance_id: str, action: str):
        """记录已由GuidanceCard执行的操作，不重复调用处理函数。"""
        logger.info("引导操作: %s - %s", guidance_id, action)

    def show_welcome_tutorial(self):
        """显示实际欢迎教程内容。"""
        QMessageBox.information(
            self.guidance_panel, "欢迎教程",
            "1. 查看历史开奖数据并确认数据来源。\n"
            "2. 选择分析或预测功能。\n"
            "3. 在设置中保存偏好，需要重启的项目会单独提示。\n"
            "彩票结果不可预测，请理性使用分析结果。"
        )

    def show_quick_start_guide(self):
        """显示实际快速开始指南。"""
        QMessageBox.information(
            self.guidance_panel, "快速开始",
            "先加载真实历史数据，再选择图表或模型。数据不足或依赖不可用时，"
            "对应功能会显示错误或保持禁用，不会生成演示结果。"
        )

    def open_settings_page(self):
        """向宿主界面发出真实的设置页面请求。"""
        self.settingsRequested.emit()

    def update_context(self, context: Dict[str, Any]):
        """更新上下文信息"""
        self.guidance_panel.update_user_context(context)


def main():
    """测试主函数"""
    app = QApplication(sys.argv)

    # 创建主窗口
    window = QWidget()
    window.setWindowTitle("智能引导系统演示（模拟行为）")
    window.resize(800, 600)

    layout = QHBoxLayout(window)

    # 创建智能引导系统
    guidance_system = SmartGuidanceSystem(demo=True)

    # 添加引导面板
    layout.addWidget(guidance_system.get_guidance_panel(), 2)

    # 添加推荐控件
    layout.addWidget(guidance_system.get_recommendation_widget(), 1)

    window.show()

    # 模拟用户行为
    def simulate_behavior():
        guidance_system.track_user_behavior("model_training_completed", {
            "model_type": "XGBoost",
            "accuracy": 85.6
        })

    def simulate_low_confidence():
        guidance_system.track_user_behavior("prediction_low_confidence", {
            "confidence": 0.3
        })

    # 延迟模拟
    QTimer.singleShot(3000, simulate_behavior)
    QTimer.singleShot(6000, simulate_low_confidence)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
