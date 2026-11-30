"""
AI彩票预测系统 - 数据导出模块
提供多种格式的数据导出功能：Excel、PDF、图片、HTML等
"""

import os
import json
import re
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from xml.sax.saxutils import escape
import base64
from io import BytesIO
import logging

try:
    from core.database_adapter import DatabaseAdapter
except ImportError:
    from ..core.database_adapter import DatabaseAdapter
try:
    from analysis.prediction_statistics import PredictionStatistics
    from analysis.lottery_analysis import LotteryAnalysis
    from analysis.lottery_visualization import LotteryVisualization
except ImportError:
    from ..analysis.prediction_statistics import PredictionStatistics
    from ..analysis.lottery_analysis import LotteryAnalysis
    from ..analysis.lottery_visualization import LotteryVisualization

logger = logging.getLogger(__name__)

# ReportLab内置CID字体用于在PDF中实际呈现中文。
if 'STSong-Light' not in pdfmetrics.getRegisteredFontNames():
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))


class DataExporter:
    """数据导出器"""

    def __init__(self, db_adapter: DatabaseAdapter = None):
        """
        初始化数据导出器

        Args:
            db_adapter: 数据库适配器实例
        """
        self.db_adapter = db_adapter or DatabaseAdapter()
        self.statistics = PredictionStatistics()
        self.analysis = LotteryAnalysis()
        self.visualization = LotteryVisualization()

        # 创建导出目录
        self.export_dir = Path("exports")
        self.export_dir.mkdir(exist_ok=True)

        # 创建子目录
        (self.export_dir / "excel").mkdir(exist_ok=True)
        (self.export_dir / "pdf").mkdir(exist_ok=True)
        (self.export_dir / "images").mkdir(exist_ok=True)
        (self.export_dir / "html").mkdir(exist_ok=True)
        (self.export_dir / "json").mkdir(exist_ok=True)

    @staticmethod
    def _validate_prediction_data(data: Dict[str, Any]):
        if not isinstance(data, dict) or not data:
            raise ValueError("预测数据为空或查询失败")
        history = data.get('prediction_history')
        if not isinstance(history, list) or not history:
            raise ValueError("没有可导出的预测记录")
        if not isinstance(data.get('accuracy_stats'), dict) or not data['accuracy_stats']:
            raise ValueError("预测统计数据为空或查询失败")
        if not isinstance(data.get('model_performance'), dict):
            raise ValueError("模型性能数据无效")
        for key in ('accuracy_stats', 'model_performance'):
            if data[key].get('error'):
                raise ValueError(f"{key} 查询失败: {data[key]['error']}")

    @staticmethod
    def _validate_analysis_result(result: Dict[str, Any]):
        if not isinstance(result, dict) or not result:
            raise ValueError("分析结果为空或查询失败")
        if result.get('error'):
            raise ValueError(f"分析失败: {result['error']}")
        if int(result.get('data_count') or 0) <= 0:
            raise ValueError("没有可导出的历史开奖数据")

    @staticmethod
    def _safe_component(value: Any) -> str:
        component = re.sub(r'[^\w\-]+', '_', str(value or 'all'), flags=re.UNICODE).strip('._')
        return component or 'all'

    @staticmethod
    def _html_value(value: Any) -> str:
        return escape(str(value))

    def _output_path(self, subdirectory: str, filename: str) -> Path:
        directory = (self.export_dir / subdirectory).resolve()
        filepath = (directory / filename).resolve()
        if filepath.parent != directory:
            raise ValueError("导出文件名包含非法路径")
        return filepath

    @staticmethod
    def _pdf_styles():
        styles = getSampleStyleSheet()
        for name in ('Normal', 'Heading1', 'Heading2', 'Heading3', 'Title'):
            styles[name].fontName = 'STSong-Light'
        return styles

    @staticmethod
    def _paragraph(text, style):
        return Paragraph(escape(str(text)).replace('\n', '<br/>'), style)

    @staticmethod
    def _pdf_table(rows, styles, col_widths=None):
        body_style = ParagraphStyle(
            'TableBody', parent=styles['Normal'], fontSize=9, leading=12
        )
        header_style = ParagraphStyle(
            'TableHeader', parent=body_style, textColor=colors.white
        )
        converted = []
        for row_index, row in enumerate(rows):
            style = header_style if row_index == 0 else body_style
            converted.append([DataExporter._paragraph(cell, style) for cell in row])
        table = Table(converted, colWidths=col_widths, repeatRows=1)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495e')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f4f6f7')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#bdc3c7')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        return table

    def _get_prediction_history_strict(self, lottery_type=None, limit=50, days=30):
        """直接查询预测记录，避免底层适配器吞掉数据库异常。"""
        if not isinstance(days, int) or isinstance(days, bool) or days <= 0:
            raise ValueError("导出统计天数必须为正整数")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise ValueError("导出记录上限必须为正整数")
        conditions = ["created_at >= ?"]
        params = [(datetime.now() - timedelta(days=days)).isoformat()]
        if lottery_type:
            conditions.append("lottery_type = ?")
            params.append(lottery_type)
        params.append(limit)
        conn = self.db_adapter.db_manager.get_connection()
        cursor = None
        try:
            cursor = conn.execute(f'''
                SELECT * FROM prediction_records
                WHERE {' AND '.join(conditions)}
                ORDER BY created_at DESC
                LIMIT ?
            ''', params)
            history = []
            for row in cursor:
                record = dict(row)
                if record.get('numbers_data'):
                    record['numbers_data'] = json.loads(record['numbers_data'])
                history.append(record)
            return history
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    def _save_export_record(self, export_type, export_content, file_path,
                            file_size, export_params):
        """通过export_history表保存记录，适配器没有同名方法。"""
        conn = self.db_adapter.db_manager.get_connection()
        try:
            conn.execute('''
                INSERT INTO export_history
                (export_type, export_content, file_path, file_size, export_params)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                export_type, export_content, str(file_path), file_size,
                json.dumps(export_params or {}, ensure_ascii=False, default=str)
            ))
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def export_prediction_data(self, export_format: str = 'excel',
                             model_name: str = None, lottery_type: str = None,
                             days: int = 30) -> str:
        """
        导出预测数据

        Args:
            export_format: 导出格式 ('excel', 'pdf', 'json', 'html')
            model_name: 模型名称筛选
            lottery_type: 彩票类型筛选
            days: 统计天数

        Returns:
            导出文件路径
        """
        try:
            # 获取预测数据
            prediction_data = self._get_prediction_data(model_name, lottery_type, days)
            self._validate_prediction_data(prediction_data)

            # 生成文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = "_".join((
                "prediction_data", self._safe_component(model_name),
                self._safe_component(lottery_type), f"{days}days", timestamp,
            ))

            if export_format == 'excel':
                return self._export_to_excel(prediction_data, base_filename)
            elif export_format == 'pdf':
                return self._export_prediction_to_pdf(prediction_data, base_filename)
            elif export_format == 'json':
                return self._export_to_json(prediction_data, base_filename)
            elif export_format == 'html':
                return self._export_prediction_to_html(prediction_data, base_filename)
            else:
                raise ValueError(f"不支持的导出格式: {export_format}")

        except Exception as e:
            logger.error(f"导出预测数据失败: {e}")
            raise

    def export_analysis_report(self, lottery_type: str, period_range: str = "最近100期",
                             export_format: str = 'pdf', include_charts: bool = True) -> str:
        """
        导出分析报告

        Args:
            lottery_type: 彩票类型
            period_range: 期数范围
            export_format: 导出格式
            include_charts: 是否包含图表

        Returns:
            导出文件路径
        """
        try:
            # 获取分析结果
            analysis_result = self.analysis.comprehensive_analysis(lottery_type, period_range)
            self._validate_analysis_result(analysis_result)

            # 生成文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = "_".join((
                "analysis_report", self._safe_component(lottery_type),
                self._safe_component(period_range), timestamp,
            ))

            if export_format == 'pdf':
                return self._export_analysis_to_pdf(analysis_result, base_filename, include_charts)
            elif export_format == 'html':
                return self._export_analysis_to_html(analysis_result, base_filename, include_charts)
            elif export_format == 'excel':
                return self._export_analysis_to_excel(analysis_result, base_filename)
            elif export_format == 'json':
                return self._export_to_json(analysis_result, base_filename)
            else:
                raise ValueError(f"不支持的导出格式: {export_format}")

        except Exception as e:
            logger.error(f"导出分析报告失败: {e}")
            raise

    def export_charts(self, chart_data: Dict[str, Any], export_format: str = 'png',
                     dpi: int = 300, size: tuple = (12, 8)) -> List[str]:
        """
        导出图表

        Args:
            chart_data: 图表数据
            export_format: 导出格式 ('png', 'pdf', 'svg', 'jpg')
            dpi: 分辨率
            size: 图表尺寸

        Returns:
            导出文件路径列表
        """
        exported_files = []
        current_filepath = None
        try:
            if export_format not in {'png', 'pdf', 'svg', 'jpg'}:
                raise ValueError(f"不支持的图表格式: {export_format}")
            if not isinstance(chart_data, dict):
                raise ValueError("图表数据不能为空")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            chart_types = chart_data.get('types', ['frequency', 'trend', 'analysis'])
            if not chart_types:
                raise ValueError("未指定图表类型")

            for chart_type in chart_types:
                fig = None
                try:
                    fig = self._create_chart_by_type(chart_type, chart_data)
                    if fig is None:
                        raise ValueError(f"{chart_type}图表数据不足")
                    fig.set_size_inches(*size)
                    filename = f"chart_{self._safe_component(chart_type)}_{timestamp}.{export_format}"
                    filepath = self._output_path("images", filename)
                    current_filepath = filepath
                    fig.savefig(filepath, format=export_format, dpi=dpi,
                                bbox_inches='tight', facecolor='white')
                    exported_files.append(str(filepath))
                    current_filepath = None
                finally:
                    if fig is not None:
                        plt.close(fig)
            return exported_files
        except Exception as exc:
            cleanup_files = list(exported_files)
            if current_filepath is not None:
                cleanup_files.append(str(current_filepath))
            for filepath in cleanup_files:
                try:
                    Path(filepath).unlink(missing_ok=True)
                except OSError:
                    logger.warning(f"清理失败图表文件: {filepath}")
            logger.error(f"导出图表失败: {exc}")
            raise

    def export_comprehensive_report(self, lottery_type: str, model_name: str = None,
                                  period_range: str = "最近100期", days: int = 30) -> str:
        """
        导出综合报告（包含预测、分析、图表）

        Args:
            lottery_type: 彩票类型
            model_name: 模型名称
            period_range: 期数范围
            days: 统计天数

        Returns:
            导出文件路径
        """
        try:
            # 收集所有数据
            prediction_data = self._get_prediction_data(model_name, lottery_type, days)
            analysis_result = self.analysis.comprehensive_analysis(lottery_type, period_range)
            statistics_data = self.statistics.get_comprehensive_statistics(days)
            self._validate_prediction_data(prediction_data)
            self._validate_analysis_result(analysis_result)
            if not isinstance(statistics_data, dict) or not statistics_data:
                raise ValueError("综合统计数据为空或查询失败")

            # 生成图表
            charts_data = self._prepare_charts_data(lottery_type, analysis_result, statistics_data)

            # 生成文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = "_".join((
                "comprehensive_report", self._safe_component(lottery_type),
                self._safe_component(model_name), timestamp,
            )) + ".pdf"
            filepath = self._output_path("pdf", filename)

            # 创建PDF报告
            self._create_comprehensive_pdf(
                filepath, lottery_type, prediction_data,
                analysis_result, statistics_data, charts_data
            )

            # 记录导出历史
            try:
                self._save_export_record(
                    export_type='pdf',
                    export_content='comprehensive_report',
                    file_path=str(filepath),
                    file_size=os.path.getsize(filepath),
                    export_params={
                        'lottery_type': lottery_type,
                        'model_name': model_name,
                        'period_range': period_range,
                        'days': days
                    }
                )
            except Exception:
                filepath.unlink(missing_ok=True)
                raise

            return str(filepath)

        except Exception as e:
            logger.error(f"导出综合报告失败: {e}")
            raise

    def _get_prediction_data(self, model_name: str = None, lottery_type: str = None,
                           days: int = 30) -> Dict[str, Any]:
        """获取预测数据"""
        try:
            # 获取预测历史；查询异常必须向上传播，不能伪装成空数据。
            prediction_history = self._get_prediction_history_strict(lottery_type, days=days)
            if model_name:
                prediction_history = [
                    record for record in prediction_history
                    if record.get('model_name') == model_name
                ]

            # 获取准确率统计
            accuracy_stats = self.statistics.get_comprehensive_statistics(
                days, model_name=model_name, lottery_type=lottery_type
            )

            # 获取模型性能
            model_performance = self.statistics.get_model_performance(model_name, lottery_type, days)

            return {
                'prediction_history': prediction_history,
                'accuracy_stats': accuracy_stats,
                'model_performance': model_performance,
                'summary': {
                    'total_predictions': len(prediction_history),
                    'model_name': model_name,
                    'lottery_type': lottery_type,
                    'period_days': days,
                    'export_time': datetime.now().isoformat()
                }
            }

        except Exception as e:
            logger.error(f"获取预测数据失败: {e}")
            raise

    def _export_to_excel(self, data: Dict[str, Any], base_filename: str) -> str:
        """导出到Excel格式"""
        try:
            filename = f"{base_filename}.xlsx"
            filepath = self._output_path("excel", filename)

            with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
                # 写入摘要信息
                if 'summary' in data:
                    summary_df = pd.DataFrame([data['summary']])
                    summary_df.to_excel(writer, sheet_name='摘要', index=False)

                # 写入预测历史
                if 'prediction_history' in data and data['prediction_history']:
                    pred_df = pd.DataFrame(data['prediction_history'])
                    pred_df.to_excel(writer, sheet_name='预测历史', index=False)

                # 写入准确率统计
                if 'accuracy_stats' in data:
                    stats = data['accuracy_stats']
                    if 'overall' in stats:
                        overall_df = pd.DataFrame([stats['overall']])
                        overall_df.to_excel(writer, sheet_name='总体统计', index=False)

                    if 'by_model' in stats and stats['by_model']:
                        model_df = pd.DataFrame.from_dict(stats['by_model'], orient='index')
                        model_df.to_excel(writer, sheet_name='模型对比', index=True)

                # 写入模型性能
                if 'model_performance' in data and data['model_performance']:
                    perf_df = pd.DataFrame([data['model_performance']])
                    perf_df.to_excel(writer, sheet_name='模型性能', index=False)

            return str(filepath)

        except Exception as e:
            logger.error(f"导出Excel失败: {e}")
            raise

    def _export_to_json(self, data: Dict[str, Any], base_filename: str) -> str:
        """导出到JSON格式"""
        try:
            filename = f"{base_filename}.json"
            filepath = self._output_path("json", filename)

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)

            return str(filepath)

        except Exception as e:
            logger.error(f"导出JSON失败: {e}")
            raise

    def _export_prediction_to_pdf(self, data: Dict[str, Any], base_filename: str) -> str:
        """导出预测数据到PDF"""
        try:
            filename = f"{base_filename}.pdf"
            filepath = self._output_path("pdf", filename)

            doc = SimpleDocTemplate(str(filepath), pagesize=A4)
            styles = self._pdf_styles()
            story = []

            # 添加标题
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=18,
                spaceAfter=30,
                alignment=1  # 居中
            )
            story.append(Paragraph("AI彩票预测数据报告", title_style))
            story.append(Spacer(1, 20))

            # 添加摘要信息
            if 'summary' in data:
                summary = data['summary']
                story.append(Paragraph("报告摘要", styles['Heading2']))
                summary_text = f"""
                • 模型名称: {summary.get('model_name', '全部模型')}
                • 彩票类型: {summary.get('lottery_type', '全部类型')}
                • 统计天数: {summary.get('period_days', 30)}天
                • 预测总数: {summary.get('total_predictions', 0)}次
                • 导出时间: {summary.get('export_time', 'N/A')}
                """
                story.append(self._paragraph(summary_text, styles['Normal']))
                story.append(Spacer(1, 20))

            # 添加模型性能表格
            if 'model_performance' in data and data['model_performance']:
                story.append(Paragraph("模型性能分析", styles['Heading2']))

                perf = data['model_performance']
                avg_score = perf.get('avg_weighted_hit_score', perf.get('avg_accuracy'))
                max_score = perf.get('max_accuracy')
                hit_3_rate = perf.get('hit_3_plus_rate', perf.get('success_rate'))
                avg_text = f"{avg_score:.2f}/100" if isinstance(avg_score, (int, float)) else '暂无'
                max_text = f"{max_score:.2f}/100" if isinstance(max_score, (int, float)) else '暂无'
                hit_3_text = f"{hit_3_rate:.2f}%" if isinstance(hit_3_rate, (int, float)) else '暂无'
                perf_data = [
                    ['指标', '数值'],
                    ['预测总数', str(perf.get('total_predictions', 0))],
                    ['平均加权号码命中评分', avg_text],
                    ['最高加权号码命中评分', max_text],
                    ['平均命中数', str(perf.get('avg_hits', 0))],
                    ['最高命中数', str(perf.get('max_hits', 0))],
                    ['至少命中3个号码的预测占比（非中奖率）', hit_3_text]
                ]

                perf_table = Table(perf_data)
                perf_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, -1), 'STSong-Light'),
                    ('FONTSIZE', (0, 0), (-1, 0), 14),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))

                story.append(perf_table)
                story.append(Spacer(1, 20))

            # 构建PDF
            doc.build(story)

            return str(filepath)

        except Exception as e:
            logger.error(f"导出预测PDF失败: {e}")
            raise

    def _export_analysis_to_pdf(self, analysis_result: Dict[str, Any],
                              base_filename: str, include_charts: bool = True) -> str:
        """导出分析结果到PDF"""
        buffer = None
        try:
            filename = f"{base_filename}.pdf"
            filepath = self._output_path("pdf", filename)

            doc = SimpleDocTemplate(str(filepath), pagesize=A4)
            styles = self._pdf_styles()
            story = []

            # 添加标题
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=18,
                spaceAfter=30,
                alignment=1
            )
            story.append(self._paragraph(
                f"{analysis_result.get('lottery_type', '')}数据分析报告", title_style
            ))
            story.append(Spacer(1, 20))

            # 添加基本信息
            basic_info = f"""
            • 彩票类型: {analysis_result.get('lottery_type', 'N/A')}
            • 分析期数: {analysis_result.get('period_range', 'N/A')}
            • 数据样本: {analysis_result.get('data_count', 0)}期
            • 分析评分（启发式，非中奖概率）: {analysis_result.get('confidence_score', 0):.1f}/100
            • 分析时间: {analysis_result.get('analysis_date', 'N/A')}
            """
            story.append(Paragraph("基本信息", styles['Heading2']))
            story.append(self._paragraph(basic_info, styles['Normal']))
            story.append(Spacer(1, 20))

            # 添加综合评分
            if 'scores' in analysis_result:
                scores = analysis_result['scores']
                story.append(Paragraph("综合评分", styles['Heading2']))

                scores_data = [
                    ['评分项目', '分数'],
                    ['规律性评分', f"{scores.get('regularity_score', 0):.1f}/100"],
                    ['随机性评分', f"{scores.get('randomness_score', 0):.1f}/100"],
                    ['热度评分', f"{scores.get('hotness_score', 0):.1f}/100"],
                    ['稳定性评分', f"{scores.get('stability_score', 0):.1f}/100"],
                    ['综合评分', f"{scores.get('overall_score', 0):.1f}/100"]
                ]

                scores_table = Table(scores_data)
                scores_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, -1), 'STSong-Light'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))

                story.append(scores_table)
                story.append(Spacer(1, 20))

            # 添加分析建议
            if 'recommendations' in analysis_result and analysis_result['recommendations']:
                story.append(Paragraph("分析建议", styles['Heading2']))
                for index, recommendation in enumerate(analysis_result['recommendations'], 1):
                    story.append(self._paragraph(
                        f"{index}. {recommendation}", styles['Normal']
                    ))
                story.append(Spacer(1, 20))

            # 如果包含图表，添加图表；失败时向上抛出。
            if include_charts:
                fig = None
                buffer = BytesIO()
                try:
                    fig = self.visualization.create_comprehensive_analysis_chart(analysis_result)
                    if fig is None:
                        raise ValueError("分析图表数据不足")
                    fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
                    buffer.seek(0)
                    story.append(Paragraph("综合分析图表", styles['Heading2']))
                    story.append(Image(buffer, width=6*inch, height=4*inch))
                finally:
                    if fig is not None:
                        plt.close(fig)

            # 构建PDF
            doc.build(story)

            return str(filepath)

        except Exception as e:
            logger.error(f"导出分析PDF失败: {e}")
            raise
        finally:
            if buffer is not None:
                buffer.close()

    def _export_prediction_to_html(self, data: Dict[str, Any], base_filename: str) -> str:
        """导出预测数据到HTML"""
        esc = self._html_value
        try:
            filename = f"{base_filename}.html"
            filepath = self._output_path("html", filename)

            # 构建HTML内容
            html_content = f"""
            <!DOCTYPE html>
            <html lang="zh-CN">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>AI彩票预测数据报告</title>
                <style>
                    body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; margin: 20px; }}
                    .header {{ text-align: center; color: #2c3e50; }}
                    .section {{ margin: 20px 0; }}
                    .section h2 {{ color: #3498db; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
                    table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
                    th {{ background-color: #3498db; color: white; }}
                    tr:nth-child(even) {{ background-color: #f2f2f2; }}
                    .summary {{ background-color: #ecf0f1; padding: 15px; border-radius: 5px; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>🎯 AI彩票预测数据报告</h1>
                    <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
            """

            # 添加摘要信息
            if 'summary' in data:
                summary = data['summary']
                html_content += f"""
                <div class="section">
                    <h2>📊 报告摘要</h2>
                    <div class="summary">
                        <p><strong>模型名称:</strong> {esc(summary.get('model_name', '全部模型'))}</p>
                        <p><strong>彩票类型:</strong> {esc(summary.get('lottery_type', '全部类型'))}</p>
                        <p><strong>统计天数:</strong> {esc(summary.get('period_days', 30))}天</p>
                        <p><strong>预测总数:</strong> {esc(summary.get('total_predictions', 0))}次</p>
                    </div>
                </div>
                """

            # 添加模型性能表格
            if 'model_performance' in data and data['model_performance']:
                perf = data['model_performance']
                avg_score = perf.get('avg_weighted_hit_score', perf.get('avg_accuracy'))
                max_score = perf.get('max_accuracy')
                hit_3_rate = perf.get('hit_3_plus_rate', perf.get('success_rate'))
                avg_text = f"{avg_score:.2f}/100" if isinstance(avg_score, (int, float)) else '暂无'
                max_text = f"{max_score:.2f}/100" if isinstance(max_score, (int, float)) else '暂无'
                hit_3_text = f"{hit_3_rate:.2f}%" if isinstance(hit_3_rate, (int, float)) else '暂无'
                html_content += f"""
                <div class="section">
                    <h2>📈 模型性能分析</h2>
                    <table>
                        <tr><th>指标</th><th>数值</th></tr>
                        <tr><td>预测总数</td><td>{esc(perf.get('total_predictions', 0))}</td></tr>
                        <tr><td>平均加权号码命中评分</td><td>{avg_text}</td></tr>
                        <tr><td>最高加权号码命中评分</td><td>{max_text}</td></tr>
                        <tr><td>平均命中数</td><td>{esc(perf.get('avg_hits', 0))}</td></tr>
                        <tr><td>最高命中数</td><td>{esc(perf.get('max_hits', 0))}</td></tr>
                        <tr><td>至少命中3个号码的预测占比（非中奖率）</td><td>{hit_3_text}</td></tr>
                    </table>
                    <p>评分仅表示号码命中表现，不是中奖概率或投资回报率。</p>
                </div>
                """

            # 添加预测历史表格
            if 'prediction_history' in data and data['prediction_history']:
                html_content += """
                <div class="section">
                    <h2>📋 预测历史记录</h2>
                    <table>
                        <tr><th>ID</th><th>彩票类型</th><th>模型</th><th>预测类型</th><th>创建时间</th></tr>
                """

                for record in data['prediction_history'][:20]:  # 只显示前20条
                    html_content += f"""
                        <tr>
                            <td>{esc(record.get('id', ''))}</td>
                            <td>{esc(record.get('lottery_type', ''))}</td>
                            <td>{esc(record.get('model_name', ''))}</td>
                            <td>{esc(record.get('prediction_type', ''))}</td>
                            <td>{esc(record.get('created_at', ''))}</td>
                        </tr>
                    """

                html_content += "</table></div>"

            html_content += """
            </body>
            </html>
            """

            # 写入文件
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(html_content)

            return str(filepath)

        except Exception as e:
            logger.error(f"导出HTML失败: {e}")
            raise

    def _export_analysis_to_html(self, analysis_result: Dict[str, Any],
                               base_filename: str, include_charts: bool = True) -> str:
        """导出分析结果到HTML"""
        esc = self._html_value
        try:
            filename = f"{base_filename}.html"
            filepath = self._output_path("html", filename)

            # 构建HTML内容
            html_content = f"""
            <!DOCTYPE html>
            <html lang="zh-CN">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>{esc(analysis_result.get('lottery_type', ''))}数据分析报告</title>
                <style>
                    body {{ font-family: 'Microsoft YaHei', Arial, sans-serif; margin: 20px; }}
                    .header {{ text-align: center; color: #2c3e50; }}
                    .section {{ margin: 20px 0; }}
                    .section h2 {{ color: #e74c3c; border-bottom: 2px solid #e74c3c; padding-bottom: 10px; }}
                    .info-box {{ background-color: #ecf0f1; padding: 15px; border-radius: 5px; margin: 10px 0; }}
                    .score-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
                    .score-item {{ background-color: #3498db; color: white; padding: 10px; border-radius: 5px; text-align: center; }}
                    ul {{ list-style-type: none; padding: 0; }}
                    li {{ background-color: #f8f9fa; margin: 5px 0; padding: 10px; border-left: 4px solid #3498db; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>🔍 {esc(analysis_result.get('lottery_type', ''))}数据分析报告</h1>
                    <p>分析时间: {esc(analysis_result.get('analysis_date', 'N/A'))}</p>
                </div>
            """

            # 添加基本信息
            html_content += f"""
            <div class="section">
                <h2>📊 基本信息</h2>
                <div class="info-box">
                    <p><strong>彩票类型:</strong> {esc(analysis_result.get('lottery_type', 'N/A'))}</p>
                    <p><strong>分析期数:</strong> {esc(analysis_result.get('period_range', 'N/A'))}</p>
                    <p><strong>数据样本:</strong> {esc(analysis_result.get('data_count', 0))}期</p>
                    <p><strong>分析评分（启发式，非中奖概率）:</strong> {analysis_result.get('confidence_score', 0):.1f}/100</p>
                </div>
            </div>
            """

            # 添加综合评分
            if 'scores' in analysis_result:
                scores = analysis_result['scores']
                html_content += f"""
                <div class="section">
                    <h2>🎯 综合评分</h2>
                    <div class="score-grid">
                        <div class="score-item">
                            <h4>规律性</h4>
                            <p>{scores.get('regularity_score', 0):.1f}/100</p>
                        </div>
                        <div class="score-item">
                            <h4>随机性</h4>
                            <p>{scores.get('randomness_score', 0):.1f}/100</p>
                        </div>
                        <div class="score-item">
                            <h4>热度指数</h4>
                            <p>{scores.get('hotness_score', 0):.1f}/100</p>
                        </div>
                        <div class="score-item">
                            <h4>稳定性</h4>
                            <p>{scores.get('stability_score', 0):.1f}/100</p>
                        </div>
                    </div>
                </div>
                """

            # 添加分析建议
            if 'recommendations' in analysis_result and analysis_result['recommendations']:
                html_content += """
                <div class="section">
                    <h2>💡 分析建议</h2>
                    <ul>
                """

                for rec in analysis_result['recommendations']:
                    html_content += f"<li>{esc(rec)}</li>"

                html_content += "</ul></div>"

            # 如果包含图表，添加图表；所有资源在finally中关闭。
            if include_charts:
                fig = None
                buffer = BytesIO()
                try:
                    fig = self.visualization.create_comprehensive_analysis_chart(analysis_result)
                    if fig is None:
                        raise ValueError("分析图表数据不足")
                    fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
                    buffer.seek(0)
                    image_base64 = base64.b64encode(buffer.getvalue()).decode()
                    html_content += f"""
                    <div class="section">
                        <h2>📈 综合分析图表</h2>
                        <img src="data:image/png;base64,{image_base64}" style="width: 100%; max-width: 800px;" alt="综合分析图表">
                    </div>
                    """
                finally:
                    if fig is not None:
                        plt.close(fig)
                    buffer.close()

            html_content += """
            </body>
            </html>
            """

            # 写入文件
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(html_content)

            return str(filepath)

        except Exception as e:
            logger.error(f"导出分析HTML失败: {e}")
            raise

    def _export_analysis_to_excel(self, analysis_result: Dict[str, Any], base_filename: str) -> str:
        """导出分析结果到Excel"""
        try:
            filename = f"{base_filename}.xlsx"
            filepath = self._output_path("excel", filename)

            with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
                # 基本信息
                basic_info = {
                    '彩票类型': analysis_result.get('lottery_type', 'N/A'),
                    '分析期数': analysis_result.get('period_range', 'N/A'),
                    '数据样本': analysis_result.get('data_count', 0),
                    '分析评分（启发式，非中奖概率）': analysis_result.get('confidence_score', 0),
                    '分析时间': analysis_result.get('analysis_date', 'N/A')
                }
                basic_df = pd.DataFrame([basic_info])
                basic_df.to_excel(writer, sheet_name='基本信息', index=False)

                # 综合评分
                if 'scores' in analysis_result:
                    scores_df = pd.DataFrame([analysis_result['scores']])
                    scores_df.to_excel(writer, sheet_name='综合评分', index=False)

                # 频率分析
                if 'frequency' in analysis_result and 'error' not in analysis_result['frequency']:
                    freq_data = analysis_result['frequency']
                    if 'red_frequency' in freq_data:
                        red_freq_df = pd.DataFrame(list(freq_data['red_frequency'].items()),
                                                 columns=['号码', '频率'])
                        red_freq_df.to_excel(writer, sheet_name='红球频率', index=False)

                    if 'blue_frequency' in freq_data:
                        blue_freq_df = pd.DataFrame(list(freq_data['blue_frequency'].items()),
                                                  columns=['号码', '频率'])
                        blue_freq_df.to_excel(writer, sheet_name='蓝球频率', index=False)

                # 分析建议
                if 'recommendations' in analysis_result and analysis_result['recommendations']:
                    rec_df = pd.DataFrame({'建议': analysis_result['recommendations']})
                    rec_df.to_excel(writer, sheet_name='分析建议', index=False)

            return str(filepath)

        except Exception as e:
            logger.error(f"导出分析Excel失败: {e}")
            raise

    def _create_chart_by_type(self, chart_type: str, chart_data: Dict[str, Any]):
        """根据真实数据创建图表，缺少数据时拒绝生成。"""
        lottery_type = chart_data.get('lottery_type', '双色球')
        if chart_type == 'frequency':
            frequency_data = chart_data.get('frequency_data')
            if not isinstance(frequency_data, dict) or not frequency_data:
                raise ValueError("频率图表数据不足")
            if 'red_frequency' in frequency_data:
                frequency_data = {
                    'red_balls': {str(k): v for k, v in frequency_data['red_frequency'].items()},
                    'blue_balls': {str(k): v for k, v in frequency_data.get('blue_frequency', {}).items()}
                }
            elif 'front_frequency' in frequency_data:
                frequency_data = {
                    'front_balls': {str(k): v for k, v in frequency_data['front_frequency'].items()},
                    'back_balls': {str(k): v for k, v in frequency_data.get('back_frequency', {}).items()}
                }
            required = ('red_balls', 'blue_balls') if lottery_type == '双色球' else ('front_balls', 'back_balls')
            if not all(frequency_data.get(key) for key in required):
                raise ValueError("频率图表缺少有效号码频次")
            return self.visualization.create_number_frequency_chart(
                frequency_data, lottery_type, 'bar'
            )

        if chart_type == 'trend':
            history_data = chart_data.get('history_data')
            if not isinstance(history_data, list) or not history_data:
                raise ValueError("趋势图表数据不足")
            return self.visualization.create_trend_chart(
                history_data, lottery_type, 'frequency'
            )

        if chart_type == 'analysis':
            analysis_data = chart_data.get('analysis_data')
            self._validate_analysis_result(analysis_data)
            return self.visualization.create_comprehensive_analysis_chart(analysis_data)

        raise ValueError(f"不支持的图表类型: {chart_type}")

    def _prepare_charts_data(self, lottery_type: str, analysis_result: Dict[str, Any],
                           statistics_data: Dict[str, Any]) -> Dict[str, Any]:
        """准备图表数据"""
        return {
            'lottery_type': lottery_type,
            'frequency_data': analysis_result.get('frequency', {}),
            'analysis_data': analysis_result,
            'statistics_data': statistics_data
        }

    def _create_comprehensive_pdf(self, filepath: Path, lottery_type: str,
                                prediction_data: Dict[str, Any], analysis_result: Dict[str, Any],
                                statistics_data: Dict[str, Any], charts_data: Dict[str, Any]):
        """创建包含预测、分析、统计和图表的综合PDF报告。"""
        self._validate_prediction_data(prediction_data)
        self._validate_analysis_result(analysis_result)
        if not isinstance(statistics_data, dict) or not statistics_data:
            raise ValueError("综合统计数据为空")
        buffer = None
        try:
            doc = SimpleDocTemplate(str(filepath), pagesize=A4)
            styles = self._pdf_styles()
            story = []
            title_style = ParagraphStyle(
                'ComprehensiveTitle', parent=styles['Heading1'],
                fontSize=20, spaceAfter=30, alignment=1
            )
            story.append(self._paragraph(f"{lottery_type}综合分析报告", title_style))
            story.append(Spacer(1, 20))
            story.append(Paragraph("报告概述", styles['Heading2']))
            story.append(self._paragraph(
                f"本报告涵盖预测性能、历史开奖数据分析、统计指标和可视化图表。\n"
                f"报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                styles['Normal']
            ))
            story.append(Spacer(1, 16))

            # 预测摘要与性能
            story.append(Paragraph("一、预测数据与性能", styles['Heading2']))
            summary = prediction_data.get('summary', {})
            summary_rows = [['项目', '值']] + [
                [key, summary.get(key, 'N/A')]
                for key in ('model_name', 'lottery_type', 'period_days',
                            'total_predictions', 'export_time')
            ]
            story.append(self._pdf_table(summary_rows, styles))
            story.append(Spacer(1, 12))
            performance = prediction_data.get('model_performance', {})
            if performance:
                performance_rows = [['指标', '值']] + [
                    [key, performance.get(key, 0)]
                    for key in ('total_predictions', 'avg_accuracy', 'max_accuracy',
                                'avg_hits', 'max_hits', 'success_rate')
                ]
                story.append(self._pdf_table(performance_rows, styles))
                story.append(Spacer(1, 12))
            history = prediction_data.get('prediction_history', [])
            history_rows = [['ID', '彩票类型', '模型', '预测类型', '创建时间']]
            for record in history[:20]:
                history_rows.append([
                    record.get('id', ''), record.get('lottery_type', ''),
                    record.get('model_name', ''), record.get('prediction_type', ''),
                    record.get('created_at', '')
                ])
            story.append(self._pdf_table(history_rows, styles))
            story.append(Spacer(1, 16))

            # 历史数据分析
            story.append(Paragraph("二、历史数据分析", styles['Heading2']))
            analysis_rows = [
                ['项目', '值'],
                ['彩票类型', analysis_result.get('lottery_type', lottery_type)],
                ['分析期数', analysis_result.get('period_range', 'N/A')],
                ['数据样本', f"{analysis_result.get('data_count', 0)}期"],
                ['分析评分（启发式，非中奖概率）', analysis_result.get('confidence_score', 0)],
                ['分析时间', analysis_result.get('analysis_date', 'N/A')]
            ]
            story.append(self._pdf_table(analysis_rows, styles))
            story.append(Spacer(1, 12))
            scores = analysis_result.get('scores')
            if scores:
                score_rows = [['评分项目', '分数']] + [
                    [key, value] for key, value in scores.items()
                ]
                story.append(self._pdf_table(score_rows, styles))
                story.append(Spacer(1, 12))
            recommendations = analysis_result.get('recommendations') or []
            if recommendations:
                story.append(Paragraph("分析建议", styles['Heading3']))
                for index, recommendation in enumerate(recommendations, 1):
                    story.append(self._paragraph(
                        f"{index}. {recommendation}", styles['Normal']
                    ))
                story.append(Spacer(1, 12))
            frequency = analysis_result.get('frequency')
            if isinstance(frequency, dict) and 'error' not in frequency:
                frequency_rows = [['号码', '出现次数']]
                for key in ('red_frequency', 'blue_frequency',
                            'front_frequency', 'back_frequency'):
                    values = frequency.get(key)
                    if isinstance(values, dict):
                        frequency_rows.extend(
                            [number, count] for number, count in values.items()
                        )
                if len(frequency_rows) > 1:
                    story.append(Paragraph("号码频率", styles['Heading3']))
                    story.append(self._pdf_table(frequency_rows, styles))
                    story.append(Spacer(1, 16))

            # 综合统计
            story.append(Paragraph("三、综合统计", styles['Heading2']))
            overall = statistics_data.get('overall')
            if isinstance(overall, dict) and overall:
                overall_rows = [['统计指标', '值']] + [
                    [key, value] for key, value in overall.items()
                ]
                story.append(self._pdf_table(overall_rows, styles))
                story.append(Spacer(1, 12))
            for section, title in (('by_lottery_type', '按彩票类型统计'),
                                   ('by_model', '按模型统计')):
                values = statistics_data.get(section)
                if isinstance(values, dict) and values:
                    story.append(Paragraph(title, styles['Heading3']))
                    rows = [['分类', '统计内容']]
                    for name, value in values.items():
                        rows.append([name, json.dumps(value, ensure_ascii=False, default=str)])
                    story.append(self._pdf_table(rows, styles))
                    story.append(Spacer(1, 12))

            # 可视化图表
            if charts_data:
                story.append(Paragraph("四、可视化图表", styles['Heading2']))
                fig = None
                buffer = BytesIO()
                try:
                    fig = self.visualization.create_comprehensive_analysis_chart(analysis_result)
                    if fig is None:
                        raise ValueError("综合图表数据不足")
                    fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
                    buffer.seek(0)
                    story.append(Image(buffer, width=7*inch, height=5*inch))
                finally:
                    if fig is not None:
                        plt.close(fig)

            story.append(Spacer(1, 16))
            story.append(self._paragraph(
                "温馨提示：彩票开奖结果具有随机性，本报告不构成中奖承诺或投注建议。",
                styles['Normal']
            ))
            doc.build(story)
        except Exception as exc:
            logger.error(f"创建综合PDF失败: {exc}")
            raise
        finally:
            if buffer is not None:
                buffer.close()

    def get_export_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取导出历史记录；查询失败向上抛出。"""
        conn = self.db_adapter.db_manager.get_connection()
        cursor = None
        try:
            cursor = conn.execute('''
                SELECT * FROM export_history
                ORDER BY created_at DESC
                LIMIT ?
            ''', (limit,))
            history = []
            for row in cursor:
                record = dict(row)
                if record.get('export_params'):
                    record['export_params'] = json.loads(record['export_params'])
                history.append(record)
            return history
        except Exception as exc:
            logger.error(f"获取导出历史失败: {exc}")
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    def clean_old_exports(self, days: int = 30):
        """清理旧导出；仅删除文件成功或已不存在的记录。"""
        conn = self.db_adapter.db_manager.get_connection()
        cursor = None
        try:
            cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
            cursor = conn.execute('''
                SELECT id, file_path FROM export_history
                WHERE created_at < ?
            ''', (cutoff_date,))
            rows = cursor.fetchall()
            cursor.close()
            cursor = None

            deleted_count = 0
            deletable_ids = []
            export_root = self.export_dir.resolve()
            for row in rows:
                file_path = Path(row['file_path']).resolve()
                if not file_path.is_relative_to(export_root):
                    logger.error("拒绝删除导出目录之外的文件: %s", file_path)
                    continue
                try:
                    if file_path.exists():
                        file_path.unlink()
                        deleted_count += 1
                    deletable_ids.append(row['id'])
                except Exception as exc:
                    # 保留对应数据库记录，下次清理时重试。
                    logger.error(f"删除文件失败 {file_path}: {exc}")

            if deletable_ids:
                placeholders = ','.join('?' for _ in deletable_ids)
                cursor = conn.execute(
                    f"DELETE FROM export_history WHERE id IN ({placeholders})",
                    deletable_ids
                )
                removed_count = cursor.rowcount
            else:
                removed_count = 0
            conn.commit()
            logger.info(
                f"清理完成: 删除 {deleted_count} 个文件, {removed_count} 条记录"
            )
            return {"deleted_files": deleted_count, "deleted_records": removed_count}
        except Exception as exc:
            conn.rollback()
            logger.error(f"清理旧导出文件失败: {exc}")
            raise
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()


# 使用示例
if __name__ == "__main__":
    # 创建导出器实例
    exporter = DataExporter()

    # 导出预测数据
    try:
        excel_file = exporter.export_prediction_data('excel', 'deepseek-chat', '双色球', 30)
        print(f"Excel文件已导出: {excel_file}")

        pdf_file = exporter.export_analysis_report('双色球', '最近100期', 'pdf', True)
        print(f"PDF报告已导出: {pdf_file}")

        comprehensive_file = exporter.export_comprehensive_report('双色球', 'deepseek-chat')
        print(f"综合报告已导出: {comprehensive_file}")

    except Exception as e:
        print(f"导出失败: {e}")
