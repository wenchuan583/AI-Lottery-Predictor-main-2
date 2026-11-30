#!/usr/bin/env python3
"""PyQt 后台任务与界面回归测试，默认使用 offscreen 和临时数据库。"""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent
PLUGIN_PATH = ROOT / ".venv/lib/python3.14/site-packages/PyQt5/Qt5/plugins/platforms"
if PLUGIN_PATH.exists():
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(PLUGIN_PATH))

import pytest
from PyQt5.QtWidgets import QApplication

from src.core.database_adapter import DatabaseAdapter
from src.core.database_manager import DatabaseManager
from test_core_functionality import make_history


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def make_adapter(manager):
    adapter = object.__new__(DatabaseAdapter)
    adapter.db_manager = manager
    adapter.data_dir = str(Path(manager.db_path).parent)
    adapter.history_cache_file = str(Path(adapter.data_dir) / "history_cache.json")
    return adapter


def configure_gui_modules(monkeypatch, tmp_path, records=None):
    import src.gui.enhanced_main_gui as gui
    import src.gui.chart_widgets as charts
    from src.analysis.lottery_analysis import LotteryAnalysis
    from src.analysis.prediction_statistics import PredictionStatistics
    from src.ml.model_manager import ModelManager

    db_path = str(tmp_path / "lottery.db")
    adapter = make_adapter(DatabaseManager(db_path))
    if records:
        lottery_type = "双色球" if "red_balls" in records[0]["numbers"] else "大乐透"
        adapter.db_manager.save_lottery_history_batch(lottery_type, records)

    monkeypatch.setattr(gui, "DatabaseManager", lambda: DatabaseManager(db_path))
    monkeypatch.setattr(gui, "DatabaseAdapter", lambda: adapter)
    monkeypatch.setattr(gui, "LotteryAnalysis", lambda: LotteryAnalysis(DatabaseManager(db_path)))
    monkeypatch.setattr(gui, "PredictionStatistics", lambda: PredictionStatistics(DatabaseManager(db_path)))
    monkeypatch.setattr(gui, "ModelManager", lambda: ModelManager(models_dir=str(tmp_path / "models")))
    monkeypatch.setattr(charts, "DatabaseAdapter", lambda: adapter)
    monkeypatch.setattr(charts, "PredictionStatistics", lambda: PredictionStatistics(DatabaseManager(db_path)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return gui, adapter, db_path


def test_prediction_worker_rejects_insufficient_history(monkeypatch, tmp_path):
    gui, adapter, _ = configure_gui_modules(monkeypatch, tmp_path, make_history("双色球", 5))
    worker = gui.PredictionThread("双色球", "RandomForest", periods=100)
    errors = []
    finished = []
    worker.error.connect(errors.append)
    worker.finished.connect(finished.append)
    worker.run()
    assert not finished
    assert len(errors) == 1 and "不足10期" in errors[0]
    assert adapter.db_manager.get_prediction_history() == []


@pytest.mark.parametrize("stale", [False, True])
def test_history_worker_validates_and_reports_cache_state(monkeypatch, tmp_path, stale):
    from src.realtime.data_fetcher import FetchResult

    gui, adapter, _ = configure_gui_modules(monkeypatch, tmp_path)
    records = make_history("双色球", 3)
    records[1]["numbers"]["blue_balls"] = [17]

    class ControlledFetcher:
        def __init__(self, **kwargs):
            self.cleared = False

        def clear_cache(self, lottery_type):
            self.cleared = True

        def get_latest_data(self, lottery_type, periods):
            return FetchResult(records, stale=stale, source="controlled-test")

        def close(self):
            pass

    monkeypatch.setattr(gui, "DataFetcher", ControlledFetcher)
    worker = gui.HistoryRefreshThread("双色球", 10, force=True)
    results, errors = [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert not errors
    assert results[0]["stale"] is stale
    assert results[0]["source"] == "controlled-test"
    assert results[0]["fetched_count"] == 2
    assert len(adapter.db_manager.get_lottery_history("双色球", 10)) == 2


def test_history_worker_rejects_all_invalid_rows(monkeypatch, tmp_path):
    gui, adapter, _ = configure_gui_modules(monkeypatch, tmp_path)
    records = make_history("双色球", 1)
    records[0]["numbers"]["red_balls"] = [1, 2, 3, 4, 5, 5]

    class InvalidFetcher:
        def __init__(self, **kwargs):
            pass

        def get_latest_data(self, lottery_type, periods):
            return records

        def close(self):
            pass

    monkeypatch.setattr(gui, "DataFetcher", InvalidFetcher)
    worker = gui.HistoryRefreshThread("双色球", 1)
    errors = []
    worker.error.connect(errors.append)
    worker.run()
    assert len(errors) == 1 and "均未通过" in errors[0]
    assert adapter.db_manager.get_lottery_history("双色球") == []


def test_comprehensive_analysis_worker_returns_result(monkeypatch, tmp_path):
    gui, _, _ = configure_gui_modules(monkeypatch, tmp_path, make_history("双色球", 60))
    worker = gui.AnalysisThread("双色球", "最近50期", force_refresh=True)
    results, errors = [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()
    assert not errors, errors
    assert results[0]["data_count"] == 50
    assert results[0]["scores"]


def test_analysis_worker_rejects_unknown_type(monkeypatch, tmp_path):
    gui, _, _ = configure_gui_modules(monkeypatch, tmp_path)
    worker = gui.AnalysisThread("双色球", "最近50期", analysis_type="unsupported")
    errors = []
    worker.error.connect(errors.append)
    worker.run()
    assert len(errors) == 1 and "不支持" in errors[0]


def test_main_window_loads_local_history_and_supported_models(qapp, monkeypatch, tmp_path):
    gui, adapter, _ = configure_gui_modules(monkeypatch, tmp_path, make_history("双色球", 20))
    window = gui.EnhancedPredictorWindow()
    try:
        assert window.isVisible() is False
        assert "2025020" in window.history_data_widget.toPlainText()
        assert "RandomForest" in window.available_models
        assert window.predict_button.isEnabled()
        window.export_content_combo.setCurrentText("综合报告")
        window.update_export_formats()
        assert [window.export_format_combo.itemText(i) for i in range(window.export_format_combo.count())] == ["PDF"]
        window.export_content_combo.setCurrentText("预测数据")
        window.update_export_formats()
        assert "JSON" in [window.export_format_combo.itemText(i) for i in range(window.export_format_combo.count())]
    finally:
        window.close()
        adapter.db_manager.close()


@pytest.mark.parametrize(
    ("lottery_type", "response"),
    [
        ("双色球", "第1组：01-02-03-04-05-05+06"),
        ("大乐透", "第1组：01-02-03-04-05+06-06"),
    ],
)
def test_llm_number_extraction_rejects_duplicates(lottery_type, response):
    from src.gui.llm_predictor_gui import PredictorWindow

    window = PredictorWindow.__new__(PredictorWindow)
    assert window._extract_numbers_from_prediction(response, lottery_type) == []


def test_llm_prediction_rejects_invalid_response_before_saving(monkeypatch):
    from src.gui.llm_predictor_gui import PredictorWindow

    window = PredictorWindow.__new__(PredictorWindow)
    saved = []
    window.db_adapter = type("Adapter", (), {"save_prediction_result": lambda self, **kwargs: saved.append(kwargs)})()
    monkeypatch.setattr(window, "_get_or_fetch_history", lambda *args: ("history", None))
    monkeypatch.setattr(window, "_request_chat_completion", lambda *args: "响应中没有号码组合")
    worker = type("Worker", (), {"check_interrupted": lambda self: None})()

    with pytest.raises(ValueError, match="未提取到有效"):
        window._run_first_prediction(worker, "test-model", "双色球", "最近20期", "prompt")
    assert saved == []


def test_llm_prediction_propagates_database_save_failure(monkeypatch):
    from src.gui.llm_predictor_gui import PredictorWindow

    class FailingAdapter:
        def save_prediction_result(self, **kwargs):
            raise RuntimeError("database unavailable")

    window = PredictorWindow.__new__(PredictorWindow)
    window.db_adapter = FailingAdapter()
    monkeypatch.setattr(window, "_get_or_fetch_history", lambda *args: ("history", None))
    monkeypatch.setattr(
        window,
        "_request_chat_completion",
        lambda *args: "第1组：01-02-03-04-05-06+07",
    )
    worker = type("Worker", (), {"check_interrupted": lambda self: None})()

    with pytest.raises(RuntimeError, match="database unavailable"):
        window._run_first_prediction(worker, "test-model", "双色球", "最近20期", "prompt")


def test_llm_secondary_prediction_persists_extracted_numbers(monkeypatch):
    from src.gui.llm_predictor_gui import PredictorWindow

    saved = []
    window = PredictorWindow.__new__(PredictorWindow)
    window.db_adapter = type(
        "Adapter", (), {"save_prediction_result": lambda self, **kwargs: saved.append(kwargs)}
    )()
    monkeypatch.setattr(window, "_get_or_fetch_history", lambda *args: ("history", None))
    monkeypatch.setattr(
        window,
        "_request_chat_completion",
        lambda *args: "第1组：01-02-03-04-05+06-07",
    )
    worker = type("Worker", (), {"check_interrupted": lambda self: None})()

    window._run_secondary_prediction(worker, "test-model", "大乐透", "最近20期", "prompt")
    assert saved[0]["prediction_type"] == "second"
    assert saved[0]["extracted_numbers"] == [["01", "02", "03", "04", "05", "06", "07"]]


def test_secondary_prediction_requires_matching_lottery_type(qapp, monkeypatch, tmp_path):
    gui, adapter, _ = configure_gui_modules(monkeypatch, tmp_path, make_history("双色球", 20))
    warnings = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args))
    window = gui.EnhancedPredictorWindow()
    try:
        window.first_prediction_numbers = [[1, 2, 3, 4, 5, 6, 7]]
        window.first_prediction_lottery_type = "双色球"
        window.secondary_predict_button.setEnabled(True)
        window.lottery_type_combo.setCurrentText("大乐透")
        window.do_secondary_predict()
        assert not window.secondary_predict_button.isEnabled()
        assert not hasattr(window, "prediction_worker")
        assert warnings and "当前彩票类型" in warnings[-1][2]
    finally:
        window.close()
        adapter.db_manager.close()


def test_close_waits_for_running_workers_before_closing_database(qapp, monkeypatch, tmp_path):
    gui, adapter, _ = configure_gui_modules(monkeypatch, tmp_path, make_history("双色球", 20))
    warnings = []
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda *args: warnings.append(args))

    class RunningWorker:
        def __init__(self):
            self.cancelled = False

        def isRunning(self):
            return True

        def requestInterruption(self):
            self.cancelled = True

        def wait(self, timeout):
            return False

    class CloseEvent:
        def __init__(self):
            self.ignored = False
            self.accepted = False

        def ignore(self):
            self.ignored = True

        def accept(self):
            self.accepted = True

    window = gui.EnhancedPredictorWindow()
    worker = RunningWorker()
    window.workers.append(worker)
    event = CloseEvent()
    try:
        window.closeEvent(event)
        assert event.ignored and not event.accepted
        assert worker.cancelled
        assert not adapter.db_manager._closed
        assert window._closing is False
        assert window.system_timer.isActive()
        assert warnings
    finally:
        window.workers.clear()
        window.close()
        adapter.db_manager.close()


def test_export_worker_rejects_missing_output_file(monkeypatch, tmp_path):
    gui, _, _ = configure_gui_modules(monkeypatch, tmp_path)

    class FakeExporter:
        def export_prediction_data(self, **kwargs):
            return str(tmp_path / "missing.json")

    monkeypatch.setattr(gui, "DataExporter", FakeExporter)
    worker = gui.ExportThread("prediction", "json", lottery_type="双色球")
    errors, finished = [], []
    worker.error.connect(errors.append)
    worker.finished.connect(finished.append)
    worker.run()
    assert not finished
    assert len(errors) == 1 and "未生成有效文件" in errors[0]


def test_statistics_worker_rejects_empty_report(monkeypatch, tmp_path):
    gui, _, _ = configure_gui_modules(monkeypatch, tmp_path)

    class FakeManager:
        def close(self):
            pass

    class FakeStatistics:
        def __init__(self):
            self.db_manager = FakeManager()

        def get_comprehensive_statistics(self, days, model_name=None, lottery_type=None):
            return {}

        def generate_performance_report(self, **kwargs):
            return ""

    monkeypatch.setattr(gui, "PredictionStatistics", FakeStatistics)
    worker = gui.StatisticsThread(days=30)
    errors, finished = [], []
    worker.error.connect(errors.append)
    worker.finished.connect(finished.append)
    worker.run()
    assert not finished
    assert len(errors) == 1 and "报告为空" in errors[0]


@pytest.mark.parametrize("lottery_type", ["双色球", "大乐透"])
def test_analysis_chart_worker_renders_real_hot_cold_lists(
    qapp, monkeypatch, tmp_path, lottery_type
):
    import matplotlib.pyplot as plt
    import src.gui.chart_widgets as charts

    gui, _, _ = configure_gui_modules(
        monkeypatch, tmp_path, make_history(lottery_type, 60)
    )
    monkeypatch.setattr(charts, "LotteryAnalysis", gui.LotteryAnalysis)
    worker = charts.ChartUpdateThread('analysis', {
        'lottery_type': lottery_type,
        'period_range': '最近50期',
        'force_refresh': True,
    })
    try:
        figure = worker._create_analysis_chart()
        assert figure is not None
        assert len(figure.axes) == 9
        assert all(axis.has_data() or axis.texts for axis in figure.axes)
    finally:
        plt.close('all')
        worker.statistics.db_manager.close()
        worker.analysis.db_manager.close()


def test_chart_font_supports_chinese():
    import matplotlib.pyplot as plt
    from matplotlib.ft2font import FT2Font
    import src.gui.chart_widgets  # noqa: F401

    from matplotlib import font_manager

    for family in plt.rcParams['font.sans-serif']:
        try:
            font_path = font_manager.findfont(
                font_manager.FontProperties(family=family), fallback_to_default=False
            )
        except ValueError:
            continue
        font = FT2Font(font_path)
        if all(ord(character) in font.get_charmap() for character in '彩票综合分析'):
            return
    pytest.fail('未找到支持中文的图表字体')


def test_period_parser():
    from src.gui.enhanced_main_gui import parse_period_count

    assert parse_period_count("最近100期") == 100
    assert parse_period_count("20") == 20
    with pytest.raises(ValueError):
        parse_period_count("全部")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
