#!/usr/bin/env python3
"""高级功能回归测试：只调用真实实现，不生成模拟性能或成功率。"""

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.optimization.intelligent_tuner import (
    BayesianOptimizer,
    GeneticOptimizer,
    GridSearchOptimizer,
    ParameterSpace,
    RandomSearchOptimizer,
)
from src.quantum.quantum_algorithms import GroverSearch, QAOAOptimizer, QuantumAnnealer
from test_core_functionality import db, make_history


def test_grid_search_uses_real_objective_evaluations():
    calls = []

    def objective(params):
        calls.append(dict(params))
        return -((params["x"] - 3) ** 2)

    optimizer = GridSearchOptimizer(objective, [ParameterSpace("x", "int", (0, 5))])
    result = optimizer.optimize(max_evaluations=20)
    assert result.best_params == {"x": 3}
    assert result.best_score == 0
    assert result.total_evaluations == len(calls) == len(result.optimization_history)
    assert all(entry["status"] == "success" for entry in result.optimization_history)
    assert result.optimization_time >= 0


def test_random_search_respects_evaluation_budget():
    calls = []

    def objective(params):
        calls.append(params["x"])
        return -abs(params["x"] - 0.25)

    optimizer = RandomSearchOptimizer(objective, [ParameterSpace("x", "float", (0.0, 1.0))])
    result = optimizer.optimize(max_evaluations=7)
    assert result.total_evaluations == 7
    assert len(calls) == 7
    assert result.best_score == -min(abs(value - 0.25) for value in calls)


def test_genetic_search_stays_within_budget():
    calls = []

    def objective(params):
        calls.append(params["x"])
        return -(params["x"] - 2) ** 2

    optimizer = GeneticOptimizer(objective, [ParameterSpace("x", "int", (0, 4))])
    result = optimizer.optimize(max_evaluations=12, population_size=4)
    assert 0 < result.total_evaluations <= 12
    assert result.total_evaluations == len(calls)
    assert result.best_score <= 0


@pytest.mark.parametrize("score", [float("nan"), float("inf"), "not-a-number"])
def test_optimizer_rejects_invalid_scores(score):
    optimizer = RandomSearchOptimizer(lambda params: score, [ParameterSpace("x", "int", (0, 1))])
    with pytest.raises((TypeError, ValueError)):
        optimizer.optimize(max_evaluations=1)
    assert optimizer.optimization_history[-1]["status"] == "error"
    assert optimizer.optimization_history[-1]["score"] is None


def test_bayesian_optimizer_does_not_disguise_missing_dependency():
    from src.optimization import intelligent_tuner

    if intelligent_tuner.OPTUNA_AVAILABLE:
        pytest.skip("Optuna 已安装；由真实 Optuna 测试覆盖")
    optimizer = BayesianOptimizer(lambda params: 1.0, [ParameterSpace("x", "int", (0, 1))])
    with pytest.raises(ImportError, match="Optuna"):
        optimizer.optimize(max_evaluations=1)


def test_qaoa_quantum_path_is_explicitly_unavailable():
    optimizer = QAOAOptimizer(2)
    with pytest.raises(NotImplementedError, match="QAOA"):
        optimizer.optimize(lambda solution: 1.0)


def test_qaoa_classical_fallback_calls_objective_and_is_labeled():
    calls = []

    def objective(solution):
        calls.append(np.asarray(solution).copy())
        return -float(np.sum((solution - 0.5) ** 2))

    result = QAOAOptimizer(3)._classical_fallback(
        objective, max_fallback_evaluations=8, seed=42
    )
    assert len(calls) == 8
    assert result.execution_mode == "classical_fallback"
    assert result.quantum_cost == 0
    assert result.classical_cost == 8
    assert result.success_probability == 0.0
    assert result.metadata["success_probability"] == "not_estimated"
    assert np.isfinite(result.result).all()


def test_simulated_annealer_reports_classical_mode_and_real_energy():
    h = np.array([1.0, -1.0, 0.5])
    J = np.array([[0.0, 0.2, 0.0], [0.2, 0.0, -0.3], [0.0, -0.3, 0.0]])
    annealer = QuantumAnnealer(3)
    result = annealer.solve_ising(h, J, num_reads=5, annealing_time=10)
    assert result["execution_mode"] == "classical_simulated_annealing"
    assert result["backend"] == "cpu"
    assert result["num_reads"] == 5
    energy = annealer._calculate_ising_energy(np.array(result["best_solution"]), h, J)
    assert result["best_energy"] == pytest.approx(energy)
    assert result["best_energy"] == min(item["energy"] for item in result["solutions"])


def test_grover_compatibility_path_is_classical_exhaustive_search():
    result = GroverSearch(3).search(lambda value: value == 5)
    assert result["found_item"] == 5
    assert result["target_items"] == [5]
    assert result["algorithm"] == "classical_exhaustive_search"
    assert result["execution_mode"] == "classical_fallback"
    assert "未执行" in result["note"]


def test_visualization_uses_supplied_history_or_reports_missing_dependency(tmp_path):
    from src.visualization import enhanced_charts

    history = []
    for record in make_history("双色球", 20):
        history.append({
            "period": record["period"],
            "date": record["date"],
            "numbers": {
                "red": record["numbers"]["red_balls"],
                "blue": record["numbers"]["blue_balls"],
            },
        })
    engine = enhanced_charts.EnhancedVisualizationEngine()
    if not enhanced_charts.PLOTLY_AVAILABLE:
        with pytest.raises(RuntimeError, match="Plotly"):
            engine.create_chart(enhanced_charts.ChartType.HEATMAP, "heatmap", {"history_data": history})
        return

    chart = engine.create_chart(enhanced_charts.ChartType.HEATMAP, "heatmap", {"history_data": history})
    assert chart is not None and chart.figure is not None
    assert len(chart.figure.data) > 0
    output = tmp_path / "heatmap.html"
    engine.export_chart("heatmap", str(output), "html")
    assert output.stat().st_size > 100


def test_ai_assistant_queries_real_database_without_remote_api(tmp_path, monkeypatch):
    from src.ai_assistant.intelligent_assistant import IntelligentAssistant
    from src.core.database_manager import DatabaseManager

    for key in ("OPENAI_API_KEY", "YUNWU_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MODEL", "YUNWU_MODEL"):
        monkeypatch.delenv(key, raising=False)
    db = DatabaseManager(str(tmp_path / "lottery.db"))
    try:
        records = make_history("双色球", 20)
        db.save_lottery_history_batch("双色球", records)
        assistant = IntelligentAssistant(database_adapter=db, llm_timeout=1)
        response = assistant.process_message("查询双色球最近10期历史数据")
        assert response.content
        assert response.metadata["mode"] == "real_data_query"
        assert response.metadata["llm_mode"] == "local_rules"
    finally:
        db.close()


def test_export_rejects_path_traversal_and_escapes_html(tmp_path):
    from src.utils.data_export import DataExporter

    exporter = DataExporter.__new__(DataExporter)
    exporter.export_dir = tmp_path
    (tmp_path / "html").mkdir()
    with pytest.raises(ValueError, match="非法路径"):
        exporter._output_path("html", "../escape.html")

    payload = "<script>alert('x')</script>"
    output = Path(exporter._export_prediction_to_html({
        "summary": {"model_name": payload},
        "prediction_history": [{"model_name": payload}],
    }, "safe"))
    content = output.read_text(encoding="utf-8")
    assert payload not in content
    assert "&lt;script&gt;" in content


def test_export_history_applies_date_filter(tmp_path):
    from src.core.database_manager import DatabaseManager
    from src.utils.data_export import DataExporter

    db = DatabaseManager(str(tmp_path / "lottery.db"))
    try:
        old_id = db.save_prediction_record(
            "双色球", "RandomForest", "first", "{}", [1, 2, 3, 4, 5, 6, 1], "2025001"
        )
        new_id = db.save_prediction_record(
            "双色球", "RandomForest", "first", "{}", [1, 2, 3, 4, 5, 6, 1], "2025002"
        )
        conn = db.get_connection()
        try:
            conn.execute(
                "UPDATE prediction_records SET created_at = ? WHERE id = ?",
                ("2020-01-01T00:00:00", old_id),
            )
            conn.commit()
        finally:
            conn.close()
        exporter = DataExporter.__new__(DataExporter)
        exporter.db_adapter = SimpleNamespace(db_manager=db)
        records = exporter._get_prediction_history_strict("双色球", days=30)
        assert [record["id"] for record in records] == [new_id]
    finally:
        db.close()


def test_logger_does_not_report_failed_operation_as_completed():
    from src.utils.structured_logger import PerformanceTracker, StructuredLogger

    logger = StructuredLogger.__new__(StructuredLogger)
    logger.name = "test"
    logger.performance_tracker = PerformanceTracker()
    errors, completions = [], []
    logger.error = lambda *args, **kwargs: errors.append((args, kwargs))
    logger.info = lambda *args, **kwargs: completions.append((args, kwargs))
    with pytest.raises(RuntimeError, match="controlled"):
        with logger.performance_context("failed-operation"):
            raise RuntimeError("controlled")
    assert len(errors) == 1
    assert completions == []
    assert logger.performance_tracker.active_operations == {}


def test_error_decorator_retries_original_operation_after_recovery(monkeypatch):
    from src.utils import error_handler as module

    class FakeHandler:
        def create_error_info(self, *args, **kwargs):
            return object()

        def handle_error(self, error_info, auto_recover):
            return None

    monkeypatch.setattr(module, "get_error_handler", lambda: FakeHandler())
    calls = []

    @module.error_handler(error_id="controlled", category=module.ErrorCategory.NETWORK)
    def operation():
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("controlled")
        return "recovered"

    assert operation() == "recovered"
    assert len(calls) == 2


def test_qnn_rejects_nonfinite_training_without_success(monkeypatch):
    from src.quantum import quantum_algorithms

    monkeypatch.setattr(quantum_algorithms, "QISKIT_AVAILABLE", True)
    monkeypatch.setattr(quantum_algorithms, "AER_AVAILABLE", True)
    model = quantum_algorithms.QuantumNeuralNetwork(1, 1)
    with pytest.raises(ValueError, match="NaN"):
        model.train(np.array([[np.nan]]), np.array([0.0]), epochs=1)
    assert model.trained is False
    with pytest.raises(ValueError, match="learning_rate"):
        model.train(np.array([[0.0]]), np.array([0.0]), epochs=1, learning_rate=np.nan)
    assert model.trained is False


def test_roc_auc_requires_probability_or_decision_scores():
    from src.optimization.intelligent_tuner import (
        IntelligentTuner,
        OptimizationMethod,
        OptimizationObjective,
        ParameterSpace,
    )

    class PredictOnlyModel:
        def __init__(self, **params):
            pass

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    tuner = IntelligentTuner()
    with pytest.raises(ValueError, match="predict_proba"):
        tuner.optimize_model_parameters(
            PredictOnlyModel, [ParameterSpace("unused", "int", (0, 1))],
            np.array([[0.0], [1.0]]), np.array([0, 1]),
            np.array([[0.0], [1.0]]), np.array([0, 1]),
            method=OptimizationMethod.GRID_SEARCH, max_evaluations=1,
            objective=OptimizationObjective.ROC_AUC,
        )


def test_learning_rate_scheduler_rejects_full_retraining_models():
    from src.optimization.intelligent_tuner import IntelligentTuner

    class FullRetrainingModel:
        def __init__(self):
            self.fit_calls = 0

        def fit(self, X, y):
            self.fit_calls += 1
            return self

    model = FullRetrainingModel()
    with pytest.raises(ValueError, match="partial_fit"):
        IntelligentTuner().adaptive_learning_rate_schedule(
            model, np.array([[0.0]]), np.array([0.0]),
            np.array([[0.0]]), np.array([0.0]),
        )
    assert model.fit_calls == 0


def test_assistant_nltk_missing_corpus_falls_back_without_claiming_readiness(monkeypatch):
    from src.ai_assistant import intelligent_assistant as module

    monkeypatch.setattr(module, "NLTK_AVAILABLE", True)

    def missing_corpus(text):
        raise LookupError("missing punkt_tab")

    monkeypatch.setattr(module, "word_tokenize", missing_corpus)
    processor = module.NLPProcessor.__new__(module.NLPProcessor)
    processor.nlp_model = None
    processor.nltk_tokenizer_ready = True
    assert processor.tokenize("hello world") == ["hello", "world"]
    assert processor.nltk_tokenizer_ready is False


def test_assistant_single_date_query_uses_filtered_database_query(tmp_path, monkeypatch):
    from src.ai_assistant.intelligent_assistant import AssistantServices
    from src.core.database_manager import DatabaseManager

    db = DatabaseManager(str(tmp_path / "lottery.db"))
    try:
        db.save_lottery_history_batch("双色球", make_history("双色球", 3))

        def unexpected_scan(*args, **kwargs):
            raise AssertionError("filtered query must not scan recent history")

        monkeypatch.setattr(db, "get_lottery_history", unexpected_scan)
        result = AssistantServices(db).load_history(
            "双色球", limit=10, dates=["2025/01/02"]
        )
        assert [record["period"] for record in result["records"]] == ["2025002"]
        assert result["source"] == "database"
    finally:
        db.close()


def test_memory_monitor_reports_actual_stop():
    from src.utils.memory_optimizer import MemoryMonitor

    monitor = MemoryMonitor()
    monitor.start_monitoring(interval=10)
    assert monitor.stop_monitoring() is True
    assert monitor.monitoring is False
    assert monitor._monitor_thread is None


def test_compression_preserves_dtype_and_rejects_corrupt_data():
    import pandas as pd
    from src.utils.memory_optimizer import DataCompressor

    frame = pd.DataFrame({"precise": [0.12345678901234568]})
    restored = DataCompressor.decompress_dataframe(
        DataCompressor.compress_dataframe(frame)
    )
    assert restored["precise"].dtype == np.float64
    assert restored.loc[0, "precise"] == frame.loc[0, "precise"]
    with pytest.raises(ValueError, match="压缩方法"):
        DataCompressor.compress_array(np.array([1]), method="unknown")
    with pytest.raises(Exception):
        DataCompressor.decompress_array(b"not-gzip")


def test_cache_rejects_oversized_values_and_does_not_overflow_on_decompression():
    from src.utils.memory_optimizer import MemoryEfficientCache

    tiny = MemoryEfficientCache(max_memory_mb=1e-6, compression_threshold=0)
    with pytest.raises(ValueError, match="缓存容量"):
        tiny.put("too-large", np.zeros(1000))
    assert tiny.get_stats()["total_items"] == 0

    cache = MemoryEfficientCache(max_memory_mb=0.001, compression_threshold=0)
    value = np.zeros(2000)
    cache.put("compressed", value)
    assert "compressed" in cache.compressed_cache
    restored = cache.get("compressed")
    assert np.array_equal(restored, value)
    assert "compressed" in cache.compressed_cache
    assert cache.current_memory <= cache.max_memory_mb * 1024 * 1024


def test_dataframe_optimization_does_not_downcast_float64():
    import pandas as pd
    from src.utils.memory_optimizer import MemoryOptimizer

    value = 0.12345678901234568
    frame = pd.DataFrame({"precise": [value]})
    optimizer = MemoryOptimizer.__new__(MemoryOptimizer)
    optimized = optimizer.optimize_dataframe(frame)
    assert optimized["precise"].dtype == np.float64
    assert optimized.loc[0, "precise"] == value


@pytest.mark.parametrize("numbers", [
    [1, 2, 3, 4, 5, 6],
    [1, 2, 3, 4, 5, 5, 7],
    [1, 2, 3, 4, 5, 6, 17],
    [1, 2, 3, 4, 5, 6.0, 7],
    [1, 2, 3, 4, 5, True, 7],
])
def test_prediction_statistics_rejects_invalid_numbers(db, numbers):
    from src.analysis.prediction_statistics import PredictionStatistics

    statistics = PredictionStatistics(db)
    with pytest.raises(ValueError):
        statistics.calculate_hit_analysis(numbers, [1, 2, 3, 4, 5, 6, 7], "双色球")
    with pytest.raises(ValueError):
        statistics.record_prediction("双色球", "invalid", numbers, "2025001")
    with db.get_connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM prediction_records").fetchone()[0] == 0


def test_prediction_statistics_uses_verified_records_and_real_number_counts(db):
    from src.analysis.prediction_statistics import PredictionStatistics

    statistics = PredictionStatistics(db)
    predicted = [1, 2, 3, 4, 5, 6, 7]
    actual = [1, 2, 3, 4, 5, 6, 8]
    first_id = db.save_prediction_record(
        "双色球", "model-a", "first", "{}", predicted, "2025001"
    )
    second_id = db.save_prediction_record(
        "双色球", "model-b", "first", "{}", [10, 11, 12, 13, 14, 15, 16], "2025001"
    )
    statistics.record_prediction("双色球", "model-a", predicted, "2025001", first_id)
    statistics.record_prediction("双色球", "model-b", [10, 11, 12, 13, 14, 15, 16], "2025001", second_id)

    verified = statistics.verify_prediction(first_id, [str(number) for number in actual])
    assert verified["weighted_hit_score"] == 80.0
    assert verified["score_semantics"] == "weighted_number_hit_score_not_win_probability"
    assert verified["hit_analysis"]["total_hits"] == 6

    performance = statistics.get_model_performance(model_name="model-a")
    assert performance["avg_weighted_hit_score"] == 80.0
    assert performance["hit_3_plus_rate"] == 100.0
    assert statistics.get_model_performance(model_name="model-b")["has_data"] is False

    comprehensive = statistics.get_comprehensive_statistics(
        model_name="model-a", lottery_type="双色球"
    )
    assert list(comprehensive["by_model"]) == ["model-a"]
    assert list(comprehensive["by_lottery_type"]) == ["双色球"]
    assert comprehensive["filters"]["lottery_type"] == "双色球"
    hot = comprehensive["hot_numbers_performance"]
    assert hot["verified_prediction_count"] == 1
    red_stats = hot["number_statistics"]["双色球"]["red"]
    blue_stats = hot["number_statistics"]["双色球"]["blue"]
    assert red_stats[1] == {"predicted_count": 1, "hit_count": 1, "hit_rate": 100.0}
    assert blue_stats[7] == {"predicted_count": 1, "hit_count": 0, "hit_rate": 0.0}
    assert red_stats[33]["predicted_count"] == 0
    assert red_stats[33]["hit_rate"] is None

    report = statistics.generate_performance_report(model_name="model-a")
    assert "平均加权号码命中评分" in report
    assert "至少命中3个号码的预测占比" in report
    assert "预测性能优秀" not in report
    assert "成功率较高" not in report
    assert "不是中奖概率" in report


def test_prediction_statistics_export_sanitizes_names_and_writes_empty_csv(db, tmp_path, monkeypatch):
    from src.analysis.prediction_statistics import PredictionStatistics

    monkeypatch.chdir(tmp_path)
    statistics = PredictionStatistics(db)
    output = Path(statistics.export_statistics_data(
        "csv", model_name="../../outside", days=30
    ))
    assert output.is_file()
    assert output.parent == tmp_path / "statistics_export"
    assert ".." not in output.name and "/" not in output.name
    content = output.read_text(encoding="utf-8-sig")
    assert "avg_weighted_hit_score" in content

    json_output = Path(statistics.export_statistics_data(
        "json", model_name="model-a", days=30
    ))
    payload = json.loads(json_output.read_text(encoding="utf-8"))
    assert payload["overall"]["has_data"] is False
    assert payload["filters"]["model_name"] == "model-a"


def test_prediction_verification_requires_exactly_one_record(db):
    from src.analysis.prediction_statistics import PredictionStatistics

    statistics = PredictionStatistics(db)
    prediction_id = db.save_prediction_record(
        "双色球", "model-a", "first", "{}", [1, 2, 3, 4, 5, 6, 7], "2025001"
    )
    with pytest.raises(ValueError, match="不存在或不是唯一记录"):
        statistics._update_verification_record(
            prediction_id, [1, 2, 3, 4, 5, 6, 7], 7, 100.0, datetime.now()
        )


def test_prediction_export_rejects_query_error_payloads():
    from src.utils.data_export import DataExporter

    payload = {
        "prediction_history": [{"id": 1}],
        "accuracy_stats": {"error": "database failed"},
        "model_performance": {},
    }
    with pytest.raises(ValueError, match="accuracy_stats"):
        DataExporter._validate_prediction_data(payload)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
