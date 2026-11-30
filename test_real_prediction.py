#!/usr/bin/env python3
"""真实模块集成测试；默认离线运行，联网测试需显式开启。"""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from src.analysis.lottery_analysis import LotteryAnalysis
from src.core.database_manager import DatabaseManager
from src.ml.model_manager import ModelManager
from src.realtime.data_fetcher import DataFetcher, FetchResult
from test_core_functionality import make_history


@pytest.fixture
def db(tmp_path):
    manager = DatabaseManager(str(tmp_path / "lottery.db"))
    yield manager
    manager.close()


def test_remote_failure_returns_stale_cache_not_success():
    fetcher = DataFetcher(timeout=1, max_retries=1, cache_ttl_hours=1)
    try:
        records = make_history("双色球", 3)
        fetcher._update_cache(
            "双色球", records,
            fetched_at=datetime.now(timezone.utc) - timedelta(hours=2),
            source="primary",
        )

        def fail(*args, **kwargs):
            raise ConnectionError("controlled offline test")

        fetcher._fetch_from_source = fail
        result = fetcher.get_latest_data("双色球", 3)
        assert len(result) == 3
        assert result.stale is True
        assert result.source == "cache"
        assert result.is_fresh is False
        assert all(record["stale"] for record in result)
    finally:
        fetcher.close()


def test_demo_data_cannot_enter_production_cache():
    fetcher = DataFetcher(timeout=1, max_retries=1)
    try:
        with pytest.raises(ValueError, match="演示数据"):
            fetcher._update_cache("双色球", [{"is_demo": True}], source="primary")
        assert fetcher.latest_data_cache == {}
    finally:
        fetcher.close()


@pytest.mark.parametrize("lottery_type", ["双色球", "大乐透"])
def test_real_model_training_prediction_and_persistence(db, tmp_path, lottery_type):
    history = make_history(lottery_type, 80)
    db.save_lottery_history_batch(lottery_type, history)
    manager = ModelManager(models_dir=str(tmp_path / "models"))
    model = manager.create_model("RandomForest", lottery_type, n_estimators=10, random_state=42)
    assert model is not None
    assert manager.train_model(f"RandomForest_{lottery_type}", history) is True
    assert len(model.red_models) == model.red_count
    assert len(model.blue_models) == model.blue_count

    prediction = manager.predict_with_model(f"RandomForest_{lottery_type}", history)
    assert prediction["success"] is True, prediction
    assert prediction["model_prediction"] is True
    assert prediction["is_fallback"] is False
    assert prediction["method"] == "random_forest"
    assert prediction["confidence_semantics"] == "heuristic_model_score_not_win_probability"
    assert model.validate_prediction(prediction["red_balls"], prediction["blue_balls"])

    assert manager.save_model(f"RandomForest_{lottery_type}") is True
    reloaded_manager = ModelManager(models_dir=str(tmp_path / "models"))
    assert reloaded_manager.load_model(f"RandomForest_{lottery_type}") is True
    reloaded = reloaded_manager.predict_with_model(f"RandomForest_{lottery_type}", history)
    assert reloaded["success"] is True, reloaded
    assert reloaded["red_balls"] == prediction["red_balls"]
    assert reloaded["blue_balls"] == prediction["blue_balls"]

    canonical = manager.models[f"RandomForest_{lottery_type}"]._normalize_history(history)[-1]["numbers"]
    main_key, extra_key = ("red_balls", "blue_balls") if lottery_type == "双色球" else ("front_area", "back_area")
    numbers = prediction["red_balls"] + prediction["blue_balls"]
    record_id = db.save_prediction_record(
        lottery_type, "RandomForest", "first",
        json.dumps(prediction, ensure_ascii=False, default=str), numbers, "2025081",
    )
    assert isinstance(record_id, int) and record_id > 0
    saved = db.get_prediction_history(lottery_type, limit=1)
    assert saved[0]["id"] == record_id
    assert saved[0]["numbers_data"] == numbers
    assert db.get_prediction_accuracy_stats(lottery_type=lottery_type)["has_data"] is False
    assert canonical[main_key] and canonical[extra_key]


@pytest.mark.parametrize("lottery_type", ["双色球", "大乐透"])
def test_recommendation_engine_returns_valid_nonfabricated_results(tmp_path, lottery_type):
    from src.ml.recommendation_engine import RecommendationEngine

    manager = ModelManager(models_dir=str(tmp_path / "models"))
    engine = RecommendationEngine(lottery_type, manager)
    result = engine.generate_recommendations(make_history(lottery_type, 60), num_recommendations=3)
    assert result["success"] is True, result
    assert len(result["recommendations"]) == 3
    assert result["data_period"] == 60
    for recommendation in result["recommendations"]:
        main_count, extra_count = (6, 1) if lottery_type == "双色球" else (5, 2)
        main = recommendation["red_balls"]
        extra = recommendation["blue_balls"]
        assert len(main) == main_count and len(set(main)) == main_count
        assert len(extra) == extra_count and len(set(extra)) == extra_count
        assert 1 <= min(main) and max(main) <= (33 if main_count == 6 else 35)
        assert 1 <= min(extra) and max(extra) <= (16 if extra_count == 1 else 12)
    for score in result["confidence_scores"]:
        assert score is None or 0 <= score <= 1


@pytest.mark.asyncio
async def test_stream_engine_processes_real_event_and_shuts_down():
    from src.streaming.realtime_processor import RealtimeStreamEngine, StreamEvent, StreamEventType

    engine = RealtimeStreamEngine(buffer_size=10, worker_count=1)
    processed = []

    async def process(event):
        processed.append(event.event_id)

    engine.register_processor(StreamEventType.DATA_ARRIVAL, "regression", process)
    assert await engine.start() is True
    try:
        event = StreamEvent(
            event_id="regression-1",
            event_type=StreamEventType.DATA_ARRIVAL,
            timestamp=datetime.now().timestamp(),
            data={"period": "2025001"},
            source="test",
        )
        assert await engine.emit_event(event) is True
        async with asyncio.timeout(3):
            while not processed:
                await asyncio.sleep(0.01)
        assert processed == ["regression-1"]
        assert engine.get_system_stats()["system"]["total_processed"] == 1
    finally:
        assert await engine.stop() is True
    assert engine.running is False
    assert not engine.worker_tasks


@pytest.mark.asyncio
async def test_stream_event_without_processor_is_not_counted_as_success():
    from src.streaming.realtime_processor import RealtimeStreamEngine, StreamEvent, StreamEventType

    engine = RealtimeStreamEngine(worker_count=1)
    event = StreamEvent(
        event_id="unhandled-1",
        event_type=StreamEventType.DATA_ARRIVAL,
        timestamp=datetime.now().timestamp(),
        data={},
        source="test",
    )
    assert await engine._handle_event(event) is False


@pytest.mark.asyncio
async def test_stream_trend_windows_do_not_mix_lottery_types():
    from src.streaming.realtime_processor import (
        LotteryStreamAnalyzer,
        RealtimeStreamEngine,
        StreamEvent,
        StreamEventType,
    )

    analyzer = LotteryStreamAnalyzer(RealtimeStreamEngine(worker_count=1))
    for index in range(10):
        result = await analyzer._analyze_trends(StreamEvent(
            event_id=f"ssq-{index}",
            event_type=StreamEventType.DATA_ARRIVAL,
            timestamp=float(index),
            data={
                "lottery_type": "双色球",
                "numbers": {"red": [1, 2, 3, 4, 5, 6], "blue": [1]},
            },
            source="test",
        ))
    await analyzer._analyze_trends(StreamEvent(
        event_id="dlt-1",
        event_type=StreamEventType.DATA_ARRIVAL,
        timestamp=10.0,
        data={
            "lottery_type": "大乐透",
            "numbers": {"red": [10, 11, 12, 13, 14], "blue": [5, 6]},
        },
        source="test",
    ))

    assert result["lottery_type"] == "双色球"
    assert result["data_points"] == 10
    assert all(number <= 6 for number, _ in result["hot_red_numbers"])
    assert len(analyzer.trend_windows["大乐透"]) == 1


def test_scheduler_rejects_restart_while_old_threads_are_alive():
    from src.realtime.scheduler import TaskScheduler

    scheduler = TaskScheduler(max_workers=1)
    assert scheduler.start() is True
    try:
        scheduler.running = False
        assert scheduler.start() is False
        assert len(scheduler.workers) == 1
        assert scheduler.wait_for_tasks([]) is False
    finally:
        assert scheduler.stop(timeout=3) is True


@pytest.mark.parametrize("has_success", [True, False])
def test_realtime_analysis_requires_one_real_success(monkeypatch, has_success):
    import src.analysis.advanced_analysis as advanced_module
    from src.realtime.realtime_processor import RealtimeProcessor

    class FakeAnalyzer:
        def __init__(self, lottery_type):
            self.lottery_type = lottery_type

        def correlation_analysis(self, history):
            return {"ok": True} if has_success else {"error": "controlled failure"}

        def seasonality_detection(self, history):
            raise RuntimeError("controlled failure")

        def anomaly_detection(self, history):
            raise RuntimeError("controlled failure")

        def pattern_recognition(self, history):
            raise RuntimeError("controlled failure")

        def clustering_analysis(self, history):
            raise RuntimeError("controlled failure")

    class FakeDB:
        def __init__(self):
            self.saved = []

        def get_lottery_history(self, lottery_type, limit):
            return make_history(lottery_type, 20)

        def save_analysis_result(self, *args):
            self.saved.append(args)

    monkeypatch.setattr(advanced_module, "AdvancedAnalysis", FakeAnalyzer)
    processor = object.__new__(RealtimeProcessor)
    processor.db_manager = FakeDB()

    result = processor._perform_analysis("双色球")

    assert result["success"] is has_success
    assert len(result["results"]) == int(has_success)
    assert len(processor.db_manager.saved) == int(has_success)
    assert len(result["errors"]) == (4 if has_success else 5)


def test_official_api_payloads_normalize_periods_and_numbers():
    fetcher = DataFetcher(timeout=1, max_retries=1)
    try:
        ssq = fetcher._parse_api_response({
            "state": 0,
            "result": [{"code": "2026136", "date": "2026-11-26(四)",
                        "red": "09,11,22,27,30,33", "blue": "05"}],
        }, "shuangseqiu", None, "中国福彩网官方开奖接口")
        dlt = fetcher._parse_api_response({
            "success": True, "errorCode": "0",
            "value": {"list": [{"lotteryDrawNum": "26136", "lotteryDrawTime": "2026-11-28",
                                "lotteryDrawResult": "01 12 24 28 32 01 08"}]},
        }, "daletou", None, "中国体彩网官方开奖接口")
        assert ssq[0]["period"] == "2026136"
        assert ssq[0]["numbers"] == {"red_balls": [9, 11, 22, 27, 30, 33], "blue_balls": [5]}
        assert dlt[0]["period"] == "2026136"
        assert dlt[0]["numbers"] == {"front_area": [1, 12, 24, 28, 32], "back_area": [1, 8]}
        assert fetcher._normalise_record({
            "period": "2026136", "date": "2026-11-28",
            "numbers": {"front_area": [1, 2, 3, 4, 5.5], "back_area": [1, 8]},
        }, "daletou") is None
    finally:
        fetcher.close()


def test_incomplete_latest_source_falls_back_to_stale_cache():
    fetcher = DataFetcher(timeout=1, max_retries=1, cache_ttl_hours=1)
    try:
        fetcher._update_cache(
            "双色球", make_history("双色球", 10),
            fetched_at=datetime.now(timezone.utc) - timedelta(hours=2),
            source="primary",
        )
        fetcher._fetch_from_source = lambda *args, **kwargs: FetchResult(
            make_history("双色球", 3), source="partial", stale=False)
        result = fetcher.get_latest_data("双色球", 10)
        assert len(result) == 10
        assert result.stale is True
        assert result.source == "cache"
    finally:
        fetcher.close()


def test_500wan_pagination_failure_does_not_return_partial_fresh_data():
    fetcher = DataFetcher(timeout=1, max_retries=1)
    try:
        config = fetcher.data_sources["shuangseqiu"]["secondary"]
        fetcher._get_current_number_500wan = lambda *args: "2025001"
        fetcher._spider_500wan_data = lambda *args: None
        with pytest.raises(RuntimeError, match="不完整"):
            fetcher._fetch_from_500wan_correct("shuangseqiu", config, 10)
    finally:
        fetcher.close()


def test_explicit_stale_cache_is_not_reported_fresh():
    fetcher = DataFetcher(timeout=1, max_retries=1, cache_ttl_hours=24)
    try:
        fetcher._update_cache("双色球", make_history("双色球", 3), stale=True)
        result = fetcher._get_cached_data("双色球", 3)
        assert result.stale is True
        assert all(item["stale"] for item in result)
        assert fetcher.get_cache_status()["双色球"]["stale"] is True
        assert fetcher.is_cache_valid("双色球") is False
    finally:
        fetcher.close()


@pytest.mark.skipif(
    os.environ.get("RUN_NETWORK_TESTS") != "1",
    reason="联网测试默认跳过；设置 RUN_NETWORK_TESTS=1 可验证真实远程开奖数据",
)
@pytest.mark.parametrize("lottery_type", ["双色球", "大乐透"])
def test_live_remote_history(lottery_type):
    fetcher = DataFetcher(timeout=15, max_retries=2)
    try:
        result = fetcher.get_latest_data(lottery_type, 10)
        assert len(result) >= 1
        assert result.is_fresh is True
        assert result.stale is False
        db = DatabaseManager(":memory:")
        try:
            db.save_lottery_history_batch(lottery_type, result)
            assert len(db.get_lottery_history(lottery_type, 10)) == len(result)
            analysis = LotteryAnalysis(db).analyze_lottery_data(lottery_type, result)
            assert "error" not in analysis
        finally:
            db.close()
    finally:
        fetcher.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
