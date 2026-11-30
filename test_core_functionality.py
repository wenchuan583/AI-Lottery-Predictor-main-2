#!/usr/bin/env python3
"""核心功能回归测试；所有数据均写入临时数据库。"""

import json
from datetime import date, datetime, timedelta

import pytest

from src.analysis.lottery_analysis import LotteryAnalysis
from src.analysis.prediction_statistics import PredictionStatistics
from src.core.database_manager import DataMigration, DatabaseManager


def make_history(lottery_type="双色球", count=80):
    start = date(2025, 1, 1)
    records = []
    for index in range(count):
        shift = index % 11
        if lottery_type == "双色球":
            red = sorted({((index * 7 + offset * 5 + shift) % 33) + 1 for offset in range(6)})
            if len(red) != 6:
                red = sorted({1, 2, 3, 4, 5, ((index + shift) % 28) + 6})
            numbers = {"red_balls": red, "blue_balls": [(index * 3 + shift) % 16 + 1]}
        else:
            front = sorted({((index * 7 + offset * 6 + shift) % 35) + 1 for offset in range(5)})
            if len(front) != 5:
                front = [1, 2, 3, 4, (index % 31) + 5]
            back = sorted({(index + offset * 3 + shift) % 12 + 1 for offset in range(2)})
            if len(back) != 2:
                back = [1, (index % 11) + 2]
            numbers = {"front_area": front, "back_area": back}
        records.append({
            "period": f"2025{index + 1:03d}",
            "date": (start + timedelta(days=index)).isoformat(),
            "numbers": numbers,
        })
    return records


@pytest.fixture
def db(tmp_path):
    manager = DatabaseManager(str(tmp_path / "lottery.db"))
    yield manager
    manager.close()


def test_memory_database_persists_across_connections():
    manager = DatabaseManager(":memory:")
    try:
        record = make_history("双色球", 1)[0]
        manager.save_lottery_history("双色球", record["period"], record["date"], record["numbers"])
        assert len(manager.get_lottery_history("双色球", 10)) == 1
        with manager.get_connection() as connection:
            assert connection.execute("SELECT COUNT(*) FROM lottery_history").fetchone()[0] == 1
    finally:
        manager.close()
    with pytest.raises(RuntimeError):
        manager.get_connection()


@pytest.mark.parametrize("lottery_type", ["双色球", "大乐透"])
def test_database_normalizes_and_deduplicates_history(db, lottery_type):
    records = make_history(lottery_type, 4)
    for record in records:
        db.save_lottery_history(lottery_type, record["period"], record["date"], record["numbers"])

    replacement = make_history(lottery_type, 1)[0]
    db.save_lottery_history(lottery_type, replacement["period"], replacement["date"], replacement["numbers"])
    history = db.get_lottery_history(lottery_type, limit=100)

    assert len(history) == 4
    assert history[0]["period"] == records[-1]["period"]
    assert history[0]["date"] == records[-1]["date"]
    assert isinstance(history[0]["numbers"], dict)
    assert all(isinstance(number, int) for value in history[0]["numbers"].values() for number in value)


@pytest.mark.parametrize("numbers", [
    {"red_balls": [1, 2, 3, 4, 5, 5], "blue_balls": [1]},
    {"red_balls": [1, 2, 3, 4, 5, 34], "blue_balls": [1]},
    {"red_balls": [1, 2, 3, 4, 5, 6], "blue_balls": [17]},
    {"red_balls": [1, 2, 3, 4, 5, 6.0], "blue_balls": [1]},
    {"red_balls": [1, 2, 3, 4, 5, ""], "blue_balls": [1]},
    {"red_balls": [1, 2, 3, 4, 5], "blue_balls": [1]},
])
def test_database_rejects_invalid_numbers(db, numbers):
    with pytest.raises(ValueError):
        db.save_lottery_history("双色球", "2025001", "2025-01-01", numbers)
    assert db.get_lottery_history("双色球") == []


def test_json_migration_preserves_original_cache_expiry(db, tmp_path):
    json_path = tmp_path / "history_cache.json"
    created_at = datetime.now() - timedelta(hours=2)
    json_path.write_text(json.dumps({
        "双色球_最近20期": {
            "lottery_type": "双色球",
            "period": "最近20期",
            "data": "cached-history",
            "timestamp": created_at.isoformat(),
        }
    }), encoding="utf-8")

    DataMigration(db, str(json_path)).migrate_from_json()
    with db.get_connection() as connection:
        expires_at = datetime.fromisoformat(connection.execute(
            "SELECT expires_at FROM cache_data WHERE cache_key = '双色球_最近20期'"
        ).fetchone()[0])

    expected_expiry = created_at + timedelta(hours=24)
    assert abs((expires_at - expected_expiry).total_seconds()) < 2
    assert db.get_cache_data("双色球_最近20期") == "cached-history"


def test_empty_json_migration_does_not_create_backup(db, tmp_path):
    json_path = tmp_path / "history_cache.json"
    json_path.write_text("{}", encoding="utf-8")

    DataMigration(db, str(json_path)).migrate_from_json()

    assert list(tmp_path.glob("history_cache.json.backup.*")) == []


def test_analysis_result_is_upserted_and_cache_expires(db):
    db.save_analysis_result("双色球", "comprehensive", "最近100期", {"version": 1}, 50)
    db.save_analysis_result("双色球", "comprehensive", "最近100期", {"version": 2}, 75)

    cached = db.get_analysis_result("双色球", "comprehensive", "最近100期")
    assert cached["data"] == {"version": 2}
    assert cached["confidence_score"] == 75
    with db.get_connection() as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM analysis_results WHERE lottery_type = '双色球'"
        ).fetchone()[0] == 1
        connection.execute(
            "UPDATE analysis_results SET expires_at = '2000-01-01T00:00:00'"
        )
    assert db.get_analysis_result("双色球", "comprehensive", "最近100期") is None


def test_statistics_include_only_verified_predictions_and_filter_models(db):
    analyzer = LotteryAnalysis(db)
    records = make_history("双色球", 3)
    numbers = records[0]["numbers"]["red_balls"] + records[0]["numbers"]["blue_balls"]
    first_id = db.save_prediction_record(
        "双色球", "随机森林", "first", json.dumps({"numbers": numbers}), numbers, "2025004"
    )
    second_id = db.save_prediction_record(
        "双色球", "其他模型", "first", json.dumps({"numbers": numbers}), numbers, "2025004"
    )
    statistics = PredictionStatistics(db)
    statistics.record_prediction("双色球", "随机森林", numbers, "2025004", first_id)
    statistics.record_prediction("双色球", "其他模型", numbers, "2025004", second_id)

    empty = statistics.get_model_performance(model_name="随机森林")
    assert empty["has_data"] is False
    assert empty["avg_accuracy"] is None

    statistics.verify_prediction(first_id, numbers)
    verified = statistics.get_model_performance(model_name="随机森林")
    assert verified["has_data"] is True
    assert verified["total_predictions"] == 1
    assert verified["avg_accuracy"] == 100.0
    assert statistics.get_model_performance(model_name="其他模型")["has_data"] is False

    stats = db.get_prediction_accuracy_stats(lottery_type="双色球", model_name="随机森林")
    assert stats["total_predictions"] == 1
    assert stats["avg_accuracy_score"] == 100.0
    assert db.get_prediction_accuracy_stats(model_name="其他模型")["has_data"] is False


@pytest.mark.parametrize("lottery_type", ["双色球", "大乐透"])
def test_analysis_uses_real_history_and_reports_latest_missing_as_zero(db, lottery_type):
    records = make_history(lottery_type, 80)
    db.save_lottery_history_batch(lottery_type, records)
    analyzer = LotteryAnalysis(db)

    result = analyzer.analyze_lottery_data(lottery_type, records)
    assert "error" not in result
    assert result["data_count"] == 80
    assert result["confidence_score"] == 100.0
    for name in ("frequency_analysis", "trend_analysis", "pattern_analysis", "hot_cold_analysis"):
        assert "error" not in result[name], result[name]

    normalized = analyzer._to_legacy_history(records, lottery_type)
    missing = analyzer._analyze_missing(normalized, lottery_type)
    main_key, extra_key = ("red", "blue") if lottery_type == "双色球" else ("front", "back")
    canonical_main = [int(value) for value in normalized[0]["numbers"][main_key].split(",")]
    canonical_extra = [int(value) for value in normalized[0]["numbers"][extra_key].split(",")]
    assert all(missing[f"{main_key}_missing"][number] == 0 for number in canonical_main)
    assert all(missing[f"{extra_key}_missing"][number] == 0 for number in canonical_extra)


def test_comprehensive_analysis_has_real_scores_and_consistent_cache_shape(db):
    db.save_lottery_history_batch("双色球", make_history("双色球", 60))
    analyzer = LotteryAnalysis(db)
    result = analyzer.comprehensive_analysis("双色球", "最近50期", force_refresh=True, use_parallel=False)

    assert "error" not in result
    assert result["data_count"] == 50
    assert 0 <= result["confidence_score"] <= 100
    assert {"regularity_score", "randomness_score", "hotness_score", "stability_score", "overall_score"} <= result["scores"].keys()
    assert all(0 <= score <= 100 for score in result["scores"].values())

    cached = analyzer.comprehensive_analysis("双色球", "最近50期", force_refresh=False)
    assert cached["data_count"] == 50
    assert cached["scores"] == result["scores"]
    assert "data" not in cached


def test_empty_history_is_an_explicit_failure(db):
    analyzer = LotteryAnalysis(db)
    direct = analyzer.analyze_lottery_data("双色球", [])
    comprehensive = analyzer.comprehensive_analysis("双色球", force_refresh=True)
    assert direct["error"] == "无有效历史数据"
    assert direct["confidence_score"] == 0.0
    assert comprehensive["error"] == "无历史数据"
    assert comprehensive["data_count"] == 0
    assert comprehensive["confidence_score"] == 0.0


def test_ai_assistant_uses_explicit_local_rule_mode(db, monkeypatch):
    from src.ai_assistant.intelligent_assistant import IntelligentAssistant

    for key in ("OPENAI_API_KEY", "YUNWU_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MODEL", "YUNWU_MODEL"):
        monkeypatch.delenv(key, raising=False)
    assistant = IntelligentAssistant(database_adapter=db, llm_timeout=1)
    response = assistant.process_message("你好")
    assert response.content
    assert response.metadata["llm_mode"] == "local_rules"
    assert response.metadata["confidence_semantics"] == "intent_recognition_only"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
