"""实时流处理、WebSocket 广播与内存启发式预测。"""

import asyncio
import inspect
import json
import logging
import random
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import websockets

logger = logging.getLogger(__name__)


class StreamEventType(Enum):
    DATA_ARRIVAL = "data_arrival"
    PREDICTION_REQUEST = "prediction_request"
    MODEL_UPDATE = "model_update"
    ALERT = "alert"
    SYSTEM_STATUS = "system_status"
    USER_ACTION = "user_action"


class StreamProcessingMode(Enum):
    BATCH = "batch"
    STREAMING = "streaming"
    MICRO_BATCH = "micro_batch"


@dataclass
class StreamEvent:
    event_id: str
    event_type: StreamEventType
    timestamp: float
    data: Dict[str, Any]
    source: str
    priority: int = 1
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["event_type"] = self.event_type.value
        return result


class StreamBuffer:
    """线程安全的流缓冲区。"""

    def __init__(self, max_size: int = 10000, ttl_seconds: int = 300):
        if max_size < 1 or ttl_seconds <= 0:
            raise ValueError("max_size 和 ttl_seconds 必须大于 0")
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.buffer = deque(maxlen=max_size)
        self.index: Dict[str, StreamEvent] = {}
        self.lock = threading.RLock()

    def add(self, event: StreamEvent):
        with self.lock:
            if len(self.buffer) == self.max_size:
                evicted = self.buffer.popleft()
                self.index.pop(evicted.event_id, None)
            self.buffer.append(event)
            self.index[event.event_id] = event
            # 事件可能乱序，不能只从 deque 左侧清理。
            cutoff = time.time() - self.ttl_seconds
            kept = deque(maxlen=self.max_size)
            for value in self.buffer:
                if value.timestamp >= cutoff:
                    kept.append(value)
                else:
                    self.index.pop(value.event_id, None)
            self.buffer = kept

    def get_events(self, event_type: Optional[StreamEventType] = None,
                   since: Optional[float] = None,
                   limit: Optional[int] = None) -> List[StreamEvent]:
        with self.lock:
            events = []
            for event in reversed(self.buffer):
                if event_type and event.event_type != event_type:
                    continue
                if since is not None and event.timestamp < since:
                    continue
                events.append(event)
                if limit is not None and len(events) >= limit:
                    break
            return events

    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            event_types = defaultdict(int)
            for event in self.buffer:
                event_types[event.event_type.value] += 1
            return {
                "total_events": len(self.buffer),
                "buffer_utilization": len(self.buffer) / self.max_size,
                "event_types": dict(event_types),
                "oldest_event_age": time.time() - self.buffer[0].timestamp if self.buffer else 0,
                "newest_event_age": time.time() - self.buffer[-1].timestamp if self.buffer else 0,
            }


class StreamProcessor:
    """单个事件处理器。"""

    def __init__(self, processor_id: str, process_func: Callable[[StreamEvent], Any]):
        self.processor_id = processor_id
        self.process_func = process_func
        self.processed_count = 0
        self.error_count = 0
        self.last_processed_time = None
        self.processing_times = deque(maxlen=1000)

    async def process(self, event: StreamEvent) -> Any:
        start_time = time.time()
        try:
            if inspect.iscoroutinefunction(self.process_func):
                result = await self.process_func(event)
            else:
                result = self.process_func(event)
                if asyncio.iscoroutine(result):
                    result = await result
            self.processing_times.append(time.time() - start_time)
            self.processed_count += 1
            self.last_processed_time = time.time()
            return result
        except Exception:
            self.error_count += 1
            logger.error("流处理器 %s 处理失败", self.processor_id, exc_info=True)
            raise

    def get_stats(self) -> Dict[str, Any]:
        times = list(self.processing_times)
        return {
            "processor_id": self.processor_id,
            "processed_count": self.processed_count,
            "error_count": self.error_count,
            "error_rate": self.error_count / max(self.processed_count + self.error_count, 1),
            "avg_processing_time": sum(times) / len(times) if times else 0,
            "max_processing_time": max(times) if times else 0,
            "min_processing_time": min(times) if times else 0,
            "last_processed_time": self.last_processed_time,
        }


class RealtimeStreamEngine:
    """并发广播、可追踪任务并可完整停止的实时流引擎。"""

    def __init__(self, buffer_size: int = 10000, worker_count: int = 4,
                 broadcast_timeout: float = 2.0):
        if worker_count < 1 or broadcast_timeout <= 0:
            raise ValueError("worker_count 和 broadcast_timeout 必须大于 0")
        self.buffer = StreamBuffer(buffer_size)
        self.processors: Dict[StreamEventType, Dict[str, StreamProcessor]] = {}
        self.subscribers: Dict[StreamEventType, List[Callable]] = defaultdict(list)
        self.running = False
        self.worker_count = worker_count
        self.broadcast_timeout = broadcast_timeout
        self.event_queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self.websocket_clients: set = set()
        self.websocket_server = None
        self.worker_tasks: List[asyncio.Task] = []
        self.metrics_task: Optional[asyncio.Task] = None
        self._tasks: set = set()
        self._lifecycle_lock = asyncio.Lock()
        self.metrics = {
            "events_processed": 0,
            "events_failed": 0,
            "events_dropped": 0,
            "callback_failures": 0,
            "start_time": None,
            "processing_rate": 0.0,
        }

    def register_processor(self, event_type: StreamEventType, processor_id: str,
                           process_func: Callable[[StreamEvent], Any]):
        self.processors.setdefault(event_type, {})[processor_id] = StreamProcessor(
            processor_id, process_func
        )

    def subscribe(self, event_type: StreamEventType, callback: Callable[[StreamEvent], Any]):
        self.subscribers[event_type].append(callback)

    def _track_task(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task):
        self._tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error("流任务异常: %s", error,
                         exc_info=(type(error), error, error.__traceback__))

    async def emit_event(self, event: StreamEvent) -> bool:
        """入队并通知订阅者；队列满时明确返回 False，不广播丢弃的事件。"""
        try:
            self.event_queue.put_nowait(event)
        except asyncio.QueueFull:
            self.metrics["events_dropped"] += 1
            logger.error("事件队列已满，丢弃事件: %s", event.event_id)
            return False
        self.buffer.add(event)

        callbacks = tuple(self.subscribers.get(event.event_type, ()))
        if callbacks:
            tasks = [self._track_task(self._invoke_callback(callback, event))
                     for callback in callbacks]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    self.metrics["callback_failures"] += 1
                    logger.error("事件回调执行失败: %s", result)

        await self._broadcast_to_websockets(event)
        return True

    @staticmethod
    async def _invoke_callback(callback: Callable, event: StreamEvent):
        result = callback(event)
        if asyncio.iscoroutine(result):
            await result

    async def _broadcast_to_websockets(self, event: StreamEvent) -> int:
        """对连接副本并发限时发送，慢客户端不会阻塞其他客户端。"""
        clients = tuple(self.websocket_clients)
        if not clients:
            return 0
        message = json.dumps(event.to_dict(), ensure_ascii=False)
        tasks = [self._track_task(self._send_to_client(client, message))
                 for client in clients]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for client, result in zip(clients, results):
            if result is not True:
                self.websocket_clients.discard(client)
        return sum(result is True for result in results)

    async def _send_to_client(self, client, message: str) -> bool:
        try:
            await asyncio.wait_for(client.send(message), timeout=self.broadcast_timeout)
            return True
        except (websockets.ConnectionClosed, TimeoutError) as exc:
            logger.warning("WebSocket客户端断开或发送超时: %s", exc)
        except Exception as exc:
            logger.error("WebSocket广播失败: %s", exc)
        try:
            await asyncio.wait_for(client.close(), timeout=self.broadcast_timeout)
        except Exception:
            pass
        return False

    async def _process_events(self):
        while self.running:
            try:
                event = await asyncio.wait_for(self.event_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            try:
                handled = await self._handle_event(event)
                if handled:
                    self.metrics["events_processed"] += 1
                else:
                    self.metrics["events_failed"] += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.metrics["events_failed"] += 1
                logger.error("事件处理异常: %s", exc, exc_info=True)
            finally:
                self.event_queue.task_done()

    async def _handle_event(self, event: StreamEvent) -> bool:
        processors = tuple(self.processors.get(event.event_type, {}).values())
        if not processors:
            logger.debug("没有找到事件类型 %s 的处理器", event.event_type.value)
            return False
        tasks = [self._track_task(processor.process(event)) for processor in processors]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        failed = False
        for processor, result in zip(processors, results):
            if isinstance(result, BaseException):
                failed = True
                logger.error("事件 %s 的处理器 %s 失败: %s",
                             event.event_id, processor.processor_id, result)
        return not failed

    async def start_websocket_server(self, host: str = "localhost", port: int = 8765):
        if self.websocket_server is not None:
            raise RuntimeError("WebSocket服务器已经启动")

        async def handle_client(websocket, path=None):
            # websockets >= 14 的新版 handler 只接收一个参数。
            self.websocket_clients.add(websocket)
            address = getattr(websocket, "remote_address", None)
            logger.info("WebSocket客户端连接: %s", address)
            try:
                await websocket.wait_closed()
            finally:
                self.websocket_clients.discard(websocket)
                logger.info("WebSocket客户端断开: %s", address)

        self.websocket_server = await websockets.serve(handle_client, host, port)
        logger.info("WebSocket服务器启动: ws://%s:%s", host, port)
        return self.websocket_server

    async def start(self) -> bool:
        async with self._lifecycle_lock:
            if self.running:
                return False
            self.running = True
            self.metrics["start_time"] = time.time()
            self.worker_tasks = [
                self._track_task(self._process_events()) for _ in range(self.worker_count)
            ]
            self.metrics_task = self._track_task(self._update_metrics())
        logger.info("实时流处理引擎启动，工作协程数: %s", self.worker_count)
        return True

    async def stop(self) -> bool:
        """取消并 await 所有任务，关闭服务器/客户端，清空队列与单例引用。"""
        global _stream_engine
        async with _get_singleton_lock():
            if _stream_engine is self:
                _stream_engine = None
        async with self._lifecycle_lock:
            self.running = False
            tasks = list(self._tasks)
            current = asyncio.current_task()
            tasks = [task for task in tasks if task is not current and not task.done()]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            server = self.websocket_server
            self.websocket_server = None
            if server is not None:
                server.close()

            clients = tuple(self.websocket_clients)
            if clients:
                await asyncio.gather(
                    *(self._close_client(client) for client in clients),
                    return_exceptions=True,
                )
            self.websocket_clients.clear()
            if server is not None:
                await server.wait_closed()
            while True:
                try:
                    self.event_queue.get_nowait()
                    self.event_queue.task_done()
                except asyncio.QueueEmpty:
                    break
            self.worker_tasks = []
            self.metrics_task = None
            self._tasks.clear()
            self.metrics["start_time"] = None
            self.metrics["processing_rate"] = 0.0
        logger.info("实时流处理引擎已停止")
        return True

    @staticmethod
    async def _close_client(client):
        try:
            await asyncio.wait_for(client.close(), timeout=2.0)
        except Exception:
            pass

    async def _update_metrics(self):
        last_processed = 0
        last_time = time.time()
        while self.running:
            await asyncio.sleep(5)
            current_time = time.time()
            delta = self.metrics["events_processed"] - last_processed
            elapsed = current_time - last_time
            if elapsed > 0:
                self.metrics["processing_rate"] = delta / elapsed
            last_processed = self.metrics["events_processed"]
            last_time = current_time

    def get_system_stats(self) -> Dict[str, Any]:
        processor_stats = {}
        for event_type, processors in self.processors.items():
            processor_stats[event_type.value] = {
                processor_id: processor.get_stats()
                for processor_id, processor in processors.items()
            }
        uptime = time.time() - self.metrics["start_time"] if self.metrics["start_time"] else 0
        return {
            "system": {
                "running": self.running,
                "uptime_seconds": uptime,
                "worker_count": self.worker_count,
                "websocket_clients": len(self.websocket_clients),
                "queue_size": self.event_queue.qsize(),
                "processing_rate": self.metrics["processing_rate"],
                "total_processed": self.metrics["events_processed"],
                "total_failed": self.metrics["events_failed"],
                "total_dropped": self.metrics["events_dropped"],
                "active_tasks": len(self._tasks),
            },
            "buffer": self.buffer.get_stats(),
            "processors": processor_stats,
        }


class LotteryStreamAnalyzer:
    """仅使用内存事件数据的启发式分析器。"""

    def __init__(self, stream_engine: RealtimeStreamEngine):
        self.stream_engine = stream_engine
        self.analysis_cache = {}
        self.trend_windows: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        self.stream_engine.register_processor(
            StreamEventType.DATA_ARRIVAL, "trend_analyzer", self._analyze_trends
        )
        self.stream_engine.register_processor(
            StreamEventType.DATA_ARRIVAL, "pattern_detector", self._detect_patterns
        )
        self.stream_engine.register_processor(
            StreamEventType.PREDICTION_REQUEST, "realtime_predictor", self._make_prediction
        )

    @staticmethod
    def _normalise_numbers(data: Dict[str, Any]) -> Dict[str, List[int]]:
        numbers = data.get("numbers", {})
        if not isinstance(numbers, dict):
            return {"red": [], "blue": []}
        red = numbers.get("red", numbers.get("red_balls", numbers.get("front_area", [])))
        blue = numbers.get("blue", numbers.get("blue_balls", numbers.get("back_area", [])))
        return {"red": list(red), "blue": list(blue)}

    async def _analyze_trends(self, event: StreamEvent) -> Dict[str, Any]:
        lottery_type = event.data.get("lottery_type", "双色球")
        if lottery_type not in {"双色球", "大乐透"}:
            raise ValueError(f"不支持的彩票类型: {lottery_type}")
        numbers = self._normalise_numbers(event.data)
        if not numbers["red"] or not numbers["blue"]:
            return {}
        window = self.trend_windows[lottery_type]
        window.append({
            "timestamp": event.timestamp,
            "numbers": numbers,
            "sum": sum(numbers["red"]) + sum(numbers["blue"]),
            "lottery_type": lottery_type,
            "is_demo": bool(event.data.get("is_demo")),
        })
        if len(window) < 10:
            return {}
        analysis = self._calculate_trends(lottery_type)
        await self.stream_engine.emit_event(StreamEvent(
            event_id=f"trend_{uuid.uuid4().hex}",
            event_type=StreamEventType.SYSTEM_STATUS,
            timestamp=time.time(),
            data={"type": "trend_analysis", "lottery_type": lottery_type,
                  "analysis": analysis,
                  "is_demo": bool(event.data.get("is_demo"))},
            source="trend_analyzer",
        ))
        return analysis

    def _calculate_trends(self, lottery_type: str) -> Dict[str, Any]:
        recent = list(self.trend_windows[lottery_type])[-10:]
        if not recent:
            return {}
        sums = [item["sum"] for item in recent]
        red_freq = defaultdict(int)
        blue_freq = defaultdict(int)
        for item in recent:
            for number in item["numbers"]["red"]:
                red_freq[number] += 1
            for number in item["numbers"]["blue"]:
                blue_freq[number] += 1
        return {
            "lottery_type": lottery_type,
            "sum_trend": "rising" if sums[-1] > sums[0] else "falling",
            "sum_volatility": max(sums) - min(sums),
            "average_sum": sum(sums) / len(sums),
            "hot_red_numbers": sorted(red_freq.items(), key=lambda x: x[1], reverse=True)[:5],
            "hot_blue_numbers": sorted(blue_freq.items(), key=lambda x: x[1], reverse=True)[:2],
            "data_points": len(recent),
            "analysis_time": time.time(),
        }

    async def _detect_patterns(self, event: StreamEvent) -> Dict[str, Any]:
        patterns = {
            "consecutive_numbers": self._check_consecutive_pattern(event.data),
            "odd_even_ratio": self._check_odd_even_pattern(event.data),
            "zone_distribution": self._check_zone_pattern(event.data),
        }
        if any(patterns.values()):
            await self.stream_engine.emit_event(StreamEvent(
                event_id=f"alert_{uuid.uuid4().hex}",
                event_type=StreamEventType.ALERT,
                timestamp=time.time(),
                data={"type": "pattern_alert", "patterns": patterns,
                      "original_data": event.data,
                      "is_demo": bool(event.data.get("is_demo"))},
                source="pattern_detector", priority=2,
            ))
        return patterns

    def _check_consecutive_pattern(self, data: Dict[str, Any]) -> bool:
        red = sorted(self._normalise_numbers(data)["red"])
        return sum(b - a == 1 for a, b in zip(red, red[1:])) >= 3

    def _check_odd_even_pattern(self, data: Dict[str, Any]) -> bool:
        red = self._normalise_numbers(data)["red"]
        if not red:
            return False
        odd = sum(number % 2 for number in red)
        return odd == 0 or odd == len(red)

    def _check_zone_pattern(self, data: Dict[str, Any]) -> bool:
        red = self._normalise_numbers(data)["red"]
        if not red:
            return False
        # 同时兼容双色球1-33和大乐透1-35的三个区间。
        maximum = max(red)
        width = (maximum + 2) // 3
        zones = [
            sum(1 <= number <= width for number in red),
            sum(width + 1 <= number <= 2 * width for number in red),
            sum(2 * width + 1 <= number <= maximum for number in red),
        ]
        return any(count == 0 for count in zones)

    async def _make_prediction(self, event: StreamEvent) -> Dict[str, Any]:
        lottery_type = event.data.get("lottery_type", "双色球")
        if lottery_type not in {"双色球", "大乐透"}:
            raise ValueError(f"不支持的彩票类型: {lottery_type}")
        recent = list(self.trend_windows[lottery_type])[-20:]
        if not recent:
            raise ValueError("insufficient_data")
        prediction = self._generate_realtime_prediction(recent)
        await self.stream_engine.emit_event(StreamEvent(
            event_id=f"prediction_{uuid.uuid4().hex}",
            event_type=StreamEventType.SYSTEM_STATUS,
            timestamp=time.time(),
            data={"type": "prediction_result", "lottery_type": lottery_type,
                  "prediction": prediction,
                  "confidence": None, "method": "heuristic",
                  "is_demo": any(item.get("is_demo") for item in recent)},
            source="realtime_predictor",
        ))
        return prediction

    def _generate_realtime_prediction(self, recent_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        red_freq = defaultdict(int)
        blue_freq = defaultdict(int)
        for item in recent_data:
            for number in item["numbers"]["red"]:
                red_freq[number] += 1
            for number in item["numbers"]["blue"]:
                blue_freq[number] += 1
        is_dlt = recent_data[-1].get("lottery_type") == "大乐透"
        red_count, red_max, blue_count, blue_max = (5, 35, 2, 12) if is_dlt else (6, 33, 1, 16)
        red_candidates = sorted(red_freq, key=lambda number: (red_freq[number], number))
        blue_candidates = sorted(blue_freq, key=lambda number: (blue_freq[number], number))
        start, end = len(red_candidates) // 3, 2 * len(red_candidates) // 3
        selected_red = red_candidates[start:end][:red_count]
        start, end = len(blue_candidates) // 3, 2 * len(blue_candidates) // 3
        selected_blue = blue_candidates[start:end][:blue_count]
        remaining_red = sorted(set(range(1, red_max + 1)) - set(selected_red))
        remaining_blue = sorted(set(range(1, blue_max + 1)) - set(selected_blue))
        selected_red += random.sample(remaining_red, red_count - len(selected_red))
        selected_blue += random.sample(remaining_blue, blue_count - len(selected_blue))
        return {
            "red_numbers": sorted(selected_red),
            "blue_numbers": sorted(selected_blue),
            "confidence": None,
            "data_points_used": len(recent_data),
            "prediction_time": time.time(),
            "method": "heuristic",
            "is_demo": any(item.get("is_demo") for item in recent_data),
        }


_stream_engine: Optional[RealtimeStreamEngine] = None
_singleton_lock: Optional[asyncio.Lock] = None
_singleton_loop = None


def _get_singleton_lock() -> asyncio.Lock:
    """为当前事件循环创建锁，避免跨 asyncio.run 复用已绑定锁。"""
    global _singleton_lock, _singleton_loop
    loop = asyncio.get_running_loop()
    if _singleton_lock is None or _singleton_loop is not loop:
        _singleton_lock = asyncio.Lock()
        _singleton_loop = loop
    return _singleton_lock


async def get_stream_engine() -> RealtimeStreamEngine:
    global _stream_engine
    async with _get_singleton_lock():
        if _stream_engine is None:
            _stream_engine = RealtimeStreamEngine()
            await _stream_engine.start()
        elif not _stream_engine.running:
            await _stream_engine.start()
        return _stream_engine


async def shutdown_stream_engine() -> bool:
    """停止并重置全局流引擎单例。"""
    global _stream_engine
    async with _get_singleton_lock():
        engine = _stream_engine
        _stream_engine = None
    return await engine.stop() if engine else True


async def main():
    """演示入口：模拟数据仅进入内存，不连接数据库。"""
    engine = RealtimeStreamEngine()
    LotteryStreamAnalyzer(engine)
    await engine.start()
    await engine.start_websocket_server()

    async def simulate_data_stream():
        for i in range(10):
            await engine.emit_event(StreamEvent(
                event_id=f"data_{i}", event_type=StreamEventType.DATA_ARRIVAL,
                timestamp=time.time(), source="data_simulator",
                data={"period": f"2024{i + 1:03d}", "is_demo": True,
                      "numbers": {"red": sorted(random.sample(range(1, 34), 6)),
                                  "blue": [random.randint(1, 16)]}},
            ))
            await asyncio.sleep(0.1)
        await engine.emit_event(StreamEvent(
            event_id="prediction_request_1",
            event_type=StreamEventType.PREDICTION_REQUEST,
            timestamp=time.time(), data={"request_type": "next_period"},
            source="data_simulator",
        ))

    demo_task = asyncio.create_task(simulate_data_stream())
    try:
        await demo_task
        await asyncio.sleep(0.5)
        print(json.dumps(engine.get_system_stats(), indent=2, ensure_ascii=False))
    finally:
        demo_task.cancel()
        await asyncio.gather(demo_task, return_exceptions=True)
        await engine.stop()


if __name__ == "__main__":
    asyncio.run(main())
