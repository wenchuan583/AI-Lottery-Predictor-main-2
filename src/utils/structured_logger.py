"""
结构化日志系统
提供高性能、可配置的结构化日志记录功能
"""

import logging
import json
import time
import os
import sys
import threading
from typing import Dict, Any, Optional, List, Union, Callable
from datetime import datetime, timezone
from pathlib import Path
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from dataclasses import dataclass, asdict
from enum import Enum
import queue
import atexit
from contextlib import contextmanager
import traceback
import psutil


class LogLevel(Enum):
    """日志级别"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class LogFormat(Enum):
    """日志格式"""
    JSON = "json"
    TEXT = "text"
    STRUCTURED = "structured"


@dataclass
class LogEntry:
    """日志条目"""
    timestamp: float
    level: str
    logger_name: str
    message: str
    module: Optional[str] = None
    function: Optional[str] = None
    line_number: Optional[int] = None
    thread_id: Optional[int] = None
    process_id: Optional[int] = None
    extra_fields: Optional[Dict[str, Any]] = None
    exception_info: Optional[Dict[str, Any]] = None
    performance_info: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = asdict(self)
        result['timestamp_iso'] = datetime.fromtimestamp(
            self.timestamp, tz=timezone.utc
        ).isoformat()
        return result

    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(',', ':'))


class PerformanceTracker:
    """性能跟踪器"""

    def __init__(self):
        self.active_operations = {}
        self.lock = threading.Lock()

    def start_operation(self, operation_id: str, operation_name: str,
                       context: Optional[Dict[str, Any]] = None):
        """开始操作跟踪"""
        with self.lock:
            self.active_operations[operation_id] = {
                'name': operation_name,
                'start_time': time.time(),
                'context': context or {}
            }

    def end_operation(self, operation_id: str,
                     result: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """结束操作跟踪"""
        with self.lock:
            operation = self.active_operations.pop(operation_id, None)
            if operation:
                duration = time.time() - operation['start_time']
                return {
                    'operation_name': operation['name'],
                    'duration_seconds': duration,
                    'start_time': operation['start_time'],
                    'context': operation['context'],
                    'result': result or {}
                }
        return None


class LogFilter:
    """日志过滤器"""

    def __init__(self):
        self.filters = []

    def add_filter(self, filter_func: Callable[[LogEntry], bool]):
        """添加过滤函数"""
        self.filters.append(filter_func)

    def should_log(self, log_entry: LogEntry) -> bool:
        """检查是否应该记录日志"""
        for filter_func in self.filters:
            try:
                if not filter_func(log_entry):
                    return False
            except Exception:
                # 过滤器异常时默认允许记录
                pass
        return True


class AsyncLogWriter:
    """异步日志写入器，停止时先排空队列再join工作线程。"""

    def __init__(self, max_queue_size: int = 10000):
        self.max_queue_size = max_queue_size
        self.log_queue = queue.Queue(maxsize=max_queue_size)
        self.writers = []
        self.running = False
        self._accepting = False
        self.worker_thread = None
        self.lock = threading.Lock()

    def add_writer(self, writer: Callable[[LogEntry], None]):
        """添加写入器"""
        with self.lock:
            self.writers.append(writer)

    def start(self):
        """启动异步写入"""
        with self.lock:
            if self.running:
                return
            if self.worker_thread is not None and self.worker_thread.is_alive():
                raise RuntimeError("日志工作线程尚未停止")
            self.log_queue = queue.Queue(maxsize=self.max_queue_size)
            self._accepting = True
            self.running = True
            self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self.worker_thread.start()

    def stop(self):
        """停止异步写入，确保已接受的日志全部处理完毕。"""
        with self.lock:
            if not self.running and self.worker_thread is None:
                return
            self._accepting = False
            worker = self.worker_thread
        if worker is None:
            return
        if worker is threading.current_thread():
            raise RuntimeError("不能从日志写入线程中停止自身")

        # accepting已关闭，排空期间不会再有生产者写入。
        while True:
            try:
                log_entry = self.log_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if log_entry is not None:
                    self._dispatch(log_entry)
            finally:
                self.log_queue.task_done()

        self.log_queue.put(None)
        worker.join()
        with self.lock:
            self.running = False

    def write_log(self, log_entry: LogEntry):
        """写入日志"""
        with self.lock:
            if not self.running or not self._accepting:
                raise RuntimeError("日志写入器已停止")
            try:
                self.log_queue.put(log_entry, block=False)
            except queue.Full:
                # 队列满时丢弃最旧的日志，同时维护unfinished_tasks计数。
                try:
                    dropped = self.log_queue.get_nowait()
                    if dropped is not None:
                        self.log_queue.task_done()
                except queue.Empty:
                    pass
                try:
                    self.log_queue.put(log_entry, block=False)
                except queue.Full:
                    pass

    def _dispatch(self, log_entry: LogEntry):
        with self.lock:
            writers = list(self.writers)
        for writer in writers:
            try:
                writer(log_entry)
            except Exception as exc:
                print(f"日志写入器错误: {exc}", file=sys.stderr)

    def _worker_loop(self):
        """工作循环"""
        while True:
            log_entry = self.log_queue.get()
            try:
                if log_entry is None:
                    break
                self._dispatch(log_entry)
            except Exception as exc:
                print(f"日志工作线程错误: {exc}", file=sys.stderr)
            finally:
                self.log_queue.task_done()


class FileWriter:
    """文件写入器"""

    def __init__(self, file_path: str, log_format: LogFormat = LogFormat.JSON,
                 max_file_size: int = 100 * 1024 * 1024,  # 100MB
                 backup_count: int = 5):
        self.file_path = Path(file_path)
        self.log_format = log_format
        self.max_file_size = max_file_size
        self.backup_count = backup_count

        # 确保目录存在
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

        # 创建文件处理器
        self.handler = RotatingFileHandler(
            self.file_path,
            maxBytes=max_file_size,
            backupCount=backup_count,
            encoding='utf-8'
        )

        self.lock = threading.Lock()

    def close(self):
        """关闭文件处理器。"""
        with self.lock:
            self.handler.close()

    def write(self, log_entry: LogEntry):
        """写入日志条目"""
        with self.lock:
            try:
                if self.log_format == LogFormat.JSON:
                    message = log_entry.to_json()
                elif self.log_format == LogFormat.STRUCTURED:
                    message = self._format_structured(log_entry)
                else:
                    message = self._format_text(log_entry)

                # 创建日志记录
                record = logging.LogRecord(
                    name=log_entry.logger_name,
                    level=getattr(logging, log_entry.level),
                    pathname="",
                    lineno=log_entry.line_number or 0,
                    msg=message,
                    args=(),
                    exc_info=None
                )

                self.handler.emit(record)

            except Exception as e:
                print(f"文件写入错误: {e}", file=sys.stderr)

    def _format_structured(self, log_entry: LogEntry) -> str:
        """格式化结构化文本"""
        timestamp = datetime.fromtimestamp(log_entry.timestamp).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

        parts = [
            f"[{timestamp}]",
            f"[{log_entry.level}]",
            f"[{log_entry.logger_name}]",
            log_entry.message
        ]

        if log_entry.extra_fields:
            extra_str = json.dumps(log_entry.extra_fields, ensure_ascii=False)
            parts.append(f"EXTRA: {extra_str}")

        if log_entry.performance_info:
            perf_str = json.dumps(log_entry.performance_info, ensure_ascii=False)
            parts.append(f"PERF: {perf_str}")

        if log_entry.exception_info:
            exc_str = json.dumps(log_entry.exception_info, ensure_ascii=False)
            parts.append(f"EXCEPTION: {exc_str}")

        return " ".join(parts)

    def _format_text(self, log_entry: LogEntry) -> str:
        """格式化纯文本"""
        timestamp = datetime.fromtimestamp(log_entry.timestamp).strftime('%Y-%m-%d %H:%M:%S')
        return f"{timestamp} [{log_entry.level}] {log_entry.logger_name}: {log_entry.message}"


class ConsoleWriter:
    """控制台写入器"""

    def __init__(self, log_format: LogFormat = LogFormat.TEXT,
                 colored: bool = True):
        self.log_format = log_format
        self.colored = colored
        self.lock = threading.Lock()

        # 颜色映射
        self.colors = {
            'DEBUG': '\033[36m',    # 青色
            'INFO': '\033[32m',     # 绿色
            'WARNING': '\033[33m',  # 黄色
            'ERROR': '\033[31m',    # 红色
            'CRITICAL': '\033[35m', # 紫色
            'RESET': '\033[0m'      # 重置
        } if colored else {}

    def write(self, log_entry: LogEntry):
        """写入日志条目"""
        with self.lock:
            try:
                if self.log_format == LogFormat.JSON:
                    message = log_entry.to_json()
                else:
                    message = self._format_colored_text(log_entry)

                print(message, file=sys.stdout if log_entry.level in ['DEBUG', 'INFO'] else sys.stderr)

            except Exception as e:
                print(f"控制台写入错误: {e}", file=sys.stderr)

    def _format_colored_text(self, log_entry: LogEntry) -> str:
        """格式化彩色文本"""
        timestamp = datetime.fromtimestamp(log_entry.timestamp).strftime('%H:%M:%S.%f')[:-3]

        if self.colored and log_entry.level in self.colors:
            color = self.colors[log_entry.level]
            reset = self.colors['RESET']
            level_str = f"{color}[{log_entry.level}]{reset}"
        else:
            level_str = f"[{log_entry.level}]"

        return f"{timestamp} {level_str} {log_entry.logger_name}: {log_entry.message}"


class StructuredLogger:
    """结构化日志器"""

    def __init__(self, name: str):
        self.name = name
        self.extra_fields = {}
        self.performance_tracker = PerformanceTracker()
        self.log_filter = LogFilter()

        # 配置和写入器在每次记录时动态获取，以支持运行时重配。
        self.config = get_logger_config()
        self.async_writer = get_async_writer()

    def set_extra_fields(self, **fields):
        """设置额外字段"""
        self.extra_fields.update(fields)

    def clear_extra_fields(self):
        """清除额外字段"""
        self.extra_fields.clear()

    def _create_log_entry(self, level: str, message: str,
                         extra: Optional[Dict[str, Any]] = None,
                         exc_info: Optional[Exception] = None,
                         performance_info: Optional[Dict[str, Any]] = None) -> LogEntry:
        """创建日志条目"""
        # 获取调用信息
        frame = sys._getframe(3)  # 跳过内部调用层级

        # 合并额外字段
        merged_extra = self.extra_fields.copy()
        if extra:
            merged_extra.update(extra)

        # 处理异常信息
        exception_info = None
        if exc_info:
            exception_info = {
                'type': type(exc_info).__name__,
                'message': str(exc_info),
                'traceback': traceback.format_exc()
            }

        return LogEntry(
            timestamp=time.time(),
            level=level,
            logger_name=self.name,
            message=message,
            module=frame.f_globals.get('__name__'),
            function=frame.f_code.co_name,
            line_number=frame.f_lineno,
            thread_id=threading.get_ident(),
            process_id=os.getpid(),
            extra_fields=merged_extra if merged_extra else None,
            exception_info=exception_info,
            performance_info=performance_info
        )

    def _log(self, level: str, message: str, **kwargs):
        """内部日志方法"""
        # 重配后复用logger对象时，也必须使用最新级别和写入器。
        self.config = get_logger_config()
        if not self._should_log(level):
            return

        log_entry = self._create_log_entry(level, message, **kwargs)

        # 应用过滤器
        if not self.log_filter.should_log(log_entry):
            return

        # 异步模式写入队列；同步模式直接调用写入器。
        self.async_writer = get_async_writer()
        if self.async_writer is not None:
            try:
                self.async_writer.write_log(log_entry)
            except RuntimeError as exc:
                print(f"日志系统正在停止，丢弃日志: {exc}", file=sys.stderr)
        else:
            get_logger_manager().write_log(log_entry)

    def _should_log(self, level: str) -> bool:
        """检查是否应该记录日志"""
        level_values = {
            'DEBUG': 10,
            'INFO': 20,
            'WARNING': 30,
            'ERROR': 40,
            'CRITICAL': 50
        }

        current_level = level_values.get(level, 20)
        if hasattr(self.config.min_level, 'value'):
            min_level = level_values.get(self.config.min_level.value, 20)
        else:
            min_level = level_values.get(self.config.min_level, 20)

        return current_level >= min_level

    def debug(self, message: str, **kwargs):
        """记录DEBUG日志"""
        self._log('DEBUG', message, **kwargs)

    def info(self, message: str, **kwargs):
        """记录INFO日志"""
        self._log('INFO', message, **kwargs)

    def warning(self, message: str, **kwargs):
        """记录WARNING日志"""
        self._log('WARNING', message, **kwargs)

    def error(self, message: str, exc_info: Optional[Exception] = None, **kwargs):
        """记录ERROR日志"""
        self._log('ERROR', message, exc_info=exc_info, **kwargs)

    def critical(self, message: str, exc_info: Optional[Exception] = None, **kwargs):
        """记录CRITICAL日志"""
        self._log('CRITICAL', message, exc_info=exc_info, **kwargs)

    @contextmanager
    def performance_context(self, operation_name: str,
                          context: Optional[Dict[str, Any]] = None):
        """性能跟踪上下文"""
        operation_id = f"{self.name}_{operation_name}_{time.time()}"

        self.performance_tracker.start_operation(operation_id, operation_name, context)
        completed = False

        try:
            yield
            completed = True
        except Exception as e:
            self.error(f"操作 {operation_name} 发生异常", exc_info=e)
            raise
        finally:
            perf_info = self.performance_tracker.end_operation(operation_id)
            if perf_info and completed:
                self.info(f"操作完成: {operation_name}", performance_info=perf_info)

    def add_filter(self, filter_func: Callable[[LogEntry], bool]):
        """添加日志过滤器"""
        self.log_filter.add_filter(filter_func)


@dataclass
class LoggerConfig:
    """日志器配置"""
    min_level: LogLevel = LogLevel.INFO
    console_enabled: bool = True
    console_format: LogFormat = LogFormat.TEXT
    console_colored: bool = True
    file_enabled: bool = True
    file_path: str = "logs/app.log"
    file_format: LogFormat = LogFormat.JSON
    file_max_size: int = 100 * 1024 * 1024  # 100MB
    file_backup_count: int = 5
    async_enabled: bool = True
    async_queue_size: int = 10000


class LoggerManager:
    """日志器管理器，支持异步和同步两种模式。"""

    def __init__(self, config: LoggerConfig):
        self.config = config
        self.loggers = {}
        self.async_writer = None
        self.writers = []
        self.lock = threading.Lock()
        self._initialize()

    def _initialize(self):
        """初始化日志系统"""
        try:
            if self.config.console_enabled:
                self.writers.append(ConsoleWriter(
                    self.config.console_format, self.config.console_colored
                ).write)
            if self.config.file_enabled:
                file_writer = FileWriter(
                    self.config.file_path,
                    self.config.file_format,
                    self.config.file_max_size,
                    self.config.file_backup_count
                )
                self.writers.append(file_writer.write)
                self._file_writer = file_writer

            if self.config.async_enabled:
                self.async_writer = AsyncLogWriter(self.config.async_queue_size)
                for writer in self.writers:
                    self.async_writer.add_writer(writer)
                self.async_writer.start()
        except Exception:
            self.cleanup()
            raise

    def get_logger(self, name: str) -> StructuredLogger:
        """获取日志器"""
        with self.lock:
            if name not in self.loggers:
                self.loggers[name] = StructuredLogger(name)
            return self.loggers[name]

    def write_log(self, log_entry: LogEntry):
        """同步模式直接写入所有输出。"""
        with self.lock:
            writers = list(self.writers)
        for writer in writers:
            try:
                writer(log_entry)
            except Exception as exc:
                print(f"日志写入器错误: {exc}", file=sys.stderr)

    def cleanup(self):
        """清理资源，可重复调用。"""
        with self.lock:
            writer = self.async_writer
            self.async_writer = None
            file_writer = getattr(self, '_file_writer', None)
            self.writers = []
        if writer is not None:
            writer.stop()
        if file_writer is not None:
            file_writer.close()
        with self.lock:
            self.loggers.clear()


# 全局配置和管理器
_logger_config = LoggerConfig()
_logger_manager = None
_logger_lock = threading.RLock()


def configure_logging(config: LoggerConfig):
    """配置日志系统，重配前先停止并清理旧管理器。"""
    global _logger_config, _logger_manager
    with _logger_lock:
        if _logger_manager is not None:
            _logger_manager.cleanup()
        _logger_config = config
        try:
            _logger_manager = LoggerManager(config)
        except Exception:
            _logger_manager = None
            raise


def get_logger_config() -> LoggerConfig:
    """获取日志配置"""
    return _logger_config


def get_logger_manager() -> LoggerManager:
    """获取当前日志管理器。"""
    global _logger_manager
    with _logger_lock:
        if _logger_manager is None:
            _logger_manager = LoggerManager(_logger_config)
        return _logger_manager


def get_async_writer() -> Optional[AsyncLogWriter]:
    """获取异步写入器；同步模式下返回None。"""
    return get_logger_manager().async_writer


def get_structured_logger(name: str) -> StructuredLogger:
    """获取结构化日志器"""
    return get_logger_manager().get_logger(name)


def _cleanup_logging():
    global _logger_manager
    with _logger_lock:
        if _logger_manager is not None:
            _logger_manager.cleanup()
            _logger_manager = None


atexit.register(_cleanup_logging)


# 便捷函数
def setup_default_logging(log_dir: str = "logs", log_level: LogLevel = LogLevel.INFO):
    """设置默认日志配置"""
    config = LoggerConfig(
        min_level=log_level,
        file_path=os.path.join(log_dir, "app.log")
    )
    configure_logging(config)


# 性能监控装饰器
def log_performance(logger_name: str = None, operation_name: str = None):
    """性能监控装饰器"""
    def decorator(func):
        actual_logger_name = logger_name or func.__module__
        actual_operation_name = operation_name or func.__name__

        def wrapper(*args, **kwargs):
            logger = get_structured_logger(actual_logger_name)
            with logger.performance_context(actual_operation_name):
                return func(*args, **kwargs)

        return wrapper
    return decorator
