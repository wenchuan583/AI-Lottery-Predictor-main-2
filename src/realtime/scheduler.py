"""任务调度器 - 支持可取消、可等待停止的定时任务。"""

import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from queue import Empty, Queue
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    """任务状态枚举。"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    """任务数据类。"""

    id: str
    name: str
    func: Callable
    args: tuple = ()
    kwargs: dict = None
    schedule_time: datetime = None
    interval_seconds: Optional[int] = None
    max_retries: int = 3
    retry_count: int = 0
    status: TaskStatus = TaskStatus.PENDING
    created_at: datetime = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Any = None
    error: Optional[str] = None

    def __post_init__(self):
        if self.kwargs is None:
            self.kwargs = {}
        if self.created_at is None:
            self.created_at = datetime.now()


class TaskScheduler:
    """线程任务调度器。

    ``stop`` 会取消尚未执行的任务，并等待正在执行的任务及所有工作线程退出。
    Python 无法强制终止用户函数，因此调用方仍需让任务函数能够自行返回。
    """

    def __init__(self, max_workers: int = 5):
        if max_workers < 1:
            raise ValueError("max_workers 必须大于 0")
        self.max_workers = max_workers
        self.tasks: Dict[str, Task] = {}
        self.task_queue: Queue = Queue()
        self.workers: List[threading.Thread] = []
        self.scheduler_thread: Optional[threading.Thread] = None
        self.running = False
        self.lock = threading.RLock()
        self._task_finished = threading.Condition(self.lock)
        self._stop_event = threading.Event()
        self._active_tasks: set = set()
        self.stats = {
            "total_tasks": 0,
            "completed_tasks": 0,
            "failed_tasks": 0,
            "cancelled_tasks": 0,
        }
        self.recurring_tasks: Dict[str, Dict] = {}

    def start(self) -> bool:
        """启动调度器，重复调用不会创建额外线程。"""
        with self.lock:
            if self.running:
                return False
            alive = [thread for thread in self.workers if thread.is_alive()]
            if self.scheduler_thread and self.scheduler_thread.is_alive():
                alive.append(self.scheduler_thread)
            if alive:
                logger.error("调度器尚未完全停止，拒绝重复启动: %s",
                             [thread.name for thread in alive])
                return False
            self._stop_event.clear()
            self.running = True
            self.workers = []
            for i in range(self.max_workers):
                worker = threading.Thread(
                    target=self._worker_loop,
                    name=f"TaskWorker-{i + 1}",
                    daemon=True,
                )
                worker.start()
                self.workers.append(worker)
            self.scheduler_thread = threading.Thread(
                target=self._scheduler_loop,
                name="TaskScheduler",
                daemon=True,
            )
            self.scheduler_thread.start()
        logger.info("调度器已启动，工作线程数: %s", self.max_workers)
        return True

    def stop(self, timeout: Optional[float] = None) -> bool:
        """停止调度并等待在途任务结束。

        默认无限等待，确保返回后没有工作线程仍在运行。传入 timeout 时，若线程
        仍未退出则返回 False，而不会把未结束的任务误报为已完成。
        """
        global _global_scheduler
        with self.lock:
            if (not self.running
                    and not any(t.is_alive() for t in self.workers)
                    and not (self.scheduler_thread and self.scheduler_thread.is_alive())):
                return True
            self.running = False
            self._stop_event.set()
            for config in self.recurring_tasks.values():
                config["active"] = False
            for task in self.tasks.values():
                if task.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
                    self._mark_cancelled_locked(task)
            threads = list(self.workers)
            if self.scheduler_thread:
                threads.append(self.scheduler_thread)

        # 队列中的任务不会执行；逐个确认 task_done，避免 join 永久阻塞。
        while True:
            try:
                task = self.task_queue.get_nowait()
            except Empty:
                break
            with self.lock:
                if task.status == TaskStatus.PENDING:
                    self._mark_cancelled_locked(task)
            self.task_queue.task_done()

        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=timeout)

        alive = [t.name for t in threads if t.is_alive()]
        if alive:
            logger.error("调度器停止超时，仍有线程运行: %s", alive)
            return False
        with self.lock:
            self.workers = []
            self.scheduler_thread = None
            self._active_tasks.clear()
        # 直接停止全局实例时也清除单例，避免后续获取到已停止的调度器。
        # 不持有 self.lock 获取单例锁，与 get_global_scheduler 的锁顺序保持一致。
        with _scheduler_lock:
            if _global_scheduler is self:
                _global_scheduler = None
        logger.info("调度器已停止，所有在途任务已结束")
        return True

    def _mark_cancelled_locked(self, task: Task):
        if task.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
            task.status = TaskStatus.CANCELLED
            task.completed_at = datetime.now()
            task.error = task.error or "cancelled"
            self.stats["cancelled_tasks"] += 1
            self._task_finished.notify_all()

    def add_task(self, task_id: str, name: str, func: Callable,
                 args: tuple = (), kwargs: dict = None,
                 schedule_time: Optional[datetime] = None,
                 max_retries: int = 3) -> bool:
        """添加一次性任务。"""
        with self.lock:
            if not self.running:
                logger.error("调度器未运行，无法添加任务: %s", task_id)
                return False
            if task_id in self.tasks:
                logger.warning("任务ID %s 已存在", task_id)
                return False
            task = Task(
                id=task_id, name=name, func=func, args=args, kwargs=kwargs or {},
                schedule_time=schedule_time, max_retries=max_retries,
            )
            self.tasks[task_id] = task
            self.stats["total_tasks"] += 1
            if schedule_time is None or schedule_time <= datetime.now():
                self.task_queue.put(task)
        logger.info("任务已添加: %s - %s", task_id, name)
        return True

    def add_recurring_task(self, task_id: str, name: str, func: Callable,
                           interval_seconds: int, args: tuple = (),
                           kwargs: dict = None, max_retries: int = 3) -> bool:
        """添加周期性任务。"""
        if interval_seconds <= 0:
            raise ValueError("interval_seconds 必须大于 0")
        with self.lock:
            if not self.running:
                logger.error("调度器未运行，无法添加周期任务: %s", task_id)
                return False
            if task_id in self.recurring_tasks:
                logger.warning("周期性任务ID %s 已存在", task_id)
                return False
            self.recurring_tasks[task_id] = {
                "name": name,
                "func": func,
                "interval_seconds": interval_seconds,
                "args": args,
                "kwargs": kwargs or {},
                "max_retries": max_retries,
                "next_run": datetime.now(),
                "last_run": None,
                "run_count": 0,
                "active": True,
            }
        logger.info("周期性任务已添加: %s", task_id)
        return True

    def cancel_task(self, task_id: str) -> bool:
        """取消任务；运行中的函数会等待自然结束，但不会计为成功。"""
        with self.lock:
            task = self.tasks.get(task_id)
            if task and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
                self._mark_cancelled_locked(task)
                return True
            config = self.recurring_tasks.get(task_id)
            if config:
                config["active"] = False
                return True
            logger.warning("任务不存在: %s", task_id)
            return False

    def wait_for_tasks(self, task_ids=None, timeout: Optional[float] = None) -> bool:
        """等待指定任务（含周期任务的在途实例）结束。"""
        if task_ids is not None and not task_ids:
            return False
        prefixes = tuple(task_ids) if task_ids is not None else None
        deadline = time.monotonic() + timeout if timeout is not None else None

        def matches(task_id):
            return prefixes is None or any(
                task_id == prefix or task_id.startswith(prefix + "_")
                for prefix in prefixes
            )

        with self._task_finished:
            while True:
                active = [task_id for task_id in self._active_tasks if matches(task_id)]
                queued = any(
                    task.status == TaskStatus.PENDING and matches(task.id)
                    for task in self.tasks.values()
                )
                if not active and not queued:
                    return True
                remaining = deadline - time.monotonic() if deadline is not None else None
                if remaining is not None and remaining <= 0:
                    return False
                self._task_finished.wait(remaining)

    def get_task_status(self, task_id: str) -> Optional[Dict]:
        with self.lock:
            task = self.tasks.get(task_id)
            if task:
                return {
                    "id": task.id,
                    "name": task.name,
                    "status": task.status.value,
                    "created_at": task.created_at.isoformat(),
                    "started_at": task.started_at.isoformat() if task.started_at else None,
                    "completed_at": task.completed_at.isoformat() if task.completed_at else None,
                    "retry_count": task.retry_count,
                    "max_retries": task.max_retries,
                    "error": task.error,
                    "type": "one_time",
                }
            config = self.recurring_tasks.get(task_id)
            if config:
                return {
                    "id": task_id,
                    "name": config["name"],
                    "status": "active" if config["active"] else "inactive",
                    "interval_seconds": config["interval_seconds"],
                    "next_run": config["next_run"].isoformat(),
                    "last_run": config["last_run"].isoformat() if config["last_run"] else None,
                    "run_count": config["run_count"],
                    "type": "recurring",
                }
            return None

    def list_tasks(self, status_filter: Optional[str] = None) -> List[Dict]:
        with self.lock:
            result = []
            for task in self.tasks.values():
                if status_filter is None or task.status.value == status_filter:
                    result.append({
                        "id": task.id, "name": task.name,
                        "status": task.status.value,
                        "created_at": task.created_at.isoformat(),
                        "type": "one_time",
                    })
            for task_id, config in self.recurring_tasks.items():
                status = "active" if config["active"] else "inactive"
                if status_filter is None or status == status_filter:
                    result.append({
                        "id": task_id, "name": config["name"], "status": status,
                        "interval_seconds": config["interval_seconds"],
                        "run_count": config["run_count"], "type": "recurring",
                    })
            return result

    def get_statistics(self) -> Dict:
        with self.lock:
            return {
                **self.stats,
                "pending_tasks": sum(t.status == TaskStatus.PENDING for t in self.tasks.values()),
                "running_tasks": sum(t.status == TaskStatus.RUNNING for t in self.tasks.values()),
                "recurring_tasks": len(self.recurring_tasks),
                "active_recurring_tasks": sum(c["active"] for c in self.recurring_tasks.values()),
                "queue_size": self.task_queue.qsize(),
                "workers": len(self.workers),
                "scheduler_running": self.running,
            }

    def _scheduler_loop(self):
        while not self._stop_event.is_set():
            try:
                current_time = datetime.now()
                with self.lock:
                    for task in list(self.tasks.values()):
                        if (task.status == TaskStatus.PENDING and task.schedule_time
                                and task.schedule_time <= current_time):
                            # 入队后清除时间，避免下一轮重复入队。
                            task.schedule_time = None
                            self.task_queue.put(task)
                    for task_id, config in list(self.recurring_tasks.items()):
                        if config["active"] and config["next_run"] <= current_time:
                            instance_id = f"{task_id}_{config['run_count']}"
                            task = Task(
                                id=instance_id,
                                name=f"{config['name']} (#{config['run_count']})",
                                func=config["func"], args=config["args"],
                                kwargs=config["kwargs"],
                                max_retries=config["max_retries"],
                            )
                            self.tasks[instance_id] = task
                            self.stats["total_tasks"] += 1
                            self.task_queue.put(task)
                            config["last_run"] = current_time
                            config["next_run"] = current_time + timedelta(
                                seconds=config["interval_seconds"]
                            )
                            config["run_count"] += 1
                self._stop_event.wait(0.1)
            except Exception as exc:
                logger.error("调度器循环异常: %s", exc)
                self._stop_event.wait(1)

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                task = self.task_queue.get(timeout=0.2)
            except Empty:
                continue
            try:
                with self.lock:
                    cancelled = task.status == TaskStatus.CANCELLED
                if not cancelled:
                    self._execute_task(task)
            finally:
                self.task_queue.task_done()

    def _execute_task(self, task: Task):
        with self.lock:
            if task.status != TaskStatus.PENDING:
                return
            task.status = TaskStatus.RUNNING
            task.started_at = datetime.now()
            self._active_tasks.add(task.id)
        try:
            result = task.func(*task.args, **task.kwargs)
            with self.lock:
                if task.status == TaskStatus.CANCELLED or self._stop_event.is_set():
                    task.completed_at = datetime.now()
                    task.error = task.error or "cancelled"
                else:
                    task.status = TaskStatus.COMPLETED
                    task.completed_at = datetime.now()
                    task.result = result
                    self.stats["completed_tasks"] += 1
        except Exception as exc:
            logger.error("任务执行失败: %s - %s", task.id, exc)
            with self.lock:
                task.retry_count += 1
                if task.status == TaskStatus.CANCELLED or self._stop_event.is_set():
                    task.completed_at = datetime.now()
                    task.error = task.error or f"cancelled: {exc}"
                elif task.retry_count < task.max_retries:
                    task.status = TaskStatus.PENDING
                    task.error = f"重试 {task.retry_count}: {exc}"
                    delay = min(60, 2 ** task.retry_count)
                    task.schedule_time = datetime.now() + timedelta(seconds=delay)
                else:
                    task.status = TaskStatus.FAILED
                    task.completed_at = datetime.now()
                    task.error = str(exc)
                    self.stats["failed_tasks"] += 1
        finally:
            with self._task_finished:
                self._active_tasks.discard(task.id)
                self._task_finished.notify_all()

    def cleanup_completed_tasks(self, max_age_hours: int = 24) -> int:
        cutoff_time = datetime.now() - timedelta(hours=max_age_hours)
        with self.lock:
            ids = [
                task_id for task_id, task in self.tasks.items()
                if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED)
                and task.completed_at and task.completed_at < cutoff_time
            ]
            for task_id in ids:
                del self.tasks[task_id]
        return len(ids)

    def export_task_history(self, filepath: str) -> bool:
        try:
            with self.lock:
                history = {
                    "export_time": datetime.now().isoformat(),
                    "statistics": self.get_statistics(),
                    "tasks": [
                        {
                            "id": t.id, "name": t.name, "status": t.status.value,
                            "created_at": t.created_at.isoformat(),
                            "started_at": t.started_at.isoformat() if t.started_at else None,
                            "completed_at": t.completed_at.isoformat() if t.completed_at else None,
                            "retry_count": t.retry_count, "error": t.error,
                        }
                        for t in self.tasks.values()
                    ],
                    "recurring_tasks": {
                        task_id: {
                            "name": c["name"], "run_count": c["run_count"],
                            "active": c["active"],
                            "last_run": c["last_run"].isoformat() if c["last_run"] else None,
                            "next_run": c["next_run"].isoformat(),
                        }
                        for task_id, c in self.recurring_tasks.items()
                    },
                }
            with open(filepath, "w", encoding="utf-8") as file:
                json.dump(history, file, ensure_ascii=False, indent=2)
            return True
        except Exception as exc:
            logger.error("导出任务历史失败: %s", exc)
            return False


_global_scheduler: Optional[TaskScheduler] = None
_scheduler_lock = threading.Lock()


def get_global_scheduler() -> TaskScheduler:
    """获取全局调度器实例。"""
    global _global_scheduler
    with _scheduler_lock:
        if _global_scheduler is None:
            _global_scheduler = TaskScheduler()
            _global_scheduler.start()
        return _global_scheduler


def shutdown_global_scheduler(timeout: Optional[float] = None) -> bool:
    """停止并重置全局调度器，即使停止失败也不保留失效单例。"""
    global _global_scheduler
    with _scheduler_lock:
        scheduler = _global_scheduler
        _global_scheduler = None
    return scheduler.stop(timeout=timeout) if scheduler else True
