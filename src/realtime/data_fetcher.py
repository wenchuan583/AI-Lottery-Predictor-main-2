"""实时彩票数据获取器。

期号按 ``YYYYNNN`` 的完整序列分页，不跨年做整数减法；日期范围在取得数据后
过滤。返回值兼容 list，同时携带 fetched_at/stale，调用方可识别过期缓存。
"""

import copy
import json
import logging
import os
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from itertools import islice
from typing import Dict, Iterable, List, Optional, Tuple

import requests

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

logger = logging.getLogger(__name__)

LOTTERY_CODES = {"双色球": "shuangseqiu", "大乐透": "daletou"}
CODE_LOTTERIES = {code: name for name, code in LOTTERY_CODES.items()}


class FetchResult(list):
    """带获取时间与新鲜度的 list 兼容结果。"""

    def __init__(self, values=(), fetched_at: Optional[datetime] = None,
                 stale: bool = False, source: str = "unknown"):
        super().__init__(values)
        self.fetched_at = fetched_at or datetime.now(timezone.utc)
        self.stale = stale
        self.source = source

    @property
    def is_fresh(self) -> bool:
        return not self.stale


class DataFetcher:
    """从多个来源获取开奖数据，过期缓存仅可用于展示，不可视为更新成功。"""

    PAGE_SIZE = 100
    MIN_YEAR = 2000

    def __init__(self, timeout: int = 10, max_retries: int = 3,
                 cache_ttl_hours: float = 24):
        if timeout <= 0 or max_retries < 1 or cache_ttl_hours <= 0:
            raise ValueError("timeout、max_retries、cache_ttl_hours 必须大于 0")
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache_ttl_hours = cache_ttl_hours
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/91.0.4472.124 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        })
        self.data_sources = {
            "shuangseqiu": {
                "primary": {
                    "name": "中国福彩网官方开奖接口",
                    "url": "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice",
                    "method": "GET", "parser": "json", "provider": "china_welfare",
                    "params": {"name": "ssq"},
                },
                "secondary": {
                    "name": "500彩票网双色球历史数据",
                    "base_url": "https://datachart.500.com/ssq/history/",
                    "history_url": "https://datachart.500.com/ssq/history/history.shtml",
                    "data_url": "https://datachart.500.com/ssq/history/newinc/history.php",
                    "method": "GET", "parser": "html", "encoding": "gb2312",
                },
            },
            "daletou": {
                "primary": {
                    "name": "中国体彩网官方开奖接口",
                    "url": "https://webapi.sporttery.cn/gateway/lottery/getHistoryPageListV1.qry",
                    "method": "GET", "parser": "json", "provider": "china_sports",
                    "params": {
                        "gameNo": "85", "provinceId": "0", "isVerify": "1",
                        "startTerm": "", "endTerm": "",
                    },
                },
                "secondary": {
                    "name": "500彩票网大乐透历史数据",
                    "base_url": "https://datachart.500.com/dlt/history/",
                    "history_url": "https://datachart.500.com/dlt/history/history.shtml",
                    "data_url": "https://datachart.500.com/dlt/history/newinc/history.php",
                    "method": "GET", "parser": "html", "encoding": "gb2312",
                },
            },
        }
        self.latest_data_cache: Dict[str, FetchResult] = {}
        self.cache_timestamp: Dict[str, datetime] = {}
        self.lock = threading.RLock()

    @staticmethod
    def _lottery_code(lottery_type: str) -> str:
        try:
            return LOTTERY_CODES[lottery_type]
        except KeyError as exc:
            raise ValueError(f"不支持的彩票类型: {lottery_type}") from exc

    @staticmethod
    def _validate_count(value: int, name: str, allow_zero: bool = False):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} 必须为整数")
        if value < 0 or (value == 0 and not allow_zero):
            raise ValueError(f"{name} 必须大于等于 {0 if allow_zero else 1}")

    @staticmethod
    def _validate_period(period: str) -> str:
        period = str(period).strip()
        if not re.fullmatch(r"\d{7}", period) or int(period[4:]) < 1:
            raise ValueError(f"无效期号: {period!r}，应为 YYYYNNN")
        return period

    @staticmethod
    def _parse_date(value) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        match = re.search(r"\d{4}-\d{2}-\d{2}", text)
        if not match:
            return None
        try:
            return date.fromisoformat(match.group()).isoformat()
        except ValueError:
            return None

    @classmethod
    def _date_filter(cls, start_date=None, end_date=None) -> Tuple[Optional[str], Optional[str]]:
        start = cls._parse_date(start_date) if start_date else None
        end = cls._parse_date(end_date) if end_date else None
        if start_date and not start:
            raise ValueError(f"无效开始日期: {start_date!r}")
        if end_date and not end:
            raise ValueError(f"无效结束日期: {end_date!r}")
        if start and end and start > end:
            raise ValueError("开始日期不能晚于结束日期")
        return start, end

    @staticmethod
    def _max_period_in_year(year: int, lottery_code: str) -> int:
        """返回开奖星期几的日历上界；节假日空缺由服务端返回结果自然处理。"""
        weekdays = (1, 3, 6) if lottery_code == "shuangseqiu" else (0, 2, 5)
        current = date(year, 1, 1)
        count = 0
        while current.year == year:
            if current.weekday() in weekdays:
                count += 1
            current += timedelta(days=1)
        return count

    @classmethod
    def _period_sequence(cls, lottery_code: str, start_period: str,
                         end_period: str) -> Iterable[str]:
        start = cls._validate_period(start_period)
        end = cls._validate_period(end_period)
        if start > end:
            raise ValueError("开始期号不能晚于结束期号")
        year = int(end[:4])
        number = int(end[4:])
        start_year = int(start[:4])
        while year >= start_year:
            maximum = cls._max_period_in_year(year, lottery_code)
            last = min(number, maximum)
            first = int(start[4:]) if year == start_year else 1
            for value in range(last, first - 1, -1):
                yield f"{year}{value:03d}"
            year -= 1
            number = cls._max_period_in_year(year, lottery_code)

    def _calculate_start_period(self, lottery_code: str, end_period: str,
                                periods: int) -> str:
        """按实际返回的开奖期号确定起点，不用日历上界猜测节假日空缺。"""
        self._validate_count(periods, "periods")
        end = self._validate_period(end_period)
        data = self._fetch_from_500wan_correct(
            lottery_code, self.data_sources[lottery_code]["primary"], periods,
            end_period=end,
        )
        if len(data) < periods:
            raise RuntimeError("可用开奖记录不足，无法确定实际起始期号")
        return data[-1]["period"]

    def get_latest_data(self, lottery_type: str, periods: int = 1,
                        offset: int = 0) -> List[Dict]:
        """获取最新数据，offset 按完整期号序列跳过，而非忽略。"""
        self._validate_count(periods, "periods")
        self._validate_count(offset, "offset", allow_zero=True)
        code = self._lottery_code(lottery_type)
        for source_type in ("primary", "secondary"):
            try:
                data = self._fetch_from_source(
                    code, source_type, periods, offset=offset,
                )
                if data:
                    if len(data) < periods:
                        raise RuntimeError("数据源返回记录不足，拒绝把不完整结果当作新鲜数据")
                    self._update_cache(lottery_type, data, source=source_type)
                    return data
            except Exception as exc:
                logger.warning("从 %s 源获取数据失败: %s", source_type, exc)
        cached = self._get_cached_data(lottery_type, periods, offset=offset)
        if cached:
            logger.warning("远程数据源不可用，返回 stale=%s 的缓存", cached.stale)
        return cached

    def get_historical_data(self, lottery_type: str, start_period: str = None,
                            end_period: str = None, start_date: str = None,
                            end_date: str = None, offset: int = 0,
                            limit: int = None) -> List[Dict]:
        """按期号或日期范围获取历史数据，支持过滤后的 offset/limit。"""
        code = self._lottery_code(lottery_type)
        self._validate_count(offset, "offset", allow_zero=True)
        if limit is not None:
            self._validate_count(limit, "limit")
        start_date, end_date = self._date_filter(start_date, end_date)
        if start_period:
            start_period = self._validate_period(start_period)
        if end_period:
            end_period = self._validate_period(end_period)
        if start_period and end_period and start_period > end_period:
            raise ValueError("开始期号不能晚于结束期号")
        if not any((start_period, end_period, start_date, end_date)):
            raise ValueError("历史查询至少需要期号或日期范围")

        for source_type in ("primary", "secondary"):
            try:
                data = self._fetch_from_source(
                    code, source_type, limit or self.PAGE_SIZE, offset=offset,
                    start_period=start_period, end_period=end_period,
                    start_date=start_date, end_date=end_date, limit=limit,
                )
                if data:
                    self._update_cache(lottery_type, data, source=source_type)
                    return data
            except Exception as exc:
                logger.warning("从 %s 源获取历史范围失败: %s", source_type, exc)
        cached = self._get_cached_data(
            lottery_type, limit or self.PAGE_SIZE, offset=offset,
            start_period=start_period, end_period=end_period,
            start_date=start_date, end_date=end_date,
        )
        if cached:
            logger.warning("历史范围远程查询失败，返回 stale=%s 的缓存", cached.stale)
        return cached

    def check_new_results(self, lottery_type: str, last_known_period: str) -> Optional[Dict]:
        """只把更新且更新的新鲜期号识别为新结果。"""
        result = self.get_latest_data(lottery_type, 1)
        if not result or getattr(result, "stale", False):
            return None
        latest = result[0].get("period", "")
        if latest and latest > str(last_known_period):
            return result[0]
        return None

    def get_all_historical_data(self, lottery_type: str, max_periods: int = 2000,
                                offset: int = 0) -> List[Dict]:
        self._validate_count(max_periods, "max_periods")
        return self.get_latest_data(lottery_type, max_periods, offset=offset)

    def auto_update_data(self, lottery_type: str, check_interval_hours: int = 2) -> bool:
        """仅在取得新鲜且确实更新的数据时返回 True。"""
        if self.is_cache_valid(lottery_type, check_interval_hours):
            return False
        with self.lock:
            previous = self.latest_data_cache.get(lottery_type)
            previous_period = previous[0].get("period", "") if previous else ""
        result = self.get_latest_data(lottery_type, 10)
        if not result or getattr(result, "stale", False):
            return False
        latest_period = result[0].get("period", "")
        return bool(latest_period and latest_period > previous_period)

    def _fetch_from_source(self, lottery_code: str, source_type: str,
                           periods: int, offset: int = 0,
                           start_period: str = None, end_period: str = None,
                           start_date: str = None, end_date: str = None,
                           limit: int = None) -> List[Dict]:
        config = self.data_sources[lottery_code].get(source_type)
        if not config:
            return []
        if config.get("provider") in {"china_welfare", "china_sports"}:
            return self._fetch_from_official_api(
                lottery_code, config, periods, offset=offset,
                start_period=start_period, end_period=end_period,
                start_date=start_date, end_date=end_date, limit=limit,
            )
        if source_type == "secondary":
            return self._fetch_from_500wan_correct(
                lottery_code, config, periods, offset=offset,
                start_period=start_period, end_period=end_period,
                start_date=start_date, end_date=end_date, limit=limit,
            )
        if config.get("parser") == "json":
            return self._fetch_from_api(
                lottery_code, config, periods, offset=offset,
                start_period=start_period, end_period=end_period,
                start_date=start_date, end_date=end_date, limit=limit,
            )
        return []

    def _fetch_from_500wan_correct(self, lottery_code: str, source_config: Dict,
                                   periods: int, offset: int = 0,
                                   start_period: str = None, end_period: str = None,
                                   start_date: str = None, end_date: str = None,
                                   limit: int = None) -> List[Dict]:
        self._validate_count(periods, "periods")
        self._validate_count(offset, "offset", allow_zero=True)
        if limit is not None:
            self._validate_count(limit, "limit")
        start_date, end_date = self._date_filter(start_date, end_date)
        lottery_name = "ssq" if lottery_code == "shuangseqiu" else "dlt"
        end_period = self._validate_period(end_period) if end_period else \
            self._get_current_number_500wan(lottery_name, source_config)
        if not end_period:
            return []
        if start_period:
            sequence_start = self._validate_period(start_period)
            if sequence_start > end_period:
                raise ValueError("开始期号不能晚于结束期号")
        else:
            sequence_start = f"{self.MIN_YEAR}001"

        sequence = self._period_sequence(lottery_code, sequence_start, end_period)
        target = limit if limit is not None else periods
        collected = []
        seen = set()
        while len(collected) < offset + target:
            page = list(islice(sequence, self.PAGE_SIZE))
            if not page:
                break
            data = self._spider_500wan_data(lottery_name, page[-1], page[0], source_config)
            if data is None:
                raise RuntimeError("500彩票网分页请求失败，拒绝返回不完整的新鲜数据")
            for item in data:
                period = item.get("period")
                if not period or period in seen:
                    continue
                if period < page[-1] or period > page[0]:
                    continue
                if start_period and period < start_period:
                    continue
                draw_date = item.get("date")
                if start_date and (not draw_date or draw_date < start_date):
                    continue
                if end_date and draw_date and draw_date > end_date:
                    continue
                if end_date and not draw_date:
                    continue
                seen.add(period)
                collected.append(item)
            if start_date and data and max(
                (x.get("date") or "") for x in data
            ) < start_date:
                break
        collected.sort(key=lambda item: item["period"], reverse=True)
        if not any((start_period, start_date, end_date)) and len(collected) < offset + target:
            raise RuntimeError("500彩票网可用记录不足，拒绝返回不完整的新鲜数据")
        return FetchResult(
            collected[offset:offset + target], source=source_config["name"], stale=False,
        )

    def _fetch_historical_range(self, lottery_code: str, start_period: str,
                                end_period: str, offset: int = 0,
                                start_date: str = None, end_date: str = None,
                                limit: int = None) -> List[Dict]:
        return self._fetch_from_500wan_correct(
            lottery_code, self.data_sources[lottery_code]["primary"],
            limit or self.PAGE_SIZE, offset=offset,
            start_period=start_period, end_period=end_period,
            start_date=start_date, end_date=end_date, limit=limit,
        )

    def _get_current_number_500wan(self, lottery_name: str, source_config: Dict) -> Optional[str]:
        response = self._make_request(source_config["history_url"])
        if not response:
            return None
        response.encoding = source_config.get("encoding", "gb2312")
        if BS4_AVAILABLE:
            element = BeautifulSoup(response.text, "html.parser").find("input", id="end")
            if element and element.get("value"):
                return self._validate_period(element["value"])
        # value 属性可能位于 id 之前或之后。
        for tag in re.findall(r"<input\b[^>]*>", response.text, flags=re.I):
            if re.search(r"\bid\s*=\s*['\"]end['\"]", tag, flags=re.I):
                match = re.search(r"\bvalue\s*=\s*['\"](\d+)['\"]", tag, flags=re.I)
                if match:
                    return self._validate_period(match.group(1))
        return None

    def _spider_500wan_data(self, lottery_name: str, start: str, end: str,
                            source_config: Dict) -> Optional[List[Dict]]:
        """请求完整期号边界；start/end 不做跨年整数减法。

        请求失败返回 None，成功但无开奖记录返回空列表，使调用方可区分节假日
        造成的整页空缺与网络失败。
        """
        lottery_code = "shuangseqiu" if lottery_name == "ssq" else "daletou"
        params = {"start": start, "end": end}
        response = self._make_request(source_config["data_url"], params=params)
        if not response:
            return None
        response.encoding = source_config.get("encoding", "gb2312")
        if not BS4_AVAILABLE:
            logger.error("需要 BeautifulSoup 来解析500彩票网数据")
            return None
        soup = BeautifulSoup(response.text, "html.parser")
        tbody = soup.find("tbody", id="tdata")
        if not tbody:
            return None
        results = []
        for row in tbody.find_all("tr"):
            cells = row.find_all("td")
            minimum = 8
            if len(cells) < minimum:
                continue
            try:
                period = self._validate_period(cells[0].get_text(strip=True))
                if lottery_name == "ssq":
                    red = [int(cells[i].get_text(strip=True)) for i in range(1, 7)]
                    blue = [int(cells[7].get_text(strip=True))]
                    numbers = {"red_balls": red, "blue_balls": blue}
                else:
                    front = [int(cells[i].get_text(strip=True)) for i in range(1, 6)]
                    back = [int(cells[i].get_text(strip=True)) for i in range(6, 8)]
                    numbers = {"front_area": front, "back_area": back}
                # 某些页面第9列不是日期；绝不能把销售额或当前日期冒充开奖日期。
                draw_date = None
                for cell in cells[8:]:
                    draw_date = self._parse_date(cell.get_text(" ", strip=True))
                    if draw_date:
                        break
                item = self._normalise_record(
                    {"period": period, "date": draw_date, "numbers": numbers}, lottery_code
                )
                if item:
                    results.append(item)
            except (ValueError, IndexError) as exc:
                logger.debug("解析500彩票网行失败: %s", exc)
        return results

    def _fetch_from_official_api(self, lottery_code: str, source_config: Dict,
                                 periods: int, offset: int = 0,
                                 start_period: str = None, end_period: str = None,
                                 start_date: str = None, end_date: str = None,
                                 limit: int = None) -> FetchResult:
        self._validate_count(periods, "periods")
        self._validate_count(offset, "offset", allow_zero=True)
        if limit is not None:
            self._validate_count(limit, "limit")
        start_date, end_date = self._date_filter(start_date, end_date)
        if start_period:
            start_period = self._validate_period(start_period)
        if end_period:
            end_period = self._validate_period(end_period)
        if start_period and end_period and start_period > end_period:
            raise ValueError("开始期号不能晚于结束期号")

        target = limit if limit is not None else periods
        needed = offset + target
        has_range = any((start_period, end_period, start_date, end_date))
        records = []
        provider = source_config["provider"]
        headers = {"Referer": source_config.get("referer", source_config["url"])}

        if provider == "china_welfare":
            params = dict(source_config.get("params", {}))
            params["issueCount"] = str(5000 if has_range else needed)
            response = self._make_request(source_config["url"], params=params, headers=headers)
            if response is None:
                raise RuntimeError("中国福彩网开奖接口请求失败")
            payload = response.json()
            if payload.get("state") != 0:
                raise RuntimeError(f"中国福彩网接口返回错误: {payload.get('message')}")
            records = self._parse_api_response(payload, lottery_code, None, source_config["name"])
        elif provider == "china_sports":
            page_no = 1
            while True:
                params = dict(source_config.get("params", {}))
                params.update({"pageSize": str(self.PAGE_SIZE), "pageNo": str(page_no)})
                if start_period:
                    params["startTerm"] = start_period[-5:]
                if end_period:
                    params["endTerm"] = end_period[-5:]
                response = self._make_request(source_config["url"], params=params, headers=headers)
                if response is None:
                    raise RuntimeError("中国体彩网开奖接口分页请求失败")
                payload = response.json()
                if not payload.get("success") or str(payload.get("errorCode")) != "0":
                    raise RuntimeError(f"中国体彩网接口返回错误: {payload.get('errorMessage')}")
                page_records = self._parse_api_response(payload, lottery_code, None, source_config["name"])
                if not page_records:
                    break
                records.extend(page_records)
                oldest = min(page_records, key=lambda item: item["period"])
                if start_period and oldest["period"] < start_period:
                    break
                if start_date and oldest.get("date") and oldest["date"] < start_date:
                    break
                if not has_range and len(records) >= needed:
                    break
                if len(page_records) < self.PAGE_SIZE:
                    break
                page_no += 1
        else:
            raise ValueError(f"不支持的官方接口提供方: {provider}")

        filtered = self._filter_records(
            records, offset=offset, limit=target, start_period=start_period,
            end_period=end_period, start_date=start_date, end_date=end_date,
        )
        if not has_range and len(filtered) < needed:
            raise RuntimeError("官方接口返回记录不足，拒绝返回不完整的新鲜数据")
        return FetchResult(filtered, source=source_config["name"], stale=False)

    def _fetch_from_api(self, lottery_code: str, source_config: Dict, periods: int,
                        offset: int = 0, start_period: str = None,
                        end_period: str = None, start_date: str = None,
                        end_date: str = None, limit: int = None) -> List[Dict]:
        self._validate_count(periods, "periods")
        self._validate_count(offset, "offset", allow_zero=True)
        if limit is not None:
            self._validate_count(limit, "limit")
        start_date, end_date = self._date_filter(start_date, end_date)
        if start_period:
            start_period = self._validate_period(start_period)
        if end_period:
            end_period = self._validate_period(end_period)
        params = dict(source_config.get("params", {}))
        target = limit if limit is not None else periods
        params["num"] = offset + target
        # 支持这些参数的来源会直接使用；不支持的来源仍由本地过滤/切片处理。
        if start_period:
            params["start"] = start_period
        if end_period:
            params["end"] = end_period
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        response = self._make_request(
            source_config["url"], method=source_config.get("method", "GET"),
            params=params, data=params if source_config.get("method") == "POST" else None,
        )
        if not response:
            return []
        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError):
            payload = None
        if payload is not None:
            # 先解析服务端返回的全部记录，再过滤和切片；提前按 offset+target
            # 截断会把范围过滤前的记录误当作最终分页位置。
            data = self._parse_api_response(payload, lottery_code, None,
                                            source_config["name"])
        else:
            data = self._parse_text_response(response.text, lottery_code, None)
        filtered = self._filter_records(
            data, offset=offset, limit=target, start_period=start_period,
            end_period=end_period, start_date=start_date, end_date=end_date,
        )
        return FetchResult(filtered, source=source_config["name"], stale=False)

    def _parse_api_response(self, data: Dict, lottery_code: str,
                            periods: Optional[int] = None,
                            source_name: str = "") -> List[Dict]:
        if not isinstance(data, dict):
            return []
        items = []
        if source_name == "中国福彩网官方开奖接口":
            items = data.get("result", [])
        elif source_name == "中国体彩网官方开奖接口":
            items = data.get("value", {}).get("list", [])
        else:
            items = data.get("result", [])
            if isinstance(items, dict):
                items = items.get("data", [])
        if not isinstance(items, list):
            return []
        results = []
        for item in items:
            try:
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("numbers"), (dict, list)):
                    numbers = item["numbers"]
                elif lottery_code == "shuangseqiu" and "red" in item and "blue" in item:
                    numbers = self._parse_opencode_format(
                        f"{item['red']},{item['blue']}", lottery_code)
                else:
                    raw = item.get("opencode") or item.get("number") or \
                        item.get("lotteryDrawResult") or item.get("code")
                    if isinstance(raw, dict):
                        numbers = raw
                    elif raw:
                        numbers = self._parse_opencode_format(str(raw), lottery_code)
                    else:
                        continue
                record = self._normalise_record({
                    "period": item.get("expect") or item.get("issue") or
                              item.get("code") or item.get("lotteryDrawNum"),
                    "date": item.get("opentime") or item.get("date") or
                            item.get("lotteryDrawTime"),
                    "numbers": numbers,
                }, lottery_code)
                if record:
                    results.append(record)
            except (ValueError, TypeError, AttributeError) as exc:
                logger.debug("解析API数据项失败: %s", exc)
            if periods is not None and len(results) >= periods:
                break
        return results

    def _parse_opencode_format(self, opencode: str, lottery_code: str) -> Dict:
        if isinstance(opencode, dict):
            return opencode
        clean = re.sub(r"[^\d,]+", ",", str(opencode))
        numbers = [int(x) for x in clean.split(",") if x.isdigit()]
        if lottery_code == "shuangseqiu" and len(numbers) == 7:
            return {"red_balls": numbers[:6], "blue_balls": numbers[6:]}
        if lottery_code == "daletou" and len(numbers) == 7:
            return {"front_area": numbers[:5], "back_area": numbers[5:]}
        return {}

    def _parse_number_string(self, number_string: str, lottery_code: str) -> Dict:
        return self._parse_opencode_format(number_string, lottery_code)

    def _parse_text_response(self, text: str, lottery_code: str,
                             periods: Optional[int] = None) -> List[Dict]:
        records = self._parse_500wan_text(text, lottery_code)
        return records if periods is None else records[:periods]

    def _parse_500wan_text(self, content: str, lottery_code: str) -> List[Dict]:
        pattern = r"(\d{7})\s+(\d{4}-\d{2}-\d{2})[^\d]+" + \
            r"[^\d]+".join([r"(\d{1,2})"] * 7)
        results = []
        for match in re.findall(pattern, content):
            record = self._normalise_record({
                "period": match[0], "date": match[1],
                "numbers": self._parse_opencode_format(",".join(match[2:]), lottery_code),
            }, lottery_code)
            if record:
                results.append(record)
        return results

    def _parse_history_page(self, html_content: str, lottery_code: str,
                            periods: int) -> List[Dict]:
        if not BS4_AVAILABLE:
            return []
        results = []
        for row in BeautifulSoup(html_content, "html.parser").find_all("tr"):
            cells = row.find_all(["td", "th"])
            if len(cells) < 9:
                continue
            try:
                record = self._normalise_record({
                    "period": cells[0].get_text(strip=True),
                    "date": cells[1].get_text(strip=True),
                    "numbers": self._parse_opencode_format(
                        ",".join(c.get_text(strip=True) for c in cells[2:9]), lottery_code
                    ),
                }, lottery_code)
                if record:
                    results.append(record)
            except ValueError:
                continue
            if len(results) >= periods:
                break
        return results

    @classmethod
    def _normalise_record(cls, record: Dict, lottery_code: str) -> Optional[Dict]:
        if not isinstance(record, dict):
            return None
        try:
            raw_period = str(record.get("period") or "").strip()
            if lottery_code == "daletou" and re.fullmatch(r"\d{5}", raw_period):
                raw_period = f"20{raw_period}"
            period = cls._validate_period(raw_period)
        except ValueError:
            return None
        numbers = record.get("numbers")
        if not isinstance(numbers, dict):
            return None
        if lottery_code == "shuangseqiu":
            groups = (("red_balls", numbers.get("red_balls", numbers.get("red")), 6, 33),
                      ("blue_balls", numbers.get("blue_balls", numbers.get("blue")), 1, 16))
        else:
            groups = (("front_area", numbers.get("front_area", numbers.get("front")), 5, 35),
                      ("back_area", numbers.get("back_area", numbers.get("back")), 2, 12))
        normalised = {}
        for key, values, count, maximum in groups:
            if not isinstance(values, (list, tuple)) or len(values) != count:
                return None
            try:
                parsed_values = []
                for value in values:
                    if isinstance(value, bool):
                        raise ValueError
                    if isinstance(value, int):
                        parsed_values.append(value)
                    elif isinstance(value, str) and value.strip().lstrip('+-').isdigit():
                        parsed_values.append(int(value.strip()))
                    else:
                        raise ValueError
                values = parsed_values
            except (ValueError, TypeError):
                return None
            if any(value < 1 or value > maximum for value in values):
                return None
            if len(set(values)) != count:
                return None
            normalised[key] = values
        return {"period": period, "date": cls._parse_date(record.get("date")),
                "numbers": normalised}

    @classmethod
    def _filter_records(cls, records: List[Dict], offset: int = 0, limit: int = None,
                        start_period: str = None, end_period: str = None,
                        start_date: str = None, end_date: str = None) -> List[Dict]:
        filtered = []
        for record in records:
            period = record.get("period", "")
            draw_date = record.get("date")
            if start_period and period < start_period:
                continue
            if end_period and period > end_period:
                continue
            if start_date and (not draw_date or draw_date < start_date):
                continue
            if end_date and draw_date and draw_date > end_date:
                continue
            if end_date and not draw_date:
                continue
            filtered.append(record)
        filtered.sort(key=lambda item: item["period"], reverse=True)
        return filtered[offset:offset + limit]

    def _make_request(self, url: str, method: str = "GET", headers: Dict = None,
                      data: Dict = None, params: Dict = None, **kwargs) -> Optional[requests.Response]:
        for attempt in range(self.max_retries):
            try:
                response = self.session.request(
                    method.upper(), url, headers=headers, data=data, params=params,
                    timeout=self.timeout, **kwargs,
                )
                response.raise_for_status()
                return response
            except requests.exceptions.RequestException as exc:
                logger.warning("请求失败 (尝试 %s/%s): %s", attempt + 1, self.max_retries, exc)
                if attempt < self.max_retries - 1:
                    time.sleep(attempt + 1)
        return None

    def _update_cache(self, lottery_type: str, data: List[Dict],
                      fetched_at: Optional[datetime] = None, stale: bool = False,
                      source: str = "unknown"):
        if source in {"demo", "simulator", "data_simulator"} or any(
            item.get("is_demo") or item.get("demo")
            or item.get("source") in {"demo", "simulator", "data_simulator"}
            for item in data
        ):
            raise ValueError("演示数据不得写入生产缓存")
        stamp = fetched_at or datetime.now(timezone.utc)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        effective_stale = bool(stale or self._is_stale(stamp))
        cached = FetchResult(copy.deepcopy(list(data)), fetched_at=stamp,
                             stale=effective_stale, source=source)
        # 列表元素也保留元数据，兼容只读取单条记录的调用方。
        for item in cached:
            item["fetched_at"] = stamp.isoformat()
            item["stale"] = effective_stale
        with self.lock:
            self.latest_data_cache[lottery_type] = cached
            self.cache_timestamp[lottery_type] = stamp
        return cached

    def _is_stale(self, fetched_at: datetime) -> bool:
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - fetched_at
        return age.total_seconds() >= self.cache_ttl_hours * 3600

    def _get_cached_data(self, lottery_type: str, periods: int, offset: int = 0,
                         start_period: str = None, end_period: str = None,
                         start_date: str = None, end_date: str = None) -> FetchResult:
        self._validate_count(periods, "periods")
        self._validate_count(offset, "offset", allow_zero=True)
        with self.lock:
            cached = self.latest_data_cache.get(lottery_type)
            if not cached:
                return FetchResult(stale=True, source="cache")
            values = self._filter_records(
                list(cached), offset=offset, limit=periods,
                start_period=start_period, end_period=end_period,
                start_date=start_date, end_date=end_date,
            )
            values = copy.deepcopy(values)
        stale = bool(cached.stale or self._is_stale(cached.fetched_at))
        for item in values:
            item["fetched_at"] = cached.fetched_at.isoformat()
            item["stale"] = stale
        return FetchResult(values, fetched_at=cached.fetched_at, stale=stale, source="cache")

    def _fetch_from_local_cache(self, lottery_code: str, periods: int,
                                offset: int = 0, **filters) -> List[Dict]:
        """只读内存缓存；不读取可能含演示数据的历史 JSON 文件。"""
        return self._get_cached_data(CODE_LOTTERIES[lottery_code], periods,
                                     offset=offset, **filters)

    def is_cache_valid(self, lottery_type: str, max_age_hours: int = 24) -> bool:
        with self.lock:
            stamp = self.cache_timestamp.get(lottery_type)
            cached = self.latest_data_cache.get(lottery_type)
            return bool(stamp and cached is not None and not cached.stale
                        and not self._is_stale(stamp)
                        and (datetime.now(timezone.utc) - stamp).total_seconds()
                        < max_age_hours * 3600)

    def clear_cache(self, lottery_type: Optional[str] = None):
        with self.lock:
            if lottery_type:
                self.latest_data_cache.pop(lottery_type, None)
                self.cache_timestamp.pop(lottery_type, None)
            else:
                self.latest_data_cache.clear()
                self.cache_timestamp.clear()

    def get_cache_status(self) -> Dict:
        with self.lock:
            now = datetime.now(timezone.utc)
            return {
                lottery_type: {
                    "data_count": len(cached),
                    "cache_time": cached.fetched_at.isoformat(),
                    "fetched_at": cached.fetched_at.isoformat(),
                    "age_hours": (now - cached.fetched_at).total_seconds() / 3600,
                    "stale": bool(cached.stale or self._is_stale(cached.fetched_at)),
                    "source": cached.source,
                }
                for lottery_type, cached in self.latest_data_cache.items()
            }

    def close(self):
        self.session.close()
