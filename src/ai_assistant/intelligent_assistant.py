"""
AI智能助手系统
提供自然语言交互、智能分析、决策支持等功能
"""

import json
import time
import re
import os
import logging
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Any, Optional, Tuple, Callable, Union
from dataclasses import dataclass, asdict
from enum import Enum
from datetime import datetime, timedelta
from abc import ABC, abstractmethod

try:
    import numpy as np
except ImportError:  # 核心助手不依赖 numpy；真实分析/预测模块会报告自身依赖
    np = None

try:
    import pandas as pd
except ImportError:
    pd = None

logger = logging.getLogger(__name__)

# OpenAI 兼容接口使用标准库 HTTP，无需安装 openai SDK；该标志仅保留旧接口语义。
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    openai = None

try:
    import torch
    from transformers import pipeline, AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
    TORCH_AVAILABLE = True
except ImportError as e:
    TRANSFORMERS_AVAILABLE = False
    TORCH_AVAILABLE = False
    pipeline = AutoTokenizer = AutoModel = torch = None
    logger.warning(f"Transformers/PyTorch导入失败: {e}")

try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    nltk = word_tokenize = sent_tokenize = stopwords = WordNetLemmatizer = None

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    spacy = None

logger = logging.getLogger(__name__)


class ConversationRole(Enum):
    """对话角色"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class IntentType(Enum):
    """意图类型"""
    ANALYSIS_REQUEST = "analysis_request"
    PREDICTION_REQUEST = "prediction_request"
    DATA_QUERY = "data_query"
    HELP_REQUEST = "help_request"
    CONFIGURATION = "configuration"
    EXPLANATION = "explanation"
    RECOMMENDATION = "recommendation"
    COMPARISON = "comparison"
    UNKNOWN = "unknown"


class ResponseType(Enum):
    """响应类型"""
    TEXT = "text"
    DATA = "data"
    CHART = "chart"
    ACTION = "action"
    MIXED = "mixed"


@dataclass
class ConversationMessage:
    """对话消息"""
    role: ConversationRole
    content: str
    timestamp: float
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['role'] = self.role.value
        return result


@dataclass
class UserIntent:
    """用户意图"""
    intent_type: IntentType
    confidence: float
    entities: Dict[str, Any]
    parameters: Dict[str, Any]
    context: Dict[str, Any]


@dataclass
class AssistantResponse:
    """助手响应"""
    response_type: ResponseType
    content: str
    data: Optional[Dict[str, Any]] = None
    actions: Optional[List[str]] = None
    confidence: float = 0.0
    metadata: Optional[Dict[str, Any]] = None


class NLPProcessor:
    """自然语言处理器"""

    def __init__(self):
        self.tokenizer = None
        self.lemmatizer = None
        self.nlp_model = None
        self.nltk_tokenizer_ready = NLTK_AVAILABLE
        self._initialize_nlp()

    def _initialize_nlp(self):
        """初始化可用的本地 NLP 工具，不自动下载模型或数据。"""
        self.sentiment_pipeline = None
        try:
            if SPACY_AVAILABLE:
                for model_name in ("zh_core_web_sm", "en_core_web_sm", "en_core_web_md"):
                    try:
                        self.nlp_model = spacy.load(model_name)
                        logger.info("SpaCy模型加载完成: %s", model_name)
                        break
                    except OSError:
                        continue
                if self.nlp_model is None:
                    logger.info("未安装 SpaCy 语言模型，使用本地规则处理")
        except Exception as e:
            logger.warning("SpaCy初始化失败，使用本地规则处理: %s", e)

    def preprocess_text(self, text: str) -> str:
        """文本预处理"""
        # 清理文本
        text = re.sub(r'[^\w\s\u4e00-\u9fff]', '', text)  # 保留中文、英文、数字
        text = text.strip().lower()

        return text

    def tokenize(self, text: str) -> List[str]:
        """分词"""
        if self.nlp_model:
            doc = self.nlp_model(text)
            return [token.text for token in doc if not token.is_punct and not token.is_space]
        elif NLTK_AVAILABLE and self.nltk_tokenizer_ready:
            try:
                return word_tokenize(text)
            except LookupError as exc:
                self.nltk_tokenizer_ready = False
                logger.warning("NLTK 分词资源缺失，回退本地空格分词: %s", exc)
                return text.split()
        else:
            return text.split()

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """提取实体"""
        entities = {
            'numbers': [],
            'dates': [],
            'models': [],
            'actions': [],
            'periods': []
        }

        # 数字提取
        numbers = re.findall(r'\d+', text)
        entities['numbers'] = numbers

        # 日期提取
        date_patterns = [
            r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',
            r'\d{1,2}[-/]\d{1,2}[-/]\d{4}',
            r'\d{4}年\d{1,2}月\d{1,2}日'
        ]
        for pattern in date_patterns:
            dates = re.findall(pattern, text)
            entities['dates'].extend(dates)

        # 模型名称提取
        model_keywords = ['随机森林', 'xgboost', 'lstm', '神经网络', '机器学习', '深度学习']
        for keyword in model_keywords:
            if keyword in text:
                entities['models'].append(keyword)

        # 动作提取
        action_keywords = ['预测', '分析', '查询', '比较', '推荐', '解释', '配置']
        for keyword in action_keywords:
            if keyword in text:
                entities['actions'].append(keyword)

        # 期号提取
        period_pattern = r'\d{4}\d{3}'
        periods = re.findall(period_pattern, text)
        entities['periods'] = periods

        return entities

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """情感分析"""
        if hasattr(self, 'sentiment_pipeline') and self.sentiment_pipeline:
            try:
                result = self.sentiment_pipeline(text)
                return {
                    'sentiment': result[0]['label'],
                    'confidence': result[0]['score']
                }
            except Exception as e:
                logger.warning(f"情感分析失败: {e}")

        # 简单的规则基础情感分析
        positive_words = ['好', '棒', '优秀', '满意', '喜欢', '赞', '不错']
        negative_words = ['差', '糟', '失望', '不满', '讨厌', '烂', '问题']

        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)

        if positive_count > negative_count:
            return {'sentiment': 'POSITIVE', 'confidence': 0.7}
        elif negative_count > positive_count:
            return {'sentiment': 'NEGATIVE', 'confidence': 0.7}
        else:
            return {'sentiment': 'NEUTRAL', 'confidence': 0.6}


class IntentClassifier:
    """意图分类器"""

    def __init__(self):
        self.intent_patterns = self._build_intent_patterns()

    def _build_intent_patterns(self) -> Dict[IntentType, List[str]]:
        """构建意图模式"""
        return {
            IntentType.ANALYSIS_REQUEST: [
                '分析', '统计', '趋势', '频率', '规律', '模式', '特征'
            ],
            IntentType.PREDICTION_REQUEST: [
                '预测', '预报', '推测', '估计', '预估', '下期', '下一期'
            ],
            IntentType.DATA_QUERY: [
                '查询', '查看', '显示', '数据', '历史', '记录', '结果'
            ],
            IntentType.HELP_REQUEST: [
                '帮助', '如何', '怎么', '什么', '为什么', '说明', '教程'
            ],
            IntentType.CONFIGURATION: [
                '设置', '配置', '调整', '修改', '参数', '选项', '偏好'
            ],
            IntentType.EXPLANATION: [
                '解释', '说明', '原理', '为什么', '如何工作', '机制'
            ],
            IntentType.RECOMMENDATION: [
                '推荐', '建议', '推荐', '最好', '最佳', '优化', '改进'
            ],
            IntentType.COMPARISON: [
                '比较', '对比', '差异', '区别', '哪个好', '优劣'
            ]
        }

    def classify_intent(self, text: str, entities: Dict[str, List[str]]) -> UserIntent:
        """分类用户意图"""
        text_lower = text.lower()

        # 计算每个意图的匹配分数
        intent_scores = {}

        for intent_type, keywords in self.intent_patterns.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1

            # 根据实体信息调整分数
            if intent_type == IntentType.PREDICTION_REQUEST and entities['actions']:
                if '预测' in entities['actions']:
                    score += 2

            if intent_type == IntentType.DATA_QUERY and entities['numbers']:
                score += 1

            intent_scores[intent_type] = score

        # 找到最高分的意图
        best_intent = max(intent_scores.items(), key=lambda x: x[1])

        if best_intent[1] == 0:
            intent_type = IntentType.UNKNOWN
            confidence = 0.1
        else:
            intent_type = best_intent[0]
            confidence = min(0.9, best_intent[1] / len(self.intent_patterns[intent_type]))

        # 提取参数
        parameters = self._extract_parameters(text_lower, entities, intent_type)

        return UserIntent(
            intent_type=intent_type,
            confidence=confidence,
            entities=entities,
            parameters=parameters,
            context={'original_text': text}
        )

    def _extract_parameters(self, text: str, entities: Dict[str, List[str]],
                          intent_type: IntentType) -> Dict[str, Any]:
        """提取参数"""
        parameters = {}
        if '双色球' in text:
            parameters['lottery_type'] = '双色球'
        elif '大乐透' in text:
            parameters['lottery_type'] = '大乐透'

        if intent_type == IntentType.PREDICTION_REQUEST:
            # 提取预测相关参数
            if '下期' in text or '下一期' in text:
                parameters['target'] = 'next_period'

            if entities['numbers']:
                parameters['numbers'] = entities['numbers']

            if '双色球' in text:
                parameters['lottery_type'] = '双色球'
            elif '大乐透' in text:
                parameters['lottery_type'] = '大乐透'

        elif intent_type == IntentType.ANALYSIS_REQUEST:
            # 提取分析相关参数
            if '频率' in text:
                parameters['analysis_type'] = 'frequency'
            elif '趋势' in text:
                parameters['analysis_type'] = 'trend'
            elif '相关' in text:
                parameters['analysis_type'] = 'correlation'

            if entities['numbers']:
                parameters['period_count'] = int(entities['numbers'][0]) if entities['numbers'] else 30

        elif intent_type == IntentType.DATA_QUERY:
            # 提取查询相关参数
            if entities['periods']:
                parameters['periods'] = entities['periods']

            if entities['dates']:
                parameters['dates'] = entities['dates']

        return parameters


class KnowledgeBase:
    """知识库"""

    def __init__(self):
        self.knowledge = self._build_knowledge_base()

    def _build_knowledge_base(self) -> Dict[str, Any]:
        """构建知识库"""
        return {
            'lottery_info': {
                '双色球': {
                    'description': '双色球是中国福利彩票的一种，由红球和蓝球组成',
                    'red_balls': {'range': '1-33', 'count': 6},
                    'blue_balls': {'range': '1-16', 'count': 1},
                    'draw_frequency': '每周二、四、日开奖'
                },
                '大乐透': {
                    'description': '大乐透是中国体育彩票的一种',
                    'front_area': {'range': '1-35', 'count': 5},
                    'back_area': {'range': '1-12', 'count': 2},
                    'draw_frequency': '每周一、三、六开奖'
                }
            },
            'analysis_methods': {
                '频率分析': '统计每个号码在历史开奖中出现的次数',
                '趋势分析': '分析号码出现的时间趋势和周期性',
                '相关性分析': '分析不同号码之间的关联关系',
                '模式识别': '识别开奖号码中的特定模式'
            },
            'prediction_models': {
                '随机森林': '基于决策树的集成学习算法',
                'XGBoost': '梯度提升决策树算法',
                'LSTM': '长短期记忆神经网络，适合时序数据',
                '量子算法': '需依赖真实量子后端；本系统未实现时不会宣称量子优势'
            },
            'common_questions': {
                '如何提高预测准确率': [
                    '增加历史数据量',
                    '使用多种模型集成',
                    '考虑更多特征维度',
                    '定期更新模型参数'
                ],
                '哪个模型最好': [
                    '没有绝对最好的模型',
                    '建议使用集成方法',
                    '根据数据特点选择',
                    '定期评估模型性能'
                ]
            }
        }

    def search_knowledge(self, query: str) -> List[Dict[str, Any]]:
        """搜索知识库"""
        results = []
        query_lower = query.lower()

        # 搜索彩票信息
        for lottery_type, info in self.knowledge['lottery_info'].items():
            if lottery_type in query_lower or info['description'] in query_lower:
                results.append({
                    'type': 'lottery_info',
                    'title': lottery_type,
                    'content': info,
                    'relevance': 0.9
                })

        # 搜索分析方法
        for method, description in self.knowledge['analysis_methods'].items():
            if any(keyword in query_lower for keyword in method.lower().split()):
                results.append({
                    'type': 'analysis_method',
                    'title': method,
                    'content': description,
                    'relevance': 0.8
                })

        # 搜索预测模型
        for model, description in self.knowledge['prediction_models'].items():
            if model.lower() in query_lower:
                results.append({
                    'type': 'prediction_model',
                    'title': model,
                    'content': description,
                    'relevance': 0.8
                })

        # 搜索常见问题
        for question, answers in self.knowledge['common_questions'].items():
            if any(keyword in query_lower for keyword in question.lower().split()):
                results.append({
                    'type': 'faq',
                    'title': question,
                    'content': answers,
                    'relevance': 0.7
                })

        # 按相关性排序
        results.sort(key=lambda x: x['relevance'], reverse=True)

        return results


class AssistantServices:
    """真实数据、分析和模型服务；所有依赖延迟加载并显式报告失败。"""

    def __init__(self, database_adapter=None, data_fetcher=None,
                 analysis_engine=None, model_manager=None, llm_timeout: float = 30.0):
        self.database_adapter = database_adapter
        self.data_fetcher = data_fetcher
        self.analysis_engine = analysis_engine
        self.model_manager = model_manager
        self.llm_timeout = llm_timeout
        self._database_error = None
        self._fetcher_error = None
        self._analysis_error = None
        self._model_error = None

    def _get_database(self):
        if self.database_adapter is None and self._database_error is None:
            try:
                try:
                    from ..core.database_adapter import DatabaseAdapter
                except ImportError:
                    from core.database_adapter import DatabaseAdapter
                self.database_adapter = DatabaseAdapter()
            except Exception as exc:
                self._database_error = str(exc)
                logger.warning("数据库适配器初始化失败: %s", exc)
        return self.database_adapter

    def _get_fetcher(self):
        if self.data_fetcher is None and self._fetcher_error is None:
            try:
                try:
                    from ..realtime.data_fetcher import DataFetcher
                except ImportError:
                    from realtime.data_fetcher import DataFetcher
                self.data_fetcher = DataFetcher()
            except Exception as exc:
                self._fetcher_error = str(exc)
                logger.warning("数据获取器初始化失败: %s", exc)
        return self.data_fetcher

    def _get_analysis(self):
        if self.analysis_engine is None and self._analysis_error is None:
            try:
                try:
                    from ..analysis.lottery_analysis import LotteryAnalysis
                except ImportError:
                    from analysis.lottery_analysis import LotteryAnalysis
                db = self._get_database()
                manager = getattr(db, 'db_manager', db)
                self.analysis_engine = LotteryAnalysis(manager)
            except Exception as exc:
                self._analysis_error = str(exc)
                logger.warning(" LotteryAnalysis 初始化失败: %s", exc)
        return self.analysis_engine

    def _get_model_manager(self):
        if self.model_manager is None and self._model_error is None:
            try:
                try:
                    from ..ml.model_manager import ModelManager
                except ImportError:
                    from ml.model_manager import ModelManager
                models_dir = os.environ.get('LOTTERY_MODELS_DIR', 'models')
                self.model_manager = ModelManager(models_dir=models_dir)
                self.model_manager.auto_load_models()
            except Exception as exc:
                self._model_error = str(exc)
                logger.warning("ModelManager 初始化失败: %s", exc)
        return self.model_manager

    @staticmethod
    def _normalise_record(record: Dict[str, Any], lottery_type: str) -> Optional[Dict[str, Any]]:
        """将项目支持的数据格式统一并校验，拒绝不完整或伪造结构。"""
        if not isinstance(record, dict) or not record.get('period'):
            return None
        numbers = record.get('numbers', {})
        if isinstance(numbers, str):
            try:
                numbers = json.loads(numbers)
            except (TypeError, ValueError):
                return None
        if not isinstance(numbers, dict):
            return None

        def as_list(value):
            if isinstance(value, str):
                return [int(x.strip()) for x in value.split(',') if x.strip().isdigit()]
            if isinstance(value, (list, tuple)):
                try:
                    return [int(x) for x in value]
                except (TypeError, ValueError):
                    return None
            return None

        if lottery_type == '双色球':
            red = as_list(numbers.get('red', numbers.get('red_balls')))
            blue = as_list(numbers.get('blue', numbers.get('blue_balls')))
            valid = (red is not None and blue is not None and len(red) == 6 and len(blue) == 1
                     and len(set(red)) == 6 and all(1 <= n <= 33 for n in red)
                     and all(1 <= n <= 16 for n in blue))
        else:
            front = as_list(numbers.get('front', numbers.get('front_area')))
            back = as_list(numbers.get('back', numbers.get('back_area')))
            valid = (front is not None and back is not None and len(front) == 5 and len(back) == 2
                     and len(set(front)) == 5 and len(set(back)) == 2
                     and all(1 <= n <= 35 for n in front) and all(1 <= n <= 12 for n in back))
        if not valid:
            return None
        if lottery_type == '双色球':
            normalised = {'red_balls': red, 'blue_balls': blue}
        else:
            normalised = {'front_area': front, 'back_area': back}
        return {'period': str(record['period']), 'date': record.get('date', ''),
                'numbers': normalised}

    @staticmethod
    def _normalise_dates(dates: List[str]) -> List[str]:
        normalised = []
        for value in dates:
            text = str(value).strip()
            for date_format in ('%Y-%m-%d', '%Y/%m/%d', '%Y年%m月%d日', '%m-%d-%Y', '%m/%d/%Y'):
                try:
                    normalised.append(datetime.strptime(text, date_format).date().isoformat())
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f"无法识别日期: {text}")
        return sorted(set(normalised))

    @staticmethod
    def _query_filtered_history(manager, lottery_type: str, limit: int,
                                periods: List[str], dates: List[str]) -> List[Dict[str, Any]]:
        conditions = ["lottery_type = ?"]
        params: List[Any] = [lottery_type]
        if periods:
            placeholders = ','.join('?' for _ in periods)
            conditions.append(f"period IN ({placeholders})")
            params.extend(periods)
        if dates:
            placeholders = ','.join('?' for _ in dates)
            conditions.append(f"draw_date IN ({placeholders})")
            params.extend(dates)
        params.append(limit)
        conn = manager.get_connection()
        cursor = None
        try:
            cursor = conn.execute(f'''
                SELECT period, draw_date, numbers FROM lottery_history
                WHERE {' AND '.join(conditions)}
                ORDER BY period DESC LIMIT ?
            ''', params)
            return [{
                'period': row['period'], 'date': row['draw_date'],
                'numbers': json.loads(row['numbers']),
            } for row in cursor]
        finally:
            if cursor is not None:
                cursor.close()
            conn.close()

    def load_history(self, lottery_type: str, limit: int = 100,
                     periods: Optional[List[str]] = None,
                     dates: Optional[List[str]] = None) -> Dict[str, Any]:
        """优先数据库；无真实记录时才使用 DataFetcher。"""
        if lottery_type not in ('双色球', '大乐透'):
            raise ValueError('仅支持双色球或大乐透')
        if limit <= 0:
            raise ValueError('查询期数必须为正整数')
        periods = sorted(set(periods or []))
        dates = self._normalise_dates(dates or [])
        records, source, errors = [], 'database', []
        db = self._get_database()
        manager = getattr(db, 'db_manager', db)
        if manager is not None:
            try:
                if periods or dates:
                    raw = self._query_filtered_history(manager, lottery_type, limit, periods, dates)
                else:
                    raw = manager.get_lottery_history(lottery_type, limit=limit)
                records = [r for r in (self._normalise_record(r, lottery_type) for r in raw) if r]
            except Exception as exc:
                errors.append(f'数据库查询失败: {exc}')

        def matches(record):
            return ((not periods or record['period'] in set(periods))
                    and (not dates or record.get('date') in set(dates)))

        records = [record for record in records if matches(record)]
        if not records:
            fetcher = self._get_fetcher()
            if fetcher is None:
                errors.append('DataFetcher 不可用且数据库无匹配有效记录')
            else:
                try:
                    if periods:
                        raw = []
                        for period in periods:
                            raw.extend(fetcher.get_historical_data(lottery_type, period, period))
                    elif dates:
                        raw = fetcher.get_historical_data(lottery_type, dates[0], dates[-1])
                    else:
                        raw = fetcher.get_latest_data(lottery_type, limit)
                    records = [r for r in (self._normalise_record(r, lottery_type) for r in raw)
                               if r and matches(r)]
                    source = 'DataFetcher'
                except Exception as exc:
                    errors.append(f'DataFetcher 获取失败: {exc}')
        return {'records': records[:limit], 'source': source, 'errors': errors}

    def predict(self, lottery_type: str, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        manager = self._get_model_manager()
        if manager is None:
            detail = self._model_error or 'ModelManager 依赖不可用'
            raise RuntimeError(f'无法使用真实预测模型: {detail}')
        result = manager.smart_ensemble_predict(lottery_type, history)
        if not isinstance(result, dict) or not result.get('success'):
            raise RuntimeError(str(result.get('error', '真实模型未返回成功结果')
                                   if isinstance(result, dict) else '真实模型返回格式无效'))
        return result

    def analyze(self, lottery_type: str, history: List[Dict[str, Any]]) -> Dict[str, Any]:
        engine = self._get_analysis()
        if engine is None:
            detail = self._analysis_error or 'LotteryAnalysis 依赖不可用'
            raise RuntimeError(f'无法执行真实历史分析: {detail}')
        # LotteryAnalysis 的既有接口使用逗号分隔字符串；ModelManager 使用列表。
        analysis_history = []
        for record in history:
            item = {**record, 'numbers': dict(record.get('numbers', {}))}
            numbers = item['numbers']
            if lottery_type == '双色球':
                numbers['red'] = ','.join(map(str, numbers.get('red_balls', [])))
                numbers['blue'] = ','.join(map(str, numbers.get('blue_balls', [])))
            else:
                numbers['front'] = ','.join(map(str, numbers.get('front_area', [])))
                numbers['back'] = ','.join(map(str, numbers.get('back_area', [])))
            analysis_history.append(item)
        result = engine.analyze_lottery_data(lottery_type, analysis_history)
        if not isinstance(result, dict) or result.get('error') or not result.get('data_count'):
            raise RuntimeError(str(result.get('error', '分析未产生有效结果')
                                   if isinstance(result, dict) else '分析返回格式无效'))
        # 分析模块自评的 confidence_score 不是中奖率，也不作为助手意图置信度。
        result.pop('confidence_score', None)
        return result

    @staticmethod
    def api_configuration() -> Dict[str, Any]:
        key = os.environ.get('OPENAI_API_KEY') or os.environ.get('YUNWU_API_KEY')
        key = key.strip() if isinstance(key, str) else None
        base_url = (os.environ.get('OPENAI_BASE_URL') or os.environ.get('OPENAI_API_BASE')
                    or os.environ.get('YUNWU_BASE_URL') or os.environ.get('YUNWU_API_BASE')
                    or 'https://api.openai.com/v1').strip()
        model = (os.environ.get('OPENAI_MODEL') or os.environ.get('YUNWU_MODEL')
                 or 'gpt-4o-mini')
        return {'configured': bool(key), 'key': key, 'base_url': base_url, 'model': model}

    def complete(self, system_prompt: str, user_message: str) -> str:
        """调用 OpenAI 兼容 chat/completions；每次请求都有超时且不重试。"""
        config = self.api_configuration()
        if not config['configured']:
            raise RuntimeError('未配置 OPENAI_API_KEY 或 YUNWU_API_KEY')
        base = config['base_url'].rstrip('/')
        if not base.endswith('/chat/completions'):
            base += '/chat/completions'
        parsed = urllib.parse.urlparse(base)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ValueError('OpenAI 兼容 base URL 无效')
        payload = json.dumps({
            'model': config['model'],
            'messages': [{'role': 'system', 'content': system_prompt},
                         {'role': 'user', 'content': user_message}],
            'temperature': 0.2,
        }).encode('utf-8')
        request = urllib.request.Request(base, data=payload, method='POST', headers={
            'Authorization': f"Bearer {config['key']}",
            'Content-Type': 'application/json',
        })
        try:
            with urllib.request.urlopen(request, timeout=self.llm_timeout) as response:
                data = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'远程 API HTTP 错误 {exc.code}') from exc
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise RuntimeError(f'远程 API 请求失败: {exc}') from exc
        try:
            content = data['choices'][0]['message']['content']
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError('远程 API 响应缺少 choices[0].message.content') from exc
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError('远程 API 未返回文本')
        return content.strip()


class ResponseGenerator:
    """响应生成器：预测/分析/查询只使用真实服务结果。"""

    def __init__(self, knowledge_base: KnowledgeBase, services: Optional[AssistantServices] = None):
        self.knowledge_base = knowledge_base
        self.services = services or AssistantServices()
        self.response_templates = self._build_response_templates()

    def _metadata(self, intent: UserIntent, mode: str, **extra) -> Dict[str, Any]:
        llm_mode = ('openai_compatible_api_available'
                    if self.services.api_configuration()['configured'] else 'local_rules')
        return {'intent_type': intent.intent_type.value, 'mode': mode,
                'confidence_semantics': 'intent_recognition_only',
                'llm_mode': llm_mode, **extra}

    def _failure(self, intent: UserIntent, message: str, mode: str = 'local_rules') -> AssistantResponse:
        return AssistantResponse(
            response_type=ResponseType.TEXT,
            content=f"操作失败：{message}\n\n未生成预测号码或分析数据。",
            data={'success': False, 'error': message},
            confidence=intent.confidence,
            metadata=self._metadata(intent, mode, success=False),
        )

    def _general_response(self, intent: UserIntent, local_content: str) -> AssistantResponse:
        """通用问答使用真实 API；无 key 或请求失败时明确标记本地规则模式。"""
        mode = 'local_rules'
        content = local_content + '\n\n当前未配置 OPENAI_API_KEY/YUNWU_API_KEY，使用本地规则模式。'
        if self.services.api_configuration()['configured']:
            try:
                content = self.services.complete(
                    '你是彩票系统的诚实助手。不得虚构开奖数据、模型输出或中奖概率；'
                    '不得声称量子优势，不得自行生成或推荐彩票号码。'
                    '号码预测必须由本地真实模型完成。区分事实、解释和不确定性。',
                    intent.context.get('original_text', ''),
                )
                mode = 'openai_compatible_api'
            except Exception as exc:
                logger.warning("OpenAI 兼容 API 调用失败: %s", exc)
                content = (local_content + f'\n\n远程 API 调用失败，已明确回退到本地规则模式：{exc}')
        return AssistantResponse(
            response_type=ResponseType.TEXT, content=content,
            confidence=intent.confidence,
            metadata=self._metadata(intent, mode),
        )

    def _build_response_templates(self) -> Dict[IntentType, Dict[str, str]]:
        """构建响应模板"""
        return {
            IntentType.ANALYSIS_REQUEST: {
                'greeting': '我来为您进行数据分析。',
                'processing': '正在分析历史数据...',
                'result': '分析结果如下：',
                'suggestion': '基于分析结果，我建议：'
            },
            IntentType.PREDICTION_REQUEST: {
                'greeting': '我来为您进行预测分析。',
                'processing': '正在运行预测模型...',
                'result': '预测结果如下：',
                'intent_confidence': '意图识别置信度：',
                'warning': '请注意：彩票预测仅供参考，不保证准确性。'
            },
            IntentType.DATA_QUERY: {
                'greeting': '我来帮您查询数据。',
                'processing': '正在检索数据...',
                'result': '查询结果：',
                'empty': '抱歉，没有找到相关数据。'
            },
            IntentType.HELP_REQUEST: {
                'greeting': '我很乐意为您提供帮助。',
                'explanation': '让我来解释一下：',
                'guidance': '您可以尝试：'
            },
            IntentType.EXPLANATION: {
                'greeting': '让我来解释这个概念。',
                'details': '详细说明：',
                'example': '举个例子：'
            }
        }

    def generate_response(self, intent: UserIntent,
                         context: Optional[Dict[str, Any]] = None) -> AssistantResponse:
        """生成响应"""
        intent_type = intent.intent_type

        text = intent.context.get('original_text', '')
        requests_numbers = intent.intent_type == IntentType.RECOMMENDATION and any(
            keyword in text for keyword in ('号码', '选号', '胆码', '下期', '下一期'))
        if intent_type == IntentType.PREDICTION_REQUEST or requests_numbers:
            return self._generate_prediction_response(intent, context)
        elif intent_type == IntentType.ANALYSIS_REQUEST:
            return self._generate_analysis_response(intent, context)
        elif intent_type == IntentType.DATA_QUERY:
            return self._generate_query_response(intent, context)
        elif intent_type == IntentType.HELP_REQUEST:
            return self._generate_help_response(intent, context)
        elif intent_type == IntentType.EXPLANATION:
            return self._generate_explanation_response(intent, context)
        else:
            return self._generate_default_response(intent, context)

    def _generate_prediction_response(self, intent: UserIntent,
                                      context: Optional[Dict[str, Any]]) -> AssistantResponse:
        """使用 ModelManager 中已训练的真实模型；无数据/模型时明确失败。"""
        lottery_type = intent.parameters.get('lottery_type', '双色球')
        try:
            loaded = self.services.load_history(lottery_type, limit=200)
            history = loaded['records']
            if not history:
                detail = '；'.join(loaded['errors']) or '数据库和 DataFetcher 均无有效开奖记录'
                return self._failure(intent, f'没有可用的真实历史数据（{detail}）')
            prediction = self.services.predict(lottery_type, history)
            red = prediction.get('red_balls')
            blue = prediction.get('blue_balls')
            if not isinstance(red, list) or not isinstance(blue, list) or not red or not blue:
                return self._failure(intent, '真实模型未返回有效号码字段')
            try:
                red_numbers, blue_numbers = [int(n) for n in red], [int(n) for n in blue]
            except (TypeError, ValueError):
                return self._failure(intent, '真实模型返回了非整数号码')
            if lottery_type == '双色球':
                valid = (len(red_numbers) == 6 and len(set(red_numbers)) == 6
                         and all(1 <= n <= 33 for n in red_numbers)
                         and len(blue_numbers) == 1 and all(1 <= n <= 16 for n in blue_numbers))
            else:
                valid = (len(red_numbers) == 5 and len(set(red_numbers)) == 5
                         and all(1 <= n <= 35 for n in red_numbers)
                         and len(blue_numbers) == 2 and len(set(blue_numbers)) == 2
                         and all(1 <= n <= 12 for n in blue_numbers))
            if not valid:
                return self._failure(intent, '真实模型返回的号码不符合彩票规则')
            red, blue = red_numbers, blue_numbers
            model_confidence = prediction.get('confidence')
            data = {
                'success': True,
                'lottery_type': lottery_type,
                'predicted_numbers': {'red': red, 'blue': blue},
                'model_name': prediction.get('model_name', prediction.get('model_key')),
                'models_used': prediction.get('models_used'),
                'history_periods': len(history),
                'history_source': loaded['source'],
                'model_confidence_not_win_probability': model_confidence,
                'disclaimer': '模型输出不保证中奖；response.confidence 仅表示意图识别置信度。',
            }
            if lottery_type == '双色球':
                numbers_text = f"红球：{' '.join(map(str, red))}\n蓝球：{' '.join(map(str, blue))}"
            else:
                numbers_text = f"前区：{' '.join(map(str, red))}\n后区：{' '.join(map(str, blue))}"
            content = (f"真实模型预测结果（{data['model_name']}）：\n{numbers_text}\n\n"
                       f"使用真实历史记录 {len(history)} 期，来源：{loaded['source']}。\n"
                       '模型自评置信度不是中奖率；助手置信度仅表示意图识别。彩票结果不可保证。')
            return AssistantResponse(
                response_type=ResponseType.MIXED, content=content, data=data,
                confidence=intent.confidence,
                metadata=self._metadata(intent, 'real_model', success=True),
            )
        except Exception as exc:
            logger.warning("真实模型预测失败: %s", exc)
            return self._failure(intent, str(exc), mode='real_model_unavailable')

    def _generate_analysis_response(self, intent: UserIntent,
                                    context: Optional[Dict[str, Any]]) -> AssistantResponse:
        """调用 LotteryAnalysis，展示真实历史计算结果。"""
        lottery_type = intent.parameters.get('lottery_type', '双色球')
        period_count = intent.parameters.get('period_count', 100)
        try:
            period_count = max(1, min(2000, int(period_count)))
        except (TypeError, ValueError):
            return self._failure(intent, '分析期数必须是整数')
        try:
            loaded = self.services.load_history(lottery_type, limit=period_count)
            history = loaded['records']
            if not history:
                detail = '；'.join(loaded['errors']) or '数据库和 DataFetcher 均无有效开奖记录'
                return self._failure(intent, f'没有可分析的真实历史数据（{detail}）')
            analysis = self.services.analyze(lottery_type, history)
            requested = intent.parameters.get('analysis_type', 'frequency')
            key_map = {'frequency': 'frequency_analysis', 'trend': 'trend_analysis',
                       'correlation': 'correlation_analysis'}
            selected_key = key_map.get(requested)
            if selected_key:
                if selected_key not in analysis or analysis[selected_key].get('error'):
                    return self._failure(intent, str(analysis.get(selected_key, {}).get('error',
                                                       f'{requested} 分析未产生结果')))
                results = {selected_key: analysis[selected_key]}
            else:
                results = {k: v for k, v in analysis.items()
                           if k.endswith('_analysis') and isinstance(v, dict) and not v.get('error')}
                if not results:
                    return self._failure(intent, 'LotteryAnalysis 未产生任何有效分析项')
            data = {'success': True, 'lottery_type': lottery_type,
                    'analysis_type': requested, 'period_count': len(history),
                    'history_source': loaded['source'], 'results': results,
                    'disclaimer': '历史统计不代表未来中奖概率。'}
            content = (f"LotteryAnalysis 真实分析结果：\n"
                       f"彩票类型：{lottery_type}；分析类型：{requested}；"
                       f"实际使用 {len(history)} 期记录（{loaded['source']}）。\n\n"
                       f"{json.dumps(results, ensure_ascii=False, indent=2, default=str)}\n\n"
                       '以上是历史描述统计，不保证未来结果。')
            return AssistantResponse(
                response_type=ResponseType.MIXED, content=content, data=data,
                confidence=intent.confidence,
                metadata=self._metadata(intent, 'real_analysis', success=True),
            )
        except Exception as exc:
            logger.warning("真实历史分析失败: %s", exc)
            return self._failure(intent, str(exc), mode='real_analysis_unavailable')

    def _generate_query_response(self, intent: UserIntent,
                                 context: Optional[Dict[str, Any]]) -> AssistantResponse:
        """只查询真实数据库/DataFetcher 记录。"""
        lottery_type = intent.parameters.get('lottery_type', '双色球')
        periods = intent.entities.get('periods', [])
        dates = intent.entities.get('dates', [])
        limit = max(10, len(periods))
        try:
            loaded = self.services.load_history(lottery_type, limit=limit,
                                                periods=periods, dates=dates)
            records = loaded['records']
            if not records:
                message = ('没有找到匹配的真实开奖记录。' if not periods and not dates
                           else '没有找到指定期号或日期的真实开奖记录。')
                if loaded['errors']:
                    message += ' ' + '；'.join(loaded['errors'])
                return self._failure(intent, message)
            lines = []
            for record in records:
                numbers = record['numbers']
                if lottery_type == '双色球':
                    num_text = (f"红球 {' '.join(map(str, numbers['red_balls']))}，"
                                f"蓝球 {' '.join(map(str, numbers['blue_balls']))}")
                else:
                    num_text = (f"前区 {' '.join(map(str, numbers['front_area']))}，"
                                f"后区 {' '.join(map(str, numbers['back_area']))}")
                lines.append(f"{record['period']}期（{record.get('date') or '日期未提供'}）：{num_text}")
            data = {'success': True, 'query_type': 'historical_data',
                    'lottery_type': lottery_type, 'results': records,
                    'history_source': loaded['source']}
            return AssistantResponse(
                response_type=ResponseType.DATA,
                content='真实开奖记录（' + loaded['source'] + '）：\n' + '\n'.join(lines),
                data=data, confidence=intent.confidence,
                metadata=self._metadata(intent, 'real_data_query', success=True),
            )
        except Exception as exc:
            logger.warning("真实数据查询失败: %s", exc)
            return self._failure(intent, str(exc), mode='real_data_query_unavailable')

    def _generate_help_response(self, intent: UserIntent,
                              context: Optional[Dict[str, Any]]) -> AssistantResponse:
        """生成帮助响应"""
        templates = self.response_templates[IntentType.HELP_REQUEST]

        # 搜索知识库
        query = intent.context.get('original_text', '')
        knowledge_results = self.knowledge_base.search_knowledge(query)

        content = f"{templates['greeting']}\n\n"

        if knowledge_results:
            content += f"{templates['explanation']}\n"
            for result in knowledge_results[:3]:  # 显示前3个结果
                content += f"\n📌 {result['title']}：\n"
                if isinstance(result['content'], dict):
                    for key, value in result['content'].items():
                        content += f"  • {key}：{value}\n"
                elif isinstance(result['content'], list):
                    for item in result['content']:
                        content += f"  • {item}\n"
                else:
                    content += f"  {result['content']}\n"
        else:
            content += "我可以帮您：\n"
            content += "• 使用已训练模型预测（无模型时明确失败）\n"
            content += "• 使用 LotteryAnalysis 分析真实历史数据\n"
            content += "• 查询真实开奖记录\n"
            content += "• 解释算法及其局限性\n"

        content += f"\n{templates['guidance']}\n"
        content += "• 说\"预测双色球下期号码\"\n"
        content += "• 说\"分析最近30期的频率\"\n"
        content += "• 说\"查询2024001期开奖结果\"\n"

        return self._general_response(intent, content)

    def _generate_explanation_response(self, intent: UserIntent,
                                     context: Optional[Dict[str, Any]]) -> AssistantResponse:
        """解释概念；不声称未经验证的预测或量子能力。"""
        text = intent.context.get('original_text', '')
        content = '概念说明：\n'
        if '随机森林' in text:
            content += ('随机森林通过多棵决策树集成进行回归或分类。它只能学习历史数据中的统计关系，'
                        '不能保证随机彩票开奖的可预测性，也不提供中奖概率保证。')
        elif '量子' in text:
            content += ('量子算法必须由真实量子线路和后端执行。经典随机搜索或模拟退火不是量子计算；'
                        '没有真实实现或缺少 Qiskit 时，本系统会明确报错或标记 classical_fallback，'
                        '不会宣称量子优势。当前 QAOA 和通用量子 Grover oracle 未实现。')
        elif '置信度' in text:
            content += ('助手的 confidence 仅表示规则对用户意图的识别置信度，不是预测准确率或中奖率。'
                        '模型自评分和历史分析统计也不能证明未来开奖结果。')
        else:
            content += ('我可以解释随机森林、频率分析、模拟退火以及量子/经典算法的区别。'
                        '预测、分析和查询操作必须使用真实数据、真实模型或真实分析模块。')
        return self._general_response(intent, content)

    def _generate_default_response(self, intent: UserIntent,
                                 context: Optional[Dict[str, Any]]) -> AssistantResponse:
        """生成默认响应"""
        content = "抱歉，我没有完全理解您的问题。\n\n"
        content += "您可以尝试这样问我：\n"
        content += "• \"预测双色球下期号码\"\n"
        content += "• \"分析最近50期的号码频率\"\n"
        content += "• \"查询2024001期的开奖结果\"\n"
        content += "• \"解释什么是随机森林算法\"\n"
        content += "• \"如何提高预测准确率\"\n\n"
        content += "如果您需要更多帮助，请说\"帮助\"。"

        return self._general_response(intent, content)


class ConversationManager:
    """对话管理器"""

    def __init__(self):
        self.conversations = {}  # session_id -> messages
        self.max_history = 50    # 最大历史记录数

    def add_message(self, session_id: str, message: ConversationMessage):
        """添加消息"""
        if session_id not in self.conversations:
            self.conversations[session_id] = []

        self.conversations[session_id].append(message)

        # 限制历史记录长度
        if len(self.conversations[session_id]) > self.max_history:
            self.conversations[session_id] = self.conversations[session_id][-self.max_history:]

    def get_conversation_history(self, session_id: str, limit: int = 10) -> List[ConversationMessage]:
        """获取对话历史"""
        if session_id not in self.conversations:
            return []

        return self.conversations[session_id][-limit:]

    def get_context(self, session_id: str) -> Dict[str, Any]:
        """获取对话上下文"""
        history = self.get_conversation_history(session_id, limit=5)

        context = {
            'previous_intents': [],
            'mentioned_entities': set(),
            'conversation_length': len(history),
            'last_response_time': None
        }

        for message in history:
            if message.metadata:
                if 'intent_type' in message.metadata:
                    context['previous_intents'].append(message.metadata['intent_type'])

                if 'entities' in message.metadata:
                    for entity_list in message.metadata['entities'].values():
                        context['mentioned_entities'].update(entity_list)

            context['last_response_time'] = message.timestamp

        context['mentioned_entities'] = list(context['mentioned_entities'])

        return context


class IntelligentAssistant:
    """智能助手主类"""

    def __init__(self, database_adapter=None, data_fetcher=None,
                 analysis_engine=None, model_manager=None, llm_timeout: float = 30.0):
        self.nlp_processor = NLPProcessor()
        self.intent_classifier = IntentClassifier()
        self.knowledge_base = KnowledgeBase()
        self.services = AssistantServices(database_adapter, data_fetcher, analysis_engine,
                                          model_manager, llm_timeout)
        self.response_generator = ResponseGenerator(self.knowledge_base, self.services)
        self.conversation_manager = ConversationManager()

        logger.info("AI智能助手初始化完成")

    def process_message(self, user_message: str, session_id: str = "default") -> AssistantResponse:
        """处理用户消息"""
        start_time = time.time()

        # 1. 预处理文本
        processed_text = self.nlp_processor.preprocess_text(user_message)

        # 2. 提取实体
        entities = self.nlp_processor.extract_entities(user_message)

        # 3. 分类意图
        intent = self.intent_classifier.classify_intent(user_message, entities)

        # 4. 获取对话上下文
        context = self.conversation_manager.get_context(session_id)

        # 5. 生成响应；confidence 始终只表示意图识别
        response = self.response_generator.generate_response(intent, context)
        response.confidence = intent.confidence
        response.metadata = {**(response.metadata or {}),
                             'confidence_semantics': 'intent_recognition_only'}
        if response.metadata.get('llm_mode') == 'local_rules' and response.metadata.get('mode') != 'local_rules':
            response.content += '\n\n当前未配置 OPENAI_API_KEY/YUNWU_API_KEY，AI 对话使用本地规则模式；未生成虚构数据或号码。'

        # 6. 记录对话
        user_msg = ConversationMessage(
            role=ConversationRole.USER,
            content=user_message,
            timestamp=time.time(),
            metadata={
                'entities': entities,
                'intent_type': intent.intent_type.value,
                'intent_confidence': intent.confidence
            }
        )

        assistant_msg = ConversationMessage(
            role=ConversationRole.ASSISTANT,
            content=response.content,
            timestamp=time.time(),
            metadata={
                'response_type': response.response_type.value,
                'confidence': response.confidence,
                'processing_time': time.time() - start_time
            }
        )

        self.conversation_manager.add_message(session_id, user_msg)
        self.conversation_manager.add_message(session_id, assistant_msg)

        return response

    def get_conversation_history(self, session_id: str = "default") -> List[Dict[str, Any]]:
        """获取对话历史"""
        messages = self.conversation_manager.get_conversation_history(session_id)
        return [msg.to_dict() for msg in messages]

    def analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """分析情感"""
        return self.nlp_processor.analyze_sentiment(text)

    def get_system_capabilities(self) -> Dict[str, Any]:
        """获取系统能力"""
        return {
            'nlp_capabilities': {
                'text_preprocessing': True,
                'entity_extraction': True,
                'sentiment_analysis': True,
                'intent_classification': True
            },
            'supported_intents': [intent.value for intent in IntentType],
            'knowledge_domains': list(self.knowledge_base.knowledge.keys()),
            'conversation_management': True,
            'multilingual_support': False,  # 目前主要支持中文
            'available_models': {
                'nltk': NLTK_AVAILABLE,
                'nltk_tokenizer_ready': self.nlp_processor.nltk_tokenizer_ready,
                'spacy': SPACY_AVAILABLE,
                'transformers': TRANSFORMERS_AVAILABLE,
                'openai': OPENAI_AVAILABLE,
                'openai_compatible_api': self.services.api_configuration()['configured'],
                'assistant_mode': ('openai_compatible_api' if self.services.api_configuration()['configured']
                                   else 'local_rules'),
                'confidence_semantics': 'intent_recognition_only',
                'real_services': {
                    'DatabaseAdapter': self.services.database_adapter is not None,
                    'DataFetcher': self.services.data_fetcher is not None,
                    'LotteryAnalysis': self.services.analysis_engine is not None,
                    'ModelManager': self.services.model_manager is not None,
                }
            }
        }


# 全局助手实例
_intelligent_assistant = None

def get_intelligent_assistant() -> IntelligentAssistant:
    """获取智能助手实例（单例模式）"""
    global _intelligent_assistant
    if _intelligent_assistant is None:
        _intelligent_assistant = IntelligentAssistant()
    return _intelligent_assistant


def main():
    """测试主函数"""
    print("🤖 测试AI智能助手系统...")

    # 创建助手实例
    assistant = get_intelligent_assistant()

    # 获取系统能力
    capabilities = assistant.get_system_capabilities()
    print(f"系统能力: {json.dumps(capabilities, indent=2, ensure_ascii=False)}")

    # 测试对话
    test_messages = [
        "你好，我想预测双色球下期号码",
        "分析最近30期的号码频率",
        "查询2024001期的开奖结果",
        "什么是随机森林算法？",
        "如何提高预测准确率？",
        "帮助我配置系统参数"
    ]

    session_id = "test_session"

    print(f"\n开始对话测试（会话ID：{session_id}）：")
    print("=" * 60)

    for i, message in enumerate(test_messages, 1):
        print(f"\n👤 用户: {message}")

        try:
            response = assistant.process_message(message, session_id)
            print(f"🤖 助手: {response.content}")

            if response.data:
                print(f"📊 数据: {json.dumps(response.data, indent=2, ensure_ascii=False)}")

            print(f"🎯 意图识别置信度: {response.confidence:.2%}")
            print(f"📝 响应类型: {response.response_type.value}")

        except Exception as e:
            print(f"❌ 处理失败: {e}")

        print("-" * 40)

    # 测试情感分析
    print(f"\n情感分析测试:")
    test_texts = [
        "这个预测结果很好，我很满意",
        "预测不准确，很失望",
        "系统运行正常"
    ]

    for text in test_texts:
        sentiment = assistant.analyze_sentiment(text)
        print(f"文本: {text}")
        print(f"情感: {sentiment['sentiment']}, 置信度: {sentiment['confidence']:.2%}")

    # 获取对话历史
    print(f"\n对话历史:")
    history = assistant.get_conversation_history(session_id)
    for msg in history[-4:]:  # 显示最后4条消息
        role_emoji = "👤" if msg['role'] == 'user' else "🤖"
        print(f"{role_emoji} {msg['role']}: {msg['content'][:50]}...")

    print(f"\n✅ AI智能助手系统测试完成！")
    print(f"📊 处理了 {len(test_messages)} 条消息")
    print(f"💬 对话历史包含 {len(history)} 条记录")


if __name__ == "__main__":
    main()
