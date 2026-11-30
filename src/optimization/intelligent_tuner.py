"""
智能调优系统：真实参数搜索、真实目标函数评分和显式依赖错误。
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import numbers
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from scipy.optimize import minimize, differential_evolution, basinhopping
    from scipy.stats import uniform, randint
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    minimize = differential_evolution = basinhopping = uniform = randint = None

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    optuna = None

try:
    from sklearn.model_selection import cross_val_score, ParameterGrid, RandomizedSearchCV
    from sklearn.metrics import (mean_squared_error, accuracy_score, f1_score,
                                 precision_score, recall_score, roc_auc_score,
                                 mean_absolute_error, r2_score)
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    cross_val_score = ParameterGrid = RandomizedSearchCV = None
    mean_squared_error = accuracy_score = f1_score = precision_score = recall_score = None
    roc_auc_score = mean_absolute_error = r2_score = None

logger = logging.getLogger(__name__)


class OptimizationMethod(Enum):
    GRID_SEARCH = "grid_search"
    RANDOM_SEARCH = "random_search"
    BAYESIAN = "bayesian"
    GENETIC = "genetic"
    PARTICLE_SWARM = "particle_swarm"
    SIMULATED_ANNEALING = "simulated_annealing"
    DIFFERENTIAL_EVOLUTION = "differential_evolution"
    OPTUNA = "optuna"


class OptimizationObjective(Enum):
    ACCURACY = "accuracy"
    PRECISION = "precision"
    RECALL = "recall"
    F1_SCORE = "f1_score"
    ROC_AUC = "roc_auc"
    MSE = "mse"
    RMSE = "rmse"
    MAE = "mae"
    R2_SCORE = "r2_score"
    CUSTOM = "custom"


@dataclass
class OptimizationResult:
    best_params: Dict[str, Any]
    best_score: float
    optimization_history: List[Dict[str, Any]]
    method: str
    objective: str
    total_evaluations: int
    optimization_time: float
    convergence_info: Dict[str, Any]


@dataclass
class ParameterSpace:
    name: str
    param_type: str
    bounds: Optional[Tuple[Any, Any]] = None
    choices: Optional[List[Any]] = None
    log_scale: bool = False


class BaseOptimizer(ABC):
    """优化器基类。评估异常写入历史后原样抛出，绝不把 -inf 当成功结果。"""

    def __init__(self, objective_function: Callable, parameter_spaces: List[ParameterSpace]):
        if not callable(objective_function):
            raise TypeError("objective_function 必须可调用")
        self.objective_function = objective_function
        self.parameter_spaces = list(parameter_spaces)
        self._validate_spaces()
        self.optimization_history = []
        self.best_params = None
        self.best_score = -math.inf
        self.evaluation_count = 0
        self.objective_name = 'custom'

    def _validate_spaces(self):
        names = set()
        for space in self.parameter_spaces:
            if not space.name or space.name in names:
                raise ValueError("参数名必须非空且唯一")
            names.add(space.name)
            if space.param_type not in ('int', 'float', 'categorical', 'bool'):
                raise ValueError(f"不支持的参数类型: {space.param_type}")
            if space.param_type in ('int', 'float'):
                if not isinstance(space.bounds, (tuple, list)) or len(space.bounds) != 2:
                    raise ValueError(f"{space.name} 需要两个数值边界")
                low, high = space.bounds
                if (not isinstance(low, numbers.Real) or not isinstance(high, numbers.Real)
                        or not math.isfinite(float(low)) or not math.isfinite(float(high))
                        or low > high):
                    raise ValueError(f"{space.name} 的边界无效")
                if space.param_type == 'int' and (int(low) != low or int(high) != high):
                    raise ValueError(f"{space.name} 的整数边界无效")
                if space.log_scale and low <= 0:
                    raise ValueError(f"{space.name} 的对数尺度要求下界大于 0")
            elif space.param_type == 'categorical':
                if not space.choices:
                    raise ValueError(f"{space.name} 的类别不能为空")
            elif space.param_type == 'bool' and space.log_scale:
                raise ValueError("bool 参数不支持对数尺度")

    @abstractmethod
    def optimize(self, max_evaluations: int = 100, **kwargs) -> OptimizationResult:
        raise NotImplementedError

    def _reset(self):
        self.optimization_history = []
        self.best_params = None
        self.best_score = -math.inf
        self.evaluation_count = 0

    @staticmethod
    def _validate_budget(max_evaluations: int):
        if not isinstance(max_evaluations, int) or isinstance(max_evaluations, bool) or max_evaluations <= 0:
            raise ValueError("max_evaluations 必须为正整数")

    def _evaluate(self, params: Dict[str, Any]) -> float:
        """执行真实目标函数；异常和非有限分数均保留为失败记录并抛出。"""
        self.evaluation_count += 1
        entry = {'evaluation': self.evaluation_count, 'params': params.copy(),
                 'score': None, 'timestamp': time.time()}
        try:
            score = self.objective_function(params)
            if isinstance(score, (bool, np.bool_)) or not isinstance(score, numbers.Real):
                raise TypeError("目标函数必须返回实数分数")
            score = float(score)
            if not math.isfinite(score):
                raise ValueError("目标函数返回 NaN 或无穷分数")
        except Exception as exc:
            entry.update({'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc)})
            self.optimization_history.append(entry)
            logger.error("参数评估失败（evaluation=%s, params=%s）: %s",
                         self.evaluation_count, params, exc)
            raise
        entry.update({'score': score, 'status': 'success'})
        self.optimization_history.append(entry)
        if score > self.best_score:
            self.best_score = score
            self.best_params = params.copy()
        return score

    def _generate_random_params(self) -> Dict[str, Any]:
        params = {}
        for space in self.parameter_spaces:
            if space.param_type == 'int':
                low, high = space.bounds
                if space.log_scale:
                    value = int(round(10 ** random.uniform(math.log10(low), math.log10(high))))
                else:
                    value = random.randint(int(low), int(high))
                params[space.name] = max(int(low), min(int(high), value))
            elif space.param_type == 'float':
                low, high = space.bounds
                if space.log_scale:
                    value = 10 ** random.uniform(math.log10(low), math.log10(high))
                else:
                    value = random.uniform(low, high)
                params[space.name] = value
            elif space.param_type == 'categorical':
                params[space.name] = random.choice(space.choices)
            else:
                params[space.name] = random.choice([True, False])
        return params

    def _make_result(self, method: str, start_time: float,
                     convergence_info: Dict[str, Any]) -> OptimizationResult:
        if self.best_params is None or not math.isfinite(self.best_score):
            raise RuntimeError("没有真实有效的目标函数评估结果")
        return OptimizationResult(
            best_params=self.best_params.copy(), best_score=self.best_score,
            optimization_history=[entry.copy() for entry in self.optimization_history],
            method=method, objective=self.objective_name,
            total_evaluations=self.evaluation_count,
            optimization_time=time.time() - start_time,
            convergence_info={'successful_evaluations': sum(
                entry['status'] == 'success' for entry in self.optimization_history),
                **convergence_info},
        )


class GridSearchOptimizer(BaseOptimizer):
    def optimize(self, max_evaluations: int = 100, **kwargs) -> OptimizationResult:
        self._validate_budget(max_evaluations)
        self._reset()
        start_time = time.time()
        grid = {}
        for space in self.parameter_spaces:
            if space.param_type == 'int':
                low, high = space.bounds
                step = max(1, (int(high) - int(low)) // 10)
                grid[space.name] = list(range(int(low), int(high) + 1, step))
            elif space.param_type == 'float':
                grid[space.name] = np.linspace(space.bounds[0], space.bounds[1], 10).tolist()
            elif space.param_type == 'categorical':
                grid[space.name] = list(space.choices)
            else:
                grid[space.name] = [True, False]
        total_combinations = math.prod(len(values) for values in grid.values())
        evaluated = 0
        for combination in itertools.product(*grid.values()):
            if evaluated >= max_evaluations:
                break
            self._evaluate(dict(zip(grid.keys(), combination)))
            evaluated += 1
        return self._make_result('grid_search', start_time,
                                 {'total_combinations': total_combinations,
                                  'evaluated_combinations': evaluated,
                                  'truncated': evaluated < total_combinations})


class RandomSearchOptimizer(BaseOptimizer):
    def optimize(self, max_evaluations: int = 100, **kwargs) -> OptimizationResult:
        self._validate_budget(max_evaluations)
        self._reset()
        start_time = time.time()
        for _ in range(max_evaluations):
            self._evaluate(self._generate_random_params())
        return self._make_result('random_search', start_time,
                                 {'max_evaluations': max_evaluations})


class BayesianOptimizer(BaseOptimizer):
    """真实 Optuna TPE 搜索；缺依赖时明确报错，不回退随机搜索。"""

    def optimize(self, max_evaluations: int = 100, **kwargs) -> OptimizationResult:
        self._validate_budget(max_evaluations)
        if not OPTUNA_AVAILABLE:
            raise ImportError("贝叶斯优化需要 Optuna；不会以随机搜索冒充贝叶斯优化")
        self._reset()
        start_time = time.time()

        def objective(trial):
            params = {}
            for space in self.parameter_spaces:
                if space.param_type == 'int':
                    params[space.name] = trial.suggest_int(
                        space.name, int(space.bounds[0]), int(space.bounds[1]), log=space.log_scale)
                elif space.param_type == 'float':
                    params[space.name] = trial.suggest_float(
                        space.name, float(space.bounds[0]), float(space.bounds[1]), log=space.log_scale)
                elif space.param_type == 'categorical':
                    params[space.name] = trial.suggest_categorical(space.name, space.choices)
                else:
                    params[space.name] = trial.suggest_categorical(space.name, [True, False])
            return self._evaluate(params)

        sampler = optuna.samplers.TPESampler(seed=kwargs.get('seed')) if kwargs.get('seed') is not None else None
        study = optuna.create_study(direction='maximize', sampler=sampler)
        study.optimize(objective, n_trials=max_evaluations, n_jobs=1)
        return self._make_result('bayesian', start_time,
                                 {'n_trials': len(study.trials), 'best_trial': study.best_trial.number})


class GeneticOptimizer(BaseOptimizer):
    def optimize(self, max_evaluations: int = 100, population_size: int = 20,
                 mutation_rate: float = 0.1, crossover_rate: float = 0.8, **kwargs) -> OptimizationResult:
        self._validate_budget(max_evaluations)
        if population_size <= 0:
            raise ValueError("population_size 必须为正整数")
        if not 0 <= mutation_rate <= 1 or not 0 <= crossover_rate <= 1:
            raise ValueError("mutation_rate/crossover_rate 必须在 [0, 1]")
        self._reset()
        start_time = time.time()
        size = min(population_size, max_evaluations)
        population = [self._generate_random_params() for _ in range(size)]
        fitness = [self._evaluate(params) for params in population]
        generations = 0
        while self.evaluation_count < max_evaluations:
            selected = self._selection(population, fitness, max(1, size // 2))
            offspring = []
            for i in range(0, len(selected), 2):
                parent1 = selected[i]
                parent2 = selected[i + 1] if i + 1 < len(selected) else selected[0]
                if random.random() < crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()
                if random.random() < mutation_rate:
                    child1 = self._mutate(child1)
                if random.random() < mutation_rate:
                    child2 = self._mutate(child2)
                offspring.extend([child1, child2])
            offspring_fitness = [self._evaluate(params) for params in offspring
                                 if self.evaluation_count < max_evaluations]
            evaluated_offspring = offspring[:len(offspring_fitness)]
            all_individuals = population + evaluated_offspring
            all_fitness = fitness + offspring_fitness
            order = sorted(range(len(all_fitness)), key=lambda i: all_fitness[i], reverse=True)
            population = [all_individuals[i] for i in order[:size]]
            fitness = [all_fitness[i] for i in order[:size]]
            generations += 1
        return self._make_result('genetic', start_time,
                                 {'generations': generations, 'population_size': size,
                                  'max_evaluations': max_evaluations})

    def _selection(self, population: List[Dict], fitness_scores: List[float], num_selected: int) -> List[Dict]:
        selected = []
        for _ in range(num_selected):
            indices = random.sample(range(len(population)), min(3, len(population)))
            selected.append(population[max(indices, key=lambda i: fitness_scores[i])].copy())
        return selected

    def _crossover(self, parent1: Dict[str, Any], parent2: Dict[str, Any]) -> Tuple[Dict, Dict]:
        child1, child2 = parent1.copy(), parent2.copy()
        for space in self.parameter_spaces:
            if random.random() < 0.5:
                child1[space.name], child2[space.name] = child2[space.name], child1[space.name]
        return child1, child2

    def _mutate(self, individual: Dict[str, Any]) -> Dict[str, Any]:
        mutated = individual.copy()
        for space in self.parameter_spaces:
            if random.random() >= 0.3:
                continue
            if space.param_type == 'int':
                low, high = space.bounds
                span = max(1, (int(high) - int(low)) // 10)
                mutated[space.name] = max(int(low), min(int(high), individual[space.name] + random.randint(-span, span)))
            elif space.param_type == 'float':
                low, high = space.bounds
                span = (high - low) * 0.1
                mutated[space.name] = max(low, min(high, individual[space.name] + random.uniform(-span, span)))
            elif space.param_type == 'categorical':
                mutated[space.name] = random.choice(space.choices)
            else:
                mutated[space.name] = not individual[space.name]
        return mutated


class ParticleSwarmOptimizer(BaseOptimizer):
    def optimize(self, max_evaluations: int = 100, swarm_size: int = 20,
                 w: float = 0.5, c1: float = 1.5, c2: float = 1.5, **kwargs) -> OptimizationResult:
        self._validate_budget(max_evaluations)
        if swarm_size <= 0:
            raise ValueError("swarm_size 必须为正整数")
        if w < 0 or c1 < 0 or c2 < 0:
            raise ValueError("w/c1/c2 不能为负数")
        self._reset()
        start_time = time.time()
        size = min(swarm_size, max_evaluations)
        particles = []
        for _ in range(size):
            position = self._generate_random_params()
            velocity = {space.name: (0.0 if space.param_type in ('int', 'float') else None)
                        for space in self.parameter_spaces}
            particles.append({'position': position, 'velocity': velocity,
                              'best_position': position.copy(), 'best_score': self._evaluate(position)})
        leader = max(particles, key=lambda p: p['best_score'])
        global_position = leader['best_position'].copy()
        global_score = leader['best_score']
        iterations = 0
        while self.evaluation_count < max_evaluations:
            for particle in particles:
                if self.evaluation_count >= max_evaluations:
                    break
                self._update_particle(particle, global_position, w, c1, c2)
                score = self._evaluate(particle['position'])
                if score > particle['best_score']:
                    particle['best_score'] = score
                    particle['best_position'] = particle['position'].copy()
                if score > global_score:
                    global_score = score
                    global_position = particle['position'].copy()
            iterations += 1
        return self._make_result('particle_swarm', start_time,
                                 {'iterations': iterations, 'swarm_size': size,
                                  'max_evaluations': max_evaluations})

    def _update_particle(self, particle: Dict, global_best_position: Dict,
                         w: float, c1: float, c2: float):
        for space in self.parameter_spaces:
            name = space.name
            if space.param_type in ('int', 'float'):
                r1, r2 = random.random(), random.random()
                cognitive = c1 * r1 * (particle['best_position'][name] - particle['position'][name])
                social = c2 * r2 * (global_best_position[name] - particle['position'][name])
                particle['velocity'][name] = w * particle['velocity'][name] + cognitive + social
                value = particle['position'][name] + particle['velocity'][name]
                if space.param_type == 'int':
                    value = max(int(space.bounds[0]), min(int(space.bounds[1]), int(round(value))))
                else:
                    value = max(space.bounds[0], min(space.bounds[1], value))
                particle['position'][name] = value
            elif random.random() < 0.1:
                particle['position'][name] = (random.choice(space.choices)
                                              if space.param_type == 'categorical'
                                              else not particle['position'][name])


class IntelligentTuner:
    def __init__(self):
        self.optimizers = {
            OptimizationMethod.GRID_SEARCH: GridSearchOptimizer,
            OptimizationMethod.RANDOM_SEARCH: RandomSearchOptimizer,
            OptimizationMethod.BAYESIAN: BayesianOptimizer,
            OptimizationMethod.GENETIC: GeneticOptimizer,
            OptimizationMethod.PARTICLE_SWARM: ParticleSwarmOptimizer,
        }
        self.optimization_history = []
        self.best_configurations = {}
        self.learning_rate_history = []
        self.failed_optimizations = []
        self.feature_selection_history = []
        logger.info("智能调优系统初始化完成")

    def _get_optimizer(self, method: OptimizationMethod, objective_function: Callable,
                       parameter_spaces: List[ParameterSpace]) -> BaseOptimizer:
        if not isinstance(method, OptimizationMethod):
            raise ValueError("method 必须是 OptimizationMethod")
        optimizer_class = self.optimizers.get(method)
        if optimizer_class is None:
            raise ValueError(f"优化方法尚未实现: {method.value}")
        return optimizer_class(objective_function, parameter_spaces)

    @staticmethod
    def _require_sklearn():
        if not SKLEARN_AVAILABLE:
            raise ImportError("该操作需要 scikit-learn；未定义指标或返回全部特征都不是有效结果")

    def optimize_model_parameters(self, model_class, parameter_spaces: List[ParameterSpace],
                                 X_train, y_train, X_val, y_val,
                                 method: OptimizationMethod = OptimizationMethod.BAYESIAN,
                                 max_evaluations: int = 50,
                                 objective: OptimizationObjective = OptimizationObjective.ACCURACY,
                                 **kwargs) -> OptimizationResult:
        self._require_sklearn()
        if not isinstance(objective, OptimizationObjective):
            raise ValueError("objective 必须是 OptimizationObjective")
        custom_objective = kwargs.pop('objective_function', None)
        if objective == OptimizationObjective.CUSTOM and not callable(custom_objective):
            raise ValueError("CUSTOM 目标需要通过 objective_function 提供可调用评分函数")

        def objective_function(params: Dict[str, Any]) -> float:
            if objective == OptimizationObjective.CUSTOM:
                return custom_objective(model_class(**params), X_train, y_train, X_val, y_val)
            model = model_class(**params)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            if objective == OptimizationObjective.ACCURACY:
                return accuracy_score(y_val, y_pred)
            if objective == OptimizationObjective.PRECISION:
                return precision_score(y_val, y_pred, average='weighted', zero_division=0)
            if objective == OptimizationObjective.RECALL:
                return recall_score(y_val, y_pred, average='weighted', zero_division=0)
            if objective == OptimizationObjective.F1_SCORE:
                return f1_score(y_val, y_pred, average='weighted', zero_division=0)
            if objective == OptimizationObjective.ROC_AUC:
                if hasattr(model, 'predict_proba'):
                    scores = np.asarray(model.predict_proba(X_val), dtype=float)
                    if (scores.ndim != 2 or len(scores) != len(y_val)
                            or not np.all(np.isfinite(scores))):
                        raise ValueError("predict_proba 未返回与验证集等长的有限概率矩阵")
                    if scores.shape[1] == 2:
                        scores = scores[:, 1]
                    elif scores.shape[1] > 2:
                        return roc_auc_score(y_val, scores, multi_class='ovr', average='weighted')
                    else:
                        raise ValueError("ROC-AUC 需要至少两个类别的概率输出")
                elif hasattr(model, 'decision_function'):
                    scores = np.asarray(model.decision_function(X_val), dtype=float)
                    if len(scores) != len(y_val) or not np.all(np.isfinite(scores)):
                        raise ValueError("decision_function 未返回与验证集等长的有限分数")
                    if scores.ndim == 2 and scores.shape[1] > 2:
                        return roc_auc_score(y_val, scores, multi_class='ovr', average='weighted')
                else:
                    raise ValueError("ROC-AUC 需要 predict_proba 或 decision_function，不能使用类别预测值")
                return roc_auc_score(y_val, scores)
            if objective == OptimizationObjective.MSE:
                return -mean_squared_error(y_val, y_pred)
            if objective == OptimizationObjective.RMSE:
                return -math.sqrt(mean_squared_error(y_val, y_pred))
            if objective == OptimizationObjective.MAE:
                return -mean_absolute_error(y_val, y_pred)
            if objective == OptimizationObjective.R2_SCORE:
                return r2_score(y_val, y_pred)
            raise ValueError(f"未实现的目标: {objective.value}")

        optimizer = self._get_optimizer(method, objective_function, parameter_spaces)
        optimizer.objective_name = objective.value
        try:
            result = optimizer.optimize(max_evaluations, **kwargs)
        except Exception as exc:
            self.failed_optimizations.append({
                'timestamp': time.time(), 'method': method.value, 'objective': objective.value,
                'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc),
                'optimization_history': [entry.copy() for entry in optimizer.optimization_history],
            })
            raise
        self.optimization_history.append({'timestamp': time.time(), 'method': method.value,
                                          'objective': objective.value, 'result': result})
        return result

    def auto_feature_selection(self, X: pd.DataFrame, y: pd.Series,
                               feature_selection_methods: List[str] = None,
                               max_features: int = None) -> Dict[str, Any]:
        self._require_sklearn()
        if pd is None:
            raise ImportError("特征选择需要 pandas")
        if not isinstance(X, pd.DataFrame) or X.shape[1] == 0:
            raise ValueError("X 必须是非空 pandas DataFrame")
        if len(X) != len(y):
            raise ValueError("X/y 行数不一致")
        methods = feature_selection_methods or ['univariate', 'rfe', 'lasso']
        unsupported = set(methods) - {'univariate', 'rfe', 'lasso'}
        if unsupported:
            raise ValueError(f"未实现的特征选择方法: {sorted(unsupported)}")
        max_features = min(20, X.shape[1]) if max_features is None else int(max_features)
        if max_features <= 0 or max_features > X.shape[1]:
            raise ValueError("max_features 必须在 1 到特征总数之间")
        from sklearn.feature_selection import SelectKBest, RFE, SelectFromModel
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LassoCV

        results, errors = {}, {}
        if 'univariate' in methods:
            try:
                selector = SelectKBest(k=max_features).fit(X, y)
                results['univariate'] = {'features': X.columns[selector.get_support()].tolist(),
                                         'scores': selector.scores_.tolist()}
            except Exception as exc:
                errors['univariate'] = f'{type(exc).__name__}: {exc}'
                logger.error("univariate 特征选择失败: %s", exc)
        if 'rfe' in methods:
            try:
                estimator = RandomForestRegressor(n_estimators=10, random_state=42)
                selector = RFE(estimator, n_features_to_select=max_features).fit(X, y)
                results['rfe'] = {'features': X.columns[selector.support_].tolist(),
                                  'ranking': selector.ranking_.tolist()}
            except Exception as exc:
                errors['rfe'] = f'{type(exc).__name__}: {exc}'
                logger.error("rfe 特征选择失败: %s", exc)
        if 'lasso' in methods:
            try:
                lasso = LassoCV(cv=5, random_state=42).fit(X, y)
                selector = SelectFromModel(lasso, prefit=True, max_features=max_features)
                selector.fit(X)
                results['lasso'] = {'features': X.columns[selector.get_support()].tolist(),
                                    'coefficients': lasso.coef_.tolist()}
            except Exception as exc:
                errors['lasso'] = f'{type(exc).__name__}: {exc}'
                logger.error("lasso 特征选择失败: %s", exc)
        if not results:
            detail = '；'.join(f'{name}: {error}' for name, error in errors.items())
            self.feature_selection_history.append({'timestamp': time.time(), 'status': 'error',
                                                   'methods': methods, 'errors': errors})
            raise RuntimeError(f"所有特征选择方法均失败：{detail}")
        counts = {column: 0 for column in X.columns}
        for method_result in results.values():
            for feature in method_result['features']:
                counts[feature] += 1
        order = {column: i for i, column in enumerate(X.columns)}
        candidates = [feature for feature in X.columns if counts[feature] > 0]
        final_features = sorted(candidates, key=lambda feature: (-counts[feature], order[feature]))[:max_features]
        if not final_features:
            self.feature_selection_history.append({'timestamp': time.time(), 'status': 'error',
                                                   'methods': methods, 'errors': errors,
                                                   'error': '未选中任何特征'})
            raise RuntimeError("特征选择方法未选中任何特征；不会回退为全部特征")
        results['final_selection'] = {'features': final_features, 'feature_counts': counts}
        if errors:
            results['errors'] = errors
        self.feature_selection_history.append({'timestamp': time.time(),
                                               'status': 'partial' if errors else 'success',
                                               'methods': methods, 'errors': errors,
                                               'selected_features': final_features})
        return results

    def optimize_ensemble_weights(self, predictions: Dict[str, np.ndarray],
                                  y_true: np.ndarray,
                                  method: OptimizationMethod = OptimizationMethod.BAYESIAN) -> Dict[str, float]:
        self._require_sklearn()
        names = list(predictions)
        if not names:
            return {}
        if len(names) == 1:
            return {names[0]: 1.0}
        y_true = np.asarray(y_true, dtype=float)
        if y_true.ndim != 1 or not np.all(np.isfinite(y_true)):
            raise ValueError("y_true 必须是一维有限数组")
        arrays = {}
        for name in names:
            values = np.asarray(predictions[name], dtype=float)
            if values.shape != y_true.shape or not np.all(np.isfinite(values)):
                raise ValueError(f"预测 {name} 的形状或数值无效")
            arrays[name] = values
        spaces = [ParameterSpace(f'weight_{name}', 'float', bounds=(0.0, 1.0)) for name in names]

        def objective_function(params: Dict[str, Any]) -> float:
            weights = np.array([params[f'weight_{name}'] for name in names], dtype=float)
            total = float(weights.sum())
            if total <= 0:
                raise ValueError("集成权重之和必须大于 0")
            weights /= total
            combined = sum(weights[i] * arrays[name] for i, name in enumerate(names))
            return -mean_squared_error(y_true, combined)

        optimizer = self._get_optimizer(method, objective_function, spaces)
        optimizer.objective_name = OptimizationObjective.MSE.value
        try:
            result = optimizer.optimize(max_evaluations=50)
        except Exception as exc:
            self.failed_optimizations.append({
                'timestamp': time.time(), 'operation': 'ensemble_weights', 'method': method.value,
                'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc),
                'optimization_history': [entry.copy() for entry in optimizer.optimization_history],
            })
            raise
        raw = {name: result.best_params[f'weight_{name}'] for name in names}
        total = sum(raw.values())
        return {name: value / total for name, value in raw.items()}

    def adaptive_learning_rate_schedule(self, model, X_train, y_train, X_val, y_val,
                                        initial_lr: float = 0.01, patience: int = 10) -> List[float]:
        self._require_sklearn()
        if initial_lr <= 0 or patience <= 0:
            raise ValueError("initial_lr 和 patience 必须为正数")
        learning_rates = []
        best_score = -math.inf
        patience_counter = 0
        current_lr = initial_lr
        self.learning_rate_history = []
        if not callable(getattr(model, 'partial_fit', None)):
            raise ValueError("自适应学习率调度需要支持 partial_fit 的模型，不能每轮从头重训")
        for epoch in range(100):
            try:
                if hasattr(model, 'set_params'):
                    model.set_params(learning_rate=current_lr)
                elif hasattr(model, 'learning_rate'):
                    model.learning_rate = current_lr
                model.partial_fit(X_train, y_train)
                score = -mean_squared_error(y_val, model.predict(X_val))
                if not math.isfinite(score):
                    raise ValueError("验证分数非有限")
            except Exception as exc:
                self.learning_rate_history.append({'epoch': epoch, 'learning_rate': current_lr,
                                                   'status': 'error', 'error': str(exc)})
                logger.error("自适应学习率调度失败: %s", exc)
                raise
            self.learning_rate_history.append({'epoch': epoch, 'learning_rate': current_lr,
                                               'score': float(score), 'status': 'success'})
            learning_rates.append(current_lr)
            if score > best_score:
                best_score = score
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= patience:
                if current_lr > 1e-6:
                    current_lr *= 0.5
                    patience_counter = 0
                else:
                    break
        return learning_rates

    def get_optimization_summary(self) -> Dict[str, Any]:
        if not self.optimization_history:
            return {'message': '暂无优化历史'}
        summary = {'total_optimizations': len(self.optimization_history), 'methods_used': {},
                   'objectives_used': {}, 'best_results': {}, 'average_optimization_time': 0}
        total_time = 0.0
        for item in self.optimization_history:
            method, objective, result = item['method'], item['objective'], item['result']
            summary['methods_used'][method] = summary['methods_used'].get(method, 0) + 1
            summary['objectives_used'][objective] = summary['objectives_used'].get(objective, 0) + 1
            key = f'{method}_{objective}'
            if key not in summary['best_results'] or result.best_score > summary['best_results'][key]['score']:
                summary['best_results'][key] = {'score': result.best_score, 'params': result.best_params,
                                                'evaluations': result.total_evaluations}
            total_time += result.optimization_time
        summary['average_optimization_time'] = total_time / len(self.optimization_history)
        return summary


_intelligent_tuner = None


def get_intelligent_tuner() -> IntelligentTuner:
    global _intelligent_tuner
    if _intelligent_tuner is None:
        _intelligent_tuner = IntelligentTuner()
    return _intelligent_tuner


def main():
    tuner = get_intelligent_tuner()
    space = [ParameterSpace('x', 'float', bounds=(-5.0, 5.0))]
    result = tuner._get_optimizer(OptimizationMethod.GRID_SEARCH,
                                  lambda params: -(params['x'] - 1.25) ** 2, space).optimize(20)
    print(json.dumps({'best_params': result.best_params, 'best_score': result.best_score,
                      'evaluations': result.total_evaluations}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
