"""
量子/经典算法集成。

执行模式必须明确：quantum、classical_fallback 或 classical_simulated_annealing。
未实现的量子算法直接抛出 NotImplementedError，不以随机搜索冒充量子成功。
"""

import json
import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import qiskit
    from qiskit import QuantumCircuit
    from qiskit.circuit import ClassicalRegister
    from qiskit.quantum_info import SparsePauliOp
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False
    qiskit = QuantumCircuit = ClassicalRegister = SparsePauliOp = None

try:
    from qiskit_aer import AerSimulator
    AER_AVAILABLE = True
except ImportError:
    AER_AVAILABLE = False
    AerSimulator = None

try:
    import cirq
    CIRQ_AVAILABLE = True
except ImportError:
    CIRQ_AVAILABLE = False
    cirq = None


class QuantumAlgorithmType(Enum):
    """算法名称；枚举不代表该算法已实现。"""
    QAOA = "qaoa"
    VQE = "vqe"
    QSVM = "qsvm"
    QNN = "qnn"
    QGAN = "qgan"
    QUANTUM_ANNEALING = "quantum_annealing"
    GROVER = "grover"
    SHOR = "shor"


class QuantumBackend(Enum):
    SIMULATOR = "simulator"
    QASM_SIMULATOR = "qasm_simulator"
    STATEVECTOR_SIMULATOR = "statevector_simulator"
    IBM_QUANTUM = "ibm_quantum"
    CIRQ_SIMULATOR = "cirq_simulator"


@dataclass
class QuantumResult:
    """算法结果。success_probability 仅为算法测得值，不是中奖率。"""
    algorithm: str
    result: Any
    execution_time: float
    quantum_cost: int
    classical_cost: int
    success_probability: float
    metadata: Dict[str, Any]
    execution_mode: str = "quantum"


class QuantumCircuitBuilder:
    """Qiskit/Cirq 量子线路构建器。"""

    def __init__(self, num_qubits: int):
        if not isinstance(num_qubits, int) or num_qubits <= 0:
            raise ValueError("num_qubits 必须为正整数")
        self.num_qubits = num_qubits
        self.circuit = None
        if QISKIT_AVAILABLE:
            self.circuit = QuantumCircuit(num_qubits)
        elif CIRQ_AVAILABLE:
            self.qubits = [cirq.LineQubit(i) for i in range(num_qubits)]
            self.circuit = cirq.Circuit()
        else:
            raise RuntimeError("Qiskit 和 Cirq 均不可用，无法构建量子线路")

    def _require_circuit(self):
        if self.circuit is None:
            raise RuntimeError("量子线路未初始化")

    def add_hadamard(self, qubit: int):
        self._require_circuit()
        if QISKIT_AVAILABLE:
            self.circuit.h(qubit)
        else:
            self.circuit.append(cirq.H(self.qubits[qubit]))

    def add_cnot(self, control: int, target: int):
        self._require_circuit()
        if QISKIT_AVAILABLE:
            self.circuit.cx(control, target)
        else:
            self.circuit.append(cirq.CNOT(self.qubits[control], self.qubits[target]))

    def add_rotation_x(self, qubit: int, angle: float):
        self._require_circuit()
        if QISKIT_AVAILABLE:
            self.circuit.rx(angle, qubit)
        else:
            self.circuit.append(cirq.rx(angle)(self.qubits[qubit]))

    def add_rotation_y(self, qubit: int, angle: float):
        self._require_circuit()
        if QISKIT_AVAILABLE:
            self.circuit.ry(angle, qubit)
        else:
            self.circuit.append(cirq.ry(angle)(self.qubits[qubit]))

    def add_rotation_z(self, qubit: int, angle: float):
        self._require_circuit()
        if QISKIT_AVAILABLE:
            self.circuit.rz(angle, qubit)
        else:
            self.circuit.append(cirq.rz(angle)(self.qubits[qubit]))

    def add_measurement(self, qubit: int, classical_bit: int = None):
        self._require_circuit()
        if not QISKIT_AVAILABLE:
            raise NotImplementedError("Cirq 测量接口尚未实现")
        if classical_bit is None:
            classical_bit = qubit
        if self.circuit.num_clbits <= classical_bit:
            self.circuit.add_register(ClassicalRegister(classical_bit + 1 - self.circuit.num_clbits))
        self.circuit.measure(qubit, classical_bit)

    def get_circuit(self):
        return self.circuit


class QuantumOptimizer(ABC):
    """量子优化器基类。"""

    def __init__(self, num_qubits: int, backend: QuantumBackend = QuantumBackend.SIMULATOR):
        if not isinstance(num_qubits, int) or num_qubits <= 0:
            raise ValueError("num_qubits 必须为正整数")
        self.num_qubits = num_qubits
        self.backend = backend
        try:
            self.circuit_builder = QuantumCircuitBuilder(num_qubits)
        except RuntimeError:
            # 未实现的优化器仍可实例化，以便调用时得到明确的 NotImplementedError。
            self.circuit_builder = None

    @abstractmethod
    def optimize(self, objective_function: Callable, **kwargs) -> QuantumResult:
        raise NotImplementedError

    def _create_cost_hamiltonian(self, problem_matrix: np.ndarray) -> Any:
        """按上三角 QUBO 矩阵 Q 创建 E(x)=x^T Q x 的精确 Z 哈密顿量。"""
        if not QISKIT_AVAILABLE:
            raise RuntimeError("缺少 Qiskit，无法创建哈密顿量")
        matrix = np.asarray(problem_matrix, dtype=float)
        if matrix.shape != (self.num_qubits, self.num_qubits) or not np.all(np.isfinite(matrix)):
            raise ValueError("problem_matrix 必须是有限的 num_qubits × num_qubits 矩阵")
        identity = ['I'] * self.num_qubits
        coefficients = {''.join(identity): 0.0}
        for i in range(self.num_qubits):
            diagonal = float(matrix[i, i])
            coefficients[''.join(identity)] += diagonal / 2
            pauli = ['I'] * self.num_qubits
            pauli[i] = 'Z'
            coefficients[''.join(pauli)] = coefficients.get(''.join(pauli), 0.0) - diagonal / 2
            for j in range(i + 1, self.num_qubits):
                coupling = float(matrix[i, j])
                coefficients[''.join(identity)] += coupling / 4
                for qubit in (i, j):
                    pauli = ['I'] * self.num_qubits
                    pauli[qubit] = 'Z'
                    coefficients[''.join(pauli)] = coefficients.get(''.join(pauli), 0.0) - coupling / 4
                pauli = ['I'] * self.num_qubits
                pauli[i] = pauli[j] = 'Z'
                coefficients[''.join(pauli)] = coefficients.get(''.join(pauli), 0.0) + coupling / 4
        pauli_list = [(pauli, value) for pauli, value in coefficients.items() if value != 0]
        if not pauli_list:
            raise ValueError("全零 problem_matrix 不定义优化目标")
        return SparsePauliOp.from_list(pauli_list)


class QAOAOptimizer(QuantumOptimizer):
    """QAOA 尚未真实实现；保留签名但明确拒绝执行。"""

    def optimize(self, objective_function: Callable, problem_matrix: np.ndarray = None,
                 p: int = 1, max_iter: int = 100, **kwargs) -> QuantumResult:
        raise NotImplementedError(
            "QAOA 未实现：尚未建立用户目标函数与成本哈密顿量之间的正确映射，"
            "也不会忽略目标函数或以经典随机搜索冒充量子结果。"
        )

    def _classical_fallback(self, objective_function: Callable, **kwargs) -> QuantumResult:
        """显式经典回退：真实调用目标函数，可单独使用，不称为量子优化。"""
        if not callable(objective_function):
            raise TypeError("objective_function 必须可调用")
        iterations = int(kwargs.get('max_fallback_evaluations', 100))
        if iterations <= 0:
            raise ValueError("max_fallback_evaluations 必须为正整数")
        seed = kwargs.get('seed')
        rng = np.random.default_rng(seed)
        start_time = time.time()
        best_result = None
        best_score = -math.inf
        for _ in range(iterations):
            solution = rng.random(self.num_qubits)
            score = float(objective_function(solution))
            if not math.isfinite(score):
                raise ValueError("目标函数返回非有限分数")
            if score > best_score:
                best_score, best_result = score, solution.copy()
        return QuantumResult(
            algorithm="Classical_Fallback", result=best_result,
            execution_time=time.time() - start_time, quantum_cost=0,
            classical_cost=iterations, success_probability=0.0,
            metadata={'fallback_reason': 'explicit_classical_random_search',
                      'success_probability': 'not_estimated'},
            execution_mode="classical_fallback",
        )


class QuantumNeuralNetwork:
    """由真实 Qiskit 线路和 Aer 模拟器执行的变分量子神经网络。"""

    def __init__(self, num_qubits: int, num_layers: int = 3):
        if not isinstance(num_qubits, int) or num_qubits <= 0:
            raise ValueError("num_qubits 必须为正整数")
        if not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError("num_layers 必须为正整数")
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.parameters = np.random.default_rng(42).uniform(0, 2 * np.pi, num_layers * num_qubits * 3)
        self.trained = False

    def create_circuit(self, parameters: np.ndarray = None) -> QuantumCircuitBuilder:
        if parameters is None:
            parameters = self.parameters
        parameters = np.asarray(parameters, dtype=float)
        if parameters.shape != self.parameters.shape or not np.all(np.isfinite(parameters)):
            raise ValueError("参数数量不正确或包含非有限值")
        builder = QuantumCircuitBuilder(self.num_qubits)
        index = 0
        for _ in range(self.num_layers):
            for qubit in range(self.num_qubits):
                builder.add_rotation_x(qubit, parameters[index])
                builder.add_rotation_y(qubit, parameters[index + 1])
                builder.add_rotation_z(qubit, parameters[index + 2])
                index += 3
            for qubit in range(self.num_qubits - 1):
                builder.add_cnot(qubit, qubit + 1)
        return builder

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        if not QISKIT_AVAILABLE or not AER_AVAILABLE:
            raise RuntimeError("真实 QNN 执行需要 Qiskit 和 qiskit-aer；不提供经典随机替代")
        encoded = self._encode_classical_data(np.asarray(input_data, dtype=float))
        circuit = self.create_circuit(encoded).get_circuit()
        circuit.measure_all()
        counts = AerSimulator().run(circuit, shots=1000).result().get_counts()
        return self._decode_quantum_output(counts)

    def _encode_classical_data(self, data: np.ndarray) -> np.ndarray:
        if data.ndim != 1 or not np.all(np.isfinite(data)):
            raise ValueError("input_data 必须是一维有限数值数组")
        encoded = self.parameters.copy()
        for i, value in enumerate(data[:len(encoded)]):
            encoded[i] += 0.1 * float(value) * np.pi
        return encoded

    def _decode_quantum_output(self, counts: Dict[str, int]) -> np.ndarray:
        if not counts or sum(counts.values()) <= 0:
            raise ValueError("量子测量结果为空")
        total = sum(counts.values())
        expectation = sum(sum(int(bit) for bit in bits) / len(bits) * count
                          for bits, count in counts.items()) / total
        return np.array([expectation])

    def _classical_simulation(self, input_data: np.ndarray) -> np.ndarray:
        raise NotImplementedError("不存在经典的‘量子神经网络’随机模拟；请安装 Qiskit/Aer")

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              epochs: int = 100, learning_rate: float = 0.01) -> Dict[str, Any]:
        if not QISKIT_AVAILABLE or not AER_AVAILABLE:
            raise RuntimeError("真实 QNN 训练需要 Qiskit 和 qiskit-aer")
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train, dtype=float)
        if (X_train.ndim != 2 or len(X_train) == 0 or len(X_train) != len(y_train)
                or y_train.ndim != 1):
            raise ValueError("训练数据必须为非空二维 X 和一维等长 y")
        if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(y_train)):
            raise ValueError("训练数据包含 NaN 或无穷值")
        if (not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0
                or not math.isfinite(learning_rate) or learning_rate <= 0):
            raise ValueError("epochs 和 learning_rate 必须为有效正数")
        start_time = time.time()
        losses = []
        step = 0.01
        self.trained = False
        for epoch in range(epochs):
            total_loss = 0.0
            gradients = np.zeros_like(self.parameters)
            for i in range(len(X_train)):
                target = y_train[i]
                prediction = self.forward(X_train[i])
                loss = float(np.mean((prediction - target) ** 2))
                if not math.isfinite(loss):
                    raise RuntimeError("QNN 训练损失非有限，停止训练")
                total_loss += loss
                for j in range(len(self.parameters)):
                    self.parameters[j] += step
                    plus = self.forward(X_train[i])
                    self.parameters[j] -= 2 * step
                    minus = self.forward(X_train[i])
                    self.parameters[j] += step
                    gradients[j] += (float(np.mean((plus - target) ** 2))
                                     - float(np.mean((minus - target) ** 2))) / (2 * step)
            updated_parameters = self.parameters - learning_rate * gradients / len(X_train)
            if not np.all(np.isfinite(gradients)) or not np.all(np.isfinite(updated_parameters)):
                raise RuntimeError("QNN 参数梯度或更新包含非有限值，停止训练")
            self.parameters = updated_parameters
            average_loss = total_loss / len(X_train)
            losses.append(average_loss)
            if epoch % 20 == 0:
                logger.info("Epoch %s, Loss: %.6f", epoch, average_loss)
        self.trained = True
        return {'training_time': time.time() - start_time, 'final_loss': losses[-1],
                'loss_history': losses, 'epochs': epochs, 'execution_mode': 'quantum',
                'backend': 'qiskit_aer_simulator',
                'final_loss_semantics': 'last_pre_update_training_loss'}


class QuantumAnnealer:
    """兼容旧类名；实际实现为经典模拟退火，不是量子退火。"""

    execution_mode = "classical_simulated_annealing"

    def __init__(self, num_variables: int):
        if not isinstance(num_variables, int) or num_variables <= 0:
            raise ValueError("num_variables 必须为正整数")
        self.num_variables = num_variables

    def solve_ising(self, h: np.ndarray, J: np.ndarray,
                    num_reads: int = 1000, annealing_time: int = 20) -> Dict[str, Any]:
        if num_reads <= 0 or annealing_time <= 0:
            raise ValueError("num_reads 和 annealing_time 必须为正整数")
        h = np.asarray(h, dtype=float)
        J = np.asarray(J, dtype=float)
        if h.shape != (self.num_variables,) or J.shape != (self.num_variables, self.num_variables):
            raise ValueError("h/J 维度与 num_variables 不一致")
        if not np.all(np.isfinite(h)) or not np.all(np.isfinite(J)):
            raise ValueError("Ising 参数必须有限")
        rng = np.random.default_rng()
        start_time = time.time()
        energies = []
        best_energy = math.inf
        best_solution = None
        for _ in range(num_reads):
            spins = rng.choice([-1, 1], size=self.num_variables)
            temperature = 10.0
            for _ in range(annealing_time):
                current_energy = self._calculate_ising_energy(spins, h, J)
                flip = int(rng.integers(self.num_variables))
                candidate = spins.copy()
                candidate[flip] *= -1
                new_energy = self._calculate_ising_energy(candidate, h, J)
                delta = new_energy - current_energy
                if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                    spins = candidate
                temperature *= 0.95
            energy = float(self._calculate_ising_energy(spins, h, J))
            energies.append((spins.tolist(), energy))
            if energy < best_energy:
                best_energy, best_solution = energy, spins.copy()
        grouped = {}
        for solution, energy in energies:
            key = tuple(solution)
            if key not in grouped:
                grouped[key] = {'solution': solution, 'energy': energy, 'num_occurrences': 0}
            grouped[key]['num_occurrences'] += 1
        solutions = sorted(grouped.values(), key=lambda item: (item['energy'], -item['num_occurrences']))
        return {'solutions': solutions[:10], 'best_solution': best_solution.tolist(),
                'best_energy': float(best_energy), 'execution_time': time.time() - start_time,
                'num_reads': num_reads, 'algorithm': 'classical_simulated_annealing',
                'execution_mode': self.execution_mode, 'backend': 'cpu'}

    def _calculate_ising_energy(self, spins: np.ndarray, h: np.ndarray, J: np.ndarray) -> float:
        quadratic = sum(float(J[i, j]) * int(spins[i]) * int(spins[j])
                        for i in range(len(spins)) for j in range(i + 1, len(spins)))
        return float(-np.dot(h, spins) - quadratic)


class GroverSearch:
    """Grover 名称仅保留接口兼容；当前只执行明确的经典穷举。"""

    def __init__(self, num_qubits: int):
        if not isinstance(num_qubits, int) or num_qubits <= 0:
            raise ValueError("num_qubits 必须为正整数")
        self.num_qubits = num_qubits
        self.num_items = 2 ** num_qubits

    def search(self, oracle_function: Callable[[int], bool],
               num_iterations: int = None) -> Dict[str, Any]:
        if not callable(oracle_function):
            raise TypeError("oracle_function 必须可调用")
        if num_iterations is None:
            num_iterations = int(np.pi / 4 * np.sqrt(self.num_items))
        return self._classical_grover_simulation(oracle_function, num_iterations)

    def _quantum_grover_search(self, oracle_function: Callable, num_iterations: int) -> Dict[str, Any]:
        raise NotImplementedError(
            "通用 Python oracle 尚未编译为真实量子线路；随机 Z 门不是 oracle，禁用该量子路径。"
        )

    def _classical_grover_simulation(self, oracle_function: Callable, num_iterations: int) -> Dict[str, Any]:
        start_time = time.time()
        target_items = [i for i in range(self.num_items) if oracle_function(i)]
        found = target_items[0] if target_items else -1
        return {'found_item': found, 'success_probability': 1.0 if target_items else 0.0,
                'iterations': num_iterations, 'execution_time': time.time() - start_time,
                'target_items': target_items, 'search_space_size': self.num_items,
                'algorithm': 'classical_exhaustive_search',
                'execution_mode': 'classical_fallback', 'backend': 'cpu',
                'note': '经典穷举结果；未执行 Grover 量子线路'}

    def _add_oracle(self, circuit: QuantumCircuit, oracle_function: Callable):
        raise NotImplementedError("通用 oracle 量子编译未实现")

    def _add_diffusion(self, circuit: QuantumCircuit):
        raise NotImplementedError("Grover 量子路径已禁用")


class QuantumMachineLearning:
    """量子/经典算法集成入口。"""

    def __init__(self):
        self.models = {}
        self.optimization_history = []
        logger.info("量子/经典算法系统初始化完成")

    def create_qaoa_optimizer(self, num_qubits: int) -> QAOAOptimizer:
        return QAOAOptimizer(num_qubits)

    def create_quantum_neural_network(self, num_qubits: int, num_layers: int = 3) -> QuantumNeuralNetwork:
        return QuantumNeuralNetwork(num_qubits, num_layers)

    def create_quantum_annealer(self, num_variables: int) -> QuantumAnnealer:
        return QuantumAnnealer(num_variables)

    def create_grover_search(self, num_qubits: int) -> GroverSearch:
        return GroverSearch(num_qubits)

    def optimize_lottery_selection(self, historical_data: List[Dict[str, Any]],
                                   num_selections: int = 6) -> Dict[str, Any]:
        if not historical_data:
            raise ValueError("历史数据不能为空")
        if num_selections <= 0:
            raise ValueError("num_selections 必须为正整数")
        raise NotImplementedError(
            "彩票组合的 QAOA 优化未实现；不会忽略目标函数、随机填号或宣称量子优势。"
        )

    def _analyze_frequency(self, historical_data: List[Dict[str, Any]]) -> Dict[int, float]:
        frequencies = {}
        total = 0
        for entry in historical_data:
            numbers = entry.get('numbers', {})
            red = numbers.get('red', numbers.get('red_balls', []))
            if isinstance(red, str):
                red = [int(x) for x in red.split(',') if x.strip().isdigit()]
            for number in red:
                number = int(number)
                frequencies[number] = frequencies.get(number, 0) + 1
                total += 1
        return {number: count / total for number, count in frequencies.items()} if total else {}

    def _calculate_correlation_matrix(self, historical_data: List[Dict[str, Any]]) -> np.ndarray:
        appearance = np.zeros((len(historical_data), 33))
        for i, entry in enumerate(historical_data):
            numbers = entry.get('numbers', {})
            red = numbers.get('red', numbers.get('red_balls', []))
            if isinstance(red, str):
                red = [int(x) for x in red.split(',') if x.strip().isdigit()]
            for number in red:
                if 1 <= int(number) <= 33:
                    appearance[i, int(number) - 1] = 1
        if len(historical_data) == 0:
            return np.zeros((33, 33))
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.nan_to_num(np.corrcoef(appearance.T))

    def quantum_feature_selection(self, X: np.ndarray, y: np.ndarray,
                                  num_features: int = 5) -> Dict[str, Any]:
        raise NotImplementedError(
            "量子特征选择未实现：现有参数幅值不能作为真实特征重要性，也不会伪装成量子训练。"
        )

    def get_quantum_capabilities(self) -> Dict[str, Any]:
        quantum_algorithms = []
        backends = []
        if QISKIT_AVAILABLE and AER_AVAILABLE:
            quantum_algorithms = ['qnn']
            backends = ['qasm_simulator']
        return {
            'qiskit_available': QISKIT_AVAILABLE,
            'qiskit_aer_available': AER_AVAILABLE,
            'cirq_available': CIRQ_AVAILABLE,
            'supported_algorithms': quantum_algorithms,
            'supported_backends': backends,
            'implemented_classical_algorithms': ['classical_simulated_annealing',
                                                 'classical_exhaustive_search'],
            'unimplemented_quantum_algorithms': ['qaoa', 'vqe', 'qsvm', 'qgan',
                                                 'quantum_annealing', 'grover', 'shor'],
            'execution_modes': ['quantum', 'classical_fallback', 'classical_simulated_annealing'],
            'max_recommended_qubits': 12,
        }


_quantum_ml = None


def get_quantum_ml() -> QuantumMachineLearning:
    global _quantum_ml
    if _quantum_ml is None:
        _quantum_ml = QuantumMachineLearning()
    return _quantum_ml


def main():
    qml = get_quantum_ml()
    print(json.dumps(qml.get_quantum_capabilities(), ensure_ascii=False, indent=2))
    result = qml.create_quantum_annealer(2).solve_ising(
        np.array([0.1, -0.2]), np.array([[0.0, 0.3], [0.3, 0.0]]),
        num_reads=20, annealing_time=10,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    found = qml.create_grover_search(3).search(lambda item: item == 7)
    print(json.dumps(found, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
