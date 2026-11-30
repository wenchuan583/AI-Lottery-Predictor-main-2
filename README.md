# AI Lottery Predictor

基于 PyQt5 的双色球、大乐透本地可视化分析工具，提供历史数据获取、SQLite 存储、机器学习预测、统计分析、图表展示和数据导出。

> 彩票开奖具有随机性。本项目不保证中奖，模型评分是启发式分析分数，不是中奖概率；已验证记录的号码命中统计也不是中奖率。

## 已实现功能

- 双色球、大乐透历史数据获取与严格号码校验。
- 中国福利彩票、中国体育彩票官方开奖接口，以及明确标记的过期本地缓存。
- SQLite 数据持久化、历史数据迁移和预测记录管理。
- RandomForest、XGBoost、Advanced 模型；安装 TensorFlow 后才启用 LSTM。
- 频率、走势、冷热号、遗漏、奇偶、大小、和值、跨度、连号、重号等分析图表。
- 预测结果的已验证号码命中统计，明确区分“命中评分”和“中奖率”。
- Excel、CSV、JSON、PDF、HTML、PNG 导出。
- 可选 AI 助手、量子算法和超参数优化模块；缺少依赖时会明确报错或禁用。

## 环境要求

- Python 3.10+
- Windows、Linux 或 macOS
- 可视化界面需要 PyQt5；Linux 无桌面环境时可使用 `QT_QPA_PLATFORM=offscreen`

## 安装与启动

```bash
git clone https://github.com/wenchuan583/AI-Lottery-Predictor-main-2.git
cd AI-Lottery-Predictor-main-2

python -m venv .venv
source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
python src/gui/enhanced_main_gui.py
```

可选模块按需安装：

```bash
pip install tensorflow                    # LSTM
pip install optuna                        # Advanced 超参数优化
pip install plotly                        # 增强交互图表
pip install qiskit qiskit-aer cirq        # 量子算法
pip install nltk spacy transformers torch  # AI 助手增强
```

数据库、模型、日志和导出文件会保存在本地，并被 `.gitignore` 排除，不会提交到仓库。

## 测试

```bash
QT_QPA_PLATFORM=offscreen pytest -q \
  test_core_functionality.py \
  test_real_prediction.py \
  test_gui_regressions.py \
  test_advanced_features_simple.py
```

联网测试默认跳过，需要验证真实远程开奖数据时运行：

```bash
RUN_NETWORK_TESTS=1 QT_QPA_PLATFORM=offscreen pytest -q test_real_prediction.py
```

## 项目结构

```text
src/
  core/           SQLite 数据库与迁移
  realtime/       官方开奖数据获取
  ml/             随机森林、XGBoost、Advanced、LSTM
  analysis/       统计分析与预测验证
  gui/            PyQt5 主界面与图表组件
  visualization/  增强图表
  utils/          导出、日志、内存与错误处理
  streaming/      WebSocket 与实时事件处理
  optimization/   参数搜索与智能调优
  quantum/        量子算法及显式经典回退
  ai_assistant/   本地规则与 OpenAI 兼容助手
test_*.py         回归测试
docs/             项目文档
```

## 数据与结果说明

- 远程获取失败时只展示明确标记的过期缓存，不会把不完整数据报告为更新成功。
- 预测模型按时间顺序训练和验证，最新一期只用于推理。
- 启发式评分不是中奖概率，更多训练也不保证未来中奖。
- “至少命中 3 个号码的预测占比”只是号码命中分布，不是中奖率。

## 许可证

本项目基于 MIT License 开源，见 [LICENSE](LICENSE)。

原项目：<https://github.com/Pe0ny9-A/AI-Lottery-Predictor>
