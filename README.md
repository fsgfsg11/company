[README.md](https://github.com/user-attachments/files/27319026/README.md)
# AutoDS – 多Agent协同智能决策支持系统

一个基于 Python 和 scikit-learn 的轻量级多智能体（Agent）协作系统，可自动完成从异构数据接入、清洗、特征工程、建模到可解释性报告生成的全流程分析，无需专业数据分析师介入。

## 项目亮点

- **多 Agent 协同**：4 个专用 Agent 各司其职，调度器统一管理上下文。
- **自动化端到端**：从异构数据接入到 HTML 决策报告全自动。
- **可解释性**：集成 SHAP，输出易懂的特征重要性图。
- **模块化**：每个 Agent 独立，可快速替换算法或数据源。
- **轻量级**：无需数据库、GPU，单机秒级完成标准分析。

## 快速开始

### 前提
- Python 3.8 或更高版本

### 安装与运行

```bash
# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows

# 安装依赖
pip install -r requirements.txt

# 运行全流程
python main.py

# 或传入自定义数据文件
python main.py 你的数据文件.csv
```

### 查看结果

打开 `output/reports/analysis_report.html` 查看模型精度报告和 SHAP 特征重要性图。

## 文件结构

```
AutoDS/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── main.py                  # 入口程序
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py      # 调度模块
│   ├── data_agent.py        # 数据接入与清洗Agent
│   ├── feature_agent.py     # 特征工程Agent
│   ├── model_agent.py       # 建模决策Agent
│   └── explanation_agent.py # 结果解释与报告生成Agent
├── data/
│   ├── raw/                 # 原始数据
│   └── processed/           # 清洗后数据（自动生成）
├── output/
│   ├── models/              # 训练好的模型（自动生成）
│   └── reports/             # 分析报告（自动生成）
└── screenshots/             # 运行截图
```

## License

MIT License
