import time
from agents.data_agent import DataAgent
from agents.feature_agent import FeatureAgent
from agents.model_agent import ModelAgent
from agents.explanation_agent import ExplainerAgent

class Orchestrator:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.cache = {}

    def run_pipeline(self):
        print("[调度] 任务启动...")
        start = time.time()

        # 阶段1: 数据接入与清洗
        da = DataAgent(self.data_path)
        raw_df = da.load_data()
        clean_df = da.clean(raw_df)
        self.cache['clean'] = clean_df
        print("[调度] 数据清洗完成")

        # 阶段2: 特征工程
        fa = FeatureAgent()
        X, y, feature_names = fa.process(clean_df, target='risk_label')
        self.cache['X'] = X
        self.cache['y'] = y
        self.cache['feature_names'] = feature_names
        print("[调度] 特征工程完成")

        # 阶段3: 建模决策
        ma = ModelAgent()
        model, metrics = ma.train_best(X, y)
        self.cache['model'] = model
        self.cache['metrics'] = metrics
        print("[调度] 模型训练完成")

        # 阶段4: 结果解释与报告生成
        ea = ExplainerAgent()
        report_path = ea.generate_report(
            model, X, y, feature_names, metrics, output_dir='output/reports'
        )
        self.cache['report'] = report_path

        elapsed = time.time() - start
        print(f"[调度] 全流程完成，耗时 {elapsed:.1f} 秒")
        print(f"[调度] 报告已生成: {report_path}")
        return report_path
