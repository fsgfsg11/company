import shap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os
from jinja2 import Template

class ExplainerAgent:
    def generate_report(self, model, X, y, feature_names, metrics, output_dir='output/reports'):
        os.makedirs(output_dir, exist_ok=True)

        explainer = shap.TreeExplainer(model)
        sample_X = X[:100] if X.shape[0] > 100 else X
        shap_values = explainer.shap_values(sample_X)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        plt.figure()
        shap.summary_plot(shap_values, sample_X, feature_names=feature_names, show=False)
        shap_path = os.path.join(output_dir, 'shap_summary.png')
        plt.savefig(shap_path, bbox_inches='tight', dpi=100)
        plt.close()

        report_html = self._render_html(metrics, shap_path)
        report_path = os.path.join(output_dir, 'analysis_report.html')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_html)

        print(f"[解释Agent] 报告已保存至 {report_path}")
        return report_path

    def _render_html(self, metrics, shap_img):
        template = Template("""
        <html>
        <head><meta charset="utf-8"><title>智能分析报告</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            h1 { color: #2c3e50; }
            .metric { background: #ecf0f1; padding: 10px; margin: 10px 0; border-radius: 4px; }
        </style>
        </head>
        <body>
            <h1>智能决策分析报告</h1>
            <div class="metric"><strong>最优模型：</strong>{{ metrics.best_model }}</div>
            <div class="metric"><strong>交叉验证准确率：</strong>{{ "%.2f" % metrics.cv_accuracy }}</div>
            <div class="metric"><strong>模型参数：</strong>{{ metrics.params }}</div>
            <h2>特征重要性 (SHAP)</h2>
            <img src="{{ shap_img }}" width="800">
            <p><small>自动生成于 AutoDS 多Agent系统</small></p>
        </body>
        </html>
        """)
        return template.render(metrics=metrics, shap_img=os.path.basename(shap_img))
