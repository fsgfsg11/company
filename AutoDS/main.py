import sys
import os
from agents.orchestrator import Orchestrator

if __name__ == "__main__":
    data_file = "data/raw/sample.csv"
    if len(sys.argv) > 1:
        data_file = sys.argv[1]

    if not os.path.exists(data_file):
        print(f"错误：数据文件不存在 {data_file}")
        sys.exit(1)

    orch = Orchestrator(data_file)
    report = orch.run_pipeline()
    print("成功！查看报告：", report)
