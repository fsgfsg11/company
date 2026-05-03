import pandas as pd
import numpy as np
import os

class DataAgent:
    def __init__(self, file_path):
        self.file_path = file_path

    def load_data(self) -> pd.DataFrame:
        ext = os.path.splitext(self.file_path)[1].lower()
        if ext == '.csv':
            df = pd.read_csv(self.file_path)
        elif ext in ['.xls', '.xlsx']:
            df = pd.read_excel(self.file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
        print(f"[数据Agent] 成功加载 {len(df)} 行数据")
        return df

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in df.columns:
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(
                    df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
                )

        numeric_cols = df.select_dtypes(include=np.number).columns
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df[col] = df[col].clip(lower, upper)

        print("[数据Agent] 数据清洗完成")
        return df
