import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

class FeatureAgent:
    def process(self, df: pd.DataFrame, target: str):
        y = df[target].values
        X_df = df.drop(columns=[target])

        num_feats = X_df.select_dtypes(include=np.number).columns.tolist()
        cat_feats = X_df.select_dtypes(exclude=np.number).columns.tolist()

        num_transformer = Pipeline([
            ('scaler', StandardScaler())
        ])
        cat_transformer = Pipeline([
            ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ])

        preprocessor = ColumnTransformer(
            transformers=[
                ('num', num_transformer, num_feats),
                ('cat', cat_transformer, cat_feats)
            ])
        X = preprocessor.fit_transform(X_df)

        num_names = num_feats
        if cat_feats:
            cat_names = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(cat_feats)
            feature_names = list(num_names) + list(cat_names)
        else:
            feature_names = num_names

        print(f"[特征Agent] 生成 {X.shape[1]} 个特征")
        return X, y, feature_names
