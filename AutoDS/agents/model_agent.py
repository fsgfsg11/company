from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
import numpy as np

class ModelAgent:
    def train_best(self, X, y):
        models = {
            '决策树': DecisionTreeClassifier(max_depth=5, random_state=42),
            '随机森林': RandomForestClassifier(n_estimators=100, random_state=42),
            '梯度提升': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        best_score = -1
        best_model = None
        best_name = ''
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        for name, model in models.items():
            scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
            avg = scores.mean()
            print(f"[建模Agent] {name} 交叉验证准确率: {avg:.3f}")
            if avg > best_score:
                best_score = avg
                best_model = model
                best_name = name

        best_model.fit(X, y)
        metrics = {
            'best_model': best_name,
            'cv_accuracy': best_score,
            'params': str(best_model.get_params())
        }
        print(f"[建模Agent] 选择模型: {best_name}, 验证精度: {best_score:.3f}")
        return best_model, metrics
