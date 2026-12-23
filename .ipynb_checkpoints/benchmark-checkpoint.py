import time
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# 1. Generate a realistic tabular dataset (20,000 rows, 30 features)
X, y = make_classification(
    n_samples=20_000,
    n_features=30,
    n_informative=15,
    n_redundant=5,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Define models with comparable baseline hyperparameters
models = {
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",  # Fast histogram algorithm (modern default)
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=42,
        verbose=-1,  # Silence training logs
    ),
    "CatBoost": CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.1,
        thread_count=-1,
        random_seed=42,
        verbose=0,  # Silence training logs
    ),
}

# 3. Benchmark training time, inference time, Accuracy, and ROC-AUC
results = []

for name, model in models.items():
    # Train
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    # Predict
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    predict_time = time.perf_counter() - t0

    # Evaluate
    results.append({
        "Model": name,
        "Train Time (s)": round(train_time, 3),
        "Predict Time (s)": round(predict_time, 4),
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
    })

# 4. Display comparison table
df_results = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
print(df_results.to_string(index=False))
