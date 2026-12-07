"""Classical baselines: kNN, logistic regression, random forest, XGBoost."""
from . import knn, logreg, random_forest, xgb

MODELS = {"knn": knn, "logreg": logreg, "random_forest": random_forest, "xgb": xgb}
