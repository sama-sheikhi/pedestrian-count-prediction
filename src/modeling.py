import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

CAT_FEATURES = ["Sensor_ID"]
BASE_NUM = ["hour_sin", "hour_cos", "dayofweek_sin", "dayofweek_cos",
            "month_sin", "month_cos", "is_weekend"]


def get_estimator(name):
    if name == "ridge":
        return Ridge(alpha=1.0), True
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                     random_state=42, n_jobs=-1), False
    if name == "gradient_boosting":
        return GradientBoostingRegressor(random_state=42), False
    if name == "xgboost":
        return XGBRegressor(n_estimators=300, learning_rate=0.05,
                            max_depth=4, random_state=42), False
    raise ValueError(f"unknown model: {name}")


def build_model(name, num_features, log_target=False):
    estimator, scale = get_estimator(name)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("num", StandardScaler() if scale else "passthrough", num_features),
    ])
    pipe = Pipeline([("pre", pre), ("model", estimator)])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p,
                                          inverse_func=np.expm1)
    return pipe


def evaluate(name, y_true, y_pred):
    return {"model": name,
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2_score(y_true, y_pred)}