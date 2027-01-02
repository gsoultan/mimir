# Writes XGBoost models and what XGBoost answers with them to testdata/xgboost.
# tests/xgboost.rs reads category.json. Run with XGBoost installed:
#   python tools/xgboost/make.py
# Python is needed only to remake these files, never by mimir.
import json, os
import numpy as np
import xgboost as xgb

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "testdata", "xgboost")
rng = np.random.default_rng(7)
n, f = 400, 5
X = rng.normal(size=(n, f)).astype(np.float32)
X[rng.random((n, f)) < 0.1] = np.nan
z = np.nan_to_num(X)
probe = X[:60]


def save(name, booster, answers, fmt="json"):
    booster.save_model(os.path.join(here, f"{name}.{fmt}"))
    rows = [[None if np.isnan(v) else float(v) for v in r] for r in probe]
    with open(os.path.join(here, f"{name}.answers.json"), "w") as w:
        json.dump({"rows": rows, "answers": [float(v) for v in np.asarray(answers, np.float32).ravel()]}, w)


def train(params, y, rounds=30, data=None):
    d = data if data is not None else xgb.DMatrix(X, label=y)
    return xgb.train(params, d, rounds)


y = (z[:, 0] + z[:, 1] * z[:, 2] > 0).astype(np.float32)
b = train({"objective": "binary:logistic", "max_depth": 4, "eta": 0.3, "subsample": 0.8,
           "reg_alpha": 0.3, "gamma": 0.1, "seed": 1}, y)
p = b.predict(xgb.DMatrix(probe))
save("binary", b, np.stack([1 - p, p], 1))
save("binary", b, np.stack([1 - p, p], 1), fmt="ubj")

y3 = (np.digitize(z[:, 0] - z[:, 3], [-0.5, 0.5])).astype(np.float32)
m = train({"objective": "multi:softprob", "num_class": 3, "max_depth": 3, "eta": 0.2}, y3, 20)
save("multi", m, m.predict(xgb.DMatrix(probe)))
save("multi", m, m.predict(xgb.DMatrix(probe)), fmt="ubj")

yr = (3 * z[:, 0] - 2 * z[:, 4] + rng.normal(size=n)).astype(np.float32)
r = train({"objective": "reg:squarederror", "max_depth": 5, "eta": 0.1, "colsample_bynode": 0.6,
           "max_delta_step": 0.5, "seed": 3}, yr, 40)
save("regression", r, r.predict(xgb.DMatrix(probe)))

yp = rng.poisson(np.exp(0.5 * z[:, 0])).astype(np.float32)
po = train({"objective": "count:poisson", "max_depth": 3}, yp, 25)
save("poisson", po, po.predict(xgb.DMatrix(probe)))

da = train({"booster": "dart", "objective": "reg:squarederror", "max_depth": 3, "rate_drop": 0.2,
            "seed": 5}, yr, 20)
save("dart", da, da.predict(xgb.DMatrix(probe)))

Xc = X.copy()
Xc[:, 2] = rng.integers(0, 6, n)
Xc[rng.random(n) < 0.1, 2] = np.nan
yc = (np.isin(np.nan_to_num(Xc[:, 2], nan=-1), [1, 4]) ^ (z[:, 0] > 0)).astype(np.float32)
dc = xgb.DMatrix(Xc, label=yc, feature_types=["q", "q", "c", "q", "q"], enable_categorical=True)
c = xgb.train({"objective": "binary:logistic", "max_depth": 3, "max_cat_to_onehot": 1}, dc, 20)
probe = Xc[:60]
p = c.predict(xgb.DMatrix(probe, feature_types=["q", "q", "c", "q", "q"], enable_categorical=True))
save("category", c, np.stack([1 - p, p], 1))
