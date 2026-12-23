"""Writes ONNX models from scikit-learn, PyTorch, LightGBM and XGBoost for the
import tests of gopher-learn, with their outputs computed by ONNX Runtime.

Usage: python foreign.py dir && ONNX_FOREIGN=dir go test -run TestForeignFiles ./onnx

For every <name>.onnx in dir, <name>.json holds the inputs, the outputs of
ONNX Runtime (the value, or the probabilities in the order of "labels") and
the readers that must read the file. Files gopher-learn cannot read have
"unsupported" with a part of the expected error message instead.
Libraries that are not installed are skipped.
"""

import json
import os
import sys
import warnings

import numpy as np
import onnx
import onnxruntime as ort

warnings.filterwarnings("ignore")
rng = np.random.default_rng(7)
folder = sys.argv[1]
os.makedirs(folder, exist_ok=True)
written = []


def data(n=600, d=4, kind="regression", classes=2):
    x = rng.normal(size=(n, d)).astype(np.float32) * np.array([1, 3, 0.5, 10][:d] + [1] * max(0, d - 4), dtype=np.float32)
    z = x[:, 0] + 0.3 * x[:, 1] - 2 * x[:, 2] + 0.05 * x[:, -1] + 0.3 * rng.normal(size=n)
    if kind == "regression":
        return x, (50 + 20 * z).astype(np.float32)
    edges = np.quantile(z, np.linspace(0, 1, classes + 1)[1:-1])
    return x, np.digitize(z, edges)


def meta(model, **entries):
    for k, v in entries.items():
        p = model.metadata_props.add()
        p.key, p.value = k, v if isinstance(v, str) else json.dumps(v)


failed = []


def save(name, model, x, readers=None, unsupported=None, labels=None, output=None):
    """Saves a model and what ONNX Runtime computes for the rows x."""
    try:
        _save(name, model, x, readers, unsupported, labels, output)
    except Exception as e:  # noqa: BLE001 (report every failure at the end)
        print(f"export failed: {name}: {type(e).__name__}: {e}")
        failed.append(name)


def _save(name, model, x, readers, unsupported, labels, output):
    path = os.path.join(folder, name + ".onnx")
    if not isinstance(model, bytes):
        onnx.checker.check_model(model)
        model = model.SerializeToString()
    with open(path, "wb") as f:
        f.write(model)
    fx = {"input": x.astype(np.float64).tolist()}
    if unsupported:
        fx["unsupported"] = unsupported
    else:
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        name_in = s.get_inputs()[0].name
        outs = s.get_outputs()
        dtype = np.float64 if s.get_inputs()[0].type == "tensor(double)" else np.float32
        res = dict(zip([o.name for o in outs], s.run(None, {name_in: x.astype(dtype)})))
        if output is None:
            # the float output: probabilities of a classifier, else the value
            cand = [o.name for o in outs if o.type in ("tensor(float)", "tensor(double)") or o.type.startswith("seq")]
            output = cand[-1]
        got = res[output]
        if isinstance(got, list):  # ZipMap: a list of dicts
            keys = labels if labels is not None else list(got[0].keys())
            got = [[row[k] for k in keys] for row in got]
        fx["want"] = np.asarray(got, dtype=np.float64).reshape(len(x), -1).tolist()
        fx["readers"] = readers or ["model"]
        if labels is not None:
            fx["labels"] = [str(l) for l in labels]
    with open(os.path.join(folder, name + ".json"), "w") as f:
        json.dump(fx, f)
    written.append(name)


def sklearn_models():
    try:
        from skl2onnx import to_onnx
        from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingRegressor,
                                      RandomForestClassifier, RandomForestRegressor)
        from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
    except ImportError as e:
        print("skipping scikit-learn:", e)
        return
    opset = {"": 17, "ai.onnx.ml": 3}

    def conv(model, x, zipmap=False):
        options = None
        if hasattr(model, "classes_") and not zipmap:
            options = {id(model): {"zipmap": False}}
        return to_onnx(model, x[:1], target_opset=opset, options=options)

    x, y = data()
    save("sklearn-linear-regression", conv(LinearRegression().fit(x, y), x), x[:100], ["model", "network", "regression"])
    m = make_pipeline(StandardScaler(), Ridge(alpha=0.5)).fit(x, y)
    save("sklearn-scaler-ridge", to_onnx(m, x[:1], target_opset=opset), x[:100], ["model", "network", "regression"])
    m = make_pipeline(MinMaxScaler(), MLPRegressor(hidden_layer_sizes=(16, 8), max_iter=300, random_state=1)).fit(x, y)
    save("sklearn-minmax-mlp-regressor", to_onnx(m, x[:1], target_opset=opset), x[:100], ["model", "network"])
    save("sklearn-gb-regressor", conv(GradientBoostingRegressor(n_estimators=40, max_depth=3, random_state=1).fit(x, y), x), x[:200], ["model", "gbdt"])
    save("sklearn-random-forest-regressor", conv(RandomForestRegressor(n_estimators=15, max_depth=5, random_state=1).fit(x, y), x), x[:200], ["model", "gbdt"])
    save("sklearn-hist-gb-regressor", conv(HistGradientBoostingRegressor(max_iter=30, random_state=1).fit(x, y), x), x[:200], ["model", "gbdt"])

    # ai.onnx.ml opset 5: newer converters may write TreeEnsemble
    opset5 = {"": 21, "ai.onnx.ml": 5}
    try:
        onx = to_onnx(GradientBoostingRegressor(n_estimators=20, max_depth=3, random_state=1).fit(x, y), x[:1], target_opset=opset5)
        save("sklearn-gb-regressor-ml5", onx, x[:200], ["model", "gbdt"])
    except Exception as e:  # noqa: BLE001 (an older converter)
        print("skipping ai.onnx.ml opset 5:", e)

    for k in (2, 3):
        x, y = data(kind="classification", classes=k)
        lr = LogisticRegression(max_iter=500).fit(x, y)
        save(f"sklearn-logistic-{k}", conv(lr, x), x[:100], ["model", "network", "logistic"], labels=lr.classes_.tolist())
        gb = GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=1).fit(x, y)
        save(f"sklearn-gb-classifier-{k}", conv(gb, x), x[:200], ["model", "gbdt"], labels=gb.classes_.tolist())
        mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(12,), max_iter=400, random_state=1)).fit(x, y)
        save(f"sklearn-scaler-mlp-classifier-{k}", to_onnx(mlp, x[:1], target_opset=opset, options={id(mlp.steps[-1][1]): {"zipmap": False}}), x[:100],
             ["model", "network"], labels=mlp.classes_.tolist())
    # string labels and the default ZipMap output
    x, y = data(kind="classification", classes=3)
    names = np.array(["low", "mid", "high"])[y]
    lr = LogisticRegression(max_iter=500).fit(x, names)
    save("sklearn-logistic-strings-zipmap", conv(lr, x, zipmap=True), x[:100], ["model", "logistic"], labels=lr.classes_.tolist())

    # models the reader refuses
    x, y = data(kind="classification", classes=3)
    save("sklearn-random-forest-classifier", conv(RandomForestClassifier(n_estimators=5, random_state=1).fit(x, y), x), x[:10], unsupported="random forest classifier")
    save("sklearn-logistic-ovr", conv(OneVsRestClassifier(LogisticRegression()).fit(x, y), x), x[:10], unsupported="")


def torch_models():
    try:
        import torch
        from torch import nn
    except ImportError as e:
        print("skipping PyTorch:", e)
        return
    torch.manual_seed(1)

    def export(name, net, d, readers, labels=None, dynamo=False, metadata=None):
        metadata = metadata or {}
        net.eval()
        x = (rng.normal(size=(100, d)) * 2).astype(np.float32)
        path = os.path.join(folder, name + ".onnx")
        kwargs = dict(input_names=["input"], output_names=["output"], opset_version=17)
        if dynamo:
            kwargs["dynamo"] = True
            kwargs["dynamic_shapes"] = {"x": {0: torch.export.Dim("N")}}
        else:
            kwargs["dynamic_axes"] = {"input": {0: "N"}, "output": {0: "N"}}
            try:
                torch.onnx.export(net, torch.from_numpy(x[:1]), path, dynamo=False, **kwargs)
            except TypeError:  # PyTorch before 2.5
                torch.onnx.export(net, torch.from_numpy(x[:1]), path, **kwargs)
            m = onnx.load(path)
            meta(m, **metadata)
            save(name, m, x, readers, labels=labels)
            return
        prog = torch.onnx.export(net, (torch.from_numpy(x[:1]),), **kwargs)
        prog.save(path)
        m = onnx.load(path)
        meta(m, **metadata)
        save(name, m, x, readers, labels=labels)

    class MLP(nn.Module):
        def __init__(self, d, out, act, norm=None, final=None):
            super().__init__()
            layers = [nn.Linear(d, 16)]
            if norm == "batch":
                layers.append(nn.BatchNorm1d(16))
            if norm == "layer":
                layers.append(nn.LayerNorm(16))
            layers += [act(), nn.Dropout(0.2), nn.Linear(16, 8), act(), nn.Linear(8, out)]
            if final is not None:
                layers.append(final)
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)

    def trained(net, d):
        # a few steps, so batch norm statistics and weights are not trivial
        opt = torch.optim.Adam(net.parameters(), lr=0.01)
        net.train()
        for _ in range(30):
            x = torch.randn(64, d) * 2
            loss = net(x).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net

    export("torch-relu-regression", trained(MLP(5, 1, nn.ReLU), 5), 5, ["model", "network"])
    net = trained(MLP(4, 3, nn.Tanh, "batch", nn.Softmax(dim=1)), 4)
    export("torch-tanh-batchnorm-softmax", net, 4, ["model", "network"], ["a", "b", "c"], metadata={"labels": ["a", "b", "c"]})
    net = trained(MLP(3, 1, nn.ReLU, "layer", nn.Sigmoid()), 3)
    export("torch-layernorm-sigmoid-binary", net, 3, ["model", "network"], ["no", "yes"], metadata={"labels": ["no", "yes"], "features": ["a", "b", "c"]})
    net = trained(MLP(6, 1, nn.Sigmoid), 6)
    export("torch-sigmoid-regression", net, 6, ["model", "network"])
    try:
        import onnxscript  # noqa: F401 (the dynamo exporter needs it)
        net = trained(MLP(4, 2, nn.ReLU, None, nn.Softmax(dim=-1)), 4)
        export("torch-dynamo-softmax", net, 4, ["model", "network"], ["0", "1"], dynamo=True)
    except ImportError as e:
        print("skipping the dynamo exporter:", e)
    except Exception as e:  # noqa: BLE001 (report and go on)
        print("dynamo export failed:", e)


def boosting_models():
    try:
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType
    except ImportError as e:
        print("skipping onnxmltools:", e)
        return
    try:
        import lightgbm as lgb
        x, y = data()
        m = lgb.LGBMRegressor(n_estimators=30, num_leaves=8, verbose=-1).fit(x, y)
        save("lightgbm-regressor", onnxmltools.convert_lightgbm(m, initial_types=[("input", FloatTensorType([None, 4]))], target_opset=17), x[:200], ["model", "gbdt"])
        for k in (2, 3):
            x, y = data(kind="classification", classes=k)
            m = lgb.LGBMClassifier(n_estimators=20, num_leaves=8, verbose=-1).fit(x, y)
            onx = onnxmltools.convert_lightgbm(m, initial_types=[("input", FloatTensorType([None, 4]))], target_opset=17, zipmap=False)
            save(f"lightgbm-classifier-{k}", onx, x[:200], ["model", "gbdt"], labels=m.classes_.tolist())
    except ImportError as e:
        print("skipping LightGBM:", e)
    try:
        import xgboost as xgb
        x, y = data()
        m = xgb.XGBRegressor(n_estimators=30, max_depth=3, base_score=float(np.mean(y))).fit(x, y)
        save("xgboost-regressor", onnxmltools.convert_xgboost(m, initial_types=[("input", FloatTensorType([None, 4]))], target_opset=17), x[:200], ["model", "gbdt"])
        for k in (2, 3):
            x, y = data(kind="classification", classes=k)
            m = xgb.XGBClassifier(n_estimators=20, max_depth=3).fit(x, y)
            onx = onnxmltools.convert_xgboost(m, initial_types=[("input", FloatTensorType([None, 4]))], target_opset=17)
            save(f"xgboost-classifier-{k}", onx, x[:200], ["model", "gbdt"], labels=[str(c) for c in m.classes_.tolist()])
    except ImportError as e:
        print("skipping XGBoost:", e)


for part in (sklearn_models, torch_models, boosting_models):
    try:
        part()
    except Exception as e:  # noqa: BLE001 (go on with the other tools)
        print(f"export failed: {part.__name__}: {type(e).__name__}: {e}")
        failed.append(part.__name__)
print(f"wrote {len(written)} models to {folder} (ONNX Runtime {ort.__version__}, ONNX {onnx.__version__})")
sys.exit(1 if failed else 0)
