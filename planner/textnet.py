"""Нейронная сеть для маршрутизации заявок операторов: по тексту заявки определяет узел станка,
а по узлу специалиста ремонтной службы.

Сеть свёрточная по символам (char-CNN): заявки короткие, с опечатками и сокращениями, поэтому
сочетания символов работают надёжнее слов. Обучение на PyTorch (функция train). В приложении сеть
считается копией весов на NumPy (класс CharCNN), так приложение не зависит от PyTorch;
совпадение двух расчётов проверяет тест tests/test_textnet.py.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

MAX_LEN = 120
KERNELS = (3, 5, 7)
EMB, FILTERS = 48, 96
SEED = 42
AUTO_ACCURACY = 0.97   # требуемая точность автоматической передачи заявки на проверочной части


def labeled_requests(clean):
    """Заявки с узлом, который указал ремонтник в наряде по этой заявке."""
    r = clean.requests
    o = clean.orders[clean.orders["request_id"].notna()][["request_id", "component_name"]]
    o = o.dropna(subset=["component_name"]).drop_duplicates("request_id", keep="first")
    d = r.merge(o, on="request_id", how="left")
    d["text"] = d["request_text"].astype(object).map(lambda v: "" if v is None else str(v).strip())
    return d.sort_values("created_at").reset_index(drop=True)


def time_split(d, val_share=0.2, test_share=0.2):
    n = len(d)
    a, b = int(n * (1 - val_share - test_share)), int(n * (1 - test_share))
    return d.iloc[:a], d.iloc[a:b], d.iloc[b:]


class CharCNN:
    """Расчёт обученной сети на NumPy."""

    def __init__(self, vocab, classes, weights, specialist=None, threshold=0.8, meta=None):
        self.vocab = list(vocab)
        self.char_id = {ch: i + 2 for i, ch in enumerate(self.vocab)}   # 0 - заполнитель, 1 - неизвестный символ
        self.classes = list(classes)
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.specialist = specialist or {}
        self.threshold = threshold
        self.meta = meta or {}

    def encode(self, texts):
        out = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.char_id.get(ch, 1) for ch in str(t or "").lower()[:MAX_LEN]]
            out[i, :len(ids)] = ids
        return out

    def logits(self, ids):
        x = self.w["emb"][ids]                                  # (B, L, E)
        feats = []
        for k in KERNELS:
            W, b = self.w[f"conv{k}_w"], self.w[f"conv{k}_b"]     # (F, E, k), (F,)
            pad = k // 2
            xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
            win = np.lib.stride_tricks.sliding_window_view(xp, k, axis=1)   # (B, L, E, k)
            h = np.einsum("blek,fek->blf", win, W, optimize=True) + b
            feats.append(np.maximum(h, 0).max(axis=1))
        h = np.concatenate(feats, axis=1)
        return h @ self.w["out_w"].T + self.w["out_b"]

    def predict_proba(self, texts, batch=256):
        texts = list(texts)
        if not texts:
            return np.zeros((0, len(self.classes)))
        ids = self.encode(texts)
        parts = []
        for s in range(0, len(ids), batch):
            z = self.logits(ids[s:s + batch])
            z = z - z.max(axis=1, keepdims=True)
            e = np.exp(z)
            parts.append(e / e.sum(axis=1, keepdims=True))
        return np.vstack(parts)

    def route(self, texts, threshold=None):
        """Таблица: узел, специалист, уверенность, решение (передать исполнителю или диспетчеру на разбор)."""
        texts = ["" if t is None else str(t) for t in texts]
        th = self.threshold if threshold is None else float(threshold)
        p = self.predict_proba(texts)
        top = p.argmax(axis=1)
        conf = p.max(axis=1)
        blank = np.array([len(t.strip()) < 3 for t in texts], dtype=bool)
        order = np.argsort(-p, axis=1)
        comp = [self.classes[i] for i in top]
        second = [self.classes[order[i, 1]] for i in range(len(texts))] if len(self.classes) > 1 else [None] * len(texts)
        return pd.DataFrame({
            "узел": comp,
            "специалист": [self.specialist.get(c, "") for c in comp],
            "уверенность": np.round(conf, 3),
            "второй вариант": second,
            "решение": np.where((conf >= th) & ~blank, "передать исполнителю", "передать диспетчеру"),
        })

    # --- хранение -------------------------------------------------------------------------------
    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "textnet_weights.npz", **self.w)
        meta = dict(self.meta, vocab="".join(self.vocab), classes=self.classes, specialist=self.specialist,
                    threshold=self.threshold, max_len=MAX_LEN, kernels=list(KERNELS))
        (folder / "textnet.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        meta = json.loads((folder / "textnet.json").read_text(encoding="utf-8"))
        with np.load(folder / "textnet_weights.npz") as z:
            weights = {k: z[k] for k in z.files}
        extra = {k: v for k, v in meta.items() if k not in ("vocab", "classes", "specialist", "threshold",
                                                              "max_len", "kernels")}
        return cls(list(meta["vocab"]), meta["classes"], weights, meta.get("specialist"), meta.get("threshold", 0.8),
                   extra)


def _sci(x):
    """Малое число в записи с запятой и степенью десяти: 8,3·10⁻⁷."""
    if not x:
        return "0"
    mant, exp = f"{x:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant.replace('.', ',')}·10{str(int(exp)).translate(sup)}"


def torch_net(n_chars, n_classes):
    """Та же сеть на PyTorch: вложение символов, три свёртки с max-pooling, выходной слой."""
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(n_chars, EMB, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(EMB, FILTERS, k, padding=k // 2) for k in KERNELS])
            self.drop = nn.Dropout(0.3)
            self.out = nn.Linear(len(KERNELS) * FILTERS, n_classes)

        def forward(self, x):
            h = self.emb(x).transpose(1, 2)
            h = torch.cat([torch.relu(conv(h)).max(dim=2).values for conv in self.convs], dim=1)
            return self.out(self.drop(h))

    return Net()


def torch_state(weights):
    """Веса NumPy в виде state_dict для torch_net."""
    import torch
    sd = {"emb.weight": weights["emb"], "out.weight": weights["out_w"], "out.bias": weights["out_b"]}
    for j, k in enumerate(KERNELS):
        sd[f"convs.{j}.weight"] = weights[f"conv{k}_w"]
        sd[f"convs.{j}.bias"] = weights[f"conv{k}_b"]
    return {k: torch.tensor(np.asarray(v, np.float32)) for k, v in sd.items()}


def torch_available():
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class TextResult:
    net: CharCNN
    metrics: pd.DataFrame
    confusion: pd.DataFrame
    coverage: pd.DataFrame
    history: list
    split: dict
    errors: pd.DataFrame
    notes: list = field(default_factory=list)


def _scores(name, true, pred, specialist):
    st = pd.Series(true).map(specialist)
    sp = pd.Series(pred).map(specialist)
    return {"модель": name, "точность (узел)": accuracy_score(true, pred),
            "macro-F1 (узел)": f1_score(true, pred, average="macro"),
            "точность (специалист)": accuracy_score(st, sp)}


def train(clean, epochs=40, patience=5, progress=None):
    """Обучение сети на PyTorch и сравнение с TF-IDF + логистической регрессией."""
    import torch
    from torch import nn

    say = progress or (lambda *_: None)
    d = labeled_requests(clean)
    d = d[d["text_ok"] & d["component_name"].notna()].reset_index(drop=True)
    if len(d) < 300:
        raise ValueError("Мало заявок с указанным узлом. Для обучения сети нужно не меньше 300")
    tr, va, te = time_split(d)
    classes = sorted(d["component_name"].unique())
    specialist = clean.components.set_index("component_name")["specialist"].to_dict()
    class_id = {c: i for i, c in enumerate(classes)}
    vocab = sorted(set("".join(tr["text"].str.lower())))
    char_id = {ch: i + 2 for i, ch in enumerate(vocab)}

    def encode(texts):
        out = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [char_id.get(ch, 1) for ch in t.lower()[:MAX_LEN]]
            out[i, :len(ids)] = ids
        return torch.tensor(out)

    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    X_tr, X_va, X_te = encode(tr["text"]), encode(va["text"]), encode(te["text"])
    y_tr = torch.tensor(tr["component_name"].map(class_id).to_numpy())
    y_va = va["component_name"].map(class_id).to_numpy()
    net = torch_net(len(vocab) + 2, len(classes))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(SEED)
    best_f1, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(X_tr), generator=gen)
        total = 0.0
        for s in range(0, len(X_tr), 64):
            b = order[s:s + 64]
            opt.zero_grad()
            loss = loss_fn(net(X_tr[b]), y_tr[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            va_pred = net(X_va).argmax(dim=1).numpy()
        f1 = f1_score(y_va, va_pred, average="macro")
        history.append({"эпоха": epoch, "потери на обучении": total / len(X_tr), "macro-F1 на проверке": f1})
        say(f"Эпоха {epoch}, macro-F1 на проверке {f1:.3f}".replace(".", ","))
        if f1 > best_f1 + 1e-4:
            best_f1, wait = f1, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    sd = net.state_dict()
    weights = {"emb": sd["emb.weight"].numpy(), "out_w": sd["out.weight"].numpy(), "out_b": sd["out.bias"].numpy()}
    for j, k in enumerate(KERNELS):
        weights[f"conv{k}_w"] = sd[f"convs.{j}.weight"].numpy()
        weights[f"conv{k}_b"] = sd[f"convs.{j}.bias"].numpy()

    with torch.no_grad():
        p_va_t = torch.softmax(net(X_va), dim=1).numpy()
        p_te_t = torch.softmax(net(X_te), dim=1).numpy()
    np_net = CharCNN(vocab, classes, weights, specialist)
    p_te = np_net.predict_proba(te["text"].tolist())
    max_diff = float(np.abs(p_te - p_te_t).max())

    # порог уверенности: наименьший, при котором точность автоматической передачи на проверке не ниже 97 %
    conf_va, ok_va = p_va_t.max(axis=1), (p_va_t.argmax(axis=1) == y_va)
    threshold = 0.95
    for th in np.round(np.arange(0.50, 0.96, 0.05), 2):
        m = conf_va >= th
        if m.sum() and ok_va[m].mean() >= AUTO_ACCURACY:
            threshold = float(th)
            break
    np_net.threshold = threshold

    say("Сравнение с TF-IDF + логистической регрессией")
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, min_df=2, sublinear_tf=True)
    base = LogisticRegression(C=5.0, max_iter=3000).fit(tfidf.fit_transform(tr["text"]), tr["component_name"])
    base_pred = base.predict(tfidf.transform(te["text"]))
    nn_pred = np.array(classes)[p_te.argmax(axis=1)]
    true = te["component_name"].to_numpy()
    metrics = pd.DataFrame([_scores("Свёрточная сеть по символам", true, nn_pred, specialist),
                            _scores("TF-IDF + логистическая регрессия", true, base_pred, specialist)])
    cm = pd.DataFrame(confusion_matrix(true, nn_pred, labels=classes), index=classes, columns=classes)
    conf_te, ok_te = p_te.max(axis=1), nn_pred == true
    cov = []
    for th in np.round(np.arange(0.5, 1.0, 0.05), 2):
        m = conf_te >= th
        cov.append({"порог уверенности": th, "доля заявок автоматически": m.mean(),
                    "точность автоматической передачи": ok_te[m].mean() if m.sum() else np.nan})
    errors = te.loc[~ok_te, ["created_at", "text", "component_name"]].copy()
    errors["сеть"] = nn_pred[~ok_te]
    errors["уверенность"] = np.round(conf_te[~ok_te], 3)
    split = {"обучение": len(tr), "проверка": len(va), "тест": len(te),
             "тест с": str(te["created_at"].min().date())}
    np_net.meta = {"trained_on": split, "test_accuracy": float(metrics.iloc[0]["точность (узел)"]),
                   "test_specialist_accuracy": float(metrics.iloc[0]["точность (специалист)"]),
                   "numpy_vs_torch_max_diff": max_diff, "epochs": len(history)}
    notes = [f"Наибольшее расхождение вероятностей NumPy и PyTorch на тесте {_sci(max_diff)}"]
    return TextResult(np_net, metrics, cm, pd.DataFrame(cov), history, split, errors, notes)
