"""Нейронная сеть для заявок: расчёт на NumPy совпадает с PyTorch, решения о передаче заявки."""
import numpy as np
import pytest

from planner import textnet

TEXTS = ["стук в шпинделе на высоких оборотах", "течёт масло из гидростанции, давление падает",
         "ошибка привода оси X при разгоне", "не включается насос СОЖ", "", "???", "Сильная вибрация, шум"]


def test_numpy_matches_torch(bundle):
    torch = pytest.importorskip("torch")
    net = bundle.textnet
    model = textnet.torch_net(len(net.vocab) + 2, len(net.classes))
    model.load_state_dict(textnet.torch_state(net.w))
    model.eval()
    with torch.no_grad():
        p_torch = torch.softmax(model(torch.tensor(net.encode(TEXTS))), dim=1).numpy()
    p_numpy = net.predict_proba(TEXTS)
    assert np.abs(p_numpy - p_torch).max() < 1e-5


def test_probabilities(bundle):
    p = bundle.textnet.predict_proba(TEXTS)
    assert p.shape == (len(TEXTS), len(bundle.textnet.classes))
    assert np.allclose(p.sum(axis=1), 1.0)


def test_route_decisions(bundle):
    net = bundle.textnet
    r = net.route(TEXTS, threshold=0.0)
    assert (r.loc[r.index[:4], "решение"] == "передать исполнителю").all()
    assert r.loc[4, "решение"] == "передать диспетчеру"          # пустая заявка всегда к диспетчеру
    assert (net.route(TEXTS, threshold=1.01)["решение"] == "передать диспетчеру").all()
    assert set(r["узел"]) <= set(net.classes)
    assert (r["специалист"].str.len() > 0).all()


def test_threshold_from_validation(bundle):
    assert 0.5 <= bundle.textnet.threshold <= 0.95
    assert textnet.AUTO_ACCURACY == 0.97
