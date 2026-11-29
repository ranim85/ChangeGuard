import pytest
import torch

from changeguard.models import ChangeRiskNet, LogKeyGRU


def _batch(b=4, t=12, k=8, f=13, vocab=50):
    msg = torch.randint(1, vocab, (b, t))
    msg[0] = 0                                   # an empty message must not crash
    mask = torch.zeros(b, k, dtype=torch.bool)
    mask[:, -3:] = True
    return msg, torch.randn(b, f), torch.randn(b, k, f + 1), mask


@pytest.mark.parametrize("cell", ["gru", "lstm"])
@pytest.mark.parametrize("attention", [True, False])
def test_change_risk_net_shapes(cell, attention):
    model = ChangeRiskNet(vocab_size=50, n_metrics=13, n_hist_features=14, cell=cell,
                          attention=attention, hidden=16, emb_dim=8)
    logits, attn = model(*_batch(), return_attention=True)
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()
    if attention:
        assert attn.shape == (4, 12)
        assert torch.allclose(attn.sum(-1), torch.ones(4), atol=1e-5)


def test_attention_ignores_padding():
    model = ChangeRiskNet(vocab_size=50, n_metrics=13, n_hist_features=14, hidden=16, emb_dim=8)
    msg, m, h, hm = _batch()
    msg[1, 5:] = 0
    _, attn = model(msg, m, h, hm, return_attention=True)
    assert attn[1, 5:].sum() < 1e-3


def test_ablation_views():
    for kw in ({"use_message": False}, {"use_metrics": False, "use_history": False}):
        model = ChangeRiskNet(vocab_size=50, n_metrics=13, n_hist_features=14, hidden=16, **kw)
        assert model(*_batch()).shape == (4,)
    with pytest.raises(ValueError):
        ChangeRiskNet(50, 13, 14, use_message=False, use_metrics=False, use_history=False)


def test_model_can_overfit_tiny_batch():
    torch.manual_seed(0)
    model = ChangeRiskNet(vocab_size=50, n_metrics=13, n_hist_features=14, hidden=16, dropout=0.0)
    batch = _batch(b=8)
    y = torch.tensor([0, 1] * 4, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(*batch), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_logkey_model(cell):
    model = LogKeyGRU(num_keys=30, hidden=16, cell=cell)
    out = model(torch.randint(0, 30, (5, 10)))
    assert out.shape == (5, 30)
