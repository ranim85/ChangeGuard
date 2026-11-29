import numpy as np

from changeguard.data.logs import EOS, NextKeyDataset
from changeguard.evaluation.metrics import best_threshold, classification_report, popt, recall_at_effort
from changeguard.text import Vocab, tokenize


def test_tokenize_normalises_identifiers():
    toks = tokenize("HBASE-1234 Fix NPE in RegionServer, see https://x.y/z (commit abc1234def)")
    assert "<issue>" in toks and "<url>" in toks and "<sha>" in toks
    assert "fix" in toks and "npe" in toks
    assert not any(t.startswith("hbase") for t in toks)


def test_tokenize_drops_signoff_lines():
    assert "signed" not in tokenize("Add cache\n\nSigned-off-by: Jane <j@x.org>")


def test_vocab_roundtrip(tmp_path):
    v = Vocab.build(["fix bug in parser", "fix race in parser", "add parser test"], min_freq=2)
    ids = v.encode("fix unknownword parser", max_len=5)
    assert len(ids) == 5 and ids[1] == 1 and ids[-1] == 0
    v.save(tmp_path / "v.json")
    assert Vocab.load(tmp_path / "v.json").itos == v.itos


def test_perfect_ranking_metrics():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.95])
    effort = np.ones(6)
    rep = classification_report(y, p, best_threshold(y, p), effort)
    assert rep["auc"] == 1.0 and rep["f1"] == 1.0 and rep["mcc"] == 1.0
    assert abs(popt(y, p, effort) - 1.0) < 1e-6


def test_recall_at_effort_prefers_small_risky_changes():
    y = np.array([1, 1, 0, 0])
    effort = np.array([10.0, 10.0, 40.0, 40.0])
    good = recall_at_effort(y, np.array([0.9, 0.9, 0.1, 0.1]), effort)
    bad = recall_at_effort(y, np.array([0.1, 0.1, 0.9, 0.9]), effort)
    assert good == 1.0 and bad == 0.0


def test_next_key_dataset_includes_end_of_session():
    ds = NextKeyDataset([[5, 22, 11]], window=4)
    assert len(ds) == 4
    x, y = ds[3]
    assert y.item() == EOS and x.tolist() == [0, 5, 22, 11]
