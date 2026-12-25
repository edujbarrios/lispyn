from pathlib import Path
import pytest
from lispyn import research as r


def test_retrieval():
    assert r.chunk_text("abcde", 3, 1) == ["abc", "cde"]
    assert r.semantic_search([1, 0], [[0, 1], [1, 0]], 1) == [(1, 1.0)]
    with pytest.raises(ValueError):
        r.semantic_search([0], [[1]])
    with pytest.raises(ValueError):
        r.prompt_template("{x.real}", {"x": 1})


def test_science():
    assert r.effect_size([2, 3, 4], [1, 2, 3]) == pytest.approx(1)
    assert r.compare_distributions([1], [2])["ks_distance"] == 1
    assert r.explain_prediction(sum, [1, 2], [0, 0]) == [1, 2]
    assert r.feature_importance([[1, -3], [-3, 1]]) == [2, 2]
    assert r.hyperparameter_search(lambda p: p["n"], {"n": [5, 1]})[0]["score"] == 1
    assert r.walk_forward_validation([1, 2, 3], 2, 1, lambda x, h: [x[-1]])[0]["mae"] == 1


def test_research_hy():
    from lispyn.compiler import run_hy
    path = Path(__file__).resolve().parents[1] / "examples" / "research_tools.hy"
    assert run_hy(path) == 0
