import pytest

from cyberguard.analysis import risk_level


def test_flags_abusive_text(analyzer):
    r = analyzer.analyze("you are an ugly stupid loser")
    assert r["is_bullying"] and r["score"] >= r["threshold"]
    assert r["verdict"].startswith("⚠️") and r["category"]
    assert {h["word"] for h in r["highlights"]} & {"ugly", "stupid", "loser"}


def test_clean_text_passes(analyzer):
    r = analyzer.analyze("what a lovely sunny day")
    assert not r["is_bullying"] and r["bullying_labels"] == [] and r["highlights"] == []


def test_probabilities_sum_to_one(analyzer):
    r = analyzer.analyze("you idiot")
    assert sum(r["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-2)


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_rejected(analyzer, bad):
    with pytest.raises(ValueError):
        analyzer.analyze(bad)


def test_too_long_rejected(analyzer):
    with pytest.raises(ValueError):
        analyzer.analyze("a" * 201)


def test_risk_levels_monotonic():
    order = ["very_low", "low", "moderate", "high", "very_high"]
    levels = [order.index(risk_level(s, 0.4)) for s in (0.05, 0.3, 0.5, 0.8, 0.95)]
    assert levels == sorted(levels) and levels[0] == 0 and levels[-1] == 4


def test_non_english_gets_warning(analyzer):
    r = analyzer.analyze("Das ist ein sehr schöner Tag und ich gehe heute spazieren")
    assert r["language"]["code"] == "de" and r["language"]["warning"]
