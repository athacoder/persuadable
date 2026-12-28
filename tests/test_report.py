import json

import pytest

from persuadable import criteo, report, site, study
from persuadable.effects import Effect
from persuadable.world import build


def test_customers_needed_by_hand():
    # Error bars shrink with the square root of the trial, so a quarter of the lead needs 16 times.
    now = report.customers_needed(Effect(0, 0.01), 1_000, 0.028016)
    assert now == pytest.approx(1_000, rel=0.001)
    assert report.customers_needed(Effect(0, 0.01), 1_000, 0.028016 / 4) == pytest.approx(16 * now)


def result(values, leads, true):
    pairs = {r: (v, 1.0) for r, v in zip(study.RULES, values, strict=True)}
    lead = {m: (v, 1.0) for m, v in zip(study.MODELS, leads, strict=True)}
    return {
        "value": pairs,
        "ordered lead": lead,
        "honest": (1.0, 1.0),
        "true": dict(zip(study.RULES, true, strict=True)),
    }


def test_careful_needs_a_clear_lead():
    small = result([1, 2, 0, 0, 0], [2.0, 0, 0, 0], [3, 2, 2, 2, 2])  # 2.0 would pass a lone test
    large = result([1, 0, 9, 0, 0], [0, 4.0, 0, 0], [1, 1, 5, 1, 1])
    assert study.choose(small, "best number") == "S"
    assert study.choose(small, "careful") == "buyers"
    assert study.choose(large, "careful") == "T"
    s = study.summary([small, large])
    assert s["best number"] == {"chose a model": 1, "chose a worse model": 0.5, "earned": 3.5}
    assert s["careful"] == {"chose a model": 0.5, "chose a worse model": 0, "earned": 4}
    assert s["best possible"] == 4


def test_results_reach_the_website_file(customers, tmp_path):
    (tmp_path / "study").mkdir()
    for kind in study.KINDS:
        rounds = [study.world_round(build(customers, kind), 1_000, 0)]
        for n in study.SIZES:
            (tmp_path / "study" / f"{kind}-{n}.json").write_text(json.dumps(rounds))
    (tmp_path / "criteo").mkdir()
    ad_trial = result([1, 2, 0, 0, 0], [0, 0, 0, 0], [3, 2, 2, 2, 2])
    ad_trial["true lead"] = {m: (-1.0, 0.1) for m in study.MODELS}
    for n in criteo.SIZES:
        for s in range(2):
            (tmp_path / "criteo" / f"{n}-{s}.json").write_text(json.dumps([ad_trial] * 2))
    (tmp_path / "criteo-audit.json").write_text("{}")
    small = customers.take(slice(0, 3_000))
    y = {o: small.y["visit"] for o in ("visit", "spend")}
    trial = type(small)(small.x, small.arm, y, small.names, small.arms, small.share)
    text = report.text(report.write(trial, tmp_path / "email.json"))
    assert "3,000 customers" in text
    site.write(tmp_path, tmp_path / "data.json")
    data = json.loads((tmp_path / "data.json").read_text())
    assert [s["customers"] for s in data["sizes"]] == list(study.SIZES)
    assert [s["customers"] for s in data["real"]] == sorted(criteo.SIZES)
    assert data["real"][0]["budgets"]["0.1"]["best number"]["chose a worse model"] == 1
    assert len(data["games"]) == 6 and set(data["games"][0]["true"]) == set(study.RULES)
