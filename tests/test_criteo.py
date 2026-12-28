import json

import numpy as np
import pytest

from persuadable import criteo, effects
from persuadable.rules import RULES
from persuadable.study import MODELS
from persuadable.trials import Trial

GAIN = 0.05


@pytest.fixture(scope="module")
def pooled(tmp_path_factory):
    """Two tests glued together: the busier one also treated more people. True gain: 0.05."""
    rng = np.random.default_rng(0)
    n = 120_000
    busy = rng.random(n) < 0.5
    arm = rng.random(n) < np.where(busy, 0.95, 0.75)
    visit = rng.random(n) < np.where(busy, 0.30, 0.05) + GAIN * arm
    f = rng.normal(0, 1, (n, 12))
    f[:, 0] += 5 * busy
    order = np.argsort(~arm, kind="stable")  # sorted, as the real file is
    table = np.column_stack([f, arm, visit * 0, visit, arm])[order]
    folder = tmp_path_factory.mktemp("criteo")
    header = ",".join([*criteo.NAMES, "treatment", "conversion", "visit", "exposure"])
    np.savetxt(folder / "raw.csv", table, delimiter=",", header=header, comments="", fmt="%.4f")
    patch = pytest.MonkeyPatch()
    patch.setattr(criteo, "TRUTH", 30_000)
    facts = criteo.prepare(folder / "raw.csv", folder / "ready")
    patch.undo()
    return folder / "ready", facts


def test_weighting_removes_a_planted_bias(pooled):
    _, facts = pooled
    assert facts["effect"] > GAIN + 0.03
    assert facts["effect, weighted"] == pytest.approx(GAIN, abs=0.012)
    assert facts["largest gap"] > 0.4 and facts["largest gap, weighted"] < 0.05


def test_scores_need_each_persons_own_chance(pooled):
    trial = criteo.draw(criteo._load(str(pooled[0])), 60_000, 0)
    nothing = np.zeros((len(trial), 2))  # no help from expectations
    right = effects.adjusted(effects.scores(trial, "visit", nothing), 1)
    flat = Trial(trial.x, trial.arm, trial.y, trial.names, trial.arms, trial.share)
    wrong = effects.adjusted(effects.scores(flat, "visit", nothing), 1)
    assert abs(right.value - GAIN) < 4 * right.se
    assert abs(wrong.value - GAIN) > 6 * wrong.se


def test_the_truth_group_is_apart_and_unbiased(pooled):
    d = criteo._load(str(pooled[0]))
    assert len(d["arm"]) == 60_000 and len(d["truth_gain"]) == 30_000
    mine = {row.tobytes() for row in np.asarray(d["x"])}
    assert not any(row.tobytes() in mine for row in np.asarray(d["truth_x"]))
    gain = np.asarray(d["truth_gain"], float)
    assert abs(gain.mean() - GAIN) < 4 * gain.std() / np.sqrt(len(gain))


def test_a_round_is_saved_and_read_back(pooled, tmp_path):
    result = criteo.one_round(str(pooled[0]), 4_000, 0)
    assert result == criteo.one_round(str(pooled[0]), 4_000, 0)
    (tmp_path / "4000-0.json").write_text(json.dumps(result))
    (tmp_path / "4000-1.json").write_text(json.dumps(result))
    by_budget = criteo.results(tmp_path, 4_000)
    assert len(by_budget) == 2 and len(by_budget[0]) == 2
    assert by_budget[1][0]["true"]["buyers"] == pytest.approx(result[1]["true"]["buyers"])


def test_the_summary_judges_a_choice_by_the_truth():
    def trial(value, ordered, lead):
        return {
            "value": {r: (value if r == "S" else 0.010, 0.001) for r in RULES},
            "ordered lead": {m: (ordered if m == "S" else -0.001, 0.001) for m in MODELS},
            "true": {r: 0.010 + (lead if r == "S" else 0) for r in RULES},
            "true lead": {m: (lead if m == "S" else 0.0, 0.0001) for m in MODELS},
            "honest": (0.010, 0.001),
        }

    # S looks best three times. It is proven and better once, unproven and worse twice.
    out = criteo.summary(
        [trial(0.013, 0.005, 0.002), trial(0.012, 0.001, -0.001), trial(0.011, 0.001, -0.00005)]
    )
    assert out["best number"]["chose a worse model"] == pytest.approx(2 / 3)
    assert out["best number"]["clearly worse"] == pytest.approx(1 / 3)
    assert out["careful"]["chose a model"] == pytest.approx(1 / 3)
    assert out["careful"]["chose a worse model"] == 0
    assert out["careful"]["lead"] == pytest.approx(0.002 / 3)
    assert out["value reported"] == pytest.approx(0.012)
    assert out["best number"]["se"] >= 0.0001
