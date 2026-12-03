"""
Checks that the fake world behaves as designed. For maintainers; you don't need this to
run the notebook.

    pytest dev/                                          # offline, about 10 seconds
    BANDITDB_URL=http://localhost:8080 pytest dev/       # also runs BanditDB end to end
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import policies                                            # noqa: E402
import world                                               # noqa: E402
from world import ACTIONS, BEST_ACTION, FEATURES, SEGMENTS  # noqa: E402

N, CAP = policies.N_CLAIMS, policies.REFUND_CAP


@pytest.fixture(scope="module")
def data():
    return world.load()


@pytest.fixture(scope="module")
def baselines(data):
    sim = world.Simulator(data)
    return {p.name: policies.run_policy(p, data, sim)
            for p in (policies.Random(), policies.FixedRule(), policies.Oracle(sim))}


def _share(results, name):
    return results[name]["reward_usd"].sum() / results["Oracle"]["reward_usd"].sum()


def test_claims_are_the_same_every_time():
    a, _ = world.generate()
    b, _ = world.generate()
    assert a.equals(b)


def test_segment_shares_match_the_spec(data):
    shares = data.truth["segment"].value_counts(normalize=True)
    for seg, spec in SEGMENTS.items():
        assert abs(shares[seg] - spec["share"]) < 0.02


def test_context_is_scaled_to_0_1(data):
    assert list(data.contexts.columns) == FEATURES
    assert data.contexts.min().min() >= 0 and data.contexts.max().max() <= 1


def test_best_action_table_matches_the_economics(data):
    """BEST_ACTION is the best action in dollars for most of each segment, before drift.
    Not all: a lost parcel from a low-value customer with a big order is worth a
    specialist more than a refund."""
    sim = world.Simulator(data, drift=False)
    seg = data.truth["segment"].to_numpy()
    for s, best in BEST_ACTION.items():
        idx = np.where(seg == s)[0][:300]
        picks = [ACTIONS[np.argmax([sim.expected_reward_usd(i, a) for a in ACTIONS])] for i in idx]
        assert np.mean([p == best for p in picks]) > 0.8, s


def test_outcomes_do_not_leak_the_segment(data):
    """Regression: the simulator's dice must not repeat the generator's."""
    sim = world.Simulator(data)
    seg = data.truth["segment"].to_numpy()
    means = [sim.u_retain[seg == s].mean() for s in SEGMENTS]
    assert max(means) - min(means) < 0.05


def test_baselines_land_where_designed(baselines):
    assert 0.70 <= _share(baselines, "Fixed rule") <= 0.85
    assert 0.50 <= _share(baselines, "Random") <= 0.65


def test_every_baseline_respects_the_refund_budget(baselines):
    for name, df in baselines.items():
        assert df["refunds_used"].iloc[-1] <= CAP, name


@pytest.mark.skipif("BANDITDB_URL" not in os.environ, reason="needs a BanditDB server")
def test_banditdb_beats_the_fixed_rule(data):
    results = policies.run(data, policies.connect(), progress=False)
    late = slice(1_000, None)
    assert results["BanditDB"]["reward_usd"].iloc[late].sum() > results["Fixed rule"]["reward_usd"].iloc[late].sum()
    assert results["BanditDB"]["refunds_used"].iloc[-1] <= CAP
