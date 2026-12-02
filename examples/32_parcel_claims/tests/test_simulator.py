"""
The simulator is the claim behind the video, so it is tested like code.

    pytest tests/                       # offline checks, about 10 seconds
    BANDITDB_URL=http://localhost:8080 pytest tests/   # also runs BanditDB end to end
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import experiment as ex                      # noqa: E402
from src.generate_data import generate                # noqa: E402
from src.features import FEATURES, build_contexts     # noqa: E402
from src.loop import run_policy                       # noqa: E402
from src.policies import FixedRule, Oracle, Random    # noqa: E402
from src.simulator import Simulator                   # noqa: E402
from src.world import ACTIONS, BEST_ACTION, SEGMENTS  # noqa: E402

N = ex.N_CLAIMS
CAP = ex.REFUND_CAP


@pytest.fixture(scope="module")
def world():
    claims, perception, truth = generate()
    return claims, perception, truth, build_contexts(claims, perception)


def _share(results, name):
    return results[name]["reward_usd"].sum() / results["Oracle"]["reward_usd"].sum()


@pytest.fixture(scope="module")
def baselines(world):
    claims, _, truth, ctx = world
    sim = Simulator(claims, truth, seed=32)
    ids = claims["claim_id"].tolist()
    return {p.name: run_policy(p, ctx, ids, sim, N, CAP) for p in (Random(32), FixedRule(), Oracle(sim, N, CAP))}


def test_generator_is_deterministic():
    a, _, _ = generate()
    b, _, _ = generate()
    assert a.equals(b)


def test_segment_shares_match_the_spec(world):
    _, _, truth, _ = world
    shares = truth["segment"].value_counts(normalize=True)
    for seg, spec in SEGMENTS.items():
        assert abs(shares[seg] - spec["share"]) < 0.02


def test_context_is_scaled_to_unit_interval(world):
    ctx = world[3]
    assert list(ctx.columns) == FEATURES
    assert ctx.min().min() >= 0 and ctx.max().max() <= 1


def test_best_action_table_matches_the_economics(world):
    """BEST_ACTION (used to outline chart 3) is the argmax of expected dollars for most of each
    segment, before drift. Not all: a lost parcel from a low-LTV customer with a big order is
    worth a specialist more than a refund."""
    claims, _, truth, _ = world
    sim = Simulator(claims, truth, seed=32, drift=False)
    seg = truth["segment"].to_numpy()
    for s, best in BEST_ACTION.items():
        idx = np.where(seg == s)[0][:300]
        picks = [ACTIONS[np.argmax([sim.expected_reward_usd(i, a) for a in ACTIONS])] for i in idx]
        assert np.mean([p == best for p in picks]) > 0.8, s


def test_outcomes_do_not_leak_the_segment(world):
    """Regression: the simulator's draws must be independent of the generator's."""
    claims, _, truth, _ = world
    sim = Simulator(claims, truth, seed=32)
    seg = truth["segment"].to_numpy()
    means = [sim.u_retain[seg == s].mean() for s in SEGMENTS]
    assert max(means) - min(means) < 0.05


def test_oracle_beats_baselines_by_the_designed_margin(baselines):
    fixed, rand = _share(baselines, "Fixed rule"), _share(baselines, "Random")
    assert 0.70 <= fixed <= 0.85, fixed
    assert 0.50 <= rand <= 0.65, rand


def test_every_policy_respects_the_refund_budget(baselines):
    for name, df in baselines.items():
        assert df["refunds_used"].iloc[-1] <= CAP, name


@pytest.mark.skipif("BANDITDB_URL" not in os.environ, reason="needs a BanditDB server")
def test_banditdb_beats_the_fixed_rule(world):
    from src.banditdb_policy import connect
    claims, perception, truth, ctx = world
    results = ex.run(ex.Data(claims, perception, truth, ctx), connect(), progress=False)
    late = slice(1_000, None)
    b = results["BanditDB"]["reward_usd"].iloc[late].sum()
    f = results["Fixed rule"]["reward_usd"].iloc[late].sum()
    assert b > f
    assert results["BanditDB"]["refunds_used"].iloc[-1] <= CAP
