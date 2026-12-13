"""Grounding (experiments/ground.py): the fits, the library, and a
controller's latents on its own rollouts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")

from expliccit_env.labels import WINDOWED, WINDOWS_MS, label_name  # noqa: E402
from expliccit_env.policy import OBS_DIM  # noqa: E402
from expliccit_env.train import actors, data, fit, lcfs  # noqa: E402
from expliccit_env.train.recurrent import OBS_MIN_RTT, decision_steps  # noqa: E402
from expliccit_env.train.spec import Bins, Net1Spec, PPOSpec  # noqa: E402

from .test_train import EXPLICCIT_LCFS, _noisy  # noqa: E402

_PATH = Path(__file__).resolve().parents[1] / "experiments" / "ground.py"
_spec = importlib.util.spec_from_file_location("ground", _PATH)
assert _spec is not None and _spec.loader is not None
ground: Any = importlib.util.module_from_spec(_spec)
sys.modules["ground"] = ground
_spec.loader.exec_module(ground)


def test_ground_probe_scores_linear_and_quadratic_relations() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 3))
    y = np.stack([z @ [1.0, -2.0, 0.5] + 3, z[:, 0] * z[:, 1], rng.normal(size=4000)], axis=1)
    y[::7, 0] = np.nan  # undefined rows are left out, not scored as errors
    fit, score = slice(0, 3000), slice(3000, None)
    linear = ground.r2(z[fit], y[fit], z[score], y[score])
    assert linear[0] > 0.999 and linear[1] < 0.1 and linear[2] < 0.05
    q = ground.quadratic(z)
    assert q.shape == (4000, 9)
    assert ground.r2(q[fit], y[fit], q[score], y[score])[1] > 0.999
    # A variable that is sometimes undefined: its indicator carries that.
    b = z.copy()
    b[z[:, 2] > 1, 2] = np.nan
    b_fit, b_score = ground.filled(b[fit], b[score])
    assert b_fit.shape[1] == 4 and np.isfinite(b_score).all()
    target = np.isnan(b[:, 2:3]).astype(np.float64)
    assert ground.r2(b_fit, target[fit], b_score, target[score])[0] > 0.999


def test_ground_selection_finds_the_features_that_span_the_latents() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(6000, 6))
    gap = rng.random(6000) < 0.2  # feature 4 is undefined on a fifth of the rows
    cols = [np.ones(6000), *x.T, (gap - gap.mean()) / gap.std()]
    cols[5] = np.where(gap, 0.0, x[:, 4])
    design = np.stack(cols, axis=1)
    lib = ground.Library(
        names=tuple(f"f{i}" for i in range(6)),
        variable=tuple(f"v{i // 2}" for i in range(6)),
        columns=((1,), (2,), (3,), (4,), (5, 7), (6,)),
        same_as={},
        fit=design[:4000],
        score=design[4000:],
        base=(),
        base_fit=np.zeros((4000, 0)),
        base_score=np.zeros((2000, 0)),
    )
    # Two latents: mixes of features 1 and 4, where 4 also acts by being undefined.
    z = np.stack([2 * x[:, 1] + cols[5] + 3 * gap, x[:, 1] - cols[5]], axis=1)
    z += 0.01 * rng.normal(size=z.shape)
    m = ground.Moments.of(lib, z[:4000], z[4000:])
    order = ground.greedy(lib, m, list(range(6)), 3)
    assert set(order[:2]) == {1, 4}
    # The latents are read as places, so a mix is near linear and not exactly so.
    assert m.r2(ground._columns(lib, order[:2])).min() > 0.9
    assert m.r2(ground._columns(lib, order[:1])).min() < 0.9
    sel = ground._selection(lib, (z[:4000], z[4000:]))
    assert sel["formulas"] == [] and sel["formula_path"] == sel["hidden_path"]
    assert sel["flexible"]["picked"] > 0.99
    assert sel["library"] > 0.9


def test_the_grounding_library_holds_every_stored_label_and_composite() -> None:
    rng = np.random.default_rng(2)
    stored = {c for name in lcfs.LCF_UNITS for c in lcfs.columns([name])}
    labels = lcfs.Labels({c: rng.uniform(1, 1e7, 50).astype(np.float32) for c in stored})
    names, b = ground.base_variables(SimpleNamespace(labels=labels))
    # Every label in every window it has, and every composite: nothing is listed twice.
    assert set(names) == set(lcfs.LCF_UNITS) and b.shape == (50, len(names))
    assert {label_name(n, w) for n in WINDOWED for w in WINDOWS_MS} <= set(names) | {
        label_name("drop_fraction", w) for w in WINDOWS_MS
    }
    # A label column that no LCF names still joins; the window in force,
    # which the steps carry for fitted formulas, does not.
    labels["made_up_bytes"] = np.full(50, 2000.0, np.float32)
    labels[lcfs.WINDOW] = np.full(50, 40.0, np.float32)
    names = ground.base_variables(SimpleNamespace(labels=labels))[0]
    assert "made_up_bytes" in names and lcfs.WINDOW not in names
    # With only one window stored, the other window's composites are left out.
    short = lcfs.Labels({k: v for k, v in labels.items() if not k.endswith("_10ms")})
    assert not any(
        n.endswith("_10ms") for n in ground.base_variables(SimpleNamespace(labels=short))[0]
    )
    # Taking a label out takes out both windows and what is computed from it.
    assert ground.sources("capacity_bps_10ms") == {"capacity_bps"}
    assert ground.sources("fair_share_bps_10ms") == {"capacity_bps", "active_flows"}
    assert ground.sources("sender_cwnd") == {"sender_cwnd"}


def _steps(n_episodes: int, length: int, rng: np.random.Generator) -> Any:
    """Episodes of ``length`` steps with two random-walk variables."""
    n = n_episodes * length
    obs = np.zeros((n, OBS_DIM), np.float32)
    obs[:, OBS_MIN_RTT] = 20.0  # a decision every second step
    return SimpleNamespace(
        obs=obs,
        episode=np.repeat(np.arange(n_episodes), length),
        step=np.tile(np.arange(length), n_episodes),
    )


def test_decisions_are_the_graphs_and_leave_out_each_episodes_last_step() -> None:
    s = _steps(3, 11, np.random.default_rng(0))
    d = ground.decisions(s)
    per = decision_steps(s.obs[:11, OBS_MIN_RTT])
    assert per.tolist() == [0, 2, 4, 6, 8, 10]
    assert d.tolist() == [e * 11 + k for e in range(3) for k in (0, 2, 4, 6, 8)]


def test_the_held_gap_is_the_window_moved_between_decisions_of_one_episode() -> None:
    episode = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1], np.int64)
    cwnd = np.array([4, 8, 8, 8, 16, 2, 4, 4, 4], np.float32)
    d = np.array([0, 2, 3, 5, 7], np.int64)
    # Episode 0: decision 0 set 8, in force at 2 is 8; decision 2 set 8, in
    # force at 3 is 8. Episode 1: decision 5 set 4, in force at 7 is 4. The
    # pair across the episodes' boundary counts for nothing.
    assert ground.held_gap(episode, cwnd, d).tolist() == [0.0, 0.0, 0.0]
    cwnd[2] = 4  # the sender halved the window before decision 2
    assert ground.held_gap(episode, cwnd, d).tolist() == [-1.0, 0.0, 0.0]


def test_the_library_finds_a_windowed_feature_and_drops_repeats() -> None:
    rng = np.random.default_rng(3)
    s = _steps(40, 200, rng)
    n = s.episode.size
    v = np.cumsum(rng.normal(size=(n, 2)), axis=0)
    v = np.concatenate([v, v[:, :1] * 2 + 1], axis=1)  # variable c repeats a
    names = ["a", "b", "c"]
    idx = ground.decisions(s)
    feats, x = ground.features(names, v, s, idx)
    assert x.shape == (idx.size, 3 * 8) and feats[:3] == names
    assert "mean_240ms(b)" in feats and "change_60ms(a)" in feats
    # A window stops at the episode's start: its first step has no change yet.
    first = np.flatnonzero(s.step[idx] == 0)
    assert np.isnan(x[first, feats.index("change_60ms(a)")]).all()
    assert np.array_equal(x[first, feats.index("mean_960ms(b)")], v[idx[first], 1])
    half = idx.size // 2
    lib = ground.Library.of(feats, 3, x[:half], x[half:])
    assert lib.same_as["c"] == "a" and "c" not in lib.names
    assert lib.variable[lib.names.index("mean_240ms(b)")] == "b"
    # A latent that is the 240 ms mean of b: the selection finds that feature.
    z = np.nan_to_num(x[:, [feats.index("mean_240ms(b)")]])
    m = ground.Moments.of(lib, z[:half], z[half:])
    (first_pick,) = ground.greedy(lib, m, list(range(len(lib.names))), 1)
    assert lib.names[first_pick] == "mean_240ms(b)"
    assert m.r2(ground._columns(lib, [first_pick])).min() > 0.999
    # On a subset of the rows, the moments are those of that subset alone.
    keep_f, keep_s = np.arange(half) % 2 == 0, np.arange(idx.size - half) % 3 == 0
    part = lib.rows(keep_f, keep_s)
    sub = ground.Moments.of(part, z[:half][keep_f], z[half:][keep_s])
    assert sub.r2(ground._columns(part, [first_pick])).min() > 0.999


def _campaign(d: Path, s: data.Steps) -> None:
    """Steps as a campaign with step tables stores them."""
    d.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_id": list(s.episode_ids),
                "status": ["ok"] * len(s.episode_ids),
                "spec_json": [json.dumps({"path": {"bw": i}}) for i in range(len(s.episode_ids))],
                "controller": ["agent:x"] * len(s.episode_ids),
            }
        ),
        d / "episodes.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_id": [s.episode_ids[e] for e in s.episode],
                "step": s.step,
                "obs": pa.FixedSizeListArray.from_arrays(pa.array(s.obs.ravel()), OBS_DIM),
                "action": s.action,
                "reward": s.reward,
                "cwnd": s.cwnd,
            }
            | {f"label_{k}": v for k, v in s.labels.items()}
        ),
        d / "steps.parquet",
    )


def _check_concepts(out: Path, runs: list[Path]) -> None:
    ground.concepts(out, runs)
    con = json.loads((out / "concepts.json").read_text())
    assert set(con["runs"]) == {"a", "b", "c"} and con["inputs"][0] == ground.WINDOW
    assert len(con["inputs"]) >= 2
    assert all(len(found) == 2 for found in con["runs"].values())
    for g in (g for found in con["runs"].values() for g in found):
        assert isinstance(g["path"], bool) and isinstance(g["recovered"], bool)
        assert g["window"] <= 1 and g["ceiling"] <= 1
        assert not g["recovered"] or (g["path"] and g["ceiling"] >= ground.FLOOR)
    assert "Recovered:" in (out / "concepts.md").read_text()


def test_a_controllers_latents_are_grounded_on_its_own_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ground, "FLEX_STEPS", 20)  # its value is not under test here
    torch.manual_seed(0)
    steps = _noisy(n_episodes=12)
    net1_spec = Net1Spec(
        width=32, epochs=1, batch_size=256, lcfs=EXPLICCIT_LCFS, output=Bins(bins=8)
    )
    net1 = fit.fit_net1(net1_spec, steps, seed=0)[0]
    spec = PPOSpec.model_validate(
        {
            "paths_from": "unused",
            "net1_from": "unused",
            "u_rule": 0.25,
            "hidden": 8,
            "inputs": "raw",
            "latents": 2,
            "encoder_hidden": 16,
            "action_max": 8.0,
        }
    )
    runs = []
    for name, seed in (("a", 1), ("b", 1), ("c", 2)):  # b is a copy of a
        run = tmp_path / name
        run.mkdir()
        torch.manual_seed(seed)
        actor = actors.new_actor(actors.width(net1, spec), spec)
        torch.save(actor.state_dict(), run / "actor.pt")
        fit.save_net1(net1, net1_spec, run / "net1.pt")
        (run / "ppo_spec.json").write_text(spec.model_dump_json())
        for kind in ("fit", "score"):
            _campaign(run / "ground" / kind / "shards" / "0", steps)
        runs.append(run)
    ctl = ground.Controller.load(runs[0])
    z = ctl.encode(steps.obs[:5])
    with torch.no_grad():
        view = actors.front(net1, spec)(torch.from_numpy(steps.obs[:5]), None)[1]
        want = actors.new_actor(actors.width(net1, spec), spec)
        want.load_state_dict(torch.load(runs[0] / "actor.pt", weights_only=True))
        assert np.allclose(z, want.encode(view).numpy(), atol=1e-6) and z.shape == (5, 2)

    ground.probe(tmp_path / "probe", runs)
    result = json.loads((tmp_path / "probe" / "probe.json").read_text())
    assert set(result["runs"]) == {"a", "b", "c"}
    own = result["runs"]["a"]
    assert (
        own["k"] == 2 and own["fit"] > 100 and len(own["read_linear"]) == len(result["variables"])
    )
    assert np.isfinite(own["decision_linear"]) and np.isfinite(own["decision_quadratic"])
    assert "capacity_bps" in result["variables"] and "sender_cwnd" in result["variables"]
    assert "action collapse" in (tmp_path / "probe" / "summary.md").read_text()
    assert "decoder's memory" in (tmp_path / "probe" / "summary.md").read_text()
    assert {"change_linear", "change_flexible"} <= set(result["runs"]["a"])

    ground.select(tmp_path / "select", runs)
    sel = json.loads((tmp_path / "select" / "select.json").read_text())
    assert sel["pooled"]["2"]["runs"] == 3 and len(sel["runs"]["a"]["path"]) >= 1
    assert sel["runs"]["a"]["path"] == sel["runs"]["b"]["path"]
    # The decision is grounded as the latents are.
    assert len(sel["runs"]["a"]["decision"]["path"]) >= 1
    assert 0 <= sel["runs"]["a"]["own"] <= 1
    assert sel["runs"]["a"]["held"]["decisions"] > 0
    assert "in place of its latents" in (tmp_path / "select" / "summary.md").read_text()

    # Symbolic regression of the latents, where PySR is installed.
    if importlib.util.find_spec("pysr") is not None:
        monkeypatch.setattr(ground, "CONCEPT_ITERATIONS", 2)
        _check_concepts(tmp_path / "concepts", runs)

    # A run without a narrow middle is refused.
    wide = tmp_path / "wide"
    wide.mkdir()
    (wide / "ppo_spec.json").write_text(spec.model_copy(update={"latents": None}).model_dump_json())
    with pytest.raises(SystemExit, match="not a discovery controller"):
        ground.Controller.load(wide)


def _plain_library(x: np.ndarray, fit: int) -> ground.Library:
    design = np.concatenate([np.ones((len(x), 1)), x], axis=1)
    n = x.shape[1]
    return ground.Library(
        names=tuple(f"f{i}" for i in range(n)),
        variable=tuple(f"v{i}" for i in range(n)),
        columns=tuple((i + 1,) for i in range(n)),
        same_as={},
        fit=design[:fit],
        score=design[fit:],
        base=(),
        base_fit=np.zeros((fit, 0)),
        base_score=np.zeros((len(x) - fit, 0)),
    )


def test_pruning_puts_a_feature_that_stood_in_for_a_mix_last() -> None:
    rng = np.random.default_rng(2)
    a, b, junk = rng.normal(size=(3, 6000))
    proxy = a + b + 0.5 * rng.normal(size=6000)  # the best single feature, not a concept
    lib = _plain_library(np.stack([proxy, a, b, junk], axis=1), 4000)
    z = np.stack([a + b, a + 0.8 * b], axis=1) + 0.05 * rng.normal(size=(6000, 2))
    m = ground.Moments.of(lib, z[:4000], z[4000:])
    forward = ground.greedy(lib, m, [0, 1, 2, 3], 3)
    assert forward[0] == 0
    assert set(ground.pruned(lib, m, forward)[:2]) == {1, 2}


def test_the_flexible_fit_sees_a_variable_the_latent_holds_in_another_form() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(6000, 3))
    lib = _plain_library(x, 4000)
    z = np.minimum(x[:, 0], x[:, 1])[:, None] ** 2  # no linear fit follows this
    m = ground.Moments.of(lib, z[:4000], z[4000:])
    assert m.r2(ground._columns(lib, [0, 1, 2]))[0] < 0.5
    assert ground.flexible(lib.fit[:, 1:3], z[:4000], lib.score[:, 1:3], z[4000:]) > 0.95
    assert ground.flexible(lib.fit[:, 3:], z[:4000], lib.score[:, 3:], z[4000:]) < 0.05


def test_the_formula_search_rebuilds_a_composite_from_its_labels() -> None:
    rng = np.random.default_rng(4)
    n = 6000
    raw = {
        "capacity_bps": rng.uniform(5e6, 1e8, n),
        "base_rtt_ns": rng.uniform(1e7, 2e8, n),
        "queue_bytes": rng.uniform(0, 3e5, n),
        "busy_fraction": rng.uniform(0, 1, n),
        "active_flows": rng.integers(1, 6, n).astype(np.float64),
    }
    names = list(raw)
    # The library's own scale, as base_variables gives it.
    x = np.stack([np.log1p(raw[v] * ground._factor(v)) for v in names], axis=1)
    lib = ground.Library.of(names, len(names), x[:4000], x[4000:])
    planted = {
        # HPCC's normalized inflight, q / (C R) + U: a sum no product of powers writes.
        "busy_fraction + queue_bytes/(base_rtt_ns*capacity_bps)": raw["busy_fraction"]
        + 8 * raw["queue_bytes"] / (raw["capacity_bps"] * raw["base_rtt_ns"] * 1e-9),
        # C U, what the link sent: a product with a fraction, which log(1 + U) does not give.
        "busy_fraction*capacity_bps": raw["capacity_bps"] * raw["busy_fraction"],
    }
    for name, truth in planted.items():
        held = np.tanh(2 * (truth - truth.mean()) / truth.std())  # one latent, squashed
        z = (held + 0.1 * rng.normal(size=n))[:, None]
        wider, made = ground.formulas(lib, (z[:4000], z[4000:]), names)
        assert made[0] == name
        m = ground.Moments.of(wider, z[:4000], z[4000:])
        first = ground.greedy(wider, m, list(range(len(wider.names))), 1)[0]
        ranks = ground._places(np.stack([wider.score[:, wider.columns[first][0]], truth[4000:]], 1))
        assert abs(np.mean(ranks[:, 0] * ranks[:, 1])) > 0.999


def test_a_path_lists_what_a_variable_adds_to_the_senders_own_window() -> None:
    rng = np.random.default_rng(5)
    n = 6000
    window, capacity = rng.normal(size=n), rng.normal(size=n)
    # What the window sets (the flow's packets in flight) and what it sets in
    # part (a queue that also tells of the path).
    inflight = window + 0.05 * rng.normal(size=n)
    queue = window - 0.5 * capacity
    names = ["sender_cwnd", "inflight_pkts", "queue_pkts", "capacity_bps", "other"]
    x = np.stack([window, inflight, queue, capacity, rng.normal(size=n)], axis=1)
    lib = ground.Library.of(names, len(names), x[:4000], x[4000:])
    # A latent that is mostly the window, and the change a decision makes.
    for held in (window + 0.3 * capacity, 0.2 * capacity - 0.1 * window):
        z = (held + 0.01 * rng.normal(size=n))[:, None]
        sel = ground._selection(lib, (z[:4000], z[4000:]))
        first = sel["path"][0]
        assert first["feature"] in {"capacity_bps", "queue_pkts"}
        assert sel["own"] < first["mean"] and first["mean"] > 0.95
        assert all(p["feature"] != "sender_cwnd" for p in sel["path"])
        assert sel["hidden_path"][0] == first and sel["flexible"]["own"] < 0.95


def test_alike_formulas_count_once_and_the_simplest_is_kept() -> None:
    x = np.linspace(1, 2, 50)
    found = [
        {"formula": "a*b", "complexity": 5, "r2": 0.9},
        {"formula": "a*b + 0", "complexity": 7, "r2": 0.95},
        {"formula": "c", "complexity": 1, "r2": 0.85},
    ]
    values = [x, 2 * x + 1, np.sin(9 * x)]
    kept = ground.distinct(found, values)
    assert [g["formula"] for g in kept] == ["c", "a*b"]


def test_symbolic_regression_recovers_a_planted_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pysr")
    monkeypatch.setattr(ground, "CONCEPT_ITERATIONS", 20)
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 3, (600, 3))
    z = (x[:, 0] * x[:, 1] / x[:, 2])[:, None]
    found, values = ground.recovered(
        x[:400], z[:400], x[400:], z[400:], ["a", "b", "c"], seed=0, x_all=x
    )
    assert found[0]["r2"] > 0.99 and "[a]" in found[0]["formula"]
    assert np.allclose(values[0], z[:, 0], atol=1e-3)


def test_si_units_follow_the_library() -> None:
    packet_bits = 8.0 * ground.PACKET_SIZE
    assert ground.si_unit("mean_240ms(queue_delay_mean_ns_10ms)") == (1e-3, "s")
    assert ground.si_unit("max_960ms(arrival_rate_bps)") == (1e6, "mol * s^-1")
    assert ground.si_unit(ground.WINDOW) == (packet_bits, "mol")
    assert ground.si_unit("min_960ms(rtt_ratio)") == (1.0, "1")


def test_symbolic_regression_with_units_keeps_dimensionless_formulas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("pysr")
    monkeypatch.setattr(ground, "CONCEPT_ITERATIONS", 20)
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 3, (600, 3))  # a time, a rate and an amount
    z = (x[:, 0] * x[:, 1] / x[:, 2])[:, None]
    found, _ = ground.recovered(
        x[:400],
        z[:400],
        x[400:],
        z[400:],
        ["a", "b", "c"],
        seed=0,
        x_all=x,
        units=["s", "mol * s^-1", "mol"],
    )
    assert found[0]["r2"] > 0.99
    assert all(f"[{n}]" in found[0]["formula"] for n in "abc")


def test_varimax_undoes_a_rotation_of_sparse_loadings() -> None:
    rng = np.random.default_rng(0)
    load = np.zeros((8, 3))
    load[[0, 1], 0], load[[2, 3, 4], 1], load[[5, 6], 2] = 1.0, 1.0, 1.0
    load += 0.05 * rng.normal(size=load.shape)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    mixed = load @ q
    m = mixed @ ground.varimax(mixed)
    blocks = sorted(tuple(np.flatnonzero(np.abs(m[:, j]) > 0.5).tolist()) for j in range(3))
    assert blocks == [(0, 1), (2, 3, 4), (5, 6)]


def test_a_hits_concepts_are_its_recovered_formulas_along_the_first_basis_it_decomposes(
    tmp_path: Path,
) -> None:
    def g(j: int, formula: str) -> dict[str, Any]:
        return {"direction": j, "ceiling": 0.3, "r2": 0.3, "formula": formula, "recovered": True}

    def result(basis: str, decomposed: bool, found: list[dict[str, Any]]) -> dict[str, Any]:
        return {"run": "ctl-x", "basis": basis, "decomposed": decomposed, "found": found}

    axes = result("axes", False, [g(0, "[capacity_bps]")])
    turned = [g(0, "log([max_960ms(buffer_fill)])"), {"direction": 1, "ceiling": 0.05}]
    varimax = result("varimax", True, [*turned, g(2, "[mean_240ms(queue_pkts)] / 2")])
    assert ground.hit_concepts([axes, varimax]) == ("varimax", [turned[0], varimax["found"][2]])
    assert ground.hit_concepts([{**axes, "decomposed": True}, varimax])[0] == "axes"
    with pytest.raises(SystemExit, match="not a hit"):
        ground.hit_concepts([axes])
    # Its spec: the base settings, with the concepts as net1's LCFs.
    (tmp_path / "hit" / "decompose-ctl-x").mkdir(parents=True)
    (tmp_path / "hit" / "decompose-ctl-x" / "decompose.json").write_text(
        json.dumps([axes, varimax])
    )
    base = _PATH.parent / "specs" / "net1v4.json"
    ground.hit_spec(tmp_path / "out" / "concepts.json", tmp_path / "hit", base)
    spec = json.loads((tmp_path / "out" / "concepts.json").read_text())
    assert spec["lcfs"] == [turned[0]["formula"], "[mean_240ms(queue_pkts)] / 2"]
    assert spec | {"lcfs": None} == json.loads(base.read_text()) | {"lcfs": None}
    assert "ctl-x, along its varimax" in (tmp_path / "out" / "concepts.md").read_text()
