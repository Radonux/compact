"""Grounding: relate a trained controller's latents to ground truth.

The controllers are discovery controllers (`train ppo` with
PPOSpec.latents: an encoder in net1's place, a decoder in net2's). Each
is grounded on its own rollouts: the steps of episodes in which it drove.

Usage: python experiments/ground.py rollouts RUN_DIR --fit CAMPAIGN.json
           --score CAMPAIGN.json --build UML [--workers N] [--links N]
           [--stock cubic|bbr3]

rollouts runs RUN_DIR's policy.onnx in the closed loop, without
exploration noise, and keeps every step with its labels: on N (path,
condition) pairs of the --fit campaign (the training links; the same
pairs and seeds for every run) into RUN_DIR/ground/fit, and on every pair
of the --score campaign (the validation links) into RUN_DIR/ground/score.
Fits are made on the first and scored on the second. With --stock, a
Linux controller drives in place of the policy, on the same episodes.

Usage: python experiments/ground.py probe OUT --runs RUN_DIR...

The rows are the controllers' decisions (one per clamp(min RTT, 10 ms,
50 ms), as the policy graph counts them). A latent is the encoder's output
on that step's measurements, so it is computed here exactly as the guest
computed it. probe is the first, linear look, before any formula search.
For every run, on its own rollouts:

  decision  R^2 of the decision u (log2 of the window the controller set)
            predicted from the latents alone, by a linear fit and by a
            quadratic one. This is the check for action collapse: near 1
            at width 1 or 2, the encoder computes the decision itself and
            the width counts nothing.
  read      R^2 of each base variable predicted from the latents, linear
            and quadratic (the latents, their squares and pairwise
            products): which variables the latents carry. Quadratic
            fits are left out (n/a) above WIDE latents.
  write     R^2 of each latent predicted linearly from all base variables:
            how much of a latent the vocabulary can express at all
  spread    each latent's standard deviation. Every fit standardizes the
            latents, so one that hardly moves counts as much as the rest.

The base variables are the label columns of the step data and the
composites of them, each on a logarithmic scale (signed log1p of megabits
per second, milliseconds or packets). A linear probe is a lower bound: the
decoder is not linear, so a latent may hold a variable in a form these
fits miss.

Writes OUT/probe.json and OUT/summary.md.

Usage: python experiments/ground.py select OUT --runs RUN_DIR...

select names the few variables that span the latents beyond the sender's
own window. The window is what the controller set a moment ago, so it
predicts the latents and the next decision without saying anything about
the path, and so does every quantity the window sets (the flow's packets
in flight, its rate). A concept is a variable of the path that says more
about the latents or the decision than the window's own history does. So
every fit below holds the window's features (OWN under the eight
operators) and a path lists what is added to them; "own" is the R^2 of
the window's features alone. A variable the window sets adds nothing to
them; one the window sets only in part (the queue) adds what it tells of
the path. The base variables
are every label the step data stores, in each window it is stored in
(labels.py), every composite of them (train/lcfs.py), and four sender
measurements (window, smoothed RTT, delivery rate, loss rate). Nothing is
listed here: a label or composite added there joins the library. The
library is every base variable under eight operators: its value now, its
mean, minimum and maximum over the last 240 ms and 960 ms, and its change
over 60 ms.

Every fit is made on places: a latent and a feature are each replaced by
their rank among the fit rows (``ranked``). An encoder may hold a variable
in any monotone form, since the decoder can undo it, and x, 1 / x and
log x are one variable. On places none of that changes a fit, and a
feature that orders the rows as another does is left out as a repeat.

STEPS features are added one at a time, each the one that most raises the
R^2 of a joint linear fit of all latents on the fit rollouts. They are
then put in order by taking them away again, each time the one the fit
loses least without, so a feature that stood in for a mix of later ones
falls to the end. Every size is scored on the score rollouts. Reported
per run on its own rollouts, and per width with the latents of its runs
pooled, on the rollouts of every run given (give the runs of one teacher
together):

  path     the features in the order added, with the mean and the worst
           latent's R^2 at each size
  bounds   the R^2 with the whole library, and with expliCCit's seven
           hand-picked concepts alone
  hidden   the path and the bound when the sender's four measurements are
           taken out, so only ground truth is left. The latents are
           computed from the sender's message, so they can repeat what it
           measured; this path asks what they hold of the path's state.
  formulas the hidden path again, with formulas built from the stored
           labels behind it allowed too (``formulas``): products of two
           or three labels, and sums of two terms of one dimension. A
           linear fit on places writes neither, and they are the form of
           the literature's composites, so a concept nobody listed can
           still be written in closed form.
  flexible the R^2 of a small network, in place of the linear fit, on the
           first PICK features of each path, and on the whole library. A
           mix of concepts through a nonlinear form is not linear even on
           places, so the linear numbers are lower bounds. The features
           are enough when the network on them reaches the network on the
           whole library; what that one misses is not a function of the
           library at all (the sender's estimation error, or a variable
           nobody listed).
  decision per run, all of the above with the run's decision in place of
           its latents: the change it makes, log2 of the window it set
           less log2 of the window in force. An encoder trained end to
           end can pass the decision itself through one latent, so the
           width of the latents counts no concepts. What the decision
           reads of the path's state is asked directly here, and its path
           is the order in which concepts are tried in retraining.

Writes OUT/select.json and OUT/summary.md.

Usage: python experiments/ground.py spec OUT.json HIT_DIR [--base SPEC.json]

spec writes net1's spec for retraining a hit (step 4): SPEC.json (by
default experiments/specs/net1v4.json, the estimator's settings) with its
LCFs the hit's concepts, read from the one decompose.json under HIT_DIR
(``hit_concepts``), and OUT.md naming the run, the basis and each formula.
"""

# torch's own annotations leave many signatures partly unknown; every other
# strict check stays on.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false
# pyright: reportUnknownVariableType=false

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from expliccit_env.labels import WINDOWS_MS
from expliccit_env.mahimahi import PACKET_SIZE
from expliccit_env.policy import OBS_COLUMNS
from expliccit_env.spec import AgentCC, EpisodeSpec, OnnxPolicy, StockCC
from expliccit_env.train import actors, fit, lcfs, rollouts
from expliccit_env.train import data as steps_data
from expliccit_env.train.graph import FixedWindow
from expliccit_env.train.library import factor as _factor
from expliccit_env.train.library import history, needs_history, operators, physical, scaled
from expliccit_env.train.library import label as _label
from expliccit_env.train.recurrent import OBS_MIN_RTT, decision_steps
from expliccit_env.train.spec import Net1Spec, PPOSpec
from expliccit_env.uml import UmlBuild

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I64 = npt.NDArray[np.int64]

# Decisions used, over all runs: fits on FIT of the fit rollouts, scores on
# SCORE of the score rollouts. ponytail: a fixed subsample, every decision
# if a fit ever needs them.
FIT, SCORE = 300_000, 200_000
FLEX_STEPS = 1500  # gradient steps of the flexible fit
# The formula search: formulas kept, rows they are screened on (and those of
# these the first, coarse pass uses), factors in a
# sum's two terms together, the width above which the screen reads the
# latents linearly, and the rank correlation at which two formulas are one.
FORMULAS, SCREEN, COARSE, TERMS, WIDE, ALIKE = 32, 5000, 2000, 4, 16, 0.98
PAIRS, LABELS = 4, 12
SRTT, DELIVERY, LOST = (
    OBS_COLUMNS.index(c) for c in ("srtt_x100ms", "delivery_rate_x100mbps", "lost_x100mbps")
)
# Features in a reported path, and the leading ones the checks are made on.
STEPS, PICK = 16, 8
EXPLICCIT_LCFS = (
    "queue_delay_mean_ns",
    "queue_pkts",
    "capacity_bps",
    "free_buffer_pkts",
    "busy_fraction",
    "one_way_delay_ns",
    "receive_rate_bps",
)
SENDER = ("sender_cwnd", "sender_srtt", "sender_delivery_rate", "sender_loss_rate")
OWN = "sender_cwnd"  # what the controller itself set: held in every fit of select


def sources(variable: str) -> frozenset[str]:
    """The labels, whatever the window, a base variable is read or computed
    from; a sender measurement is its own source."""
    return frozenset(_label(c) for c in lcfs.columns([variable]))


def base_variables(s: steps_data.Steps) -> tuple[list[str], F64]:
    """Every stored label and every composite the stored labels give, on a
    logarithmic scale; NaN where it is undefined. The names depend on the
    stored columns alone, so every rollout of one guest gives the same."""
    # Not a stored feature, and not the window in force: the steps carry it
    # for fitted formulas, and here it is the sender's own, held as SENDER.
    stored = {n for n in s.labels if not needs_history(n) and n != lcfs.WINDOW}
    made = {n for n in lcfs.LCF_UNITS if n not in stored and lcfs.columns([n]) <= stored}
    names = sorted(stored | made)
    return names, np.stack([scaled(n, s.labels[n]) for n in names], axis=1)


def sender_variables(s: steps_data.Steps) -> F64:
    """SENDER: four measurements the sender has, on logarithmic scales."""
    o = s.obs.astype(np.float64)
    cols = [
        np.log2(np.maximum(s.cwnd.astype(np.float64), 1)),
        np.log(np.maximum(o[:, SRTT], 1e-4)),
        np.log1p(100 * np.maximum(o[:, DELIVERY], 0)),
        np.log1p(100 * np.maximum(o[:, LOST], 0)),
    ]
    v = np.stack(cols, axis=1)
    v[~np.isfinite(v)] = np.nan
    return v


def decisions(s: steps_data.Steps) -> I64:
    """The rows at which the controller decided, as the policy graph counts
    them; an episode's last step is left out, because a decision's window
    is read from the step after it."""
    starts = np.flatnonzero(np.r_[True, s.episode[1:] != s.episode[:-1]])
    out = []
    for a, b in zip(starts, np.r_[starts[1:], s.episode.size], strict=True):
        d = decision_steps(s.obs[a:b, OBS_MIN_RTT])
        out.append(a + d[d + 1 < b - a])
    return np.concatenate(out)


def held_gap(episode: I64, cwnd: npt.NDArray[np.float32], d: I64) -> F64:
    """For each decision after an episode's first, log2 of the window in
    force at it minus log2 of the window the previous decision set (read
    from the step after that decision). The controller asks for that same
    window at every step between its decisions (train/recurrent.py, Held),
    so a gap is what the sender did to the window in between."""
    w = np.log2(np.maximum(cwnd.astype(np.float64), 1))
    same = episode[d[1:]] == episode[d[:-1]]
    return (w[d[1:]] - w[d[:-1] + 1])[same]


def held(run: Path) -> dict[str, float]:
    """held_gap on a run's scoring rollouts: how often the window in force
    at a decision is not the one the controller last set, and by how much."""
    s = steps_data.load([run / "ground" / "score"], seed=0, val=0.0, test=0.0)
    a = np.abs(held_gap(s.episode, s.cwnd, decisions(s)))
    return {
        "decisions": float(a.size),
        "changed": float((a > 0).mean()),
        "changed_by_tenth": float((a > 0.1).mean()),
        "mean_abs": float(a.mean()),
    }


def features(names: list[str], v: F64, s: steps_data.Steps, idx: I64) -> tuple[list[str], F64]:
    """Every variable under every operator at the anchors: the features'
    names, operator by operator (the variables themselves first), and
    their values [anchor, feature]."""
    # A few thousand anchors at a time: the history is anchors x 96 x variables.
    parts = [
        operators(history(v, s.episode, s.step, i))
        for i in np.array_split(idx, idx.size // 4096 + 1)
    ]
    ops = [op for op, _ in parts[0]]
    x = np.concatenate([np.concatenate([a for _, a in part], axis=1) for part in parts])
    return [f"{op}({n})" if op else n for op in ops for n in names], x


def ranked(ref: F64, x: F64) -> F64:
    """Per column, the place of x's values among ref's, from -0.5 to 0.5;
    equal values share a place and NaN stays NaN. A latent may hold a
    variable in any monotone form, and so may a feature (x, 1 / x and
    log x are one variable), so every fit is made on places: a monotone
    change of a column changes none of them. The ranks themselves and not
    their normal scores: on the stress test's mixes of seven concepts the
    scores lost a sixth of the linear fit, since many labels sit at a
    bound for much of the time and the scores stretch the rest."""
    out = np.full(x.shape, np.nan)
    for j in range(x.shape[1]):
        r = np.sort(ref[np.isfinite(ref[:, j]), j])
        ok = np.isfinite(x[:, j])
        if r.size:
            v = x[ok, j]
            out[ok, j] = (np.searchsorted(r, v, "left") + np.searchsorted(r, v, "right")) / (
                2 * r.size
            ) - 0.5
    return out


@dataclass(frozen=True, slots=True)
class Library:
    """A design matrix of the features' places (``ranked``) among the fit
    rows, standardized.
    Column 0 is the constant. A feature owns one or two columns: its value
    (0, the fit mean, where undefined) and, if it is ever undefined, an
    indicator of that."""

    names: tuple[str, ...]  # feature -> "operator(variable)", or the variable
    variable: tuple[str, ...]  # feature -> its base variable
    columns: tuple[tuple[int, ...], ...]  # feature -> its columns
    same_as: dict[str, str]  # a feature left out -> the kept one it repeats
    fit: F64
    score: F64
    base: tuple[str, ...]  # the base variables
    base_fit: F64  # [fit row, base variable] its value now, on its log scale, unscaled
    base_score: F64

    @staticmethod
    def of(names: list[str], variables: int, fit: F64, score: F64) -> Library:
        """The features (``features``: ``variables`` base variables under
        each operator) less those that are constant, almost never defined,
        or repeat an earlier one."""
        empty = Library(
            names=(),
            variable=(),
            columns=(),
            same_as={},
            fit=np.ones((len(fit), 1)),
            score=np.ones((len(score), 1)),
            base=tuple(names[:variables]),
            base_fit=fit[:, :variables].copy(),  # not a view: the caller may drop fit
            base_score=score[:, :variables].copy(),
        )
        return empty.plus(names, [names[j % variables] for j in range(len(names))], fit, score)

    def plus(self, names: list[str], variable: list[str], fit: F64, score: F64) -> Library:
        """With these features too, less those that are constant, almost
        never defined, or repeat a feature already here."""
        have = self.fit[:, [c[0] for c in self.columns]]  # the features' values, standardized
        kept = list(self.names)
        fresh: list[tuple[str, F64]] = []
        same_as = dict(self.same_as)
        cols_fit, cols_score = list(self.fit.T), list(self.score.T)
        columns, variables = list(self.columns), list(self.variable)
        for j, name in enumerate(names):
            raw = np.where(np.isfinite(fit[:, j]), fit[:, j], np.nan)
            if np.isfinite(raw).mean() < 0.01 or np.nanstd(raw) < 1e-9:
                continue
            x = ranked(raw[:, None], raw[:, None])[:, 0]
            mean, std = np.nanmean(x), np.nanstd(x)
            xf = np.nan_to_num((x - mean) / std)
            alike = np.abs(xf @ have) / len(xf) > 0.999
            twin = self.names[int(np.argmax(alike))] if alike.any() else None
            twin = twin or next((n for n, y in fresh if abs(np.mean(xf * y)) > 0.999), None)
            if twin is not None:
                same_as[name] = twin
                continue
            kept.append(name)
            fresh.append((name, xf))
            variables.append(variable[j])
            own = [len(cols_fit)]
            cols_fit.append(xf)
            other = ranked(raw[:, None], score[:, [j]])[:, 0]
            cols_score.append(np.nan_to_num((other - mean) / std))
            gap = np.isnan(x)
            if 0 < gap.mean() < 1:
                m, sd = gap.mean(), gap.std()
                own.append(len(cols_fit))
                cols_fit.append((gap - m) / sd)
                cols_score.append((np.isnan(other) - m) / sd)
            columns.append(tuple(own))
        return replace(
            self,
            names=tuple(kept),
            variable=tuple(variables),
            columns=tuple(columns),
            same_as=same_as,
            fit=np.stack(cols_fit, axis=1),
            score=np.stack(cols_score, axis=1),
        )

    def rows(self, fit: npt.NDArray[np.bool_], score: npt.NDArray[np.bool_]) -> Library:
        """The same library on some of its rows."""
        return replace(
            self,
            fit=self.fit[fit],
            score=self.score[score],
            base_fit=self.base_fit[fit],
            base_score=self.base_score[score],
        )


@dataclass(frozen=True, slots=True)
class Controller:
    """A trained discovery controller: its width, its encoder and its decoder."""

    name: str
    k: int
    encode: Callable[[F32], F64]  # [n, 78] step messages -> [n, k] latents
    # ([t, k] latents, [t] the window in force) -> [t] the decisions u, one
    # episode's decisions in order from a zero state, each reading the
    # window in force as its previous u (as Held does)
    decide: Callable[[F64, F64], F64]

    @staticmethod
    def load(run: Path) -> Controller:
        spec = PPOSpec.model_validate_json((run / "ppo_spec.json").read_text())
        if spec.latents is None:
            raise SystemExit(f"{run}: not a discovery controller (PPOSpec.latents is unset)")
        net1, _ = fit.load_net1(run / "net1.pt")
        front = actors.front(net1, spec)
        actor = actors.new_actor(actors.width(net1, spec), spec)
        actor.load_state_dict(torch.load(run / "actor.pt", weights_only=True))
        actor.eval()

        @torch.no_grad()
        def encode(obs: F32) -> F64:
            # The view the exported graph gives the encoder (graph.Front).
            z = [actor.encode(front(o, None)[1]) for o in torch.from_numpy(obs).split(65_536)]
            return torch.cat(z).numpy().astype(np.float64)

        if not actor.memory:
            raise SystemExit(f"{run}: a decoder without memory")

        @torch.no_grad()
        def decide(z: F64, prev: F64) -> F64:
            x = np.concatenate([z, prev[:, None] / spec.action_max], 1)
            h, _ = actor.gru(torch.tensor(x, dtype=torch.float32)[None])
            return (torch.tanh(actor.head(h))[0, :, 0] * spec.action_max).numpy().astype(np.float64)

        return Controller(run.name, spec.latents, encode, decide)


@dataclass(frozen=True, slots=True)
class Rows:
    """Decisions of every run's rollouts of one kind (fit or score)."""

    owner: I64  # [a] the run (its index) whose controller drove
    obs: F32  # [a, 78] the step message at the decision
    u: F64  # [a] the decision: log2 of the window set, over FixedWindow's
    change: F64  # [a] the change it makes: u less the same of the window in force
    x: F64  # [a, F] every feature of the library, unscaled

    def own(self, run: int) -> npt.NDArray[np.bool_]:
        return self.owner == run


def _rows(runs: list[Path], kind: str, budget: int) -> tuple[list[str], int, Rows]:
    """(feature names, base variables, the rows) of each run's ground/kind."""
    rng = np.random.default_rng(0)
    names: list[str] = []
    variables = 0
    parts: list[tuple[I64, F32, F64, F64, F64]] = []
    for r, run in enumerate(runs):
        s = steps_data.load([run / "ground" / kind], seed=0, val=0.0, test=0.0)
        labels, b = base_variables(s)
        d = decisions(s)
        d = np.sort(rng.choice(d, min(d.size, budget // len(runs)), replace=False))
        base = [*labels, *SENDER]
        own, x = features(base, np.concatenate([b, sender_variables(s)], axis=1), s, d)
        if names and own != names:
            raise SystemExit(f"{run}: its step data holds other labels than {runs[0]}'s")
        names, variables = own, len(base)
        w = np.log2(np.maximum(s.cwnd.astype(np.float64), 1)) - FixedWindow.LOG2_PACKETS
        parts.append((np.full(d.size, r), s.obs[d], w[d + 1], x, w[d + 1] - w[d]))
    rows = Rows(
        owner=np.concatenate([p[0] for p in parts]),
        obs=np.concatenate([p[1] for p in parts]),
        u=np.concatenate([p[2] for p in parts]),
        x=np.concatenate([p[3] for p in parts]),
        change=np.concatenate([p[4] for p in parts]),
    )
    return names, variables, rows


def _setup(runs: list[Path]) -> tuple[list[Controller], list[str], int, Rows, Rows]:
    names_of = [r.name for r in runs]
    if len(set(names_of)) != len(runs):
        raise SystemExit(f"run directories must differ in name: {names_of}")
    names, variables, fit_rows = _rows(runs, "fit", FIT)
    _, _, score_rows = _rows(runs, "score", SCORE)
    return [Controller.load(r) for r in runs], names, variables, fit_rows, score_rows


def quadratic(z: F64) -> F64:
    """The columns of z, their squares and pairwise products."""
    i, j = np.triu_indices(z.shape[1])
    return np.concatenate([z, z[:, i] * z[:, j]], axis=1)


def r2(x_fit: F64, y_fit: F64, x: F64, y: F64) -> F64:
    """Held-out R^2 of a least-squares fit of each column of y on x, over
    the rows where that column is defined. NaN for a column that is
    undefined or constant on either side."""
    out = np.full(y.shape[1], np.nan)
    a_fit = np.concatenate([np.ones((x_fit.shape[0], 1)), x_fit], axis=1)
    a = np.concatenate([np.ones((x.shape[0], 1)), x], axis=1)
    for c in range(y.shape[1]):
        m_fit, m = np.isfinite(y_fit[:, c]), np.isfinite(y[:, c])
        if m_fit.sum() <= a.shape[1] or not m.any() or np.var(y[m, c]) == 0:
            continue
        w, *_ = np.linalg.lstsq(a_fit[m_fit], y_fit[m_fit, c], rcond=None)
        out[c] = 1 - np.mean((a[m] @ w - y[m, c]) ** 2) / np.var(y[m, c])
    return out


def r2_quadratic(x_fit: F64, y_fit: F64, x: F64, y: F64) -> F64:
    """r2 on the quadratic terms of x. NaN for every column when x is wider
    than WIDE: the terms then number in the thousands, and a fit on them
    takes more memory and time than the answer is worth."""
    if x.shape[1] > WIDE:
        return np.full(y.shape[1], np.nan)
    return r2(quadratic(x_fit), y_fit, quadratic(x), y)


def filled(b_fit: F64, b: F64) -> tuple[F64, F64]:
    """Undefined entries set to the fit rows' mean, with one indicator
    column per variable that is ever undefined, so a linear fit can use
    'undefined' as a value."""
    mean = np.nan_to_num(np.nanmean(b_fit, axis=0))
    gaps = np.isnan(b_fit).any(axis=0) | np.isnan(b).any(axis=0)

    def fill(v: F64) -> F64:
        return np.concatenate([np.where(np.isnan(v), mean, v), np.isnan(v)[:, gaps]], axis=1)

    return fill(b_fit), fill(b)


def probe(out: Path, runs: list[Path]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ctls, names, variables, fr, sr = _setup(runs)
    b_fit, b_score = fr.x[:, :variables], sr.x[:, :variables]  # the variables themselves
    bf_fit, bf_score = filled(b_fit, b_score)
    z_of = {c.name: (c.encode(fr.obs), c.encode(sr.obs)) for c in ctls}
    result: dict[str, Any] = {"variables": names[:variables], "runs": {}}
    for r, c in enumerate(ctls):
        f, s = fr.own(r), sr.own(r)
        z_fit, z_score = z_of[c.name][0][f], z_of[c.name][1][s]
        u_fit, u_score = fr.u[f][:, None], sr.u[s][:, None]
        # The change from what the decoder sees at this step: the latents
        # and the window in force. What they leave is the decoder's memory.
        now_fit = np.concatenate([z_fit, (fr.u - fr.change)[f][:, None]], axis=1)
        now_score = np.concatenate([z_score, (sr.u - sr.change)[s][:, None]], axis=1)
        mu, sd = now_fit.mean(0), now_fit.std(0) + 1e-12
        d_fit, d_score = fr.change[f][:, None], sr.change[s][:, None]
        result["runs"][c.name] = {
            "k": c.k,
            "fit": int(f.sum()),
            "score": int(s.sum()),
            "latent_std": z_fit.std(0).tolist(),
            "decision_linear": float(r2(z_fit, u_fit, z_score, u_score)[0]),
            "decision_quadratic": float(r2_quadratic(z_fit, u_fit, z_score, u_score)[0]),
            "change_linear": float(r2(now_fit, d_fit, now_score, d_score)[0]),
            "change_flexible": flexible((now_fit - mu) / sd, d_fit, (now_score - mu) / sd, d_score),
            "read_linear": r2(z_fit, b_fit[f], z_score, b_score[s]).tolist(),
            "read_quadratic": r2_quadratic(z_fit, b_fit[f], z_score, b_score[s]).tolist(),
            "write_linear": r2(bf_fit[f], z_fit, bf_score[s], z_score).tolist(),
        }
    (out / "probe.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "summary.md").write_text(summary(result))


def summary(result: dict[str, Any]) -> str:
    """Per width, the mean over its runs. Latents of two runs do not
    correspond, so a latent's score is reduced within its run first."""
    runs = list(result["runs"].values())
    widths = sorted({r["k"] for r in runs})

    def cells(score: Any) -> str:
        """One table cell per width: the mean of score(run) over its runs."""
        out = []
        for k in widths:
            v = np.array([score(r) for r in runs if r["k"] == k], dtype=np.float64)
            out.append("n/a" if np.isnan(v).all() else f"{np.nanmean(v):.3f}")
        return " | ".join(out) + " |\n"

    head = " | ".join(f"{k} latents" for k in widths) + " |\n"
    rule = "|---" * (len(widths) + 1) + "|\n"
    lines = [
        "R^2 on the validation links, each controller on its own rollouts, mean over runs.\n\n",
        "The decision u from the latents alone. Near 1 at width 1 or 2 is action "
        "collapse:\n\n| | " + head,
        rule,
    ]
    for key in ("linear", "quadratic"):
        lines.append(f"| {key} | " + cells(lambda r, key=key: r[f"decision_{key}"]))
    lines += [
        "\nThe change the decision makes, from the latents and the window in force: what "
        "the decoder sees at this step. What they leave is the decoder's memory:\n\n| | " + head,
        rule,
    ]
    for key, title in (("linear", "linear"), ("flexible", "a small network, on ranks")):
        lines.append(f"| {title} | " + cells(lambda r, key=key: r[f"change_{key}"]))
    lines.append("\n")
    for key, title in (("read_linear", "linear"), ("read_quadratic", "quadratic")):
        lines += [f"Base variable from the latents, {title}:\n\n| variable | " + head, rule]
        for i, name in enumerate(result["variables"]):
            lines.append(f"| {name} | " + cells(lambda r, i=i, key=key: r[key][i]))
        lines.append("\n")
    lines += ["Latents from all base variables, linear:\n\n| | " + head, rule]
    lines.append("| mean over latents | " + cells(lambda r: np.mean(r["write_linear"])))
    lines.append("| worst latent | " + cells(lambda r: np.min(r["write_linear"])))
    lines.append(
        "| smallest latent's standard deviation over the largest | "
        + cells(lambda r: np.min(r["latent_std"]) / np.max(r["latent_std"]))
    )
    return "".join(lines)


@dataclass(frozen=True, slots=True)
class Moments:
    """What a least-squares fit of z on columns of a library needs."""

    g_fit: F64  # X'X on the fit rows
    c_fit: F64  # X'z
    g_score: F64
    c_score: F64
    zz_score: F64  # per latent, the mean of z squared on the score rows
    var_score: F64  # per latent, its variance on the score rows

    @staticmethod
    def of(lib: Library, z_fit: F64, z_score: F64) -> Moments:
        """Of the latents' places among the fit rows, like the library's."""
        x, y = lib.fit, lib.score
        a, b = ranked(z_fit, z_fit), ranked(z_fit, z_score)
        mean, std = a.mean(0), a.std(0) + 1e-12
        a, b = (a - mean) / std, (b - mean) / std
        return Moments(
            g_fit=x.T @ x / len(a),
            c_fit=x.T @ a / len(a),
            g_score=y.T @ y / len(b),
            c_score=y.T @ b / len(b),
            zz_score=(b**2).mean(0),
            var_score=b.var(0),
        )

    def _weights(self, cols: list[int]) -> F64:
        g = self.g_fit[np.ix_(cols, cols)] + 1e-8 * np.eye(len(cols))
        return np.linalg.solve(g, self.c_fit[cols])

    def explained(self, cols: list[int]) -> float:
        """Sum over latents of the variance the fit explains on the fit rows."""
        return float(np.sum(self.c_fit[cols] * self._weights(cols)))

    def r2(self, cols: list[int]) -> F64:
        """Per latent, on the score rows, of the fit made on the fit rows."""
        w = self._weights(cols)
        g = self.g_score[np.ix_(cols, cols)]
        resid = self.zz_score - 2 * np.sum(w * self.c_score[cols], 0) + np.sum(w * (g @ w), 0)
        return 1 - resid / self.var_score


def _columns(lib: Library, features: list[int]) -> list[int]:
    return [0, *(c for f in features for c in lib.columns[f])]


def _window(lib: Library) -> list[int]:
    """The features of the sender's own window."""
    return [f for f, v in enumerate(lib.variable) if v == OWN]


def greedy(
    lib: Library, m: Moments, allowed: list[int], steps: int, held: Sequence[int] = ()
) -> list[int]:
    """Features in the order a forward selection adds them to ``held``.
    ponytail: the criterion is a linear fit, so a variable that acts only
    through a product with another is picked late; a selection scored by
    the flexible fit if PICK features prove too few for it."""
    picked: list[int] = []
    for _ in range(min(steps, len(allowed))):
        rest = [f for f in allowed if f not in picked]
        picked.append(max(rest, key=lambda f: m.explained(_columns(lib, [*held, *picked, f]))))
    return picked


def pruned(lib: Library, m: Moments, order: list[int], held: Sequence[int] = ()) -> list[int]:
    """``order`` again, by backward elimination: the last is the feature the
    fit on all of them and ``held`` loses least without, and so on down. Forward
    selection alone keeps a first pick that stood in for a mix of later ones."""
    keep, gone = list(order), []
    while len(keep) > 1:
        least = max(
            keep, key=lambda f: m.explained(_columns(lib, [*held, *(g for g in keep if g != f)]))
        )
        keep.remove(least)
        gone.append(least)
    return [*keep, *reversed(gone)]


def network(x_fit: F64, y_fit: F64) -> Callable[[F64], F64]:
    """A small network fitted to the columns of y on x, as a function of new
    rows of x. Give it inputs on a common scale (places, standardized).
    ponytail: one fixed network, a tuned one if its numbers decide a claim."""
    torch.manual_seed(0)
    a, b = (torch.tensor(q, dtype=torch.float32) for q in (x_fit, y_fit))
    net = torch.nn.Sequential(
        torch.nn.Linear(a.shape[1], 128),
        torch.nn.SiLU(),
        torch.nn.Linear(128, 128),
        torch.nn.SiLU(),
        torch.nn.Linear(128, b.shape[1]),
    )
    opt = torch.optim.Adam(net.parameters())
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=FLEX_STEPS)
    for _ in range(FLEX_STEPS):
        i = torch.randint(len(a), (2048,))
        loss = ((net(a[i]) - b[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    def predict(x: F64) -> F64:
        with torch.no_grad():
            return net(torch.tensor(x, dtype=torch.float32)).numpy().astype(np.float64)

    return predict


def held_out_r2(pred: F64, y: F64) -> F64:
    """Per column, 1 - the mean squared error over the variance."""
    return 1 - ((pred - y) ** 2).mean(0) / y.var(0)


def flexible(x_fit: F64, z_fit: F64, x: F64, z: F64) -> float:
    """The mean over latents of the held-out R^2 of a small network fitted
    to z on x. It can overfit the few links of the fit rows, so it is a
    lower bound on what any function of x explains."""
    zf, zs = ranked(z_fit, z_fit), ranked(z_fit, z)  # as Moments scores them
    scale = zf.std(0) + 1e-12
    return float(held_out_r2(network(x_fit, zf / scale)(x), zs / scale).mean())


def _path(lib: Library, m: Moments, allowed: list[int]) -> list[dict[str, Any]]:
    """The features of ``allowed`` added to the sender's own window, in
    order, each with the R^2 of the window's features and those so far."""
    held = _window(lib)
    allowed = [f for f in allowed if f not in held]
    order = pruned(lib, m, greedy(lib, m, allowed, STEPS, held), held)
    out = []
    for n in range(1, len(order) + 1):
        r = m.r2(_columns(lib, [*held, *order[:n]]))
        out.append(
            {"feature": lib.names[order[n - 1]], "mean": float(r.mean()), "worst": float(r.min())}
        )
    return out


# A stored label's factor to SI units and its dimension (bits, seconds). A
# packet counts as PACKET_SIZE bytes, as in the composites.
_SI: dict[str, tuple[float, tuple[int, int]]] = {
    "_bps": (1.0, (1, -1)),
    "_ns": (1e-9, (0, 1)),
    "_bytes": (8.0, (1, 0)),
    "_pkts": (8.0 * PACKET_SIZE, (1, 0)),
}
type Monomial = tuple[tuple[int, int], ...]  # (variable, exponent 1 or -1), ...
type Sum = tuple[Monomial, int, Monomial]  # m1 + sign * m2; sign 0 is m1 alone


def _si(label: str) -> tuple[float, tuple[int, int]]:
    return next((v for suffix, v in _SI.items() if label.endswith(suffix)), (1.0, (0, 0)))


def _sums(dims: list[tuple[int, int]], most: int) -> list[Sum]:
    """Every product of two or three of the variables or their inverses,
    and every sum and difference of two terms of one dimension, a term
    being 1 or a product of up to three, with ``most`` factors at most in
    the two together."""
    by: dict[tuple[int, int], list[Monomial]] = {}
    out: list[Sum] = []
    for r in range(min(most, 3) + 1):
        for vs in itertools.combinations(range(len(dims)), r):
            for es in itertools.product((1, -1), repeat=r):
                m = tuple(zip(vs, es, strict=True))
                d0, d1 = (sum(e * dims[v][i] for v, e in m) for i in (0, 1))
                by.setdefault((d0, d1), []).append(m)
                if r > 1:
                    out.append((m, 0, ()))
    for group in by.values():
        for a, b in itertools.combinations(group, 2):
            if len(a) + len(b) <= most:
                out += [(a, 1, b), (a, -1, b)]
    return out


def _written(f: Sum, names: list[str]) -> str:
    def term(m: Monomial) -> str:
        top = "*".join(names[v] for v, e in m if e > 0) or "1"
        under = [names[v] for v, e in m if e < 0]
        if len(under) > 1:
            return f"{top}/({'*'.join(under)})"
        return top + "".join("/" + u for u in under)

    a, sign, b = f
    return term(a) + (f" {'+' if sign > 0 else '-'} {term(b)}" if sign else "")


def _values(sums: list[Sum], raw: F64) -> F64:
    """[row, sum] from the variables' values [row, variable]."""
    made: dict[Monomial, F64] = {}

    def product(m: Monomial) -> F64:
        if m not in made:
            out = np.ones(len(raw))
            for v, e in m:
                out = out * raw[:, v] if e > 0 else out / raw[:, v]
            made[m] = out
        return made[m]

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([product(a) + sign * product(b) for a, sign, b in sums], axis=1)


def _places(x: F64) -> F64:
    """``ranked`` among x's own rows, standardized, an undefined entry in the middle."""
    r = np.nan_to_num(ranked(x, x))
    return r / (r.std(0) + 1e-12)


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A formula over some labels of one window."""

    formula: Sum
    labels: tuple[str, ...]  # the variables of the formula, without the window
    at: tuple[int, ...]  # their columns in the library's base
    name: str

    def cost(self) -> tuple[int, int, int]:
        """Factors, terms and inverses: fewer is simpler, in that order."""
        a, sign, b = self.formula
        return len(a) + len(b), abs(sign), sum(e < 0 for _, e in a + b)


def formulas(  # noqa: PLR0915  (one search, read top to bottom)
    lib: Library, z: tuple[F64, F64], picked: list[str]
) -> tuple[Library, list[str]]:
    """(the library with formulas the latents suggest, their names).

    A linear fit on places writes no product and no sum of two variables.
    This adds both, over stored labels of one window at a time (``_sums``).
    Two terms are added only if they have one dimension in SI units, so
    no coefficient is fitted. That is the form of the literature's
    composites (lcfs.COMPOSITES).

    The search has two rounds. The first tries every formula of two
    factors over all the stored labels: a difference of two variables
    that are nearly equal (arrival rate less capacity) shows in no linear
    fit on either, so the picked features cannot be trusted to lead to
    it. The second tries formulas of up to TERMS factors over LABELS
    labels: those of the first round's best PAIRS formulas, then those
    behind ``picked``, in its order.

    FORMULAS of them are kept: those the latents hold best. A formula is
    scored by how well the latents' places predict its own, with their
    squares and products while those are few: what a decoder
    can read from the latents is what they hold, however they hold it.
    The sender's own window is taken out of both first (a linear fit on
    its features), so a formula for the window itself scores nothing.
    Of formulas that order the rows alike (rank correlation above ALIKE)
    the one with the fewest factors, then the fewest inverses, is kept.
    ponytail: two terms with coefficient 1, PySR on the picked labels if
    the flexible fit shows a form beyond this."""
    index = {n: i for i, n in enumerate(lib.names)}
    stored = sorted(
        {_label(n) for n in lib.base}
        - set(lcfs.COMPOSITES)
        - {n for n in map(_label, lib.base) if n.startswith("sender_")}
    )
    some = np.random.default_rng(0).choice(len(z[0]), min(len(z[0]), SCREEN), replace=False)
    zs = _places(z[0][some])
    design = zs if zs.shape[1] > WIDE else quadratic(zs)
    # The constant and the sender's own window, taken out of the latents and
    # of every formula before one is scored on the other.
    held = np.linalg.qr(lib.fit[some][:, _columns(lib, _window(lib))])[0]
    few = min(len(some), COARSE)
    held_few = np.linalg.qr(held[:few])[0].astype(np.float32)
    q, _ = np.linalg.qr(design - held @ (held.T @ design))
    coarse = np.linalg.qr(design[:few] - held_few @ (held_few.T @ design[:few]))[0]
    coarse = coarse.astype(np.float32)
    places = np.linspace(-0.5, 0.5, few, dtype=np.float32)

    def raw(x: F64, c: _Candidate) -> F64:
        """The candidate's labels in SI units, from the library's log scale."""
        at = list(c.at)
        k = np.array([_si(n)[0] / _factor(lib.base[i]) for n, i in zip(c.labels, at, strict=True)])
        return np.sign(x[:, at]) * np.expm1(np.abs(x[:, at])) * k

    def screened(
        labels: list[str], most: int, windows: list[int]
    ) -> list[tuple[float, _Candidate]]:
        """(-score, formula) on some of the rows, with equal and undefined
        values in no particular place: there are thousands of formulas."""
        out: list[tuple[float, _Candidate]] = []
        sums = _sums([_si(n)[1] for n in labels], most)
        for w in windows:
            names = [f"{n}_{w}ms" if f"{n}_{w}ms" in lib.base else n for n in labels]
            at = tuple(lib.base.index(n) for n in names)
            whole = _Candidate(((), 0, ()), tuple(labels), at, "")
            r = raw(lib.base_fit[some[:few]], whole)
            for lo in range(0, len(sums), 1024):
                part = sums[lo : lo + 1024]
                v = _values(part, r).astype(np.float32)
                ok = np.isfinite(v)
                g = np.empty_like(v)
                np.put_along_axis(g, np.argsort(np.where(ok, v, 0), axis=0), places[:, None], 0)
                rest = g - held_few @ (held_few.T @ g)
                score = np.sum((coarse.T @ rest) ** 2, axis=0) / np.sum(g**2, axis=0)
                score[ok.mean(0) < 0.5] = 0.0
                out += [
                    (-float(c), _Candidate(f, tuple(labels), at, _written(f, names)))
                    for c, f in zip(score, part, strict=True)
                ]
        return sorted(out, key=lambda t: (t[0], t[1].cost(), t[1].name))

    def variables(c: _Candidate) -> list[str]:
        a, _, b = c.formula
        return [c.labels[v] for v, _ in a + b]

    used = {lib.variable[index[f]] for f in picked if f in index}
    pairs = screened(stored, 2, list(WINDOWS_MS))
    leads = [n for _, c in pairs[:PAIRS] for n in variables(c)]
    leads += [n for f in picked if f in index for n in sorted(sources(lib.variable[index[f]]))]
    labels = sorted(list(dict.fromkeys(n for n in leads if n in stored))[:LABELS])
    windows = [
        w
        for w in WINDOWS_MS
        if w == WINDOWS_MS[0]
        or any(v.endswith(f"_{w}ms") for v in used)
        or any(c.name.count(f"_{w}ms") for _, c in pairs[:PAIRS])
    ]
    first = sorted(
        {c.name: (s, c) for s, c in pairs + screened(labels, TERMS, windows)}.values(),
        key=lambda t: (t[0], t[1].cost(), t[1].name),
    )

    def exact(c: _Candidate) -> F64:
        return _places(_values([c.formula], raw(lib.base_fit[some], c)))[:, 0]

    def beyond(g: F64) -> float:
        return float(np.sum((q.T @ (g - held @ (held.T @ g))) ** 2) / len(some))

    found = sorted(
        ((-round(beyond(exact(c)), 2), *c.cost(), c.name), c) for _, c in first[: 16 * FORMULAS]
    )
    kept: list[_Candidate] = []
    ranks: list[F64] = []
    for _, c in found:
        g = exact(c)
        if all(abs(np.mean(g * h)) < ALIKE for h in ranks):
            kept.append(c)
            ranks.append(g)
        if len(kept) == FORMULAS:
            break
    if not kept:
        return lib, []
    fit, score = (
        np.concatenate([_values([c.formula], raw(x, c)) for c in kept], axis=1)
        for x in (lib.base_fit, lib.base_score)
    )
    names = [c.name for c in kept]
    wider = lib.plus(names, names, fit, score)
    return wider, [n for n in names if n in wider.names]


def _selection(lib: Library, z: tuple[F64, F64]) -> dict[str, Any]:
    """Of latents ``z`` on the library's rows."""
    m = Moments.of(lib, *z)
    everything = list(range(len(lib.names)))
    path = _path(lib, m, everything)
    index = {n: i for i, n in enumerate(lib.names)}

    def flex(lib: Library, path: list[dict[str, Any]]) -> float:
        index = {n: i for i, n in enumerate(lib.names)}
        cols = _columns(lib, [*_window(lib), *(index[p["feature"]] for p in path[:PICK])])[1:]
        if not cols:
            return 0.0
        return flexible(lib.fit[:, cols], z[0], lib.score[:, cols], z[1])

    lcfs = [*_window(lib), *(index[n] for n in EXPLICCIT_LCFS if n in index)]
    hidden = [
        f for f in everything if f in _window(lib) or not lib.variable[f].startswith("sender_")
    ]
    hidden_path = _path(lib, m, hidden)
    wider, made = formulas(lib, z, [p["feature"] for p in hidden_path])
    again = {n: i for i, n in enumerate(wider.names)}
    formula_path = _path(
        wider,
        Moments.of(wider, *z),
        [again[lib.names[f]] for f in hidden] + [again[n] for n in made],
    )
    return {
        "path": path,
        "own": float(m.r2(_columns(lib, _window(lib))).mean()),
        "library": float(m.r2(_columns(lib, everything)).mean()),
        "flexible": {
            "own": flex(lib, []),
            "picked": flex(lib, path),
            "hidden_picked": flex(lib, hidden_path),
            "formula_picked": flex(wider, formula_path),
            "library": flexible(lib.fit[:, 1:], z[0], lib.score[:, 1:], z[1]),
        },
        "hidden_path": hidden_path,
        "hidden_library": float(m.r2(_columns(lib, hidden)).mean()),
        "formula_path": formula_path,
        "formulas": made,
        "expliccit_lcfs": float(m.r2(_columns(lib, lcfs)).mean()),
    }


def select(out: Path, runs: list[Path]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ctls, names, variables, fr, sr = _setup(runs)
    lib = Library.of(names, variables, fr.x, sr.x)
    # The library holds the features now. The rows' own copy is a gigabyte
    # or more that nothing below reads.
    fr, sr = (replace(q, x=np.empty((len(q.u), 0))) for q in (fr, sr))
    z_of = {c.name: (c.encode(fr.obs), c.encode(sr.obs)) for c in ctls}
    result: dict[str, Any] = {
        "features": lib.names,
        "same_as": lib.same_as,
        "runs": {},
        "pooled": {},
    }
    # Each run on its own rollouts, one library of its rows at a time.
    for r, (run, c) in enumerate(zip(runs, ctls, strict=True)):
        own = lib.rows(fr.own(r), sr.own(r))
        z = (z_of[c.name][0][fr.own(r)], z_of[c.name][1][sr.own(r)])
        u = (fr.change[fr.own(r)][:, None], sr.change[sr.own(r)][:, None])
        result["runs"][c.name] = (
            {"k": c.k, "held": held(run)} | _selection(own, z) | {"decision": _selection(own, u)}
        )
        print(f"select: {c.name}", file=sys.stderr, flush=True)
    for k in sorted({c.k for c in ctls}):
        same = [z_of[c.name] for c in ctls if c.k == k]
        z = (np.concatenate([v[0] for v in same], 1), np.concatenate([v[1] for v in same], 1))
        result["pooled"][str(k)] = {"runs": len(same)} | _selection(lib, z)
        print(f"select: pooled {k}", file=sys.stderr, flush=True)
    (out / "select.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "summary.md").write_text(select_summary(result))


def select_summary(result: dict[str, Any]) -> str:
    lines = [
        "R^2 of a joint linear fit of the latents, on validation links. Every fit holds "
        "the features of the sender's own window; a path lists what is added to them. "
        "Pooled: the latents of every run of one width together.\n"
    ]
    for k, sel in result["pooled"].items():
        lines += [
            f"\n## {k} latents, {sel['runs']} runs pooled\n\n",
            f"The sender's own window alone: {sel['own']:.3f}. Whole library: "
            f"{sel['library']:.3f}. expliCCit's seven concepts: "
            f"{sel['expliccit_lcfs']:.3f}.\n\n",
            f"A small network in place of the linear fit: {sel['flexible']['own']:.3f} on "
            f"the window alone, {sel['flexible']['picked']:.3f} on "
            f"the first {PICK} features, {sel['flexible']['hidden_picked']:.3f} on the first "
            f"{PICK} without the sender's measurements, {sel['flexible']['library']:.3f} on "
            "the whole library.\n\n",
        ]
        hidden = (
            "\nThe library without the sender's measurements "
            f"(all of it: {sel['hidden_library']:.3f}):\n\n"
        )
        sums = (
            "\nGround truth again, with the sums of labels that the latents hold best "
            f"allowed too (a small network on the first {PICK}: "
            f"{sel['flexible']['formula_picked']:.3f}):\n\n"
        )
        for intro, key in (("", "path"), (hidden, "hidden_path"), (sums, "formula_path")):
            lines.append(
                intro + "| size | feature added | mean | worst latent |\n|---|---|---|---|\n"
            )
            for n, p in enumerate(sel[key], 1):
                lines.append(f"| {n} | {p['feature']} | {p['mean']:.3f} | {p['worst']:.3f} |\n")
        lines.append(
            f"\nEach run alone, its first {PICK} features:\n\n"
            "| run | mean | features |\n|---|---|---|\n"
        )
        for run, r in result["runs"].items():
            if str(r["k"]) == k:
                path = r["path"][:PICK]
                names = ", ".join(p["feature"] for p in path)
                lines.append(f"| {run} | {path[-1]['mean']:.3f} | {names} |\n")
        lines.append(
            f"\nEach run's decision (the change it makes to the window) in place of its "
            f"latents, its first {PICK} features of ground truth (linear, and a small "
            "network on them):\n\n"
            "| run | window alone | linear | network on the window | network "
            "| network on the library | features |\n"
            "|---|---|---|---|---|---|---|\n"
        )
        for run, r in result["runs"].items():
            if str(r["k"]) == k:
                d = r["decision"]
                path = d["formula_path"][:PICK]
                names = ", ".join(p["feature"] for p in path)
                lines.append(
                    f"| {run} | {d['own']:.3f} | {path[-1]['mean']:.3f} "
                    f"| {d['flexible']['own']:.3f} | {d['flexible']['formula_picked']:.3f} "
                    f"| {d['flexible']['library']:.3f} | {names} |\n"
                )
        lines.append(
            "\nThe window in force at a decision against the one the controller set at its "
            "previous decision (log2 packets):\n\n"
            "| run | decisions | changed | by more than 0.1 | mean absolute change |\n"
            "|---|---|---|---|---|\n"
        )
        for run, r in result["runs"].items():
            if str(r["k"]) == k:
                h = r["held"]
                lines.append(
                    f"| {run} | {h['decisions']:.0f} | {h['changed']:.3f} "
                    f"| {h['changed_by_tenth']:.3f} | {h['mean_abs']:.3f} |\n"
                )
    plain = {a: b for a, b in result["same_as"].items() if "(" not in a}
    if result["same_as"]:
        lines.append(
            f"\n{len(result['same_as'])} features were left out because they repeat another "
            "(correlation above 0.999; select.json lists them). Those without an operator:\n\n"
        )
        lines += [f"- {a} repeats {b}\n" for a, b in plain.items()]
    return "".join(lines)


# Symbolic regression of the latents beyond the window (concepts): rows per
# target, the largest formula, how alike two formulas' values must be to
# count once, and when a formula is recovered.
CONCEPT_ROWS, MAXSIZE, SAME = 4000, 20, 0.9
FLOOR, RECOVERED = 0.1, 0.8  # the ceiling's least R^2; PySR's least share of it
CONCEPT_ITERATIONS = 60  # PySR's niterations per latent
WINDOW = lcfs.WINDOW  # the window in force, the first input of every formula
# PySR's added loss for a formula whose units do not agree; with units, a
# formula at or above it is never kept.
UNIT_PENALTY = 1000.0


def si_unit(name: str) -> tuple[float, str]:
    """(the factor from a PySR input's physical() units to SI, its units
    for PySR). Data is in bits, as in _SI, and is carried as mol, a base
    dimension nothing measured here has."""
    label = _label(name[name.index("(") + 1 : -1] if name.endswith(")") else name)
    scale, dims = _si(label)
    unit = " * ".join(
        u if e == 1 else f"{u}^{e}" for u, e in zip(("mol", "s"), dims, strict=True) if e
    )
    return scale / _factor(label), unit or "1"


def recovered(
    x_fit: F64,
    z_fit: F64,
    x: F64,
    z: F64,
    names: list[str],
    *,
    seed: int,
    x_all: F64,
    units: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[F64]]:
    """Per column of z, the PySR formula on x, with + - * / and log, that
    scores best on the held-out rows, the simplest within 0.01 of the best
    on its Pareto front, with
    its R^2 there, and its values on x_all. With units (one per column of
    x, the values in them), only a dimensionless formula with dimensionless
    constants is kept. ponytail: one fixed search per latent."""
    out, values = [], []
    for j in range(z.shape[1]):
        g, predict = formula_of(
            x_fit, z_fit[:, j], x, z[:, j], names, seeds=[seed + j], units=units
        )
        out.append({"latent": j} | g)
        values.append(predict(x_all))
    return out, values


def formula_of(
    x_fit: F64,
    y_fit: F64,
    x: F64,
    y: F64,
    names: list[str],
    *,
    seeds: Sequence[int],
    units: Sequence[str] | None = None,
) -> tuple[dict[str, Any], Callable[[F64], F64]]:
    """The PySR formula for y on x (see ``recovered``), searched once per
    seed: of every Pareto front, the simplest within 0.01 of the best R^2 on
    the held-out rows x, y. Its entry and its values on new rows."""
    # Not a dependency of the package: the experiment runs it with
    # `uv run --with pysr==2.7.2`, which fetches Julia on first use.
    from pysr import PySRRegressor  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    front: list[tuple[int, float, int, Any]] = []
    for seed in seeds:
        dims = (
            {"dimensional_constraint_penalty": UNIT_PENALTY, "dimensionless_constants_only": True}
            if units
            else {}
        )
        reg = PySRRegressor(
            **dims,
            niterations=CONCEPT_ITERATIONS,
            populations=16,
            maxsize=MAXSIZE,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["log"],
            random_state=seed,
            progress=False,
            verbosity=0,
            temp_equation_file=True,
        )
        reg.fit(
            x_fit,
            y_fit,
            variable_names=[f"x{i}" for i in range(x.shape[1])],
            **({"X_units": list(units), "y_units": "1"} if units else {}),
        )
        for i in range(len(reg.equations_)):
            if units and reg.equations_.iloc[i]["loss"] >= UNIT_PENALTY:
                continue
            with np.errstate(all="ignore"):
                pred = np.asarray(reg.predict(x, index=i), dtype=np.float64)
            ok = np.isfinite(pred)
            r2 = (
                1 - np.mean((pred[ok] - y[ok]) ** 2) / np.var(y[ok])
                if ok.mean() > 0.99
                else -np.inf
            )
            front.append((int(reg.equations_.iloc[i]["complexity"]), float(r2), i, reg))
    best = max(f[1] for f in front)
    size, r2, i, reg = min((f for f in front if f[1] >= best - 0.01), key=lambda f: f[:2])
    formula = str(reg.sympy(i))
    for k in reversed(range(len(names))):  # x10 before x1
        formula = formula.replace(f"x{k}", f"[{names[k]}]")

    def predict(rows: F64) -> F64:
        with np.errstate(all="ignore"):
            return np.asarray(reg.predict(rows, index=i), dtype=np.float64)

    return {"formula": formula, "complexity": size, "r2": r2}, predict


def distinct(found: list[dict[str, Any]], values: list[F64]) -> list[dict[str, Any]]:
    """Of formulas whose values correlate above SAME in absolute value, the
    one with the lowest complexity, then the highest R^2."""
    order = sorted(range(len(found)), key=lambda i: (found[i]["complexity"], -found[i]["r2"]))
    kept: list[int] = []
    for i in order:
        a = values[i]
        alike = False
        for k in kept:
            ok = np.isfinite(a) & np.isfinite(values[k])
            if ok.sum() > 2 and abs(np.corrcoef(a[ok], values[k][ok])[0, 1]) > SAME:
                alike = True
                break
        if not alike:
            kept.append(i)
    return [found[i] for i in kept]


def window_pkts(q: Rows) -> F64:
    """The window in force at each decision, in packets."""
    return 2.0 ** (q.u - q.change + FixedWindow.LOG2_PACKETS)


def concepts(out: Path, runs: list[Path], *, units: bool = False) -> None:
    """Symbolic regression of what each run's latents hold beyond the
    sender's own window. A network on the window's features (the window in
    force and its history) takes the window out of each latent; PySR fits
    what remains over the window in force and the features of the runs'
    pooled path without the sender's measurements. The ceiling is a network
    on the window's and the path's features, fitted to the remainder. A
    formula is recovered when it reads the path, the ceiling reaches FLOOR
    and PySR reaches RECOVERED of it. The recovered formulas of all runs are
    pooled, and of formulas whose values correlate above SAME the simplest
    is kept. With units, the inputs are in SI and every formula and its
    constants dimensionless (recovered)."""
    out.mkdir(parents=True, exist_ok=True)
    ctls, names, variables, fr, sr = _setup(runs)
    lib = Library.of(names, variables, fr.x, sr.x)
    z_of = {c.name: (c.encode(fr.obs), c.encode(sr.obs)) for c in ctls}
    pooled = (
        np.concatenate([v[0] for v in z_of.values()], 1),
        np.concatenate([v[1] for v in z_of.values()], 1),
    )
    hidden = [
        f
        for f in range(len(lib.names))
        if f in _window(lib) or not lib.variable[f].startswith("sender_")
    ]
    path = [p["feature"] for p in _path(lib, Moments.of(lib, *pooled), hidden)[:PICK]]
    col = {n: j for j, n in enumerate(names)}
    inputs = [WINDOW, *path]
    x_fit, x_score = (
        np.concatenate([window_pkts(q)[:, None], physical(q.x[:, [col[n] for n in path]])], 1)
        for q in (fr, sr)
    )
    si = [si_unit(n) for n in inputs]
    if units:
        x_fit, x_score = (q * np.array([f for f, _ in si]) for q in (x_fit, x_score))
    own = _columns(lib, _window(lib))[1:]
    both = own + _columns(lib, [lib.names.index(n) for n in path])[1:]
    rng = np.random.default_rng(0)
    every = x_score[np.isfinite(x_score).all(1)]
    result: dict[str, Any] = {
        "inputs": inputs,
        "units": [u for _, u in si] if units else None,
        "runs": {},
        "concepts": [],
    }
    good: list[dict[str, Any]] = []
    good_values: list[F64] = []
    for r, c in enumerate(ctls):
        f, s = fr.own(r), sr.own(r)
        z_fit, z_score = z_of[c.name][0][f], z_of[c.name][1][s]
        mean, scale = z_fit.mean(0), z_fit.std(0) + 1e-12
        z_fit, z_score = (z_fit - mean) / scale, (z_score - mean) / scale
        window = network(lib.fit[f][:, own], z_fit)
        e_fit = z_fit - window(lib.fit[f][:, own])
        e_score = z_score - window(lib.score[s][:, own])
        ceiling = held_out_r2(network(lib.fit[f][:, both], e_fit)(lib.score[s][:, both]), e_score)
        a, b = x_fit[f], x_score[s]
        ok_a, ok_b = np.isfinite(a).all(1), np.isfinite(b).all(1)
        pick = rng.choice(np.flatnonzero(ok_a), min(ok_a.sum(), CONCEPT_ROWS), replace=False)
        found, values = recovered(
            a[pick],
            e_fit[pick],
            b[ok_b],
            e_score[ok_b],
            inputs,
            seed=r,
            x_all=every,
            units=result["units"],
        )
        of_window = held_out_r2(z_score - e_score, z_score)
        for g, v in zip(found, values, strict=True):
            j = g["latent"]
            g |= {
                "window": float(of_window[j]),
                "ceiling": float(ceiling[j]),
                "path": any(f"[{n}]" in g["formula"] for n in path),
            }
            g["recovered"] = bool(
                g["path"] and g["ceiling"] >= FLOOR and g["r2"] >= RECOVERED * g["ceiling"]
            )
            if g["recovered"]:
                good.append({"run": c.name} | g)
                good_values.append(v)
        result["runs"][c.name] = found
        print(f"concepts: {c.name}", file=sys.stderr, flush=True)
    result["concepts"] = distinct(good, good_values)
    result["recovered"] = len(good)
    (out / "concepts.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "concepts.md").write_text(concepts_summary(result))


HIT_FORMULAS = 3  # a decomposed network's distinct formulas, at least


def varimax(loadings: F64, steps: int = 200) -> F64:
    """The rotation R (columns x columns) under which ``loadings @ R`` has the
    most variance of squared loadings per column: each column loads on as
    few rows as it can (Kaiser's varimax)."""
    p, k = loadings.shape
    rot, gain = np.eye(k), 0.0
    for _ in range(steps):
        lr = loadings @ rot
        u, sv, vt = np.linalg.svd(loadings.T @ (lr**3 - lr * (lr**2).sum(0) / p))
        rot, last, gain = u @ vt, gain, float(sv.sum())
        if last and gain < last * (1 + 1e-9):
            break
    return rot


def _ordered(run: Path, names: list[str], budget: int) -> tuple[F32, F64, F64, I64, F64]:
    """Every decision of whole episodes of a run's score rollouts, in order,
    episodes drawn until ``budget`` decisions: (the step messages, the window
    in force and the decision, both log2 over FixedWindow's packets, the
    episode, the library's features)."""
    s = steps_data.load([run / "ground" / "score"], seed=0, val=0.0, test=0.0)
    labels, b = base_variables(s)
    d = decisions(s)
    eps = np.random.default_rng(0).permutation(np.unique(s.episode[d]))
    sizes = np.array([np.sum(s.episode[d] == e) for e in eps])
    d = d[np.isin(s.episode[d], eps[: max(1, int(np.searchsorted(np.cumsum(sizes), budget)))])]
    own, x = features([*labels, *SENDER], np.concatenate([b, sender_variables(s)], 1), s, d)
    if own != names:
        raise SystemExit(f"{run}: its score rollouts hold other labels than its fit rollouts")
    w = np.log2(np.maximum(s.cwnd.astype(np.float64), 1)) - FixedWindow.LOG2_PACKETS
    return s.obs[d], w[d], w[d + 1], s.episode[d], x


BASES = ("axes", "varimax")  # the latents as they are, and rotated


def decomposed(run: Path, seeds: int, basis: str) -> dict[str, Any]:  # noqa: PLR0915  (one test, in order)
    """Whether a run's latents are short formulas, after a change of basis.
    The window is taken out as in ``concepts``; what remains is fitted along
    the latents' own axes, or (basis "varimax") whitened and rotated toward
    the sparsest linear map from the path's features (``varimax``): the
    decoder reads the latents through a linear map, and any invertible one
    is the same controller. PySR fits each direction whose ceiling reaches
    FLOOR, once per seed. Decomposed: every such direction recovered, with
    at least HIT_FORMULAS distinct formulas. Reported beside it and not part
    of it: the decoder fed the latents rebuilt from the window, the formulas
    or a network on the path's features (other directions at their mean)
    and each decision's window in force, against the same decoder on the
    true latents, over every decision of whole episodes of the validation
    links, as R^2 of the change of the decision. It is no test: the frozen
    decoder turns the rebuilt latents' small errors into errors in u larger
    than the change itself (on exp-controller-hidden-window-44's BBRv3
    width 10 seed 3 a network on the whole library scores -2.9), so the
    test of the formulas is a decoder retrained on them, in step 4."""
    ctls, names, variables, fr, _ = _setup([run])
    c = ctls[0]
    obs, prev, u, episode, x_seq = _ordered(run, names, SCORE)
    lib = Library.of(names, variables, fr.x, x_seq)
    z_fit, z_seq = c.encode(fr.obs), c.encode(obs)
    mean, scale = z_fit.mean(0), z_fit.std(0) + 1e-12
    zf, zs = (z_fit - mean) / scale, (z_seq - mean) / scale
    own = _columns(lib, _window(lib))[1:]
    window = network(lib.fit[:, own], zf)
    w_seq = window(lib.score[:, own])
    e_fit, e_seq = zf - window(lib.fit[:, own]), zs - w_seq
    hidden = [
        f
        for f in range(len(lib.names))
        if f in _window(lib) or not lib.variable[f].startswith("sender_")
    ]
    path = [p["feature"] for p in _path(lib, Moments.of(lib, z_fit, z_seq), hidden)[:PICK]]
    cols = _columns(lib, [lib.names.index(n) for n in path])[1:]
    centre = e_fit.mean(0)
    rot = np.eye(c.k)
    if basis == "axes":
        white = back = rot
    else:
        _, sv, vt = np.linalg.svd(e_fit - centre, full_matrices=False)
        keep = sv > sv[0] * 1e-3
        white = vt[keep].T / sv[keep] * np.sqrt(len(e_fit))
        back = sv[keep, None] * vt[keep] / np.sqrt(len(e_fit))
    d_fit, d_seq = (e_fit - centre) @ white, (e_seq - centre) @ white
    if basis == "varimax":
        a = np.c_[np.ones(len(d_fit)), lib.fit[:, cols]]
        rot = varimax(np.linalg.lstsq(a, d_fit, rcond=None)[0][1:])
    d_fit, d_seq = d_fit @ rot, d_seq @ rot
    both = own + cols
    nets = network(lib.fit[:, both], d_fit)
    ceiling = held_out_r2(nets(lib.score[:, both]), d_seq)
    col = {n: j for j, n in enumerate(names)}
    inputs = [WINDOW, *path]
    x_fit = np.c_[window_pkts(fr), physical(fr.x[:, [col[n] for n in path]])]
    x_all = np.c_[
        2.0 ** (prev + FixedWindow.LOG2_PACKETS), physical(x_seq[:, [col[n] for n in path]])
    ]
    rng = np.random.default_rng(0)
    ok_a, ok_b = np.isfinite(x_fit).all(1), np.isfinite(x_all).all(1)
    pick = rng.choice(np.flatnonzero(ok_a), min(ok_a.sum(), CONCEPT_ROWS), replace=False)
    held = rng.choice(np.flatnonzero(ok_b), min(ok_b.sum(), 4 * CONCEPT_ROWS), replace=False)
    found: list[dict[str, Any]] = []
    values: list[F64] = []
    d_hat = np.zeros_like(d_seq)
    for j in range(d_seq.shape[1]):
        g: dict[str, Any] = {"direction": j, "ceiling": float(ceiling[j])}
        if ceiling[j] >= FLOOR:
            g |= {"seeds": seeds}
            f, predict = formula_of(
                x_fit[pick],
                d_fit[pick, j],
                x_all[held],
                d_seq[held, j],
                inputs,
                seeds=range(100 * j, 100 * j + seeds),
            )
            g |= f
            g["path"] = any(f"[{n}]" in g["formula"] for n in path)
            g["recovered"] = bool(g["path"] and g["r2"] >= RECOVERED * g["ceiling"])
            if g["recovered"]:  # 0, the direction's mean, where a feature is undefined
                v = np.zeros(len(x_all))
                v[ok_b] = np.nan_to_num(predict(x_all[ok_b]), nan=0.0, posinf=0.0, neginf=0.0)
                d_hat[:, j] = v
                values.append(v)
        found.append(g)
        print(f"decompose: {c.name} direction {j}: {json.dumps(g)}", file=sys.stderr, flush=True)

    def latents(d: F64) -> F64:
        return (w_seq + d @ rot.T @ back + centre) * scale + mean

    def decisions_of(z: F64) -> F64:
        out = np.empty(len(z))
        for e in np.unique(episode):
            i = episode == e
            out[i] = c.decide(z[i], prev[i])
        return out

    truth = decisions_of(z_seq)
    useful = ceiling >= FLOOR
    substituted = {
        "window": np.zeros_like(d_seq),
        "formulas": d_hat,
        "networks": np.where(useful, nets(lib.score[:, both]), 0.0),
    }
    test = {
        name: float(
            held_out_r2((decisions_of(latents(d)) - prev)[:, None], (truth - prev)[:, None])[0]
        )
        for name, d in substituted.items()
    }
    recovered_found = [g for g in found if g.get("recovered")]
    count = len(distinct(recovered_found, values))
    return {
        "run": c.name,
        "basis": basis,
        "k": c.k,
        "directions": d_seq.shape[1],
        "decisions": len(prev),
        "episodes": len(np.unique(episode)),
        "inputs": inputs,
        "replays": float(held_out_r2((truth - prev)[:, None], (u - prev)[:, None])[0]),
        "found": found,
        "formulas": count,
        "substituted": test,
        "decomposed": bool(
            count >= HIT_FORMULAS
            and all(g.get("recovered") for g in found if g["ceiling"] >= FLOOR)
        ),
    }


def decompose(out: Path, runs: list[Path], *, seeds: int, bases: Sequence[str]) -> None:
    """``decomposed`` per run and basis, into OUT/decompose.json and .md."""
    out.mkdir(parents=True, exist_ok=True)
    result = [decomposed(r, seeds, b) for r in runs for b in bases]
    (out / "decompose.json").write_text(json.dumps(result, indent=1) + "\n")
    (out / "decompose.md").write_text(decompose_summary(result))


def hit_concepts(result: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """A hit's concepts, from its decompose result: every recovered
    direction, in order, along the first basis of BASES in which it
    decomposes (its own axes before a rotation). Near-duplicates are kept:
    the decomposition counts distinct formulas but does not name them."""
    for basis in BASES:
        for r in result:
            if r["basis"] == basis and r["decomposed"]:
                return basis, [g for g in r["found"] if g.get("recovered")]
    raise SystemExit("it decomposes along no basis: not a hit")


def hit_spec(out: Path, hit: Path, base: Path) -> None:
    """``spec``: net1's spec on a hit's concepts, and a note of them."""
    found = sorted(hit.rglob("decompose.json"))
    if len(found) != 1:
        raise SystemExit(f"{hit}: {len(found)} decompose.json, not one")
    result = json.loads(found[0].read_text())
    if len({r["run"] for r in result}) != 1:
        raise SystemExit(f"{found[0]}: more than one run")
    basis, concepts = hit_concepts(result)
    raw = json.loads(base.read_text()) | {"lcfs": [g["formula"] for g in concepts]}
    Net1Spec.model_validate(raw)  # every formula is one net1 can learn
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(raw, indent=1) + "\n")
    rows = "".join(
        f"| {g['direction']} | {g['ceiling']:.3f} | {g['r2']:.3f} | `{g['formula']}` |\n"
        for g in concepts
    )
    out.with_suffix(".md").write_text(
        f"The concepts of {result[0]['run']}, along its {basis} "
        f"({found[0].relative_to(hit)}): net1's LCFs in {out.name}.\n\n"
        "| direction | ceiling | R^2 | formula |\n|---|---|---|---|\n" + rows
    )


def decompose_summary(result: list[dict[str, Any]]) -> str:
    text = (
        "Each run's latents beyond the window, along their own axes or whitened and rotated toward "
        "the sparsest map from the path's features, each direction fitted by PySR. Not a test: "
        "the decoder fed the latents rebuilt from the window alone, from the window and the "
        "recovered formulas, and from the window and a network on the path's features, against "
        "the same decoder on the true latents: R^2 of the change of the decision on the "
        "validation links. Replays: the decoder on the true "
        "latents against the decisions the rollouts recorded. Decomposed: every direction whose "
        f"ceiling reaches {FLOOR} recovered, with at least {HIT_FORMULAS} distinct formulas.\n\n"
        "| run | basis | directions | recovered | window | formulas | networks | replays "
        "| decomposed |\n|---|---|---|---|---|---|---|---|---|\n"
    )
    for r in result:
        t = r["substituted"]
        text += (
            f"| {r['run']} | {r['basis']} | {r['directions']} | {r['formulas']} "
            f"| {t['window']:.2f} | {t['formulas']:.2f} | {t['networks']:.2f} | {r['replays']:.2f} "
            f"| {'yes' if r['decomposed'] else 'no'} |\n"
        )
    for r in result:
        text += (
            f"\n{r['run']}, {r['basis']}:\n\n| direction | ceiling | R^2 | recovered | formula |\n"
        )
        text += "|---|---|---|---|---|\n"
        for g in r["found"]:
            text += (
                f"| {g['direction']} | {g['ceiling']:.2f} | {g.get('r2', float('nan')):.2f} "
                f"| {'yes' if g.get('recovered') else 'no'} | `{g.get('formula', '')}` |\n"
            )
    return text


def _concept_row(run: str, g: dict[str, Any]) -> str:
    return (
        f"| {run} | {g['latent']} | {g['window']:.2f} | {g['ceiling']:.2f} | {g['r2']:.2f} "
        f"| {g['complexity']} | {'yes' if g['recovered'] else 'no'} | `{g['formula']}` |\n"
    )


TABLE = (
    "| run | latent | the window's R^2 | ceiling of the rest | PySR's R^2 of the rest "
    "| complexity | recovered | formula |\n|---|---|---|---|---|---|---|---|\n"
)


def concepts_summary(result: dict[str, Any]) -> str:
    units = result.get("units")
    inputs = (
        [f"{n} [{u}]" for n, u in zip(result["inputs"], units, strict=True)]
        if units
        else result["inputs"]
    )
    how = (
        "in SI units (data in bits, carried as mol), the formula and its constants dimensionless"
        if units
        else "in packets, ms, Mbit/s or kB"
    )
    lines = [
        "What each latent holds beyond the sender's own window. The window's R^2: a "
        "network on the window's features. The rest is fitted by PySR over the window in "
        f"force and the inputs below, {how}, with + - * / and log; "
        "its ceiling is a network on the window's and the inputs' features. R^2 on the "
        f"validation links. Recovered: the formula reads the path, the ceiling is at least "
        f"{FLOOR} and PySR reaches {RECOVERED} of it.\n\nInputs: "
        + ", ".join(inputs)
        + "\n\n"
        + TABLE
    ]
    for run, found in result["runs"].items():
        for g in found:
            lines.append(_concept_row(run, g))
    lines.append(
        f"\nRecovered: {result['recovered']} formulas; once those whose values correlate "
        f"above {SAME} count once, {len(result['concepts'])}:\n\n" + TABLE
    )
    for g in result["concepts"]:
        lines.append(_concept_row(g["run"], g))
    return "".join(lines)


def drive(  # noqa: PLR0917  (one caller per verb, each naming what it passes)
    out: Path,
    ccs: Sequence[AgentCC | StockCC],
    duration_ms: int,
    fit_from: Path,
    score_from: Path,
    build: UmlBuild,
    *,
    workers: int,
    links: int,
) -> None:
    """The controllers, in turn, in the closed loop, every step kept, into
    OUT/ground."""
    for kind, source, n in (("fit", fit_from, links), ("score", score_from, None)):
        # The same pairs and seeds for every run: both generators start alike.
        arms = rollouts.arms(source, np.random.default_rng(0))
        if n is not None and n < len(arms):
            pick = np.random.default_rng(0).choice(len(arms), n, replace=False)
            arms = [arms[i] for i in sorted(pick.tolist())]
        episodes = [
            EpisodeSpec(
                path=p.model_copy(update={"loss": c.loss}),
                cross=c.flows(p.trace),
                cc=ccs[i % len(ccs)],
                duration_ms=duration_ms,
                seed=7 + i,
                steps=True,
            )
            for i, (p, c) in enumerate(arms)
        ]
        done = rollouts.run(out / "ground" / kind, episodes, build, workers, None)
        print(f"{out.name} {kind}: {json.dumps(done, default=float)}")


def _own(run: Path) -> tuple[AgentCC, int]:
    """(a run's exported policy, its episodes' length)."""
    spec = PPOSpec.model_validate_json((run / "ppo_spec.json").read_text())
    policy = run / "policy.onnx"
    sha = hashlib.sha256(policy.read_bytes()).hexdigest()
    return AgentCC(policy=OnnxPolicy(path=policy, sha256=sha)), spec.duration_ms


def main() -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="verb", required=True)
    ro = sub.add_parser("rollouts")
    ro.add_argument("run", type=Path)
    ro.add_argument("--fit", type=Path, required=True)
    ro.add_argument("--score", type=Path, required=True)
    ro.add_argument("--build", type=Path, required=True)
    ro.add_argument("--workers", type=int, default=1)
    ro.add_argument("--links", type=int, default=96)
    # A Linux controller in place of the run's policy, with the episode
    # length of the run's ppo_spec.json: the teachers on the same episodes.
    ro.add_argument("--stock", choices=["cubic", "bbr3"])
    sp = sub.add_parser("spec")
    sp.add_argument("out", type=Path)
    sp.add_argument("hit", type=Path)
    sp.add_argument("--base", type=Path, default=Path(__file__).parent / "specs" / "net1v4.json")
    for verb in ("probe", "select", "concepts", "decompose"):
        q = sub.add_parser(verb)
        q.add_argument("out", type=Path)
        q.add_argument("--runs", type=Path, nargs="+", required=True)
        if verb == "concepts":
            q.add_argument("--units", action="store_true", help="dimensionless, in SI units")
        if verb == "decompose":
            q.add_argument("--seeds", type=int, default=3, help="PySR searches per direction")
            q.add_argument("--bases", nargs="+", choices=BASES, default=list(BASES))
    a = p.parse_args()
    if a.verb == "rollouts":
        cc: AgentCC | StockCC
        if a.stock is None:
            cc, duration_ms = _own(a.run)
        else:
            spec = PPOSpec.model_validate_json((a.run / "ppo_spec.json").read_text())
            cc, duration_ms = StockCC(name=a.stock), spec.duration_ms
        drive(
            a.run,
            [cc],
            duration_ms,
            a.fit,
            a.score,
            UmlBuild.at(a.build),
            workers=a.workers,
            links=a.links,
        )
    elif a.verb == "concepts":
        concepts(a.out, a.runs, units=a.units)
    elif a.verb == "decompose":
        decompose(a.out, a.runs, seeds=a.seeds, bases=a.bases)
    elif a.verb == "spec":
        hit_spec(a.out, a.hit, a.base)
    else:
        {"probe": probe, "select": select}[a.verb](a.out, a.runs)


if __name__ == "__main__":
    main()
