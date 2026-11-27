"""
Tests for the baseline environment, networks and evaluation.

1. Environment: gymnasium's env checker passes; observation / action
   sizes equal Table 1's policy input / output for 5-, 30- and 118-bus.
2. Reward = Eq. (5) - rho * sum(z) from the critic, with the Eq. (3)
   ramp window around the previous step's dispatch (|dp_g| <= R).
3. Networks: Table 1 actors (LSTM width per case), critic sizes per the
   paper, SAC's conditioned sigma network, PPO's state-independent sigma.
4. Recurrence: while collecting the actor steps one observation with its
   carried LSTM state; while training it receives (B, 24, obs) windows.
5. Deterministic evaluation (batched, baselines/evaluate.py) gives the
   same costs and violations as stepping the environment.

Run:
    python scripts/test_baselines.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env
from tianshou.data import Batch, Collector
from tianshou.env import DummyVectorEnv

from dhelm_opf.baselines.agents import ALGOS, BaselineConfig, build
from dhelm_opf.baselines.env import OPFEnv
from dhelm_opf.baselines.evaluate import evaluate_baseline
from dhelm_opf.baselines.nets import CRITIC_SIZES, QCritic, TableOneNet

F64 = torch.float64
TABLE1 = {"case5": (8 + 4, 4 + 4), "case30": (44 + 5, 6 + 5), "case118": (205 + 54, 54 + 53)}


def test_env_dims() -> None:
    for case, (n_in, n_out) in TABLE1.items():
        env = OPFEnv(case, seed=0)
        check_env(env, skip_render_check=True)
        assert env.observation_space.shape == (n_in,)
        assert env.action_space.shape == (n_out,)
    print("  1. env checker, Table 1 sizes       : OK (5/30/118-bus)")


def test_reward_and_ramp() -> None:
    env = OPFEnv("case5", seed=0)
    ramp, acfg = env.agent.dhelm.ramp, env.acfg
    R = np.array([ramp.R_u(u) for u in acfg.G_ns])
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    prev = None
    for t in range(24):
        s = torch.as_tensor(env._episode[t], dtype=F64)[None]
        a = rng.uniform(-1, 1, env.action_space.shape)
        kw = {} if env.p_g_prev is None else dict(
            p_g_prev=torch.as_tensor(env.p_g_prev, dtype=F64)[None],
            p_g_s_prev=torch.as_tensor([env.p_g_s_prev], dtype=F64))
        with torch.no_grad():
            out = env.critic(s, torch.as_tensor(a, dtype=F64)[None], **kw)
        _, r, term, trunc, info = env.step(a)
        expect = float(out.r[0]) - 10.0 * float(out.z[0].sum())
        assert abs(r - expect) < 1e-9, (r, expect)
        if prev is not None:
            assert np.all(np.abs(env.p_g_prev - prev) <= R + 1e-9)
        prev = env.p_g_prev.copy()
    assert trunc and not term
    print("  2. reward = Eq.5 - 10 Σz, ramping   : OK (24 steps, truncated at the end)")


def test_networks() -> None:
    for case in ("case5", "case30", "case118"):
        env = OPFEnv(case, seed=0)
        for algo in ALGOS:
            pol, _, bs = build(algo, case, env.obs_dim, env.action_space.shape[0],
                               env.action_space, 100)
            lstms = [m for m in pol.actor.modules() if isinstance(m, torch.nn.LSTM)]
            assert all(m.hidden_size == env.agent.case.hidden for m in lstms)
            if algo == "sac":
                assert len(lstms) == 2                     # mu + conditioned sigma
                crit = pol.critic1
            elif algo == "ppo":
                assert len(lstms) == 1 and hasattr(pol.actor, "log_sigma")
                crit = pol.critic
            else:
                crit = pol.critic
            sizes = [m.out_features for m in crit.net if isinstance(m, torch.nn.Linear)][:-1]
            assert tuple(sizes) == CRITIC_SIZES[case], (case, algo, sizes)
            assert bs == env.agent.case.batch_size
    print("  3. networks per Table 1 / Sec. 4.2  : OK (actor widths, critic sizes, sigma nets)")


def test_recurrence() -> None:
    seen = {}
    orig = TableOneNet.forward

    def spy(self, obs, state=None):
        key = "train" if (obs.dim() == 3 and obs.shape[1] > 1) else "collect"
        seen.setdefault(key, set()).add((tuple(obs.shape), state is not None))
        return orig(self, obs, state)

    TableOneNet.forward = spy
    try:
        for algo in ALGOS:
            seen.clear()
            env = OPFEnv("case5", seed=0)
            pol, buf, bs = build(algo, "case5", env.obs_dim, 8, env.action_space, 2000)
            Collector(pol, DummyVectorEnv([lambda: env]), buf,
                      exploration_noise=True).collect(n_episode=2)
            if algo == "ppo":
                pol.update(0, buf, batch_size=bs, repeat=1)
            else:
                pol.update(bs, buf)
            assert ((1, 12), True) in seen["collect"]          # carried LSTM state
            assert any(s[1:] == (24, 12) for s, _ in seen["train"])
    finally:
        TableOneNet.forward = orig
    print("  4. recurrence                       : OK (state carried while collecting, "
          "(B, 24, obs) windows in training)")


def test_eval_matches_env() -> None:
    env = OPFEnv("case30", seed=0)
    pol, _, _ = build("sac", "case30", env.obs_dim, env.action_space.shape[0],
                      env.action_space, 100)
    pol.eval()
    profiles = np.stack([env.sampler.episode(24) for _ in range(3)])
    ref = {"converged": np.ones(72, bool), "cost": np.ones(72)}

    costs = []
    for k in range(3):
        env.set_profile(profiles[k])
        obs, _ = env.reset()
        state = None
        for t in range(24):
            out = pol(Batch(obs=obs[None], info={}), state=state)
            state = out.state
            obs, _, _, _, info = env.step(np.clip(out.act.detach().numpy()[0], -1, 1))
            costs.append(info["f_sum"])
    res = evaluate_baseline(pol, env, profiles.reshape(72, -1), ref)
    assert abs(res["cost_mean"] - np.mean(costs)) < 1e-6 * np.mean(costs)
    print("  5. batched evaluation = env rollout  : OK (3 profiles, deterministic SAC)")


def test_training_logs_and_ppo_clamp() -> None:
    """Logged episode stats use the 24 real steps (no padded windows);
    the PPO log-ratio clamp keeps a huge policy jump finite."""
    import importlib.util
    from dhelm_opf.baselines.agents import BaselineConfig, LOG_RATIO_MAX, build

    spec = importlib.util.spec_from_file_location(
        "train_baseline", Path(__file__).with_name("train_baseline.py"))
    tb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tb)

    env = OPFEnv("case5", seed=0)
    pol, buf, bs = build("ppo", "case5", env.obs_dim, env.action_space.shape[0],
                         env.action_space, 48, BaselineConfig())
    costs = []
    orig = env.step

    def step(a):
        out = orig(a)
        costs.append(out[4]["f_sum"])
        return out
    env.step = step
    Collector(pol, DummyVectorEnv([lambda: env]), buf).collect(n_episode=1)
    stats = tb.episode_stats(buf, np.arange(24))
    assert abs(stats["f_sum"] - np.mean(costs)) < 1e-9 * np.mean(costs)
    assert buf[np.arange(24)].info.f_sum.shape[-1] == 24   # stacked: why the fix
    print("  6. training log = mean of 24 real steps : OK")

    # PPO: make log(pi_new / pi_old) = ~1000 (exp() overflows in float32)
    batch, idx = buf.sample(0)
    batch = pol.process_fn(batch, buf, idx)
    batch.logp_old = batch.logp_old - 1000.0
    pol.learn(batch, batch_size=bs, repeat=1)
    for v in pol.state_dict().values():
        assert torch.isfinite(v).all()
    assert LOG_RATIO_MAX == 20.0
    print("  7. PPO update with a huge ratio stays finite : OK")


def test_q_limits() -> None:
    """Option (c): PV -> PQ switching = pandapower's enforce_q_lims;
    unchanged critic when nothing switches; env and batched evaluation
    agree."""
    import contextlib
    import io

    import pandapower as pp

    from dhelm_opf.environment.cases import get_case
    from dhelm_opf.environment.uncertainty import (
        OperatingScenario, apply_demand_uncertainty, apply_wind_output)
    from dhelm_opf.models.action_decoder import ActionDecoder, apply_action_to_network

    env = OPFEnv("case30", seed=0, q_limits=True)
    ag, d, critic = env.agent, env.agent.dhelm, env.critic
    rng = np.random.default_rng(0)
    err_v, n_sw, err_same = 0.0, 0, 0.0
    for _ in range(6):
        s = np.concatenate([rng.uniform(0.6, 1.1, 2 * d.n_d), rng.uniform(0.4, 1.0, d.n_w)])
        a = rng.uniform(-0.6, 0.6, ag.action_config.action_dim)
        res = env.qpf(s, a)
        assert res.converged
        net = get_case("case30").build()
        n_d = len(net.load)
        sc = OperatingScenario(s[:n_d], s[n_d:2 * n_d], s[2 * n_d:])
        apply_demand_uncertainty(net, sc)
        with contextlib.redirect_stdout(io.StringIO()):
            apply_wind_output(net, ag.uncertainty.B_w, sc.p_w_scale, ag.uncertainty.p_w_rated_mw)
        apply_action_to_network(net, ag.action_config, ActionDecoder(ag.action_config).decode(a))
        pp.runpp(net, enforce_q_lims=True, tolerance_mva=1e-9)
        err_v = max(err_v, float(np.abs(res.out.helm.v_abs[0].numpy()
                                        - net.res_bus.vm_pu.to_numpy()).max()))
        n_sw += len(res.switched)
        if not res.switched:
            with torch.no_grad():
                ref = critic(torch.as_tensor(s).reshape(1, -1), torch.as_tensor(a).reshape(1, -1))
            err_same = max(err_same, float((ref.z - res.out.z).abs().max()))
    assert n_sw > 0 and err_v < 1e-4 and err_same == 0.0, (n_sw, err_v, err_same)
    print(f"  8. Q limits = pandapower enforce_q_lims : OK ({n_sw} switched buses "
          f"in 6 samples, max |dv| {err_v:.0e} p.u.)")

    # batched evaluation (Q-limit path) = stepping the environment
    pol, _, _ = build("sac", "case30", env.obs_dim, env.action_space.shape[0],
                      env.action_space, 10, BaselineConfig())
    pol.eval()
    profiles = env.sampler.episode(24 * 2).reshape(2, 24, -1)
    costs, devs = [], []
    for prof in profiles:
        env.set_profile(prof)
        obs, _ = env.reset()
        hidden = None
        for t in range(24):
            with torch.no_grad():
                out = pol(Batch(obs=obs[None], info={}), state=hidden)
            hidden = out.state
            obs, _, _, _, info = env.step(np.clip(out.act.detach().numpy()[0], -1, 1))
            costs.append(info["f_sum"])
            devs.append(info["dev"])
    from dhelm_opf.baselines.evaluate import evaluate_baseline
    ref = {"converged": np.ones(48, bool), "cost": np.ones(48)}
    res = evaluate_baseline(pol, env, profiles.reshape(48, -1), ref)
    assert abs(res["cost_mean"] - np.mean(costs)) < 1e-6 * np.mean(costs)
    assert abs(res["dev_mean"] - np.mean(devs)) < 1e-9
    print("  9. Q-limit evaluation = env rollout     : OK (2 profiles)")


def test_paper2024_settings() -> None:
    """Option (b): the 2024 paper's DDPG noise and PPO values."""
    from dhelm_opf.baselines.agents import DecayingOUNoise

    env = OPFEnv("case5", seed=0)
    cfg = BaselineConfig(settings="paper2024")
    ppo, _, _ = build("ppo", "case5", env.obs_dim, env.action_space.shape[0],
                      env.action_space, 48, cfg)
    assert (ppo._eps_clip, ppo._weight_ent, ppo._lambda) == (0.08, 0.1, 0.7)
    ddpg, _, _ = build("ddpg", "case5", env.obs_dim, env.action_space.shape[0],
                       env.action_space, 48, cfg)
    noise = ddpg._noise
    assert isinstance(noise, DecayingOUNoise)
    np.random.seed(0)
    sig = []
    for t in range(24 * 200):
        noise((1, 8))
        if t % 24 == 0:
            sig.append(noise.sigma)
    assert 0.1 <= min(sig) and max(sig) <= 0.2 and np.std(sig) > 0.02
    noise.t, noise._x = 10 ** 6, 0.0        # after 1e6 steps: sigma x e^-10
    x = np.std([noise((1, 8)) for _ in range(23)])
    assert x < 1e-3
    tian, _, _ = build("ppo", "case5", env.obs_dim, env.action_space.shape[0],
                       env.action_space, 48, BaselineConfig())
    assert (tian._eps_clip, tian._weight_ent, tian._lambda) == (0.2, 0.01, 0.95)
    print("  10. 2024-paper settings                 : OK (OU sigma ~ U(0.1, 0.2) per "
          "episode, decay 1e-5; PPO 0.08 / 0.1 / 0.7)")


def main() -> None:
    torch.manual_seed(0)
    print("Baseline tests")
    test_env_dims()
    test_reward_and_ramp()
    test_networks()
    test_recurrence()
    test_eval_matches_env()
    test_training_logs_and_ppo_clamp()
    test_q_limits()
    test_paper2024_settings()
    print("All baseline tests passed.")


if __name__ == "__main__":
    main()
