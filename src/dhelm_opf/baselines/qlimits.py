"""
HELM power flow with generator Q limits (PV -> PQ switching), for the
baseline agents only.  Option (c) of the baseline study; NOT used by the
proposed method.

Source: the authors' 2024 paper (Sayed et al., IEEE TPWRS 39(1), 2024,
Sec. IV-E, recommendation 2 and Fig. 12), on which the 2025 paper's
baseline environment is built:

    "Because the reactive power generation limits could be small, the DCV
    value would be high and it would affect the learning convergence.
    Therefore, Algorithm 1 is called a few times by changing the type of
    violated PV buses into PQ buses until satisfying the reactive power
    capacities. [...] In this case, the reward value should be augmented
    with the action deviation term, and the DCV should contain all
    variables in (6). This method is employed for the IEEE 118-Bus
    system."

Fig. 12: call Algorithm 1 -> if Q_min <= q_i <= Q_max for all i, stop;
otherwise switch each violating bus to PQ with q_i = Q_max (or Q_min)
and call Algorithm 1 again.

Our implementation and choices (the paper gives no further detail):

* Power flow: the same D-HELM recursion (Algorithm 1, n_max = 30,
  eps = 1e-5, no-load germ) with the switched bus sets and their own
  Eq. (12) matrix A (DHelmNetwork.bus_types / solve; checked against the
  NumPy HELM to 1e-6).  Fig. 12 restarts
  from the previous solution as germ ("use the new germ"); a germ only
  changes how fast the series converges, not the solution, so the
  no-load germ is kept.
* All violating PV buses are switched at once per pass (as MATPOWER's
  runpf does by default; Fig. 12 cites MATPOWER [40]); at most
  `max_passes` passes.  Buses are not switched back (Fig. 12 has no
  PQ -> PV path).  The slack bus is never switched; its Q limit stays a
  violation in z, as before.
* Q limits per bus = summed limits of the controllable units on it
  (the critic's q_g_min / q_g_max).
* "DCV should contain all variables": a switched bus's voltage is no
  longer fixed by the agent, so its |v| limits are checked as for PQ
  buses (extra z entries).
* "Action deviation term": for switched buses, the gap between the
  agent's setpoint and the voltage that results,
  dev = sum_i |v_i| - v_i^sp| / (v_max - v_min)  (normalized like Eq. 6),
  added to the penalty: r = Eq. 5 - rho (sum z + dev).  It is a penalty,
  not a constraint, so it does not count against feasibility.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import torch

from dhelm_opf.helm.differentiable import DHelmSpecs

F64 = torch.float64


@dataclass
class QLimitResult:
    out: object              # CriticOutput (z = critic's constraints)
    z_v_switched: np.ndarray  # |v| limit violations at switched buses
    dev: float               # action-deviation term
    switched: list           # switched bus indices
    passes: int
    converged: bool


class QLimitPowerFlow:
    """Scores one (state, action) with PV -> PQ switching (batch of 1)."""

    def __init__(self, critic, net, max_passes: int = 10) -> None:
        self.critic = critic
        d = critic.dhelm
        self.d = d
        self.base = d.base_mva
        self.max_passes = int(max_passes)
        self.Y = d.Y_re.cpu().numpy() + 1j * d.Y_im.cpu().numpy()
        self.B_vs = critic.B_vs_idx.cpu().numpy()          # voltage buses incl. slack
        self.q_lo = critic.q_g_min.cpu().numpy() / self.base
        self.q_hi = critic.q_g_max.cpu().numpy() / self.base
        self.q_ctrl = critic.q_ctrl.cpu().numpy()
        self.v_min = net.bus["min_vm_pu"].to_numpy(dtype=float)
        self.v_max = net.bus["max_vm_pu"].to_numpy(dtype=float)
        self.solver_config = d.solver_config

    def __call__(self, s, a_hat, p_g_prev=None, p_g_s_prev=None) -> QLimitResult:
        d, base = self.d, self.base
        s = torch.as_tensor(s, dtype=F64).reshape(1, -1)
        a_hat = torch.as_tensor(a_hat, dtype=F64).reshape(1, -1)
        p_prev_pu = None
        if self.critic.ramping and p_g_prev is not None:
            p_prev_pu = torch.as_tensor(p_g_prev, dtype=F64).reshape(1, -1) / base
        with torch.no_grad():
            specs = d.specs(s, a_hat, p_prev_pu)
        q = specs.q[0].numpy()
        v_sp = specs.v_sp[0].numpy()

        B_v, B_q = list(d.B_v), list(d.B_q)
        q_set = specs.q.clone()               # specified q (PQ buses)
        q_d = q                                # = -q^d + fixed q
        switched = []
        types = None
        for passes in range(1, self.max_passes + 1):
            sp = DHelmSpecs(p=specs.p, q=q_set, v_sp=specs.v_sp, p_g=specs.p_g)
            with torch.no_grad():
                sol = d.solve(sp, types=types)
            e_im = sol.e_im[0].numpy()
            # unit q_g per voltage bus, p.u. (same as the critic's (16c))
            q_g = e_im[self.B_vs] - q_d[self.B_vs] + self.q_ctrl[self.B_vs]
            new = []
            for k, b in enumerate(self.B_vs):
                if b not in B_v:              # slack or already switched
                    continue
                if q_g[k] > self.q_hi[k] + 1e-9:
                    lim = self.q_hi[k]
                elif q_g[k] < self.q_lo[k] - 1e-9:
                    lim = self.q_lo[k]
                else:
                    continue
                # injection that puts the units exactly at the limit
                q_set[0, b] = lim + q_d[b] - self.q_ctrl[b]
                new.append(int(b))
            if not new or passes == self.max_passes:
                break
            for b in new:
                B_v.remove(b)
                B_q.append(b)
            switched += new
            types = d.bus_types(B_v, B_q)

        # score with the original specs: (16c) needs the load q at the
        # voltage buses, not the switched buses' fixed injections
        out = dataclasses.replace(sol, specs=specs)
        v = sol.v_re[0].numpy() + 1j * sol.v_im[0].numpy()
        kw = {}
        if p_g_s_prev is not None:
            kw["p_g_s_prev"] = torch.as_tensor(p_g_s_prev, dtype=F64).reshape(-1)
        with torch.no_grad():
            scored = self.critic.score(out, **kw)

        sw = np.asarray(switched, dtype=int)
        v_abs = np.abs(v[sw])
        span = self.v_max[sw] - self.v_min[sw]
        z_v = (np.maximum(v_abs - self.v_max[sw], 0)
               + np.maximum(self.v_min[sw] - v_abs, 0)) / span
        dev = float(np.sum(np.abs(v_abs - v_sp[sw]) / span))
        return QLimitResult(out=scored, z_v_switched=z_v, dev=dev,
                            switched=switched, passes=passes,
                            converged=bool(sol.converged[0]))
