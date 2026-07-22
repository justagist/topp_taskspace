"""Fastest trajectory through SE(3) waypoints, all constraints hard.

Two-stage:
  Stage A (warm start): kinematic pipeline from topp_taskspace.py
     pose path -> diff-IK -> TOPP-RA (joint v/a + task v/a). Near-optimal
     timing on a FIXED path, no jerk.
  Stage B (min-time NLP): Drake KinematicTrajectoryOptimization
     - B-spline path in joint space (order 6), duration T as decision var
     - minimize T
     - HARD bounds: joint pos/vel/acc/jerk (convex-hull property =>
       satisfied for ALL t, not just samples)
     - pose waypoints pinned at path parameters s_i
     - rest-to-rest boundary conditions
     - path shape DEFORMS -- this is what TOPP alone cannot do
  Stage C: task-space vel/acc check -> minimal uniform stretch if binding
     (vel ~ 1/k, acc ~ 1/k^2; joint limits only loosen under stretch).

Task v/a inside the NLP would need the duration variable inside a frame-twist
constraint, which KinematicTrajectoryOptimization's API does not expose;
stage C costs optimality only when task limits actually bind.

Deps: drake, pin (pinocchio), toppra, scipy, numpy.
"""

from __future__ import annotations

import time

import numpy as np
import pinocchio as pin
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.multibody.inverse_kinematics import (
    OrientationConstraint,
    PositionConstraint,
)
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import MultibodyPlant
from pydrake.planning import KinematicTrajectoryOptimization
from pydrake.solvers import SnoptSolver, Solve

from topp_taskspace import (
    build_pose_path,
    diff_ik_along_path,
    parameterize,
    validate,
    jerk_smooth,
    SmoothedTrajectory,
)

URDF = "data/arm6r.urdf"
EE_FRAME = "ee_link"

# ---------------------------------------------------------------------------
# Limits (symmetric)
# ---------------------------------------------------------------------------
V_J = np.full(6, 2.0)  # rad/s
A_J = np.full(6, 8.0)  # rad/s^2
J_J = np.full(6, 80.0)  # rad/s^3
V_T = np.array([0.5, 0.5, 0.5, 2.5, 2.5, 2.5])  # twist bounds
A_T = np.array([4.0, 4.0, 4.0, np.inf, np.inf, np.inf])  # linear accel only

POS_TOL = 1e-4  # m, waypoint position tolerance
ANG_TOL = 1e-3  # rad, waypoint orientation tolerance


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
pmodel = pin.buildModelFromUrdf(URDF)
pdata = pmodel.createData()
fid = pmodel.getFrameId(EE_FRAME)

plant = MultibodyPlant(time_step=0.0)
Parser(plant).AddModels(URDF)
plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("base_link"))
plant.Finalize()
plant_ctx = plant.CreateDefaultContext()
ee = plant.GetFrameByName(EE_FRAME)
world = plant.world_frame()
nq = plant.num_positions()

# ---------------------------------------------------------------------------
# Pose waypoints (joint-space perturbations -> guaranteed reachable)
# ---------------------------------------------------------------------------
q0 = np.array([0.3, 0.5, 0.6, 0.3, 0.5, 0.3])
deltas = [
    np.zeros(6),
    np.array([0.25, -0.15, 0.15, 0.30, -0.20, 0.15]),
    np.array([0.50, -0.25, 0.35, 0.55, -0.35, 0.30]),
    np.array([0.30, -0.10, 0.20, 0.25, -0.15, 0.10]),
]
poses = []
for d in deltas:
    pin.framesForwardKinematics(pmodel, pdata, q0 + d)
    poses.append(pdata.oMf[fid].copy())

# ---------------------------------------------------------------------------
# Stage A: TOPP warm start (fixed path)
# ---------------------------------------------------------------------------
t0 = time.perf_counter()
ppath = build_pose_path(poses, lam=0.1)
s_grid, qs = diff_ik_along_path(pmodel, fid, ppath, q0, n_samples=200)
topp_traj = parameterize(s_grid, qs, pmodel, fid, V_J, A_J, v_task=V_T, a_task=A_T)
print(f"[A] TOPP (fixed path, no jerk):      {topp_traj.duration:.3f} s")
topp_smoothed = jerk_smooth(topp_traj, J_J, dt=0.05)
t_A = time.perf_counter() - t0
print(f"[A] TOPP + jerk stretch (baseline):  {topp_smoothed.duration:.3f} s")

# ---------------------------------------------------------------------------
# Stage B: Drake min-time NLP (path deforms, hard jerk)
# ---------------------------------------------------------------------------
t0 = time.perf_counter()
N_CTRL = 16
ORDER = 6
trajopt = KinematicTrajectoryOptimization(nq, N_CTRL, spline_order=ORDER)
prog = trajopt.get_mutable_prog()

trajopt.AddDurationCost(1.0)
trajopt.AddDurationConstraint(0.1, 30.0)
trajopt.AddPositionBounds(
    plant.GetPositionLowerLimits(), plant.GetPositionUpperLimits()
)
trajopt.AddVelocityBounds(-V_J, V_J)
trajopt.AddAccelerationBounds(-A_J, A_J)
trajopt.AddJerkBounds(-J_J, J_J)

# rest-to-rest
trajopt.AddPathVelocityConstraint(np.zeros(nq), np.zeros(nq), 0.0)
trajopt.AddPathVelocityConstraint(np.zeros(nq), np.zeros(nq), 1.0)

# pose waypoints pinned at combined-arc-length parameters
for s_i, T_i in zip(ppath.s_knots, poses):
    p = T_i.translation
    trajopt.AddPathPositionConstraint(
        PositionConstraint(
            plant, world, p - POS_TOL, p + POS_TOL, ee, np.zeros(3), plant_ctx
        ),
        s_i,
    )
    trajopt.AddPathPositionConstraint(
        OrientationConstraint(
            plant,
            world,
            RotationMatrix(T_i.rotation),
            ee,
            RotationMatrix(),
            ANG_TOL,
            plant_ctx,
        ),
        s_i,
    )

# warm start: control points along the IK path, duration from TOPP
s_ctrl = np.linspace(0.0, 1.0, N_CTRL)
q_init = np.array([qs[np.argmin(np.abs(s_grid - s))] for s in s_ctrl]).T
prog.SetInitialGuess(trajopt.control_points(), q_init)
prog.SetInitialGuess(trajopt.duration(), topp_traj.duration)

solver = SnoptSolver()
prog.SetSolverOption(solver.solver_id(), "Major iterations limit", 2000)
prog.SetSolverOption(solver.solver_id(), "Minor iterations limit", 50000)
prog.SetSolverOption(solver.solver_id(), "Iterations limit", 200000)
# min-time objective does not need optimality certified to the 1e-6 default
prog.SetSolverOption(solver.solver_id(), "Major optimality tolerance", 1e-4)
result = solver.Solve(prog) if solver.available() else Solve(prog)
if not result.is_success():
    infeasible = result.GetInfeasibleConstraintNames(prog)
    if not infeasible:
        # iterate satisfies all constraints; the solver merely ran out of
        # budget before certifying optimality, so use it (possibly suboptimal)
        print(f"[B] warning: {result.get_solution_result()}, but the "
              "iterate is feasible; continuing with it")
    else:
        print("solver:", result.get_solver_id().name())
        print("status:", result.get_solution_result())
        details = result.get_solver_details()          # SnoptSolverDetails
        print("SNOPT info code:", details.info)
        print("\n".join(infeasible[:20]))
        raise RuntimeError(
            f"min-time NLP failed: {result.get_solution_result()} with "
            f"{len(infeasible)} infeasible constraints"
        )
qtraj = trajopt.ReconstructTrajectory(result)
t_B = time.perf_counter() - t0
T_nlp = qtraj.end_time()
print(f"[B] Drake min-time NLP (hard jerk):  {T_nlp:.3f} s")

# ---------------------------------------------------------------------------
# Stage C: task-space limit check -> minimal uniform stretch
# ---------------------------------------------------------------------------
t0 = time.perf_counter()
dt = 0.002
ts = np.arange(0.0, T_nlp, dt)
q_s = np.array([qtraj.value(t).ravel() for t in ts])
qd_s = np.array([qtraj.EvalDerivative(t, 1).ravel() for t in ts])

tw = np.empty((len(ts), 6))
for i in range(len(ts)):
    pin.framesForwardKinematics(pmodel, pdata, q_s[i])
    pin.computeJointJacobians(pmodel, pdata, q_s[i])
    Jw = pin.getFrameJacobian(pmodel, pdata, fid, pin.LOCAL_WORLD_ALIGNED)
    tw[i] = Jw @ qd_s[i]
acc = np.gradient(tw, dt, axis=0)

r_v = np.nanmax(np.abs(tw) / V_T)
r_a = np.nanmax(np.abs(acc) / A_T)
k = max(1.0, r_v, np.sqrt(r_a))
t_C = time.perf_counter() - t0
print(f"[C] task vel util {r_v:.1%}, task acc util {r_a:.1%} -> stretch x{k:.3f}")

T_final = T_nlp * k


class DrakeTrajectory:
    """Adapter exposing sample(t)->(q,qd,qdd,qddd) with the stretch applied."""

    def __init__(self, qtraj, k):
        self.qtraj, self.k = qtraj, k
        self.duration = qtraj.end_time() * k

    def sample(self, t):
        t = np.atleast_1d(t) / self.k
        q = np.array([self.qtraj.value(ti).ravel() for ti in t])
        d = [
            np.array([self.qtraj.EvalDerivative(ti, n).ravel() for ti in t]) / self.k**n
            for n in (1, 2, 3)
        ]
        return q, d[0], d[1], d[2]


final = DrakeTrajectory(qtraj, k)

# ---------------------------------------------------------------------------
# Stage C': re-time the DRAKE PATH with toppra (task limits exact, not
# uniform-stretched), then jerk-smooth. Uniform stretch slows joints that
# have headroom; TOPP re-timing rides whichever limit binds locally.
# ---------------------------------------------------------------------------
t0 = time.perf_counter()
s_dense = np.linspace(0.0, 1.0, 300)
q_path = np.array([qtraj.value(s * T_nlp).ravel() for s in s_dense])
retimed = parameterize(s_dense, q_path, pmodel, fid, V_J, A_J, v_task=V_T, a_task=A_T)
retimed_smoothed = jerk_smooth(retimed, J_J, dt=0.05)
t_Cp = time.perf_counter() - t0
print(f"[C'] Drake path + TOPP re-time + jerk: {retimed_smoothed.duration:.3f} s")

if retimed_smoothed.duration < final.duration:
    final = retimed_smoothed
    print("[C'] selected (beats uniform stretch)")

print(
    f"FINAL duration:                      {final.duration:.3f} s "
    f"(baseline {topp_smoothed.duration:.3f} s, "
    f"{100 * (1 - final.duration / topp_smoothed.duration):.1f}% faster)"
)

print("compute times:")
print(f"    [A]  baseline TOPP + jerk stretch:   {t_A * 1e3:8.1f} ms")
print(f"    [B]  Drake min-time NLP:             {t_B * 1e3:8.1f} ms")
print(f"    [C]  task check + uniform stretch:   {t_C * 1e3:8.1f} ms")
print(f"    [C'] Drake path + TOPP re-time:      {t_Cp * 1e3:8.1f} ms")
print(f"    Drake route total (A+B+C+C'):        {(t_A + t_B + t_C + t_Cp) * 1e3:8.1f} ms")

util = validate(final, pmodel, fid, V_J, A_J, J_J, v_task=V_T, a_task=A_T)
for name, v in util.items():
    print(f"    {name:<11} {v:6.1%}  {'OK' if v <= 1.005 else 'VIOLATION'}")

# waypoint pass-through check
print("    waypoint errors:")
for s_i, T_i in zip(ppath.s_knots, poses):
    q_i = final.sample(s_i * final.duration)[0][0]  # s uniform in t for r(t/T)
    pin.framesForwardKinematics(pmodel, pdata, q_i)
    e = pin.log(pdata.oMf[fid].actInv(T_i)).vector
    print(
        f"      s={s_i:.3f}: pos {np.linalg.norm(e[:3]) * 1e3:.3f} mm, "
        f"rot {np.linalg.norm(e[3:]) * 1e3:.3f} mrad"
    )

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
import os

import matplotlib

# fall back to the non-interactive Agg backend when there is no display
if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# matplotlib may also settle on Agg itself (e.g. no GUI toolkit installed)
_headless = matplotlib.get_backend().lower() == "agg"

dt_plot = 0.002
ts_f = np.arange(0.0, final.duration, dt_plot)
q_f, qd_f, qdd_f, qddd_f = final.sample(ts_f)

# baseline (stage A) on its own time axis, for comparison
ts_bl = np.arange(0.0, topp_smoothed.duration, dt_plot)
q_bl, qd_bl, qdd_bl, _ = topp_smoothed.sample(ts_bl)

# task-space twist + linear accel along the final trajectory
tw_f = np.empty((len(ts_f), 6))
ee_f = np.empty((len(ts_f), 3))
for i in range(len(ts_f)):
    pin.framesForwardKinematics(pmodel, pdata, q_f[i])
    pin.computeJointJacobians(pmodel, pdata, q_f[i])
    Jw = pin.getFrameJacobian(pmodel, pdata, fid, pin.LOCAL_WORLD_ALIGNED)
    tw_f[i] = Jw @ qd_f[i]
    ee_f[i] = pdata.oMf[fid].translation
tw_acc_f = np.gradient(tw_f, dt_plot, axis=0)

fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex="col")
fig.suptitle(
    f"Fastest trajectory, {final.duration:.3f} s "
    f"(faint black = baseline TOPP + jerk, {topp_smoothed.duration:.3f} s; "
    "dashed red = limits)"
)


def _limits(ax, lim):
    if np.isfinite(lim):
        ax.axhline(lim, color="r", ls="--", lw=0.8)
        ax.axhline(-lim, color="r", ls="--", lw=0.8)


# joint velocity / acceleration / jerk
for ax, y, y_bl, lim, name in (
    (axes[0, 0], qd_f, qd_bl, V_J[0], "joint vel [rad/s]"),
    (axes[1, 0], qdd_f, qdd_bl, A_J[0], "joint acc [rad/s^2]"),
    (axes[2, 0], qddd_f, None, J_J[0], "joint jerk [rad/s^3]"),
):
    ax.plot(ts_f, y, lw=1.0)
    if y_bl is not None:
        ax.plot(ts_bl, y_bl, lw=0.6, alpha=0.35, color="k")
    _limits(ax, lim)
    ax.set_ylabel(name)
    ax.grid(alpha=0.3)
axes[2, 0].set_xlabel("t [s]")

# task velocity / acceleration: limits are per-axis, so plot the worst axis
axes[0, 1].plot(ts_f, np.max(np.abs(tw_f[:, :3]), axis=1))
axes[0, 1].axhline(V_T[0], color="r", ls="--", lw=0.8)
axes[0, 1].set_ylabel("task lin vel, worst axis [m/s]")
axes[1, 1].plot(ts_f, np.max(np.abs(tw_f[:, 3:]), axis=1), color="tab:orange")
axes[1, 1].axhline(V_T[3], color="r", ls="--", lw=0.8)
axes[1, 1].set_ylabel("task ang vel, worst axis [rad/s]")
axes[2, 1].plot(ts_f, np.max(np.abs(tw_acc_f[:, :3]), axis=1), color="tab:green")
axes[2, 1].axhline(A_T[0], color="r", ls="--", lw=0.8)
axes[2, 1].set_ylabel("task lin accel, worst axis [m/s^2]")
axes[2, 1].set_xlabel("t [s]")
for ax in axes[:, 1]:
    ax.grid(alpha=0.3)

fig.tight_layout()

# 3D path: waypoints vs executed EE path
fig2 = plt.figure(figsize=(7, 6))
ax3 = fig2.add_subplot(projection="3d")
ax3.plot(*ee_f.T, lw=1.5, label="executed EE path")
wp = np.array([T.translation for T in poses])
ax3.scatter(*wp.T, color="r", s=40, label="pose waypoints")
ax3.set_title("End-effector path")
ax3.legend()
fig2.tight_layout()

# method comparison: positions against time, same waypoints
ee_bl = np.empty((len(ts_bl), 3))
for i in range(len(ts_bl)):
    pin.framesForwardKinematics(pmodel, pdata, q_bl[i])
    ee_bl[i] = pdata.oMf[fid].translation

fig3 = plt.figure(figsize=(13, 11))
gs = fig3.add_gridspec(4, 2)
fig3.suptitle(
    f"Baseline TOPP + jerk ({topp_smoothed.duration:.3f} s) vs "
    f"Drake route ({final.duration:.3f} s), same waypoints"
)

for j in range(nq):
    ax = fig3.add_subplot(gs[j // 2, j % 2])
    ax.plot(ts_f, q_f[:, j], lw=1.2, label="Drake route")
    ax.plot(ts_bl, q_bl[:, j], lw=1.2, ls="--", color="k", alpha=0.6,
            label="baseline")
    ax.set_ylabel(f"q{j + 1} [rad]")
    ax.grid(alpha=0.3)
    if j == 0:
        ax.legend(fontsize=8)
    if j >= nq - 2:
        ax.set_xlabel("t [s]")

ax_ee = fig3.add_subplot(gs[3, :])
_axis_colours = ("tab:blue", "tab:orange", "tab:green")
for a, (lbl, c) in enumerate(zip("xyz", _axis_colours)):
    ax_ee.plot(ts_f, ee_f[:, a], color=c, lw=1.2, label=f"EE {lbl} (Drake)")
    ax_ee.plot(ts_bl, ee_bl[:, a], color=c, lw=1.2, ls="--", alpha=0.6,
               label=f"EE {lbl} (baseline)")
# mark each waypoint at its pass-through time (nearest EE point)
for T_i in poses:
    w = T_i.translation
    t_w_f = ts_f[np.argmin(np.linalg.norm(ee_f - w, axis=1))]
    t_w_bl = ts_bl[np.argmin(np.linalg.norm(ee_bl - w, axis=1))]
    ax_ee.scatter(np.full(3, t_w_f), w, c=_axis_colours, marker="o", s=25,
                  zorder=3)
    ax_ee.scatter(np.full(3, t_w_bl), w, c=_axis_colours, marker="x", s=25,
                  zorder=3)
ax_ee.set_title("End-effector position (o = Drake waypoint pass, x = baseline)")
ax_ee.set_xlabel("t [s]")
ax_ee.set_ylabel("EE position [m]")
ax_ee.grid(alpha=0.3)
ax_ee.legend(fontsize=8, ncol=3)
fig3.tight_layout()

if _headless:
    fig.savefig("fastest_traj_profiles.png", dpi=130)
    fig2.savefig("fastest_ee_path.png", dpi=130)
    fig3.savefig("fastest_method_comparison.png", dpi=130)
    print("No display found; saved fastest_traj_profiles.png, "
          "fastest_ee_path.png and fastest_method_comparison.png")
else:
    plt.show()
