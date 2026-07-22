"""End-to-end example: 6R sample manipulator, 4 pose waypoints.

Waypoints derived from joint-space perturbations of the seed config ->
guaranteed reachable on the same IK branch (well away from singularities).
"""

import time

import numpy as np
import pinocchio as pin

from topp_taskspace import (
    build_pose_path,
    diff_ik_along_path,
    jerk_smooth,
    parameterize,
    validate,
)

model = pin.buildSampleModelManipulator()
data = model.createData()
fid = model.getFrameId("effector_body")

q0 = pin.neutral(model) + 0.3
deltas = [
    np.zeros(6),
    np.array([0.15, -0.10, 0.10, 0.20, -0.15, 0.10]),
    np.array([0.30, -0.15, 0.25, 0.35, -0.25, 0.20]),
    np.array([0.20, -0.05, 0.15, 0.15, -0.10, 0.05]),
]
poses = []
for d in deltas:
    pin.framesForwardKinematics(model, data, q0 + d)
    poses.append(data.oMf[fid].copy())

# --- limits ------------------------------------------------------------------
v_j = np.full(model.nv, 2.0)  # rad/s
a_j = np.full(model.nv, 8.0)  # rad/s^2
j_j = np.full(model.nv, 80.0)  # rad/s^3
v_t = np.array([0.25, 0.25, 0.25, 1.5, 1.5, 1.5])  # m/s, rad/s
a_t = np.array([2.0, 2.0, 2.0, np.inf, np.inf, np.inf])  # m/s^2 (linear only)

# --- pipeline ----------------------------------------------------------------
t_start = time.perf_counter()
path = build_pose_path(poses, lam=0.1)
s, qs = diff_ik_along_path(model, fid, path, q0, n_samples=200)
traj = parameterize(s, qs, model, fid, v_j, a_j, v_task=v_t, a_task=a_t)
print(f"TOPP duration:      {traj.duration:.3f} s")

sm = jerk_smooth(traj, j_j, dt=0.05)
t_elapsed = time.perf_counter() - t_start
print(f"After jerk smooth:  {sm.duration:.3f} s (stretch x{sm.stretch:.3f})")
print(f"Computation time:   {t_elapsed * 1e3:.1f} ms")

util = validate(sm, model, fid, v_j, a_j, j_j, v_task=v_t, a_task=a_t)
for k, v in util.items():
    print(f"  {k:<11} {v:6.1%} of limit  {'OK' if v <= 1.0 else 'VIOLATION'}")

# --- plots ---------------------------------------------------------------
import os

import matplotlib

# fall back to the non-interactive Agg backend when there is no display
if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

# matplotlib may also settle on Agg itself (e.g. no GUI toolkit installed)
_headless = matplotlib.get_backend().lower() == "agg"

dt_plot = 0.002
ts = np.arange(0.0, sm.duration, dt_plot)
q, qd, qdd, qddd = sm.sample(ts)

# raw TOPP trajectory (pre-smoothing) for comparison, on its own time axis
ts_raw = np.arange(0.0, traj.duration, dt_plot)
qd_raw = traj(ts_raw, 1)
qdd_raw = traj(ts_raw, 2)

# task-space twist + linear accel along smoothed trajectory
tw = np.empty((len(ts), 6))
ee = np.empty((len(ts), 3))
for i in range(len(ts)):
    pin.framesForwardKinematics(model, data, q[i])
    pin.computeJointJacobians(model, data, q[i])
    J = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)
    tw[i] = J @ qd[i]
    ee[i] = data.oMf[fid].translation
tw_acc = np.gradient(tw, dt_plot, axis=0)

fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex="col")
fig.suptitle("TOPP + jerk-smoothed trajectory (dashed red = limits)")


def _limits(ax, lim):
    if np.isfinite(lim):
        ax.axhline(lim, color="r", ls="--", lw=0.8)
        ax.axhline(-lim, color="r", ls="--", lw=0.8)


# joint velocity / acceleration / jerk
for ax, y, y_raw, lim, name in (
    (axes[0, 0], qd, qd_raw, v_j[0], "joint vel [rad/s]"),
    (axes[1, 0], qdd, qdd_raw, a_j[0], "joint acc [rad/s^2]"),
    (axes[2, 0], qddd, None, j_j[0], "joint jerk [rad/s^3]"),
):
    ax.plot(ts, y, lw=1.0)
    if y_raw is not None:
        ax.plot(ts_raw, y_raw, lw=0.6, alpha=0.35, color="k")
    _limits(ax, lim)
    ax.set_ylabel(name)
    ax.grid(alpha=0.3)
axes[2, 0].set_xlabel("t [s]  (faint black = raw TOPP)")

# task linear speed / linear accel magnitude
axes[0, 1].plot(ts, np.linalg.norm(tw[:, :3], axis=1), label="|v|")
axes[0, 1].axhline(v_t[0], color="r", ls="--", lw=0.8)
axes[0, 1].set_ylabel("task lin speed [m/s]")
axes[1, 1].plot(ts, np.linalg.norm(tw[:, 3:], axis=1), color="tab:orange")
axes[1, 1].axhline(v_t[3], color="r", ls="--", lw=0.8)
axes[1, 1].set_ylabel("task ang speed [rad/s]")
axes[2, 1].plot(ts, np.linalg.norm(tw_acc[:, :3], axis=1), color="tab:green")
axes[2, 1].axhline(a_t[0], color="r", ls="--", lw=0.8)
axes[2, 1].set_ylabel("task lin accel [m/s^2]")
axes[2, 1].set_xlabel("t [s]")
for ax in axes[:, 1]:
    ax.grid(alpha=0.3)

fig.tight_layout()

# 3D path: waypoints vs executed EE path
fig2 = plt.figure(figsize=(7, 6))
ax3 = fig2.add_subplot(projection="3d")
ax3.plot(*ee.T, lw=1.5, label="executed EE path")
wp = np.array([T.translation for T in poses])
ax3.scatter(*wp.T, color="r", s=40, label="pose waypoints")
ax3.set_title("End-effector path")
ax3.legend()
fig2.tight_layout()

if _headless:
    fig.savefig("trajectory_profiles.png", dpi=130)
    fig2.savefig("ee_path.png", dpi=130)
    print("No display found; saved trajectory_profiles.png and ee_path.png")
else:
    plt.show()
