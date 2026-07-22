"""Task-space trajectory generation via diff-IK + TOPP-RA + jerk post-smoothing.

Pipeline:
    SE(3) waypoints
      -> geometric pose path p(s), R(s)   (combined pos/rot arc-length)
      -> differential IK along s          (pinocchio CLIK, seeded, branch-checked)
      -> TOPP-RA                          (joint v/a + Cartesian speed/accel)
      -> jerk post-smoothing              (cubic refit + cube-root time stretch)

Deps: numpy, scipy, pinocchio (pip: pin), toppra
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin
import toppra as ta
import toppra.constraint as tc
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

# --------------------------------------------------------------------------- #
# 1. Geometric pose path
# --------------------------------------------------------------------------- #


@dataclass
class PosePath:
    """C2 pose path p(s), R(s) over s in [0, 1], with pose waypoints pinned
    at combined-arc-length parameters ``s_knots``."""

    pos_spline: CubicSpline
    rot_spline: RotationSpline
    s_knots: np.ndarray

    def pose(self, s: float) -> pin.SE3:
        return pin.SE3(self.rot_spline(s).as_matrix(), self.pos_spline(s))


def build_pose_path(poses: list[pin.SE3], lam: float = 0.1) -> PosePath:
    """Fit position CubicSpline + RotationSpline keyed to a shared parameter.

    ``lam`` [m/rad]: characteristic length weighting rotation in the arc-length
    metric  ds^2 = ||dp||^2 + lam^2 ||dtheta||^2.  Prevents rotation-dominant
    segments collapsing to zero parameter length (angular-velocity limit would
    then bind and stall TOPP).  Tool radius is a good value.

    NOTE: interpolating spline, no corner blending -- swap this stage for a
    justblend-style blended path if corner-cut semantics are needed.
    """
    ps = np.array([T.translation for T in poses])
    Rs = Rotation.from_matrix(np.array([T.rotation for T in poses]))

    dp = np.linalg.norm(np.diff(ps, axis=0), axis=1)
    dth = np.array(
        [(Rs[i].inv() * Rs[i + 1]).magnitude() for i in range(len(poses) - 1)]
    )
    ds = np.sqrt(dp**2 + (lam * dth) ** 2)
    if np.any(ds < 1e-12):
        raise ValueError("Duplicate consecutive poses (zero combined arc-length).")
    s = np.concatenate([[0.0], np.cumsum(ds)])
    s /= s[-1]

    return PosePath(
        pos_spline=CubicSpline(s, ps, bc_type="clamped"),
        rot_spline=RotationSpline(s, Rs),
        s_knots=s,
    )


# --------------------------------------------------------------------------- #
# 2. Differential IK along the path
# --------------------------------------------------------------------------- #


def diff_ik_along_path(
    model: pin.Model,
    frame_id: int,
    path: PosePath,
    q0: np.ndarray,
    n_samples: int = 200,
    damp: float = 1e-6,
    gain: float = 0.85,
    tol: float = 1e-6,
    max_iters: int = 200,
    branch_jump_thresh: float = 0.5,
    sigma_min_warn: float = 5e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense CLIK sweep: q(s_i) for s_i uniform in [0, 1], seeded from previous.

    Returns (s_grid, q_samples).  Raises on IK failure or joint-space jump
    (configuration-branch flip) > ``branch_jump_thresh`` [rad] per step.
    Non-convergence near sigma_min < ``sigma_min_warn`` almost always means the
    task path crosses a kinematic singularity: fix the path, not the solver.
    """
    data = model.createData()
    s_grid = np.linspace(0.0, 1.0, n_samples)
    qs = np.empty((n_samples, model.nq))
    q = q0.copy()

    for i, s in enumerate(s_grid):
        T_target = path.pose(s)
        for _ in range(max_iters):
            pin.framesForwardKinematics(model, data, q)
            err = pin.log(data.oMf[frame_id].actInv(T_target)).vector  # LOCAL
            J = pin.computeFrameJacobian(model, data, q, frame_id, pin.LOCAL)
            if np.linalg.norm(err) < tol:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), err)
            q = pin.integrate(model, q, gain * dq)
        else:
            sig = np.linalg.svd(J, compute_uv=False)[-1]
            hint = (
                " Path crosses a singularity (sigma_min="
                f"{sig:.2e}) -- reshape the task path."
                if sig < sigma_min_warn
                else " Increase max_iters/n_samples or check reachability."
            )
            raise RuntimeError(f"IK did not converge at s={s:.4f}.{hint}")
        if i > 0 and np.max(np.abs(qs[i - 1] - q)) > branch_jump_thresh:
            raise RuntimeError(
                f"Joint-space jump at s={s:.4f} -- config-branch flip or "
                "singularity crossing. Densify samples or re-seed."
            )
        qs[i] = q
    return s_grid, qs


# --------------------------------------------------------------------------- #
# 3. Custom Cartesian constraints for TOPP-RA
# --------------------------------------------------------------------------- #
#
# TOPP-RA LinearConstraint canonical form at each gridpoint i
# (u = sdd, x = sd^2):
#       F @ (a[i] u + b[i] x + c[i]) <= g
#
# Cartesian speed:  ||J qp|| sd <= v_max
#   componentwise linear/angular, squared:  (J qp)_k^2 x <= v_max_k^2
#   -> a = 0, b_k = (J qp)_k^2, c_k = -v_max_k^2, F = I, g = 0.
#   Exact (not conservative): box on each twist component.
#
# Cartesian acceleration:  xi_dot = (J qp) u + (J qpp + Jp qp) x   (twist deriv)
#   -> a = J qp, b = J qpp + Jp qp, c = 0, F = [I; -I], g = [a_max; a_max].
#   Jp = dJ/ds by central finite difference.


def _frame_jacobian(model, data, q, frame_id):
    return pin.computeFrameJacobian(model, data, q, frame_id, pin.LOCAL_WORLD_ALIGNED)


class CartesianSpeedConstraint(tc.LinearConstraint):
    """Per-component task-space velocity bound |(J(q) q'(s))_k| sd <= v_max_k.

    v_max: shape (6,) -- [vx, vy, vz, wx, wy, wz] bounds in world-aligned frame.
    Use np.inf to disable a component.
    """

    def __init__(self, model: pin.Model, frame_id: int, v_max: np.ndarray):
        super().__init__()
        self.model, self.data = model, model.createData()
        self.frame_id = frame_id
        self.v_max = np.asarray(v_max, dtype=float)
        assert self.v_max.shape == (6,)
        self.dof = model.nv
        self.identical = True
        self.set_discretization_type(tc.DiscretizationType.Collocation)

    def compute_constraint_params(self, path, gridpoints, *args, **kwargs):
        p = path.eval(gridpoints)
        ps = path.evald(gridpoints)
        N1 = gridpoints.shape[0]
        m = 6
        a = np.zeros((N1, m))
        b = np.empty((N1, m))
        c = np.tile(-(self.v_max**2), (N1, 1))
        for i in range(N1):
            J = _frame_jacobian(self.model, self.data, p[i], self.frame_id)
            b[i] = (J @ ps[i]) ** 2
        # Disabled components (inf -> c = -inf) break the LP: drop those rows.
        keep = np.isfinite(self.v_max)
        c[:, ~keep] = 0.0
        F = np.eye(m)[keep]
        g = np.zeros(int(keep.sum()))
        return a, b, c, F, g, None, None


class CartesianAccelConstraint(tc.LinearConstraint):
    """Task-space acceleration bound |d/dt (J q_dot)|_k <= a_max_k (twist rate,
    world-aligned).  a_max: shape (6,), np.inf disables a component."""

    def __init__(
        self,
        model: pin.Model,
        frame_id: int,
        a_max: np.ndarray,
        fd_step: float = 1e-4,
    ):
        super().__init__()
        self.model, self.data = model, model.createData()
        self.frame_id = frame_id
        self.a_max = np.asarray(a_max, dtype=float)
        assert self.a_max.shape == (6,)
        self.fd_step = fd_step
        self.dof = model.nv
        self.identical = True
        self.set_discretization_type(tc.DiscretizationType.Collocation)

    def compute_constraint_params(self, path, gridpoints, *args, **kwargs):
        h = self.fd_step
        lo, hi = path.path_interval
        p = path.eval(gridpoints)
        ps = path.evald(gridpoints)
        pss = path.evaldd(gridpoints)
        p_m = path.eval(np.clip(gridpoints - h, lo, hi))
        p_p = path.eval(np.clip(gridpoints + h, lo, hi))

        N1 = gridpoints.shape[0]
        m = 6
        a = np.empty((N1, m))
        b = np.empty((N1, m))
        c = np.zeros((N1, m))
        for i in range(N1):
            J = _frame_jacobian(self.model, self.data, p[i], self.frame_id)
            Jm = _frame_jacobian(self.model, self.data, p_m[i], self.frame_id)
            Jp_ = _frame_jacobian(self.model, self.data, p_p[i], self.frame_id)
            dJ_ds = (Jp_ - Jm) / (2.0 * h)
            a[i] = J @ ps[i]
            b[i] = J @ pss[i] + dJ_ds @ ps[i]

        keep = np.isfinite(self.a_max)
        E = np.eye(m)[keep]
        F = np.vstack([E, -E])
        g = np.concatenate([self.a_max[keep], self.a_max[keep]])
        return a, b, c, F, g, None, None


# --------------------------------------------------------------------------- #
# 4. TOPP-RA parameterization
# --------------------------------------------------------------------------- #


def parameterize(
    s_grid: np.ndarray,
    q_samples: np.ndarray,
    model: pin.Model,
    frame_id: int,
    v_joint: np.ndarray,  # (nv,)  symmetric joint velocity limits
    a_joint: np.ndarray,  # (nv,)  symmetric joint acceleration limits
    v_task: np.ndarray | None = None,  # (6,) twist bounds, np.inf to skip
    a_task: np.ndarray | None = None,  # (6,) twist-rate bounds
    gridpoints: int = 400,
):
    """Returns toppra parameterized trajectory q(t) (JointTrajectory)."""
    path = ta.SplineInterpolator(s_grid, q_samples)
    cons = [
        tc.JointVelocityConstraint(np.vstack([-v_joint, v_joint]).T),
        tc.JointAccelerationConstraint(np.vstack([-a_joint, a_joint]).T),
    ]
    if v_task is not None:
        cons.append(CartesianSpeedConstraint(model, frame_id, v_task))
    if a_task is not None:
        cons.append(CartesianAccelConstraint(model, frame_id, a_task))

    gp = np.linspace(0, path.duration, gridpoints)
    instance = ta.algorithm.TOPPRA(cons, path, gridpoints=gp, solver_wrapper="seidel")
    traj = instance.compute_trajectory()
    if traj is None:
        raise RuntimeError("TOPP-RA infeasible -- check limits / path singularities.")
    return traj


# --------------------------------------------------------------------------- #
# 5. Jerk post-smoothing (cube-root time stretch)
# --------------------------------------------------------------------------- #


@dataclass
class SmoothedTrajectory:
    spline: CubicSpline  # q(t), C2; jerk piecewise-constant, bounded
    duration: float
    stretch: float  # applied duration multiplier (>= 1)

    def sample(self, t):
        return (
            self.spline(t),
            self.spline(t, 1),
            self.spline(t, 2),
            self.spline(t, 3),
        )


def jerk_smooth(
    traj,  # toppra output trajectory
    j_max: np.ndarray,  # (nv,) symmetric joint jerk limits
    dt: float = 0.05,
    max_passes: int = 3,
) -> SmoothedTrajectory:
    """Refit q(t) with a clamped cubic spline (C2 => finite jerk), then
    uniformly time-stretch until max jerk <= j_max.

    Under q_T(t) = q(t/T-scaling): vel ~ 1/k, acc ~ 1/k^2, jerk ~ 1/k^3 for a
    stretch factor k -- so stretching never violates the vel/acc limits TOPP
    already satisfied, and k = (jerk_ratio)^(1/3) fixes jerk in one shot
    (iterated for refit error).

    ``dt`` is the refit KNOT spacing, a smoothing knob: TOPP output is
    bang-bang in acceleration, so fine knots reproduce the accel steps as jerk
    spikes and force large stretches (dt=0.008 -> ~x2.3 observed); coarse knots
    smear them (dt=0.05 -> ~x1.5) at the cost of larger deviation from the
    TOPP-optimal profile (and slightly from the geometric path -- re-check
    task-space tracking tolerance if tight).

    NOT a hard certificate: bounds the jerk of THIS spline model; validate()
    after, and note the controller-side interpolation is a separate contract.
    """
    ts = np.arange(0.0, traj.duration + dt, dt)
    ts[-1] = traj.duration
    qs = traj(ts)

    stretch_total = 1.0
    for _ in range(max_passes):
        spline = CubicSpline(ts, qs, bc_type="clamped")
        jerk = np.abs(spline(0.5 * (ts[:-1] + ts[1:]), 3))  # piecewise const
        ratio = float(np.max(jerk / j_max))
        if ratio <= 1.0:
            return SmoothedTrajectory(spline, ts[-1], stretch_total)
        k = ratio ** (1.0 / 3.0) * 1.02  # 2% margin for refit error
        ts = ts * k
        stretch_total *= k
    raise RuntimeError("Jerk smoothing did not converge -- lower dt or j_max sane?")


# --------------------------------------------------------------------------- #
# 6. Validation
# --------------------------------------------------------------------------- #


def validate(
    smoothed: SmoothedTrajectory,
    model: pin.Model,
    frame_id: int,
    v_joint,
    a_joint,
    j_joint,
    v_task=None,
    a_task=None,
    dt: float = 0.002,
) -> dict:
    """Dense sweep. Returns max utilization per limit (value/limit, <=1 ok)."""
    data = model.createData()
    ts = np.arange(0.0, smoothed.duration, dt)
    q, qd, qdd, qddd = smoothed.sample(ts)
    out = {
        "joint_vel": float(np.max(np.abs(qd) / v_joint)),
        "joint_acc": float(np.max(np.abs(qdd) / a_joint)),
        "joint_jerk": float(np.max(np.abs(qddd) / j_joint)),
    }
    if v_task is not None or a_task is not None:
        tw = np.empty((len(ts), 6))
        for i in range(len(ts)):
            pin.computeJointJacobians(model, data, q[i])
            pin.framesForwardKinematics(model, data, q[i])
            J = pin.getFrameJacobian(model, data, frame_id, pin.LOCAL_WORLD_ALIGNED)
            tw[i] = J @ qd[i]
        if v_task is not None:
            out["task_vel"] = float(np.nanmax(np.abs(tw) / v_task))
        if a_task is not None:
            acc = np.gradient(tw, dt, axis=0)
            out["task_acc"] = float(np.nanmax(np.abs(acc) / a_task))
    return out
