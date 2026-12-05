"""Shared dynamics models for RBE 595 (second half).

Every lecture, homework, and the project imports its models from here.
Never define a bicycle anywhere else.

Conventions (course notation contract):
    x : state, u : control, f(x, u) : continuous-time dynamics, xdot = f(x, u).

Models
    double_integrator       x = (p, v),            u = (a,)
    kinematic_bicycle       x = (px, py, theta, v), u = (delta, a)
                            reference point: REAR AXLE.
    kinematic_bicycle_servo x = (px, py, theta, v, delta), u = (delta_cmd, a)
                            the same, with a first-order steering servo
    bicycle_path_frame      x = (e_y, e_psi, v),   u = (delta, a)
                            the kinematic bicycle in the frame of a reference
                            path of curvature kappa(s); also returns s'
    dynamic_bicycle         x = (px, py, psi, v_x, v_y, omega), u = (delta, a)
                            reference point: CENTRE OF GRAVITY. Tires that
                            slip, and saturate at mu * F_z
    rear_axle_state         a dynamic_bicycle state, seen by the kinematic model

Linearizations
    bicycle_lateral_linearization   path-frame lateral error model of the
                            kinematic bicycle about a constant-curvature
                            reference, x = (e_y, e_psi), u = (delta,)
    zoh_discretize          exact zero-order-hold discretization of (A, B)

Integrators
    euler_step, rk4_step    one step of size dt with u held constant
    rollout                 zero-order-hold rollout: u is held for a control
                            period, the integrator sub-steps inside it
    path_frame_step         one control period of bicycle_path_frame, with
                            kappa(s) looked up at every sub-step
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BicycleParams:
    """AWS DeepRacer, 1/18 scale.

    VERIFY: placeholder values, to be replaced by the W10 system ID.
    The last five are used only by dynamic_bicycle.
    """
    L: float = 0.165          # wheelbase [m]
    width: float = 0.20       # body width [m]
    delta_max: float = np.deg2rad(30.0)  # steering limit [rad]
    a_max: float = 3.0        # longitudinal acceleration limit [m/s^2]
    v_max: float = 4.0        # top speed [m/s]
    tau_delta: float = 0.04   # steering servo time constant [s]
    m: float = 1.5            # mass [kg]
    Iz: float = 0.006         # yaw moment of inertia about the CG [kg m^2]
    lf: float = 0.0825        # CG to front axle [m]; CG to rear axle is L - lf
    C_alpha: float = 4.7      # cornering stiffness per unit normal load [1/rad]
    mu: float = 0.8           # tire-floor friction coefficient


DEEPRACER = BicycleParams()


# ---------------------------------------------------------------------------
# Models: f(x, u) -> xdot
# ---------------------------------------------------------------------------

def double_integrator(x, u):
    """xdot for p'' = a.  x = (p, v), u = (a,)."""
    x = np.asarray(x, dtype=float)
    u = np.atleast_1d(np.asarray(u, dtype=float))
    return np.array([x[1], u[0]])


def kinematic_bicycle(x, u, params=DEEPRACER):
    """xdot for the kinematic bicycle, rear-axle reference.

    x = (px, py, theta, v), u = (delta, a).

        px'    = v cos(theta)
        py'    = v sin(theta)
        theta' = v tan(delta) / L
        v'     = a

    Valid while the tires do not slip: lateral acceleration
    v^2 tan(delta) / L must stay well below mu * g.
    Inputs are NOT saturated here; saturation is the controller's job.
    Broadcasts over leading axes: x[..., 4], u[..., 2] (a batch of rollouts).
    """
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    theta, v = x[..., 2], x[..., 3]
    delta, a = u[..., 0], u[..., 1]
    return np.stack(np.broadcast_arrays(
        v * np.cos(theta),
        v * np.sin(theta),
        v * np.tan(delta) / params.L,
        a,
    ), axis=-1)


def kinematic_bicycle_servo(x, u, params=DEEPRACER):
    """Kinematic bicycle whose steering angle lags behind the command.

    x = (px, py, theta, v, delta), u = (delta_cmd, a).

    The first four rows are kinematic_bicycle driven by the *actual*
    steering angle delta (the fifth state); a first-order servo moves it
    towards the command:

        delta' = (delta_cmd - delta) / tau_delta

    The servo pole -1/tau_delta makes the model stiff: explicit Euler is
    unstable for dt > 2 tau_delta, RK4 for dt > 2.785 tau_delta.
    """
    x = np.asarray(x, dtype=float)
    delta_cmd, a = u
    delta = x[4]
    return np.append(kinematic_bicycle(x[:4], (delta, a), params),
                     (delta_cmd - delta) / params.tau_delta)


def bicycle_path_frame(x, u, kappa, params=DEEPRACER):
    """kinematic_bicycle written in the frame of a reference path.

    x = (e_y, e_psi, v), u = (delta, a): lateral offset of the rear axle
    (positive to the left), heading error, speed. kappa is the curvature of
    the path at the closest point, whose arc length s advances at s'.

        s'     = v cos(e_psi) / (1 - kappa e_y)
        e_y'   = v sin(e_psi)
        e_psi' = v tan(delta) / L - kappa s'
        v'     = a

    Exact (no small-error approximation) while |kappa e_y| < 1, i.e. while
    the car is closer to the path than the path's centre of curvature.
    Broadcasts over leading axes: x[..., 3], u[..., 2], kappa[...].
    Returns (xdot, sdot).
    """
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    e_y, e_psi, v = x[..., 0], x[..., 1], x[..., 2]
    sdot = v * np.cos(e_psi) / (1.0 - kappa * e_y)
    xdot = np.stack(np.broadcast_arrays(
        v * np.sin(e_psi),
        v * np.tan(u[..., 0]) / params.L - kappa * sdot,
        u[..., 1]), axis=-1)
    return xdot, sdot


def dynamic_bicycle(x, u, params=DEEPRACER, g=9.81):
    """xdot for the dynamic (single-track) bicycle: tires that slip.

    x = (px, py, psi, v_x, v_y, omega): position of the CENTRE OF GRAVITY,
    heading, body-frame velocity (forward, left), yaw rate. u = (delta, a),
    as for kinematic_bicycle: a is the commanded longitudinal acceleration.

    Each axle's tire makes a lateral force from its slip angle alpha, the
    angle between where the wheel points and where it is going:

        alpha_f = delta - atan2(v_y + lf omega, v_x)
        alpha_r =       - atan2(v_y - lr omega, v_x)
        F_y     = mu F_z tanh(C_alpha alpha / mu)

    linear (slope C_alpha F_z) for small alpha, saturating at mu F_z: no
    tire pushes harder than friction allows, however far it is turned.
    F_z is the static load split (no load transfer); the longitudinal force
    m a is applied directly (no combined slip, no wheel spin). Then

        v_x'   = a + omega v_y - F_yf sin(delta) / m
        v_y'   = (F_yf cos(delta) + F_yr) / m - omega v_x
        omega' = (lf F_yf cos(delta) - lr F_yr) / Iz

    Below about 1.5 m/s it agrees with kinematic_bicycle (slip angles are
    small); towards mu g it turns less than the steering asks (understeer),
    and the kinematic model becomes fiction. Not meant for v_x near zero:
    slip angles are computed with v_x floored at 0.2 m/s, and the lateral
    modes are stiff at low speed (rate ~ C_alpha g / v_x), so keep RK4
    sub-steps at or below 0.01 s under 1 m/s, 0.025 s above.
    Broadcasts over leading axes: x[..., 6], u[..., 2].
    """
    x, u = np.asarray(x, dtype=float), np.asarray(u, dtype=float)
    psi, vx, vy, om = x[..., 2], x[..., 3], x[..., 4], x[..., 5]
    delta, a = u[..., 0], u[..., 1]
    lf, lr = params.lf, params.L - params.lf
    mu, m = params.mu, params.m
    vxs = np.maximum(vx, 0.2)
    alpha_f = delta - np.arctan2(vy + lf * om, vxs)
    alpha_r = -np.arctan2(vy - lr * om, vxs)
    Fzf, Fzr = m * g * lr / params.L, m * g * lf / params.L
    Fyf = mu * Fzf * np.tanh(params.C_alpha * alpha_f / mu)
    Fyr = mu * Fzr * np.tanh(params.C_alpha * alpha_r / mu)
    return np.stack(np.broadcast_arrays(
        vx * np.cos(psi) - vy * np.sin(psi),
        vx * np.sin(psi) + vy * np.cos(psi),
        om,
        a + om * vy - Fyf * np.sin(delta) / m,
        (Fyf * np.cos(delta) + Fyr) / m - om * vx,
        (lf * Fyf * np.cos(delta) - lr * Fyr) / params.Iz,
    ), axis=-1)


def rear_axle_state(x, params=DEEPRACER):
    """A dynamic_bicycle state as the kinematic model sees it.

    Returns (px, py, psi, v) of the rear axle: the CG moved back by
    lr = L - lf, and v the forward speed v_x (the kinematic model has no
    sideways velocity to put v_y into). Broadcasts over leading axes.
    """
    x = np.asarray(x, dtype=float)
    lr = params.L - params.lf
    psi = x[..., 2]
    return np.stack([x[..., 0] - lr * np.cos(psi), x[..., 1] - lr * np.sin(psi),
                     psi, x[..., 3]], axis=-1)


def dynamic_from_rear_axle(x, params=DEEPRACER):
    """Inverse of rear_axle_state for a car rolling straight: v_y = omega = 0."""
    x = np.asarray(x, dtype=float)
    lr = params.L - params.lf
    psi = x[..., 2]
    zero = np.zeros_like(psi)
    return np.stack([x[..., 0] + lr * np.cos(psi), x[..., 1] + lr * np.sin(psi),
                     psi, x[..., 3], zero, zero], axis=-1)


def lateral_acceleration(v, delta, params=DEEPRACER):
    """Lateral acceleration v^2 tan(delta) / L of the kinematic bicycle."""
    return v ** 2 * np.tan(delta) / params.L


def max_noslip_speed(delta, mu, params=DEEPRACER, g=9.81):
    """Largest speed at which the no-slip assumption holds: a_lat <= mu g."""
    return np.sqrt(mu * g * params.L / np.tan(np.abs(delta)))


# ---------------------------------------------------------------------------
# Linearizations
# ---------------------------------------------------------------------------

def bicycle_lateral_linearization(v, kappa=0.0, params=DEEPRACER):
    """Lateral error dynamics of kinematic_bicycle about a reference path.

    Errors of the rear axle from a reference path of curvature kappa,
    measured in the path frame: e_y lateral offset (positive to the left),
    e_psi heading error. At constant speed v,

        e_y'   = v sin(e_psi)
        e_psi' = v tan(delta) / L - v kappa cos(e_psi) / (1 - kappa e_y)

    Linearized about e = 0 and the feedforward steering
    delta_ref = atan(L kappa) that holds the reference exactly:

        A = [[0, v], [-v kappa^2, 0]],  B = [[0], [v (1 + (L kappa)^2) / L]]

    The longitudinal dynamics (v' = a) decouple from these at this point.
    Returns (A, B, delta_ref); the control is delta = delta_ref + du.
    kappa = 0 is the straight lane, where e_y'' = (v^2 / L) delta.
    """
    L = params.L
    A = np.array([[0.0, v], [-v * kappa ** 2, 0.0]])
    B = np.array([[0.0], [v * (1.0 + (L * kappa) ** 2) / L]])
    return A, B, np.arctan(L * kappa)


def zoh_discretize(A, B, dt):
    """Exact discretization of x' = Ax + Bu with u held over dt.

    Returns (Ad, Bd) such that x[k+1] = Ad x[k] + Bd u[k].
    """
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


# ---------------------------------------------------------------------------
# Integrators
# ---------------------------------------------------------------------------

def euler_step(f, x, u, dt):
    """Forward Euler: x + dt f(x, u). Local error O(dt^2), global O(dt)."""
    return x + dt * f(x, u)


def rk4_step(f, x, u, dt):
    """Classic RK4 with u held constant. Local O(dt^5), global O(dt^4)."""
    k1 = f(x, u)
    k2 = f(x + 0.5 * dt * k1, u)
    k3 = f(x + 0.5 * dt * k2, u)
    k4 = f(x + dt * k3, u)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


INTEGRATORS = {"euler": euler_step, "rk4": rk4_step}


def path_frame_step(x, u, s, kappa_of_s, dt, n_sub=10, params=DEEPRACER):
    """One zero-order-hold period of bicycle_path_frame, RK4 with n_sub sub-steps.

    kappa_of_s(s) returns the path curvature at arc length s. It is looked up
    again at every sub-step: holding kappa over a whole 0.1 s period at 3 m/s
    smears a curvature jump over 0.3 m, which is enough to put a plan
    tens of centimetres off. Broadcasts over leading axes like
    bicycle_path_frame (s then has the leading shape).
    Returns (x_next, s_next).
    """
    def f(xx, ss):
        return bicycle_path_frame(xx, u, kappa_of_s(ss), params)

    x = np.asarray(x, dtype=float)
    s = np.asarray(s, dtype=float)
    h = dt / n_sub
    for _ in range(n_sub):
        k1, s1 = f(x, s)
        k2, s2 = f(x + 0.5 * h * k1, s + 0.5 * h * s1)
        k3, s3 = f(x + 0.5 * h * k2, s + 0.5 * h * s2)
        k4, s4 = f(x + h * k3, s + h * s3)
        x = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        s = s + h / 6.0 * (s1 + 2.0 * s2 + 2.0 * s3 + s4)
    return x, s


def rollout(f, x0, us, control_dt, dt, method="rk4"):
    """Simulate a zero-order-hold input sequence.

    us[k] is applied for control_dt seconds; the integrator takes
    control_dt / dt sub-steps of size dt inside each control period.
    control_dt must be an integer multiple of dt.

    Returns (t, X) with X[i] the state at t[i], sampled every dt.
    """
    n_sub = control_dt / dt
    if abs(n_sub - round(n_sub)) > 1e-9:
        raise ValueError("control_dt must be an integer multiple of dt")
    n_sub = int(round(n_sub))
    step = INTEGRATORS[method]

    x = np.asarray(x0, dtype=float)
    X = [x]
    for u in us:
        for _ in range(n_sub):
            x = step(f, x, u, dt)
            X.append(x)
    X = np.array(X)
    t = dt * np.arange(len(X))
    return t, X
