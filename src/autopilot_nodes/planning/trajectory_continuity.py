"""Motion-compensated trajectory history and physically reachable speeds."""

import math

import numpy as np

from ..localization.ego_odometry import plan_to_world, world_to_plan


def path_curvature(x, y):
    """Signed inverse circumradius of each consecutive triple."""
    points = np.column_stack((x, y))
    kappa = np.zeros(len(points))
    if len(points) < 3:
        return kappa
    segments = np.diff(points, axis=0)
    first, second = segments[:-1], segments[1:]
    denominator = (np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
                   * np.linalg.norm(first + second, axis=1))
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    np.divide(2.0 * cross, denominator, out=kappa[1:-1], where=denominator > 1e-10)
    kappa[0], kappa[-1] = kappa[1], kappa[-2]
    return kappa


class TrajectoryHistory:
    def __init__(self):
        self.previous = None
        self.recovery_frames = 0

    def commit(self, stamp, pose, result):
        traj = result['traj']
        if (result['permission'] != 'ALLOW' or result['continuity']['response'] == 'fast'
                or result['behavior'] == 'STOP'):
            self.recovery_frames = 2
        else:
            self.recovery_frames = max(0, self.recovery_frames - 1)
        if (result['permission'] not in ('ALLOW', 'LIMITED') or result['emg']
                or len(traj['x']) < 3 or traj['x'][-1] < 1.0):
            self.previous = None
            return
        x, y = plan_to_world(pose, traj['x'], traj['y'])
        self.previous = (stamp, x, y, traj['v'].copy(),
                         result['continuity']['target_speed_mps'], result['mode'])

    def aligned(self, stamp, pose):
        if self.previous is None:
            return None
        previous_stamp, wx, wy, speed, target, mode = self.previous
        if not 0.0 < (stamp - previous_stamp) * 1e-9 <= 0.5:
            return None
        x, y = world_to_plan(pose, wx, wy)
        if x[0] > 0.3 or x[-1] < 4.0 or np.any(np.diff(x) <= 1e-5):
            return None
        if abs(np.interp(0.0, x, y)) > 0.4:
            return None
        return dict(x=x, y=y, v=speed, target=target, mode=mode)


def continuous_path(x, y, speed, yaw_rate, history):
    """Join the measured pose and yaw rate to the current forward path."""
    from scipy.ndimage import gaussian_filter1d

    # Smooth the lateral samples before the curve is checked. Curvature
    # itself is evaluated from the final geometry without smoothing it.
    y = gaussian_filter1d(y, sigma=2.0, mode='nearest')
    if history is not None:
        old_x, old_y = history['x'], history['y']
        edge = np.clip((old_x[-1] - x) / 6.0, 0.0, 1.0)
        weight = 0.75 * edge ** 2 * (3.0 - 2.0 * edge)
        y += weight * (np.interp(x, old_x, old_y) - y)
    # Fit the local tangent and curvature of the sampled line. A quintic
    # correction matches the ego state and goes to zero with two derivatives.
    length = float(np.clip(1.5 * speed, 6.0, 16.0))
    fit = np.polynomial.polynomial.polyfit(x[:min(len(x), 7)], y[:min(len(x), 7)], 2)
    start_curvature = yaw_rate / speed if speed >= 2.0 else 0.0
    u = np.clip(x / length, 0.0, 1.0)
    dy = (-y[0] * (1 + 3*u + 6*u*u) - fit[1] * length * u * (1 + 3*u)
          + (start_curvature - 2 * fit[2]) * 0.5 * (length*u) ** 2)
    return y + (1 - u) ** 3 * dy


def sample_motion(traj, times):
    """Evaluate constant segment acceleration at each requested time."""
    i = np.clip(np.searchsorted(traj['t'], times, side='right') - 1, 0, len(traj['t']) - 1)
    elapsed = np.minimum(times, traj['t'][-1]) - traj['t'][i]
    v, a = traj['v'][i], traj['a'][i]
    return traj['s'][i] + v * elapsed + 0.5 * a * elapsed ** 2, np.maximum(v + a * elapsed, 0), a


def braking_profile(v, accel, lag, brake, jerk, step, path_s):
    """Integrate a stop from the measured state, retaining every path knot."""
    stations = [0.0]
    speeds = [v]
    # During the reaction interval the current acceleration persists. Then
    # ramp down to the braking limit or apply it directly for a fast stop.
    phases = [(lag, accel)]
    if jerk is not None:
        duration = max(0.0, (accel + brake) / jerk)
        for start in np.arange(0.0, duration, step):
            dt = min(step, duration - start)
            phases.append((dt, accel - jerk * (start + 0.5 * dt)))
    phases.append((math.inf, -brake))
    for dt, a in phases:
        if dt <= 1e-8:
            continue
        if a < 0.0:
            dt = min(dt, -v / a)
        next_v = max(0.0, v + a * dt)
        stations.append(stations[-1] + 0.5 * (v + next_v) * dt)
        speeds.append(next_v)
        v = next_v
        if v < 1e-8:
            speeds[-1] = 0.0
            break
    if stations[-1] > path_s[-1] + 1e-8:
        return None
    # Constant acceleration gives a linear squared speed in distance.
    s = np.unique(np.r_[stations, path_s[path_s < stations[-1]]])
    speed = np.sqrt(np.interp(s, stations, np.square(speeds)))
    ds = np.diff(s)
    dt = 2 * ds / (speed[:-1] + speed[1:])
    a = np.diff(speed ** 2) / (2 * ds)
    return dict(s=s, t=np.r_[0.0, np.cumsum(dt)], v=speed, a=np.r_[a, 0.0])


def curvature_speed_limit(kappa, a_lat, margin):
    """Bound both endpoints of each segment using its larger curvature."""
    curvature = np.abs(kappa)
    adjacent = np.maximum(curvature[:-1], curvature[1:])
    curvature[:-1] = adjacent
    curvature[1:] = np.maximum(curvature[1:], adjacent)
    return a_lat / np.maximum(curvature + margin, 1e-6)


def reachable_speed(s, kappa, v_ego, a_ego, target, a_lat, brake, accel, jerk,
                    lag, kappa_margin, previous=None):
    """Plan squared speed by distance, with acceleration and jerk constraints.

    Acceleration is constant between knots. The jerk rows bound the change
    between neighboring segment accelerations using a lower bound on time.
    """
    from scipy.optimize import linprog

    n = len(s)
    ds = np.diff(s)
    # Use the larger adjacent curvature at each knot. The segment speed is
    # bounded by its endpoint speeds, also when interpolated in time.
    curve_q = curvature_speed_limit(kappa, a_lat, kappa_margin)
    if v_ego ** 2 > curve_q[0] + 1e-6:
        return None, 'initial_lateral_accel'

    desired = np.full(n, max(0.0, target))
    if previous is not None:
        old_speed, supported = previous
        # Brake requests take effect immediately. A recovered speed target is
        # approached from the prior profile within the overlap.
        desired[supported] = np.minimum(desired[supported], old_speed[supported] + 0.35)
    # A lower target may arrive while the car is still accelerating. Allow
    # that physical transient and penalize target overshoot in the objective.
    upper_speed = max(float(np.max(desired)), v_ego + max(a_ego, 0.0) * lag)
    if jerk is not None:
        upper_speed += max(a_ego, 0.0) ** 2 / (2 * jerk)
    cap_q = np.minimum(curve_q, np.minimum(upper_speed ** 2, v_ego ** 2 + 2 * accel * s))
    # Preserve measured speed at the first knot. Finish the reaction interval
    # before relying on planned deceleration to make a stop feasible.
    lag_distance = v_ego * lag + 0.5 * max(0.0, a_ego) * lag ** 2
    guard = int(np.searchsorted(s, lag_distance, side='left'))
    lower_q = np.zeros(n)
    if lag_distance > 0.0:
        reaction_s = s[:guard + 1]
        lower_q[:guard + 1] = np.maximum(v_ego ** 2 + 2 * a_ego * reaction_s, 0.0)
    cap_q = np.minimum(curve_q, np.maximum(cap_q, lower_q))
    if lag_distance >= s[-1]:
        return None, 'reaction_distance'
    cap_q[0] = lower_q[0] = v_ego ** 2
    cap_q[-1] = 0.0
    if np.any(lower_q > cap_q + 1e-7):
        return None, 'speed_envelope_conflict'
    # Track target with a penalty on exceeding it. Bounds on q enforce the
    # physical speed envelope independently of that preference.
    a_rows = np.diff(np.eye(n), axis=0) / (2 * ds[:, None])
    rows = [a_rows, -a_rows, np.eye(n)]
    upper = [np.full(n - 1, accel), np.full(n - 1, brake), desired ** 2]
    slack = [np.zeros((n - 1, n)), np.zeros((n - 1, n)), -np.eye(n)]
    if jerk is not None:
        point_speed = np.sqrt(cap_q)
        segment_speed = np.maximum(np.maximum(point_speed[:-1], point_speed[1:]), 0.25)
        dt_lower = ds / segment_speed
        changes = np.vstack((a_rows[0], np.diff(a_rows, axis=0)))
        initial = np.zeros(n - 1)
        initial[0] = a_ego
        limits = jerk * np.r_[0.5 * dt_lower[0], 0.5 * (dt_lower[:-1] + dt_lower[1:])]
        rows.extend((changes, -changes))
        upper.extend((limits + initial, limits - initial))
        slack.extend((np.zeros((n - 1, n)), np.zeros((n - 1, n))))
    weights = np.r_[ds[0], ds]
    result = linprog(np.r_[-weights, 4 * weights], A_ub=np.hstack((np.vstack(rows), np.vstack(slack))),
                     b_ub=np.concatenate(upper), bounds=list(zip(lower_q, cap_q)) + [(0, None)] * n,
                     method='highs')
    if not result.success:
        return None, 'unreachable_speed_profile'
    speed = np.sqrt(np.maximum(result.x[:n], 0.0))
    # A profile with zero velocity on both sides of a nonzero segment ends
    # at the first stop. It cannot traverse that segment.
    resting = np.flatnonzero(speed[:-1] + speed[1:] < 1e-5)
    count = int(resting[0]) + 1 if resting.size else n
    if count == 1:
        return dict(t=np.array([0.0]), v=speed[:1], a=np.array([0.0])), None
    speed, ds = speed[:count], ds[:count - 1]
    dt = 2 * ds / (speed[:-1] + speed[1:])
    acceleration = np.diff(speed ** 2) / (2 * ds)
    return dict(t=np.r_[0.0, np.cumsum(dt)], v=speed, a=np.r_[acceleration, 0.0]), None
