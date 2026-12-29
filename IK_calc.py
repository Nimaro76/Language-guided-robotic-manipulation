"""Inverse kinematics for the 6-DOF arm in assets/robot.xml.

DH_calc() reads the MuJoCo XML, finds the joint axes at the zero pose and
turns them into a standard Denavit-Hartenberg table.

IK_calc(pose) solves the IK in closed form (the arm is a vertical
shoulder + 2-link planar arm + spherical wrist), using the link lengths from
the DH table, and checks every solution with the DH forward kinematics.

Conventions
-----------
* Joint angles are the MuJoCo qpos values of "joint 1" ... "joint 6".
* Poses are given in the robot base frame (= MuJoCo world, the robot sits at
  the origin) for the tool centre point (TCP). The TCP is on the hand axis,
  `tool_offset` metres past the hand_link origin (default 0.10 m = centre of
  the fingers), with the same orientation as hand_link.
* Standard DH: A_i = Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i),
  theta_i = q_i + theta_offset_i.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

ROBOT_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "robot.xml")
TOOL_OFFSET = 0.10   # hand_link origin -> middle of the fingers (m)

# ----------------------------------------------------------------------------
# small geometry helpers
# ----------------------------------------------------------------------------

def _vec(text, default):
    return np.array([float(v) for v in text.split()]) if text else np.array(default, float)


def _quat_to_rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _local_tf(elem):
    """4x4 transform of a <body> or <frame> relative to its parent."""
    for attr in ("axisangle", "euler", "xyaxes", "zaxis"):
        if elem.get(attr) is not None:
            raise NotImplementedError(f"orientation attribute '{attr}' is not supported, use quat")
    T = np.eye(4)
    T[:3, :3] = _quat_to_rot(_vec(elem.get("quat"), [1, 0, 0, 0]))
    T[:3, 3] = _vec(elem.get("pos"), [0, 0, 0])
    return T


def _rot(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _dh_matrix(a, alpha, d, theta):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0, sa, ca, d],
        [0, 0, 0, 1],
    ])


# ----------------------------------------------------------------------------
# XML -> joint axes at q = 0
# ----------------------------------------------------------------------------

def _read_chain(xml_path, n_joints):
    """Walk the body tree and return the hinge joints of the arm at q = 0.

    Returns (joints, T_flange): joints is a list of dicts with name, world
    point, world axis and range; T_flange is the world pose of the body that
    holds the last joint.
    """
    root = ET.parse(xml_path).getroot()
    world = root.find("worldbody")
    joints = []

    def has_hinge(elem):
        return any(j.get("type", "hinge") == "hinge" for j in elem.iter("joint"))

    def walk(elem, T_parent):
        for child in elem:
            if child.tag == "frame":
                found = walk(child, T_parent @ _local_tf(child))
                if found is not None:
                    return found
            elif child.tag == "body" and has_hinge(child):
                T = T_parent @ _local_tf(child)
                for j in child.findall("joint"):
                    if j.get("type", "hinge") != "hinge":
                        continue
                    point = T[:3, :3] @ _vec(j.get("pos"), [0, 0, 0]) + T[:3, 3]
                    axis = T[:3, :3] @ _vec(j.get("axis"), [0, 0, 1])
                    rng = _vec(j.get("range"), [-np.pi, np.pi])
                    joints.append(dict(name=j.get("name"), point=point,
                                       axis=axis / np.linalg.norm(axis), range=rng))
                    if len(joints) == n_joints:
                        return T
                return walk(child, T)
        return None

    T_flange = walk(world, np.eye(4))
    if T_flange is None:
        raise ValueError(f"found only {len(joints)} hinge joints in {xml_path}")
    return joints, T_flange


# ----------------------------------------------------------------------------
# DH parameters
# ----------------------------------------------------------------------------

def DH_calc(xml_path=ROBOT_XML, n_joints=6, tool_offset=TOOL_OFFSET):
    """Derive the standard DH table of the arm from robot.xml.

    The joint axes at the zero pose are the DH z-axes; each x-axis is the
    common normal of two consecutive z-axes.

    Returns a dict with
        dh          (n, 4) array, columns [a, alpha, d, theta_offset]
        T_base      world <- DH frame 0
        T_tool      DH frame n <- TCP (with hand_link orientation)
        names       joint names
        limits      (n, 2) joint ranges from the XML
    """
    joints, T_flange = _read_chain(xml_path, n_joints)

    # TCP at q = 0: along the last joint axis, past the flange body origin
    T_tcp0 = T_flange.copy()
    T_tcp0[:3, 3] = T_flange[:3, 3] + tool_offset * joints[-1]["axis"]

    # frame 0: z along joint 1, origin = point of that axis closest to the world origin
    z_prev = joints[0]["axis"]
    p1 = joints[0]["point"]
    o_prev = p1 - (p1 @ z_prev) * z_prev
    x_prev = np.array([1.0, 0, 0]) - z_prev[0] * z_prev
    if np.linalg.norm(x_prev) < 1e-6:
        x_prev = np.array([0, 1.0, 0]) - z_prev[1] * z_prev
    x_prev /= np.linalg.norm(x_prev)

    def frame(x, z, o):
        T = np.eye(4)
        T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, o
        return T

    T_base = frame(x_prev, z_prev, o_prev)
    frames = [T_base]
    dh = np.zeros((n_joints, 4))

    for i in range(n_joints):
        if i + 1 < n_joints:
            z_i, p_i = joints[i + 1]["axis"], joints[i + 1]["point"]
        else:                                   # tool frame: same axis as the last joint
            z_i, p_i = z_prev, T_tcp0[:3, 3]

        cross = np.cross(z_prev, z_i)
        if np.linalg.norm(cross) < 1e-6:        # parallel axes
            v = p_i - o_prev
            v_perp = v - (v @ z_prev) * z_prev
            if np.linalg.norm(v_perp) < 1e-6:   # same line
                x_i, o_i = x_prev, p_i
            else:
                x_i = v_perp / np.linalg.norm(v_perp)
                o_i = o_prev + v_perp
        else:
            # closest points of the lines o_prev + s z_prev and p_i + t z_i
            w = o_prev - p_i
            b = z_prev @ z_i
            den = 1 - b * b
            s = (b * (z_i @ w) - (z_prev @ w)) / den
            t = ((z_i @ w) - b * (z_prev @ w)) / den
            c_prev, o_i = o_prev + s * z_prev, p_i + t * z_i
            gap = o_i - c_prev
            if np.linalg.norm(gap) < 1e-6:      # intersecting axes
                x_i = cross / np.linalg.norm(cross)
                if x_i @ x_prev < -1e-6:
                    x_i = -x_i
            else:                               # skew axes
                x_i = gap / np.linalg.norm(gap)

        diff = o_i - o_prev
        a = diff @ x_i
        d = diff @ z_prev
        alpha = np.arctan2(np.cross(z_prev, z_i) @ x_i, z_prev @ z_i)
        theta0 = np.arctan2(np.cross(x_prev, x_i) @ z_prev, x_prev @ x_i)
        dh[i] = [a, alpha, d, theta0]

        frames.append(frame(x_i, z_i, o_i))
        z_prev, x_prev, o_prev = z_i, x_i, o_i

    dh[np.abs(dh) < 1e-12] = 0.0
    T_tool = np.linalg.inv(frames[-1]) @ T_tcp0

    return dict(
        dh=dh,
        T_base=T_base,
        T_tool=T_tool,
        names=[j["name"] for j in joints],
        limits=np.array([j["range"] for j in joints]),
        axes0=np.array([j["axis"] for j in joints]),
        R_tcp0=T_tcp0[:3, :3],
    )


def FK_calc(q, params=None):
    """DH forward kinematics: joint angles -> 4x4 TCP pose in the world."""
    p = params or _default_params()
    T = p["T_base"].copy()
    for (a, alpha, d, off), qi in zip(p["dh"], np.ravel(q)):
        T = T @ _dh_matrix(a, alpha, d, qi + off)
    return T @ p["T_tool"]


# ----------------------------------------------------------------------------
# inverse kinematics
# ----------------------------------------------------------------------------

_PARAMS = None


def _default_params():
    global _PARAMS
    if _PARAMS is None:
        _PARAMS = DH_calc()
    return _PARAMS


def _pose_to_matrix(pose):
    """Accept a 4x4 matrix, [x,y,z,qw,qx,qy,qz], or [x,y,z] (gripper pointing down)."""
    pose = np.asarray(pose, float)
    if pose.shape == (4, 4):
        return pose
    flat = pose.ravel()
    T = np.eye(4)
    T[:3, 3] = flat[:3]
    if flat.size == 7:
        T[:3, :3] = _quat_to_rot(flat[3:])
    elif flat.size == 3:
        T[:3, :3] = _rot("x", np.pi)            # TCP z-axis pointing at the floor
    else:
        raise ValueError("pose must be 4x4, [x,y,z,qw,qx,qy,qz] or [x,y,z]")
    return T


def _check_structure(p):
    """The closed form needs: vertical joint 1, joints 2-3 parallel, spherical wrist."""
    a, _, d, _ = p["dh"].T
    ax = p["axes0"]
    ok = (abs(a[0]) < 1e-6 and abs(d[1]) < 1e-6 and abs(a[2]) < 1e-6 and abs(d[2]) < 1e-6
          and abs(a[3]) < 1e-6 and abs(a[4]) < 1e-6 and abs(d[4]) < 1e-6 and abs(a[5]) < 1e-6
          and np.allclose(np.abs(ax[:, 2]), [1, 0, 0, 1, 0, 1], atol=1e-6)
          and np.allclose(ax[[1, 2, 4], 1], 1, atol=1e-6))
    if not ok:
        raise NotImplementedError("closed-form IK assumes the z-y-y-z-y-z arm in robot.xml")


def _ik_candidates(T, p):
    """All closed-form solutions (up to 8) for a TCP pose T."""
    _check_structure(p)
    a, _, d, _ = p["dh"].T
    d1, L1, L2, d6 = d[0], a[1], d[3], d[5]          # shoulder height, upper arm, forearm, wrist->TCP

    T0 = np.linalg.inv(p["T_base"]) @ T              # pose in DH frame 0
    R = T0[:3, :3] @ p["R_tcp0"].T                   # rotation the joints must produce
    z_tcp = R @ p["axes0"][5]                        # current direction of the joint 6 axis
    wc = T0[:3, 3] - d6 * z_tcp                      # wrist centre (joint 5 axis ∩ joint 6 axis)

    sols = []
    base = np.arctan2(wc[1], wc[0])
    r_xy = np.hypot(wc[0], wc[1])
    s = wc[2] - d1
    for q1, r in ((base, r_xy), (base + np.pi, -r_xy)):   # facing the target / reaching over the top
        c3 = (r * r + s * s - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        if abs(c3) > 1 + 1e-9:
            continue                                       # wrist centre out of reach
        c3 = np.clip(c3, -1, 1)
        for q3 in (np.arccos(c3), -np.arccos(c3)):         # elbow up / down
            q2 = np.arctan2(r, s) - np.arctan2(L2 * np.sin(q3), L1 + L2 * np.cos(q3))
            # wrist rotation: R = Rz(q1) Ry(q2+q3) Rz(q4) Ry(q5) Rz(q6)
            Rw = _rot("y", q2 + q3).T @ _rot("z", q1).T @ R
            sb = np.hypot(Rw[0, 2], Rw[1, 2])
            if sb < 1e-9:                                  # wrist singular: only q4 + q6 matters
                q5 = 0.0 if Rw[2, 2] > 0 else np.pi
                q6 = np.arctan2(Rw[1, 0], Rw[0, 0]) * (1 if Rw[2, 2] > 0 else -1)
                sols.append([q1, q2, q3, 0.0, q5, q6])
                continue
            for sgn in (1, -1):
                q5 = np.arctan2(sgn * sb, Rw[2, 2])
                q4 = np.arctan2(sgn * Rw[1, 2], sgn * Rw[0, 2])
                q6 = np.arctan2(sgn * Rw[2, 1], -sgn * Rw[2, 0])
                sols.append([q1, q2, q3, q4, q5, q6])
    return [_wrap(np.array(q)) for q in sols]


def IK_calc(pose, q_seed=None, params=None, tol=1e-6) -> np.ndarray:
    """Joint angles (6,) that put the TCP at `pose`.

    pose   : 4x4 matrix, [x,y,z,qw,qx,qy,qz] (MuJoCo quat order), or [x,y,z]
             (then the gripper points straight down).
    q_seed : current joint angles; among the valid solutions the one closest
             to it is returned (default: all zeros).
    Raises ValueError if the pose is out of reach or every solution breaks a joint limit.
    """
    p = params or _default_params()
    T = _pose_to_matrix(pose)
    seed = np.zeros(6) if q_seed is None else np.ravel(q_seed)[:6]
    lo, hi = p["limits"].T

    valid = []
    for q in _ik_candidates(T, p):
        T_fk = FK_calc(q, p)
        err = np.linalg.norm(T_fk[:3, 3] - T[:3, 3]) + np.linalg.norm(T_fk[:3, :3] - T[:3, :3])
        if err > tol:
            continue
        # angles are only defined mod 2*pi: take the copy closest to the seed that fits the limits
        q = seed + _wrap(q - seed)
        q = np.where(q > hi, q - 2 * np.pi, q)
        q = np.where(q < lo, q + 2 * np.pi, q)
        if np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9):
            valid.append(q)

    if not valid:
        raise ValueError("pose is unreachable or every IK solution violates the joint limits")
    joint_angles = min(valid, key=lambda q: np.linalg.norm(q - seed))
    return joint_angles
