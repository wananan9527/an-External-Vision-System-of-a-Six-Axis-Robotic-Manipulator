import math
from typing import Iterable

import numpy as np


def normalize_quaternion_xyzw(quaternion_xyzw: Iterable[float]) -> np.ndarray:
    q = np.asarray(quaternion_xyzw, dtype=float).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Quaternion norm is too small.")
    return q / norm


def quat_xyzw_to_rotmat(quaternion_xyzw: Iterable[float]) -> np.ndarray:
    x, y, z, w = normalize_quaternion_xyzw(quaternion_xyzw)
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=float,
    )


def rotmat_to_quat_xyzw(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation, dtype=float).reshape(3, 3)
    trace = float(np.trace(r))

    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s

    q = np.array([x, y, z, w], dtype=float)
    return normalize_quaternion_xyzw(q)


def make_transform(translation_xyz: Iterable[float], quaternion_xyzw: Iterable[float]) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = quat_xyzw_to_rotmat(quaternion_xyzw)
    transform[:3, 3] = np.asarray(translation_xyz, dtype=float).reshape(3)
    return transform


def invert_transform(transform: np.ndarray) -> np.ndarray:
    t = np.asarray(transform, dtype=float).reshape(4, 4)
    inv = np.eye(4, dtype=float)
    r = t[:3, :3]
    p = t[:3, 3]
    inv[:3, :3] = r.T
    inv[:3, 3] = -r.T @ p
    return inv


def transform_matrix_to_dict(transform: np.ndarray) -> dict:
    t = np.asarray(transform, dtype=float).reshape(4, 4)
    translation = t[:3, 3].tolist()
    quaternion_xyzw = rotmat_to_quat_xyzw(t[:3, :3]).tolist()
    return {"translation": translation, "rotation_xyzw": quaternion_xyzw}


def transform_dict_to_matrix(transform_dict: dict) -> np.ndarray:
    if "translation" not in transform_dict or "rotation_xyzw" not in transform_dict:
        raise KeyError("Transform dict must contain 'translation' and 'rotation_xyzw'.")
    return make_transform(transform_dict["translation"], transform_dict["rotation_xyzw"])


def transform_message_to_matrix(transform_msg) -> np.ndarray:
    if hasattr(transform_msg, "transform"):
        transform_msg = transform_msg.transform
    t = transform_msg.translation
    q = transform_msg.rotation
    return make_transform([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


def rotation_matrix_angle_deg(rotation: np.ndarray) -> float:
    r = np.asarray(rotation, dtype=float).reshape(3, 3)
    cosine = max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) * 0.5))
    return math.degrees(math.acos(cosine))


def average_quaternions_xyzw(quaternions_xyzw: np.ndarray) -> np.ndarray:
    q_arr = np.asarray(quaternions_xyzw, dtype=float)
    if q_arr.ndim != 2 or q_arr.shape[1] != 4:
        raise ValueError("Quaternions must have shape (N, 4).")
    if q_arr.shape[0] == 0:
        raise ValueError("No quaternions provided.")

    q_arr = np.array([normalize_quaternion_xyzw(q) for q in q_arr], dtype=float)
    ref = q_arr[0]
    aligned = []
    for q in q_arr:
        if float(np.dot(ref, q)) < 0.0:
            aligned.append(-q)
        else:
            aligned.append(q)
    aligned = np.asarray(aligned, dtype=float)

    accumulator = np.zeros((4, 4), dtype=float)
    for q in aligned:
        accumulator += np.outer(q, q)
    accumulator /= float(aligned.shape[0])

    eigenvalues, eigenvectors = np.linalg.eigh(accumulator)
    q_mean = eigenvectors[:, int(np.argmax(eigenvalues))]
    return normalize_quaternion_xyzw(q_mean)


def average_transforms(transforms: Iterable[np.ndarray]) -> np.ndarray:
    transform_list = [np.asarray(t, dtype=float).reshape(4, 4) for t in transforms]
    if not transform_list:
        raise ValueError("No transforms provided.")

    translations = np.array([t[:3, 3] for t in transform_list], dtype=float)
    quats = np.array([rotmat_to_quat_xyzw(t[:3, :3]) for t in transform_list], dtype=float)

    mean_transform = np.eye(4, dtype=float)
    mean_transform[:3, 3] = np.mean(translations, axis=0)
    mean_transform[:3, :3] = quat_xyzw_to_rotmat(average_quaternions_xyzw(quats))
    return mean_transform
