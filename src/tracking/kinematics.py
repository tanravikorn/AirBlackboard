"""
kinematics.py - Pure 3D Hand Kinematics, Local Coordinate Frame & Simulated Pose.

Decouples 3D hand geometry calculations from raw MediaPipe inference so that
`Hand3DPose` can be constructed from raw detections, Kalman-filtered landmarks,
or synthetic test data without importing MediaPipe or OpenCV.

Units
-----
- `landmarks_pixel`, `thumb_tip_2d`, `index_tip_2d`, `middle_tip_2d`, `palm_center_2d`: pixels (px)
- `world_landmarks_3d`, `palm_center`, `palm_length`, `palm_width`, `ref_scale`: meters (m)
- `pitch_deg`, `yaw_deg`, `roll_deg`: degrees (deg)
- `t` in `generate_simulated_hand_pose`: seconds (s)
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from src.contracts import (
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_DIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_DIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_DIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_CMC,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
)

# Minimum anatomical palm reference scale (4 cm = 0.04 m) to avoid division blow-up.
MIN_REF_SCALE_M: float = 0.04
_EPS: float = 1e-8
# Cosine-yaw threshold (~0.0057 deg around +/-90 deg) for gimbal-lock-safe Euler extraction.
_GIMBAL_LOCK_EPS: float = 1e-4


def _identity_basis() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a clean right-handed orthonormal identity basis."""
    return (
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    )


class Hand3DPose:
    """
    Full 3D and 2D kinematic representation of a single hand.

    Satisfies `src.contracts.HandPoseProtocol` structurally.
    """

    def __init__(
        self,
        handedness: str,
        confidence: float,
        landmarks_2d: np.ndarray,
        landmarks_pixel: np.ndarray,
        world_landmarks_3d: np.ndarray,
    ) -> None:
        """
        Parameters
        ----------
        handedness : str
            Hand label ("Right" or "Left").
        confidence : float
            Detection confidence score in [0.0, 1.0].
        landmarks_2d : np.ndarray
            Normalized image landmarks of shape (21, 3) with [x, y, z].
        landmarks_pixel : np.ndarray
            Screen-space pixel landmarks of shape (21, 2) with [u, v] in pixels (px).
        world_landmarks_3d : np.ndarray
            Metric 3D hand-root landmarks of shape (21, 3) with [X, Y, Z] in meters (m).
        """
        # Defensive copy prevents caller in-place mutations (e.g., Kalman buffers) from
        # desynchronizing stored landmarks vs. derived palm metrics & Euler orientation.
        arr_2d = np.array(landmarks_2d, dtype=np.float64, copy=True)
        arr_px = np.array(landmarks_pixel, dtype=np.float64, copy=True)
        arr_3d = np.array(world_landmarks_3d, dtype=np.float64, copy=True)

        if arr_2d.shape != (21, 3):
            raise ValueError(f"landmarks_2d must have shape (21, 3), got {arr_2d.shape}")
        if arr_px.shape != (21, 2):
            raise ValueError(f"landmarks_pixel must have shape (21, 2), got {arr_px.shape}")
        if arr_3d.shape != (21, 3):
            raise ValueError(f"world_landmarks_3d must have shape (21, 3), got {arr_3d.shape}")

        if not np.isfinite(arr_2d).all():
            raise ValueError("landmarks_2d must contain only finite values")
        if not np.isfinite(arr_px).all():
            raise ValueError("landmarks_pixel must contain only finite values")
        if not np.isfinite(arr_3d).all():
            raise ValueError("world_landmarks_3d must contain only finite values")

        conf_val = float(confidence)
        if not math.isfinite(conf_val):
            raise ValueError(f"confidence must be finite, got {confidence}")

        self.handedness: str = str(handedness)
        self.confidence: float = conf_val
        self.landmarks_2d: np.ndarray = arr_2d
        self.landmarks_pixel: np.ndarray = arr_px
        self.world_landmarks_3d: np.ndarray = arr_3d

        # Key 3D landmark points (meters)
        self.wrist_3d: np.ndarray = arr_3d[WRIST]
        self.thumb_tip_3d: np.ndarray = arr_3d[THUMB_TIP]
        self.index_tip_3d: np.ndarray = arr_3d[INDEX_TIP]
        self.middle_tip_3d: np.ndarray = arr_3d[MIDDLE_TIP]
        self.index_mcp_3d: np.ndarray = arr_3d[INDEX_MCP]
        self.middle_mcp_3d: np.ndarray = arr_3d[MIDDLE_MCP]
        self.pinky_mcp_3d: np.ndarray = arr_3d[PINKY_MCP]

        # Key 2D screen landmark points (pixels)
        self.thumb_tip_2d: np.ndarray = arr_px[THUMB_TIP]
        self.index_tip_2d: np.ndarray = arr_px[INDEX_TIP]
        self.middle_tip_2d: np.ndarray = arr_px[MIDDLE_TIP]

        # Palm center in 3D metric space (meters) and 2D screen space (pixels)
        self.palm_center: np.ndarray = 0.25 * (
            self.wrist_3d + self.index_mcp_3d + self.middle_mcp_3d + self.pinky_mcp_3d
        )
        self.palm_center_2d: np.ndarray = 0.25 * (
            arr_px[WRIST] + arr_px[INDEX_MCP] + arr_px[MIDDLE_MCP] + arr_px[PINKY_MCP]
        )

        # Anatomical scale references in real-world meters (guarded against norm overflow)
        with np.errstate(over="ignore", invalid="ignore"):
            palm_len = float(np.linalg.norm(self.middle_mcp_3d - self.wrist_3d))
            palm_wid = float(np.linalg.norm(self.pinky_mcp_3d - self.index_mcp_3d))
        self.palm_length: float = palm_len if math.isfinite(palm_len) else 0.0
        self.palm_width: float = palm_wid if math.isfinite(palm_wid) else 0.0
        self.ref_scale: float = max(MIN_REF_SCALE_M, self.palm_length)

        # Local orthonormal 3D coordinate basis & Euler orientation
        self.basis_x: np.ndarray
        self.basis_y: np.ndarray
        self.basis_z: np.ndarray
        self.pitch_deg: float
        self.yaw_deg: float
        self.roll_deg: float
        self.facing_desc: str

        self._compute_3d_orientation()

    def _compute_3d_orientation(self) -> None:
        """
        Compute right-handed orthonormal local basis (basis_x, basis_y, basis_z)
        and gimbal-lock-safe XYZ Euler angles (pitch_deg, yaw_deg, roll_deg) in degrees.
        """
        w = self.wrist_3d
        m = self.middle_mcp_3d
        idx = self.index_mcp_3d
        pky = self.pinky_mcp_3d

        # 1. Forward axis (Y_hand): Wrist -> Middle MCP
        # 2. Palm outward normal (Z_hand): cross product of palm span vectors
        with np.errstate(over="ignore", invalid="ignore"):
            fwd = m - w
            norm_fwd = float(np.linalg.norm(fwd))

            v1 = idx - w
            v2 = pky - w
            if self.handedness.lower() == "left":
                normal = np.cross(v2, v1)
            else:
                normal = np.cross(v1, v2)
            norm_n = float(np.linalg.norm(normal))

        # Guard against degenerate, collinear, or overflowed vectors
        if not (
            math.isfinite(norm_fwd)
            and norm_fwd >= _EPS
            and math.isfinite(norm_n)
            and norm_n >= _EPS
        ):
            x_axis, y_axis, z_axis = _identity_basis()
        else:
            y_axis = fwd / norm_fwd
            z_prelim = normal / norm_n

            # 3. Transverse axis (X_hand): strictly perpendicular to Y and preliminary Z
            x_raw = np.cross(y_axis, z_prelim)
            norm_x = float(np.linalg.norm(x_raw))
            if not (math.isfinite(norm_x) and norm_x >= _EPS):
                x_axis, y_axis, z_axis = _identity_basis()
            else:
                x_axis = x_raw / norm_x
                # 4. Re-orthonormalize Z cleanly without biasing norm by +_EPS
                z_raw = np.cross(x_axis, y_axis)
                norm_z = float(np.linalg.norm(z_raw))
                if not (math.isfinite(norm_z) and norm_z >= _EPS):
                    x_axis, y_axis, z_axis = _identity_basis()
                else:
                    z_axis = z_raw / norm_z

        self.basis_x = x_axis
        self.basis_y = y_axis
        self.basis_z = z_axis

        # Rotation matrix R = [X, Y, Z]
        rot = np.column_stack((x_axis, y_axis, z_axis))

        # Extract Euler angles (XYZ Tait-Bryan convention) with gimbal-lock handling at yaw = +/-90 deg
        cos_yaw = math.hypot(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(-rot[2, 0]), cos_yaw)
        if cos_yaw < _GIMBAL_LOCK_EPS:
            pitch = 0.0
            roll = math.atan2(float(-rot[0, 1]), float(rot[1, 1]))
        else:
            pitch = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
            roll = math.atan2(float(rot[1, 0]), float(rot[0, 0]))

        self.pitch_deg = math.degrees(pitch)
        self.yaw_deg = math.degrees(yaw)
        self.roll_deg = math.degrees(roll)

        # Qualitative facing label in MediaPipe world coordinates (+X right, +Y down, +Z away)
        nx, ny, nz = float(z_axis[0]), float(z_axis[1]), float(z_axis[2])
        if nz < -0.45:
            self.facing_desc = "Palm Facing Camera"
        elif nz > 0.45:
            self.facing_desc = "Palm Facing Away"
        elif abs(nx) > 0.5:
            self.facing_desc = "Side Profile (Edge)"
        elif ny < -0.45:
            self.facing_desc = "Palm Facing Up"
        elif ny > 0.45:
            self.facing_desc = "Palm Facing Down"
        else:
            self.facing_desc = "Angled / Oblique"


def _rotation_matrix_xyz(pitch_rad: float, yaw_rad: float, roll_rad: float) -> np.ndarray:
    """Build 3x3 rotation matrix R = Rz(roll) @ Ry(yaw) @ Rx(pitch) from angles in radians."""
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def generate_simulated_hand_pose(t: float, width: int, height: int) -> Hand3DPose:
    """
    Generate an animated synthetic 3D hand pose for camera-free `--demo` runs and tests.

    Moves the hand along a figure-8 trajectory while continuously rotating Pitch/Yaw/Roll
    and alternating between pinched (1.8 cm) and open (5.8 cm) thumb-index gaps.
    Preserves legacy v1 demo skeleton orientation for visual parity.

    Parameters
    ----------
    t : float
        Simulation timestamp in seconds (s).
    width : int
        Target frame width in pixels (px).
    height : int
        Target frame height in pixels (px).

    Returns
    -------
    Hand3DPose
        Synthetic 3D hand pose satisfying `HandPoseProtocol`.
    """
    # 2D figure-8 (lemniscate) trajectory across the screen (px)
    speed = 0.8
    scale_x = width * 0.28
    scale_y = height * 0.22
    center_x = width * 0.5
    center_y = height * 0.52

    st = t * speed
    screen_x = center_x + scale_x * math.sin(st)
    screen_y = center_y + scale_y * math.sin(2.0 * st) * 0.5

    # Continuous 3D Euler orientation modulation (radians)
    pitch_rad = math.radians(25.0 * math.sin(t * 1.1))
    yaw_rad = math.radians(35.0 * math.cos(t * 0.9))
    roll_rad = math.radians(20.0 * math.sin(t * 1.4))
    rot = _rotation_matrix_xyz(pitch_rad, yaw_rad, roll_rad)

    # Periodic pinch cycle: 3.5s pinched (1.8 cm), 1.8s open (5.8 cm)
    cycle = t % 5.3
    is_pinching = cycle < 3.5
    pinch_gap_m = 0.018 if is_pinching else 0.058

    # Base anatomical hand skeleton in hand-local metric coordinates (meters)
    base_3d = np.zeros((21, 3), dtype=np.float64)
    base_3d[WRIST] = [0.0, 0.0, 0.0]
    base_3d[INDEX_MCP] = [-0.038, 0.082, 0.0]
    base_3d[MIDDLE_MCP] = [0.0, 0.090, 0.0]
    base_3d[RING_MCP] = [0.020, 0.082, 0.0]
    base_3d[PINKY_MCP] = [0.038, 0.070, 0.0]

    # Thumb & Index tips positioned symmetrically around pinch midpoint
    half_gap = pinch_gap_m * 0.5
    base_3d[THUMB_TIP] = [-half_gap, 0.125, 0.0]
    base_3d[INDEX_TIP] = [half_gap, 0.125, 0.0]

    # Remaining fingertips (meters)
    base_3d[MIDDLE_TIP] = [0.0, 0.165, 0.02]
    base_3d[RING_TIP] = [0.032, 0.155, 0.02]
    base_3d[PINKY_TIP] = [0.060, 0.135, 0.02]

    # Interpolate intermediate finger phalanges (PIP at 40%, DIP at 75%)
    finger_chains: Tuple[Tuple[int, int, int, int], ...] = (
        (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
        (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
        (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
        (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
    )
    for mcp, pip, dip, tip in finger_chains:
        span = base_3d[tip] - base_3d[mcp]
        base_3d[pip] = base_3d[mcp] + span * 0.40
        base_3d[dip] = base_3d[mcp] + span * 0.75

    # During active draw phase, curl middle/ring/pinky into 1-finger pointing pose (1F_2F)
    if is_pinching:
        base_3d[MIDDLE_PIP] = [0.0, 0.128, 0.018]
        base_3d[MIDDLE_DIP] = [0.0, 0.112, 0.036]
        base_3d[MIDDLE_TIP] = [0.0, 0.096, 0.022]

    # Thumb intermediate joints
    base_3d[THUMB_CMC] = [-0.020, 0.030, 0.0]
    base_3d[THUMB_MCP] = [-0.035, 0.060, 0.0]
    base_3d[THUMB_IP] = [-0.030, 0.095, 0.0]

    # Apply 3D rigid rotation to all 21 landmarks
    world_3d = base_3d @ rot.T

    # Orthographic projection to screen pixel space (px)
    pixel_scale = 1400.0  # pixels per meter
    pixel_2d = np.empty((21, 2), dtype=np.float64)
    pixel_2d[:, 0] = screen_x + world_3d[:, 0] * pixel_scale
    pixel_2d[:, 1] = screen_y - world_3d[:, 1] * pixel_scale

    # Normalized [0, 1] image coordinates paired with metric depth
    norm_2d = np.empty((21, 3), dtype=np.float64)
    norm_2d[:, 0] = pixel_2d[:, 0] / max(width, 1)
    norm_2d[:, 1] = pixel_2d[:, 1] / max(height, 1)
    norm_2d[:, 2] = world_3d[:, 2]

    return Hand3DPose(
        handedness="Right",
        confidence=0.98,
        landmarks_2d=norm_2d,
        landmarks_pixel=pixel_2d,
        world_landmarks_3d=world_3d,
    )
