"""CPU/GPU-agnostic tests of gs_server/external_lidar.py on synthetic data: python tests/test_external_lidar.py

A box room, a camera that walks and turns, an external LiDAR rigidly mounted with a known transform
that sweeps a 72 deg cone while the camera moves. The calibration must recover the mount and produce a
sharp cloud; the scan helpers must read the app's formats."""
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gs_server import external_lidar as el  # noqa: E402

ROOM = np.array([[-3.0, 3.0], [-1.2, 1.6], [-4.0, 4.0]])  # x, y (up), z


def ray_box(o, d):
    """Distance along unit rays d (N,3) from o (N,3) to the inside walls of ROOM."""
    t = np.full(len(d), np.inf)
    for ax in range(3):
        for b in ROOM[ax]:
            with np.errstate(divide="ignore", invalid="ignore"):
                ti = (b - o[:, ax]) / d[:, ax]
            t = np.where((ti > 1e-6) & (ti < t), ti, t)
    return t


def camera_pose(tt):
    """Camera-to-world (NeRF axes) along a smooth walk with turning."""
    M = np.eye(4)
    M[:3, :3] = Rotation.from_euler("yx", [0.9 * np.sin(0.35 * tt), 0.15 * np.sin(0.5 * tt)]).as_matrix()
    M[:3, 3] = [1.2 * np.sin(0.2 * tt), 0.2, 1.5 * np.cos(0.17 * tt)]
    return M


def make_lidar_frames(RX, tX, lts, dur, n=6000, rng=np.random.default_rng(3)):
    frames = []
    for t_end in lts:
        u = np.linspace(0, 1, n)
        el_ang = rng.uniform(np.radians(54), np.radians(90), n)   # elevation: cone of 36 deg around +z
        az = rng.uniform(-np.pi, np.pi, n)
        d_local = np.stack([np.cos(el_ang) * np.cos(az), np.cos(el_ang) * np.sin(az), np.sin(el_ang)], 1)
        o_w, d_w = [], []
        for k in range(n):
            M = camera_pose(t_end + dur * (u[k] - 1.0))
            o_w.append(M[:3, :3] @ tX + M[:3, 3])
            d_w.append(M[:3, :3] @ (RX @ d_local[k]))
        r = ray_box(np.array(o_w), np.array(d_w)) + rng.normal(0, 0.004, n)
        frames.append((d_local * r[:, None], u))
    return frames


def test_parse_and_layout():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "000000_1795471527460627.txt"
        p.write_text("num lines: 1\npoints per line: 2\n"
                     "i = 000, j = 000, tof = 2.0000, theta = 1.5707963, phi = 0.0000\n"
                     "i = 000, j = 001, tof = 3.0000, theta = 0.0000, phi = 1.5707963\n")
        x = el.parse_lidar_frame(p)
        assert np.allclose(x[0], [0, 0, 2], atol=1e-6), x[0]   # theta = elevation: pi/2 -> +z
        assert np.allclose(x[1], [0, 3, 0], atol=1e-6), x[1]
    M = camera_pose(1.0)
    assert el._matrix_layout([M, M]) == "row"
    assert el._matrix_layout([M.T, M.T]) == "column"


def test_umeyama():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 3))
    R = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    s, Rr, t = el.umeyama(A, 2.5 * A @ R.T + [1, 2, 3])
    assert abs(s - 2.5) < 1e-9 and np.allclose(Rr, R) and np.allclose(t, [1, 2, 3])


def test_calibration_recovers_mount():
    ts = np.linspace(0, 20, 41)
    traj = el.Traj(ts, np.array([camera_pose(t) for t in ts]))
    RX = Rotation.from_rotvec(np.radians([178.0, -3.0, 4.0])).as_matrix()  # looks like the camera, as on the real rig
    tX = np.array([0.01, -0.03, 0.02])
    lts = np.arange(0.6, 19.5, 0.6)
    frames = make_lidar_frames(RX, tX, lts, dur=0.3)
    opts = dict(el.DEFAULTS, rotation_samples=6000, sweep_s_candidates=[0.3], offset_s_candidates=[0.0])
    cal = el.calibrate(frames, lts, traj, opts, log=lambda *a: None)
    err = np.degrees(Rotation.from_matrix(cal["RX"] @ RX.T).magnitude())
    assert err < 1.0, f"rotation error {err:.2f} deg"
    assert cal["sharpness_cm"][0] < 1.0, cal["sharpness_cm"]
    assert cal["sharpness_cm"][0] < cal["sharpness_no_deskew_cm"][0], "deskew should make the cloud sharper"
    assert cal["frames_fitted"] == cal["frames_scored"] == len(lts)
    # fit on a subset, score on every frame
    cal = el.calibrate(frames, lts, traj, dict(opts, calib_max_frames=20), log=lambda *a: None)
    err = np.degrees(Rotation.from_matrix(cal["RX"] @ RX.T).magnitude())
    assert err < 1.0, f"rotation error {err:.2f} deg on 20 frames"
    assert (cal["frames_fitted"], cal["frames_scored"]) == (20, len(lts)), cal
    assert cal["sharpness_cm"][0] < 1.0, cal["sharpness_cm"]


def test_voxel_thin_caps_and_keeps_coverage():
    rng = np.random.default_rng(5)
    dense = rng.uniform(0, 1, (200_000, 3))              # a dense 1 m cube
    sparse = rng.uniform(5, 15, (2_000, 3))              # a sparse far region
    xyz = np.vstack([dense, sparse])
    keep = el.voxel_thin(xyz, 20_000)
    assert 0.8 * 20_000 <= len(keep) <= 20_000, len(keep)
    assert (keep >= len(dense)).sum() > 0.9 * len(sparse), "sparse areas must keep their points"


def test_colmap_disagreeing_with_arkit_is_rejected():
    ts = np.linspace(0, 20, 41)
    M = np.array([camera_pose(t) for t in ts])
    scan = {"names": [f"f{i}.jpg" for i in range(len(ts))], "M": M, "t": ts}
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    good = {n: m @ flip for n, m in zip(scan["names"], M)}          # COLMAP = ARKit (OpenCV axes)
    poses, src, sim3, st = el.fuse_poses(scan, good, 0.3)
    assert sim3 is not None and st["pose_source"].startswith("colmap"), st
    bad = {}
    for n, m in zip(scan["names"], M):                                 # cameras turned 160 deg: mirrored model
        b = m @ flip
        b[:3, :3] = b[:3, :3] @ Rotation.from_euler("y", 160, degrees=True).as_matrix()
        bad[n] = b
    poses, src, sim3, st = el.fuse_poses(scan, bad, 0.3)
    assert sim3 is None and "disagrees" in st["pose_source"], st


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
