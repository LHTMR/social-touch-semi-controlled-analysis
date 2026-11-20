"""Scan-cloud loader: the two PLY clouds of a session and the rigid motion between them.

Synthetic tests always run. The real-data test (one per session) is skipped
unless ``RF_DRIVERS_CONFIG`` names a config file; it reads the experimental
data and writes nothing.
"""
import numpy as np
import pytest

from analysis.rf_drivers.config import DEFAULT_CONFIG_PATH, load_config
from analysis.rf_drivers.io.mesh import load_session_mesh
from analysis.rf_drivers.io.scan_cloud import load_scan_cloud, ply_hash, read_ply_points
from analysis.rf_drivers.simulate import camera_frame_points, simulate_session, write_ply_points

SHIPPED = load_config(DEFAULT_CONFIG_PATH)


def load_mesh(config, sid):
    r = config.plausible_ranges
    return load_session_mesh(
        config.slim_uv_npz(sid), config.raw_vertices_npy(sid), session_id=sid,
        expected_n_raw_vertices=len(np.load(config.raw_vertices_npy(sid))),
        clean_to_raw_max_distance_mm=config.clean_to_raw_max_distance_mm,
        mesh_extent_range_mm=r.mesh_extent_mm, mesh_edge_median_range_mm=r.mesh_edge_median_mm)


def scan_kwargs(config, mesh):
    return dict(session_id=mesh.session_id, raw_vertices=mesh.raw_vertices, mesh_ply_hash=mesh.ply_hash,
                max_rigid_residual_mm=config.location.scan_rigid_max_residual_mm)


def load_scan(config, sid, mesh):
    return load_scan_cloud(config.scan_ply(sid), config.scan_camera_frame_ply(sid), **scan_kwargs(config, mesh))


# ------------------------------------------------------------------------- scan cloud
def test_scan_cloud_loads_and_recovers_the_camera(synthetic_dataset):
    config, specs = synthetic_dataset
    for spec in specs:
        sid = spec.session_id
        mesh = load_mesh(config, sid)
        scan, truth = load_scan(config, sid, mesh), simulate_session(spec)
        assert scan.n_points == mesh.n_raw_vertices
        assert np.array_equal(scan.points, mesh.raw_vertices)
        assert scan.ply_hash == mesh.ply_hash == ply_hash(config.scan_ply(sid))
        assert scan.rigid_residual_mm < 1e-9
        assert np.allclose(scan.camera_position_xyz, truth.camera_position_xyz, atol=1e-9)
        assert np.allclose(scan.rotation, truth.camera_rotation, atol=1e-12)
        assert np.all(scan.camera_frame_points[:, 2] > 0)
        # The camera sits on the outer side: opposite the interior point, seen from the patch centre.
        assert (scan.camera_position_xyz @ truth.interior_xyz) < 0
        assert np.allclose(camera_frame_points(scan.points, scan.camera_position_xyz, scan.rotation),
                           scan.camera_frame_points, atol=1e-9)


def test_ply_round_trip_and_strict_header(tmp_path):
    points = np.random.default_rng(0).normal(size=(57, 3)) * 30.0
    for with_normals in (False, True):
        path = tmp_path / f"cloud_{with_normals}.ply"
        write_ply_points(path, points, with_normals=with_normals)
        assert np.array_equal(read_ply_points(path), points)
    good = (tmp_path / "cloud_False.ply").read_bytes()
    header_end = good.index(b"end_header\n") + len(b"end_header\n")

    def variant(name, data):
        path = tmp_path / name
        path.write_bytes(data)
        return path

    with pytest.raises(FileNotFoundError):
        read_ply_points(tmp_path / "absent.ply")
    with pytest.raises(ValueError, match="not a PLY file"):
        read_ply_points(variant("text.ply", b"hello\n" + good))
    with pytest.raises(ValueError, match="format"):
        read_ply_points(variant("ascii.ply", good.replace(b"binary_little_endian 1.0", b"ascii 1.0")))
    with pytest.raises(ValueError, match="body holds"):
        read_ply_points(variant("short.ply", good[:-5]))
    with pytest.raises(ValueError, match="must be a double"):
        read_ply_points(variant("float.ply", good.replace(b"property double x", b"property float x")))
    with pytest.raises(ValueError, match="single 'element vertex N'"):
        read_ply_points(variant("faces.ply", good[:header_end].replace(
            b"end_header\n", b"element face 0\nend_header\n") + good[header_end:]))
    with pytest.raises(ValueError, match="unsupported property"):
        read_ply_points(variant("list.ply", good[:header_end].replace(
            b"end_header\n", b"property list uchar int vertex_indices\nend_header\n") + good[header_end:]))
    with pytest.raises(ValueError, match="duplicate property"):
        read_ply_points(variant("twice.ply", good.replace(b"property uchar green", b"property uchar red")))
    nan_points = points.copy()
    nan_points[3, 1] = np.nan
    write_ply_points(tmp_path / "nan.ply", nan_points, with_normals=False)
    with pytest.raises(ValueError, match="non-finite"):
        read_ply_points(tmp_path / "nan.ply")


def test_scan_cloud_fail_fast(synthetic_dataset, tmp_path):
    config, specs = synthetic_dataset
    sid = specs[1].session_id                    # the cylinder: a flat cloud has no distinct mirror image
    mesh = load_mesh(config, sid)
    reference = load_scan(config, sid, mesh)
    pipeline, camera = config.scan_ply(sid), config.scan_camera_frame_ply(sid)
    kw = scan_kwargs(config, mesh)
    points, camera_points = read_ply_points(pipeline), read_ply_points(camera)

    def write(name, array, with_normals):
        path = tmp_path / name
        write_ply_points(path, array, with_normals=with_normals)
        return path

    with pytest.raises(FileNotFoundError):
        load_scan_cloud(tmp_path / "absent.ply", camera, **kw)
    # Same points in another row order: a row would no longer be a footprint vertex id.
    shuffled = write("shuffled.ply", points[::-1], False)
    with pytest.raises(ValueError, match="not the same array"):
        load_scan_cloud(shuffled, camera, **kw)
    with pytest.raises(ValueError, match="not the same array"):
        load_scan_cloud(write("fewer.ply", points[:-1], False), camera, **kw)
    # The mesh was built from another file.
    with pytest.raises(ValueError, match="was built from a scan with hash"):
        load_scan_cloud(pipeline, camera, **{**kw, "mesh_ply_hash": "0" * 64})
    with pytest.raises(ValueError, match="row by row"):
        load_scan_cloud(pipeline, write("camera_fewer.ply", camera_points[:-1], True), **kw)
    with pytest.raises(ValueError, match="z <= 0"):
        load_scan_cloud(pipeline, write("behind.ply", camera_points - [0.0, 0.0, 460.0], True), **kw)
    with pytest.raises(ValueError, match="not related by a rigid motion"):
        load_scan_cloud(pipeline, write("scaled.ply", camera_points * 1.01, True), **kw)
    with pytest.raises(ValueError, match="reflection"):
        load_scan_cloud(pipeline, write("mirror.ply", camera_points * [-1.0, 1.0, 1.0], True), **kw)
    # Rounding to 0.1 mm, as the pipeline does, stays within the configured residual.
    rounded = load_scan_cloud(pipeline, write("rounded.ply", np.round(camera_points, 1), True), **kw)
    assert 0.0 < rounded.rigid_residual_mm < 0.09
    assert np.linalg.norm(rounded.camera_position_xyz - reference.camera_position_xyz) < 0.5


# ----------------------------------------------------------------------- real data
@pytest.mark.rf_drivers_real_data
@pytest.mark.parametrize("session_id", SHIPPED.session_ids)
def test_real_scan_clouds_are_the_raw_scan_under_a_rigid_motion(real_data_config, session_id):
    config = real_data_config
    mesh = load_mesh(config, session_id)
    scan = load_scan(config, session_id, mesh)          # asserts PLY = raw vertices, hash, rigid motion
    assert scan.rigid_residual_mm <= config.location.scan_rigid_max_residual_mm
    assert np.all(scan.camera_frame_points[:, 2] > 400.0)            # a depth camera's working distance, mm
    assert np.isclose(np.linalg.det(scan.rotation), 1.0)
