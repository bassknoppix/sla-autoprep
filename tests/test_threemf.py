"""3MF の書き出しと読み戻し（点座標の往復、配置）。"""
import os

import numpy as np
import pytest
import trimesh

from sla_autoprep.prep.threemf import ObjectEntry, local_to_bed, read_3mf, write_3mf


def test_roundtrip(tmp_path):
    m = trimesh.creation.box(extents=(30, 20, 10))
    m.apply_translation(-m.bounds.mean(axis=0))
    pts = np.array([[1.25, -2.5, -5.0], [-10.0, 3.0, -5.0], [0.123456, 0.654321, -4.975]])
    objs = [ObjectEntry("block#1", m, 20.0, 30.0, 0.0, pts),
            ObjectEntry("block#2", m, 70.0, 30.0, 90.0, pts[:2])]
    path = str(tmp_path / "t.3mf")
    write_3mf(path, objs, head_radius=0.3)
    back = read_3mf(path)
    assert [o.name for o in back] == ["block#1", "block#2"]
    assert back[0].points.shape == (3, 3)
    assert np.allclose(back[0].points, pts, atol=1e-6)
    assert np.allclose(back[1].points, pts[:2], atol=1e-6)
    assert back[0].head_radius == pytest.approx(0.3)
    assert (back[0].x, back[0].y, back[0].z) == pytest.approx((20.0, 30.0, 5.0))
    assert back[1].rot_deg == pytest.approx(90.0)
    assert np.allclose(back[0].vertices, m.vertices, atol=1e-6)
    assert np.array_equal(back[0].faces, m.faces)


def test_uncentered_mesh_rejected(tmp_path):
    m = trimesh.creation.box(extents=(10, 10, 10))
    m.apply_translation([1.0, 0, 0])
    with pytest.raises(ValueError):
        write_3mf(str(tmp_path / "x.3mf"), [ObjectEntry("x", m, 0, 0)], 0.3)


def test_local_to_bed_rotation():
    p = np.array([[10.0, 0.0, -5.0]])
    out = local_to_bed(p, 100.0, 50.0, 90.0, 5.0)
    assert np.allclose(out, [[100.0, 60.0, 0.0]], atol=1e-9)
