#!/usr/bin/env python3
"""ダミー部品（STL）を作る。テストの回帰（tests/test_regression_dummy.py、tests/test_e2e_slow.py）と動作確認の入力。
使い方: docker/run.sh python samples/make_samples.py（どのディレクトリから実行しても samples/ に書き出す）。"""
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon

OUT = Path(__file__).resolve().parent

trimesh.creation.box(extents=(30, 20, 10)).export(OUT / 'block.stl')                 # 平らな底面
L = Polygon([(0, 0), (40, 0), (40, 12), (12, 12), (12, 30), (0, 30)]).difference(Point(30, 6).buffer(3.0)).difference(Point(6, 22).buffer(2.5))
br = trimesh.creation.extrude_polygon(L, height=5.0)                                 # 穴あきL字板
br.face_normals                                                                      # 傾ける前に法線を計算しておく（元の生成手順と同じ STL のバイト列にするため）
br.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(35), [1, 0, 0]))
br.export(OUT / 'bracket_tilt.stl')                                                  # 同じ板を35度傾けたもの
trimesh.creation.annulus(r_min=8, r_max=12, height=8).export(OUT / 'ring.stl')       # リング
c1 = trimesh.creation.cylinder(radius=6, height=14); c1.apply_translation([0, 0, 7])
c2 = trimesh.creation.cylinder(radius=12, height=4); c2.apply_translation([0, 0, 16])
trimesh.boolean.union([c1, c2]).export(OUT / 'knob.stl')                             # 段付き（フランジ下がオーバーハング）
