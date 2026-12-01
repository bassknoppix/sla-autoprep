"""PrusaSlicer が読める 3MF（配置＋サポート点）の書き出しと読み戻し。書式と座標系は初期の試作（公開リポジトリには含めていない）から引き継ぐ。

- 物体のメッシュは外接箱の中心が原点（ずれるとサポートが 1 本も付かない）。サポート点（Metadata/Slic3r_PE_sla_support_points.txt）もその座標。
- build item の transform は 3MF の行ベクトル規約（12 値 = 3×3 行列を行順＋平行移動）。Z 回転 rot のとき
  [c s 0; -s c 0; 0 0 1] で、p' = p·M + t。
- 点の 1 行は `object_id=N|x y z 先端半径 is_new_island ...`（5 値の繰り返し）。is_new_island は試作で検証した 0 のまま。
"""
from __future__ import annotations

import math
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
import trimesh

NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}


@dataclass
class ObjectEntry:
    name: str
    mesh: trimesh.Trimesh
    x: float
    y: float
    rot_deg: float = 0.0
    points: np.ndarray | None = None          # (N, 3) 物体座標
    config: dict = field(default_factory=dict)  # Slic3r_PE_model.config の物体設定


def write_3mf(path: str, objects: list[ObjectEntry], head_radius: float) -> None:
    model = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
             'xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06">',
             ' <metadata name="slic3rpe:Version3mf">1</metadata>', ' <resources>']
    cfg = ['<?xml version="1.0" encoding="UTF-8"?>', '<config>']
    build, sp = [], ['support_points_format_version=1']
    for oid, o in enumerate(objects, start=1):
        m = o.mesh
        if not np.allclose(m.bounds.mean(axis=0), 0, atol=1e-6):
            raise ValueError(f"{o.name}: メッシュが外接箱の中心に寄っていない")
        model.append(f'  <object id="{oid}" type="model">\n   <mesh>\n    <vertices>')
        model += [f'     <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x, y, z in m.vertices]
        model.append('    </vertices>\n    <triangles>')
        model += [f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces]
        model.append('    </triangles>\n   </mesh>\n  </object>')
        c, s = math.cos(math.radians(o.rot_deg)), math.sin(math.radians(o.rot_deg))
        build.append(f'  <item objectid="{oid}" transform="{c:.9f} {s:.9f} 0 {-s:.9f} {c:.9f} 0 0 0 1 '
                     f'{o.x:.6f} {o.y:.6f} {-m.bounds[0][2]:.6f}" printable="1"/>')
        obj_cfg = ''.join(f'  <metadata type="object" key="{k}" value="{v}"/>\n' for k, v in (o.config or {}).items())
        cfg.append(f' <object id="{oid}" instances_count="1">\n  <metadata type="object" key="name" value="{o.name}"/>\n'
                   f'{obj_cfg}'
                   f'  <volume firstid="0" lastid="{len(m.faces) - 1}">\n'
                   f'   <metadata type="volume" key="name" value="{o.name}"/>\n'
                   f'   <metadata type="volume" key="volume_type" value="ModelPart"/>\n  </volume>\n </object>')
        if o.points is not None and len(o.points):
            sp.append(f'object_id={oid}|' + ' '.join(f'{x:.6f} {y:.6f} {z:.6f} {head_radius:.6f} {0.0:.6f}'
                                                     for x, y, z in np.asarray(o.points, float)))
    model += [' </resources>', ' <build>'] + build + [' </build>', '</model>']
    cfg.append('</config>')
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml',
                   '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
                   ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
                   ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n</Types>')
        z.writestr('_rels/.rels',
                   '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
                   ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n</Relationships>')
        z.writestr('3D/3dmodel.model', '\n'.join(model))
        z.writestr('Metadata/Slic3r_PE_model.config', '\n'.join(cfg))
        if len(sp) > 1:
            z.writestr('Metadata/Slic3r_PE_sla_support_points.txt', '\n'.join(sp) + '\n')


@dataclass
class ReadObject:
    object_id: int
    name: str
    x: float
    y: float
    z: float
    rot_deg: float
    vertices: np.ndarray
    faces: np.ndarray
    points: np.ndarray            # (N, 3) 物体座標
    head_radius: float | None
    config: dict


def read_3mf(path: str) -> list[ReadObject]:
    """書き出した 3MF を読み戻す（検査・テスト用）。"""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read('3D/3dmodel.model'))
        names, configs = {}, {}
        if 'Metadata/Slic3r_PE_model.config' in z.namelist():
            c = ET.fromstring(z.read('Metadata/Slic3r_PE_model.config'))
            for o in c.findall('object'):
                oid = int(o.get('id'))
                kv = {md.get('key'): md.get('value') for md in o.findall('metadata') if md.get('type') == 'object'}
                names[oid] = kv.pop('name', f'object{oid}')
                configs[oid] = kv
        pts, radius = {}, {}
        if 'Metadata/Slic3r_PE_sla_support_points.txt' in z.namelist():
            for line in z.read('Metadata/Slic3r_PE_sla_support_points.txt').decode('utf8').splitlines():
                if not line.startswith('object_id='):
                    continue
                head, _, body = line.partition('|')
                oid = int(head.split('=')[1])
                vals = np.array(body.split(), float).reshape(-1, 5)
                pts[oid] = vals[:, :3]
                radius[oid] = float(vals[0, 3]) if len(vals) else None
    meshes = {}
    for obj in root.find('m:resources', NS).findall('m:object', NS):
        oid = int(obj.get('id'))
        mesh = obj.find('m:mesh', NS)
        v = np.array([[float(e.get(k)) for k in 'xyz'] for e in mesh.find('m:vertices', NS)], float)
        f = np.array([[int(e.get(k)) for k in ('v1', 'v2', 'v3')] for e in mesh.find('m:triangles', NS)], int)
        meshes[oid] = (v, f)
    out = []
    for item in root.find('m:build', NS).findall('m:item', NS):
        oid = int(item.get('objectid'))
        t = [float(v) for v in item.get('transform').split()]
        rot = math.degrees(math.atan2(t[1], t[0]))
        v, f = meshes[oid]
        out.append(ReadObject(object_id=oid, name=names.get(oid, f'object{oid}'), x=t[9], y=t[10], z=t[11], rot_deg=rot,
                              vertices=v, faces=f, points=pts.get(oid, np.zeros((0, 3))), head_radius=radius.get(oid),
                              config=configs.get(oid, {})))
    return out


def local_to_bed(points: np.ndarray, x: float, y: float, rot_deg: float, z_offset: float) -> np.ndarray:
    """物体座標の点をプレート座標（mm）に変換する。z_offset は -minz（＋浮かせ高さを足すのは呼び側）。"""
    p = np.asarray(points, float).reshape(-1, 3)
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    out = np.empty_like(p)
    out[:, 0] = p[:, 0] * c - p[:, 1] * s + x
    out[:, 1] = p[:, 0] * s + p[:, 1] * c + y
    out[:, 2] = p[:, 2] + z_offset
    return out
