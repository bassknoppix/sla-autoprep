"""型（部品 1 個の層画像）を配置位置へコピーしてプレートの SL1 を組み立てる（composite.py）。

- 画素単位の平行移動（X 19 µm、Y 24 µm、display_mirror_x = 1 の規約）と丸めた後の座標、OR での重ね合わせ、
  種類ごとの層数の違い（足りない層は空）、SL1 の書き出し（config.ini の numFast / jobDir、層ファイル名）と読み戻し。
"""
import io
import json
import zipfile

import cv2
import numpy as np
import pytest

from sla_autoprep.prep.composite import Template, _bounded_map, compose_plate, pixel_shift, read_template
from sla_autoprep.prep.config import Display

DISPLAY = Display(218.88, 122.88, 11520, 5120, True, False)
SMALL = Display(21.888, 12.288, 1152, 512, True, False)       # 1/10 の解像度（画素寸法は同じ 19 × 24 µm）


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img.astype(np.uint8) * 255)
    assert ok
    return buf.tobytes()


def write_sl1(path, job: str, layers: list[np.ndarray], n_slow=4, extra_cfg="", extra_ini=""):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("config.ini", f"action = print\njobDir = {job}\nlayerHeight = 0.05\nnumFast = {len(layers) - n_slow}\nnumSlow = {n_slow}\n"
                                 f"printTime = 100.0\nusedMaterial = 2.0\nfileCreationTimestamp = x\n{extra_cfg}")
        z.writestr("config.json", json.dumps(dict(jobDir=job, numFast=len(layers) - n_slow, numSlow=n_slow, printTime=100.0, usedMaterial=2.0)))
        z.writestr("prusaslicer.ini", "layer_height = 0.05\ninitial_layer_height = 0.05\ndisplay_mirror_x = 1\ndisplay_mirror_y = 0\n" + extra_ini)
        z.writestr("thumbnail/thumbnail400x400.png", b"PNG")
        for i, im in enumerate(layers):
            z.writestr(f"{job}{i:05d}.png", _png(im))


def test_pixel_shift_follows_mirror_convention():
    # 型はベッド中央。+x へ 1.9 mm 動かす = 100 画素。mirror_x なので列は減る（col = W − x/px）。+y へ 2.4 mm = 100 行、行は上（小さい）へ
    drow, dcol, (x, y) = pixel_shift(DISPLAY, (109.44, 61.44), (109.44 + 1.9, 61.44 + 2.4))
    assert (drow, dcol) == (-100, -100) and x == pytest.approx(111.34) and y == pytest.approx(63.84)
    # 画素格子に丸める（四捨五入。ちょうど半画素は偶数側）: 0.0096 mm は 1 画素に、0.0094 は 0 画素に
    assert pixel_shift(DISPLAY, (0, 0), (0.0096, 0.0121))[:2] == (-1, -1)
    assert pixel_shift(DISPLAY, (0, 0), (0.0094, 0.0119))[:2] == (0, 0)
    _, _, (xr, yr) = pixel_shift(DISPLAY, (10.0, 10.0), (10.0131, 10.013))
    assert xr == pytest.approx(10.019) and yr == pytest.approx(10.024)          # 丸めた後の座標は画素の整数倍
    no_mirror = Display(218.88, 122.88, 11520, 5120, False, True)
    assert pixel_shift(no_mirror, (0, 0), (1.9, 2.4))[:2] == (100, 100)


def test_read_template_crops_and_compose_translates_and_ors(tmp_path):
    H, W = SMALL.pixels_y, SMALL.pixels_x
    # 型: 中央に 20×10 画素の矩形（層 0〜2）、層 1 だけ右下に 4×4 の点も
    cx, cy = SMALL.width_mm / 2, SMALL.height_mm / 2
    col_c, row_c = int(W - cx / SMALL.px_x_mm), int(H - cy / SMALL.px_y_mm)
    layers = []
    for i in range(3):
        im = np.zeros((H, W), bool)
        im[row_c - 5:row_c + 5, col_c - 10:col_c + 10] = True
        if i == 1:
            im[row_c + 20:row_c + 24, col_c + 30:col_c + 34] = True
        layers.append(im)
    write_sl1(tmp_path / "tpl.sl1", "tpl", layers)
    tpl = read_template(str(tmp_path / "tpl.sl1"), "p", (cx, cy))
    assert tpl.n_layers == 3 and tpl.crop == (row_c - 5, col_c - 10, row_c + 24, col_c + 34)
    assert tpl.layers[0].shape == (29, 44) and tpl.layers[0].sum() == 200 and tpl.layers[1].sum() == 216
    # 2 個を置く: 1 個目は型の位置のまま、2 個目は +x 1.9 mm（100 画素左）、+y 2.4 mm（100 行上）
    items = [dict(name="a#1", key="p", x=cx, y=cy), dict(name="a#2", key="p", x=cx + 1.9, y=cy + 2.4)]
    res = compose_plate(str(tmp_path / "plate.sl1"), SMALL, {"p": tpl}, items, "plate", threads=2)
    assert res.n_layers == 3 and [(p["drow"], p["dcol"]) for p in res.placements] == [(0, 0), (-100, -100)]
    assert res.placements[1]["x_mm"] == pytest.approx(cx + 1.9) and res.placements[1]["y_mm"] == pytest.approx(cy + 2.4)
    with zipfile.ZipFile(tmp_path / "plate.sl1") as z:
        names = z.namelist()
        assert "config.ini" in names and "prusaslicer.ini" in names and "thumbnail/thumbnail400x400.png" in names
        assert [n for n in names if n.endswith(".png") and "thumb" not in n] == ["plate00000.png", "plate00001.png", "plate00002.png"]
        cfg = dict(l.split(" = ", 1) for l in z.read("config.ini").decode().splitlines() if " = " in l)
        assert cfg["jobDir"] == "plate" and cfg["numFast"] == "0" and cfg["numSlow"] == "4"     # 3 層 − numSlow 4 → 0 に丸める
        assert json.loads(z.read("config.json"))["jobDir"] == "plate"
        out0 = cv2.imdecode(np.frombuffer(z.read("plate00000.png"), np.uint8), cv2.IMREAD_GRAYSCALE) > 127
        out1 = cv2.imdecode(np.frombuffer(z.read("plate00001.png"), np.uint8), cv2.IMREAD_GRAYSCALE) > 127
    assert out0.shape == (H, W)
    expect0 = layers[0].copy()
    expect0[row_c - 105:row_c - 95, col_c - 110:col_c - 90] = True
    assert np.array_equal(out0, expect0)                                           # 平行移動して OR
    assert out1.sum() == 2 * 216 and out1[row_c - 80:row_c - 76, col_c - 70:col_c - 66].all()   # 層 1 の点も動く


def test_compose_pads_shorter_templates_and_clips_at_edges(tmp_path):
    H, W = SMALL.pixels_y, SMALL.pixels_x
    cx, cy = SMALL.width_mm / 2, SMALL.height_mm / 2
    col_c, row_c = int(W - cx / SMALL.px_x_mm), int(H - cy / SMALL.px_y_mm)
    a = np.zeros((H, W), bool); a[row_c - 2:row_c + 2, col_c - 2:col_c + 2] = True
    write_sl1(tmp_path / "a.sl1", "a", [a] * 4, extra_ini="support_object_elevation = 4.71\n")
    write_sl1(tmp_path / "b.sl1", "b", [a] * 2, extra_ini="support_object_elevation = 4.72\n")
    ta, tb = read_template(str(tmp_path / "a.sl1"), "a", (cx, cy)), read_template(str(tmp_path / "b.sl1"), "b", (cx, cy))
    items = [dict(name="a#1", key="a", x=cx, y=cy), dict(name="b#1", key="b", x=cx + 3.0, y=cy),
             dict(name="b#2", key="b", x=0.5, y=0.5)]                                   # 端からはみ出す
    res = compose_plate(str(tmp_path / "plate.sl1"), SMALL, {"a": ta, "b": tb}, items, "plate", threads=1)
    assert res.n_layers == 4
    with zipfile.ZipFile(tmp_path / "plate.sl1") as z:
        sums = [int((cv2.imdecode(np.frombuffer(z.read(f"plate{i:05d}.png"), np.uint8), cv2.IMREAD_GRAYSCALE) > 127).sum()) for i in range(4)]
    assert sums[0] == 16 * 3 - 0 or sums[0] >= 16 * 2            # b#2 は端で一部切れる
    assert sums[2] == 16 and sums[3] == 16                         # b は 2 層しか無いので層 2〜3 は a だけ
    # 背の高い型 a が載っていないプレートは b の層数（2）で終わる（上に空の層を作らない）
    res_b = compose_plate(str(tmp_path / "plate_b.sl1"), SMALL, {"a": ta, "b": tb}, items[1:], "plate_b", threads=1)
    assert res_b.n_layers == 2
    with zipfile.ZipFile(tmp_path / "plate_b.sl1") as z:
        assert sorted(n for n in z.namelist() if n.endswith(".png") and n.startswith("plate_b0")) == ["plate_b00000.png", "plate_b00001.png"]
        assert "support_object_elevation = 4.72" in z.read("prusaslicer.ini").decode()     # 設定は載っている型（b）のもの
    # 設定（prusaslicer.ini）は載っている型のうち templates の順で最初のもの（背の高い型でも items の順でもない。検査はこの型の浮かせ高さと照合する）
    with zipfile.ZipFile(tmp_path / "plate.sl1") as z:
        assert "support_object_elevation = 4.71" in z.read("prusaslicer.ini").decode()
    compose_plate(str(tmp_path / "plate_ba.sl1"), SMALL, {"b": tb, "a": ta}, items, "plate_ba", threads=1)
    with zipfile.ZipFile(tmp_path / "plate_ba.sl1") as z:
        assert "support_object_elevation = 4.72" in z.read("prusaslicer.ini").decode()


def test_bounded_map_keeps_order_and_limits_in_flight():
    """層のストリーム処理（全層を同時に持たない）: 結果は投入順、同時に走る仕事はワーカー数 × 2 以下。"""
    import threading
    import time
    lock, live, peak = threading.Lock(), [0], [0]

    def work(i):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.01)
        with lock:
            live[0] -= 1
        return i * i

    assert list(_bounded_map(work, range(50), 2)) == [i * i for i in range(50)]
    assert peak[0] <= 4
    assert list(_bounded_map(work, [], 2)) == []


def test_read_template_streams_layers_with_different_boxes(tmp_path):
    """層ごとに外接矩形が違っても、全層の外接矩形で切り出した同じ大きさの画像になる（層ごとに展開 → 切り出し → 捨てる）。"""
    H, W = SMALL.pixels_y, SMALL.pixels_x
    layers = []
    for i in range(4):
        im = np.zeros((H, W), bool)
        if i != 2:                                          # 層 2 は空
            im[100 + 10 * i:110 + 10 * i, 200 + 30 * i:220 + 30 * i] = True
        layers.append(im)
    write_sl1(tmp_path / "t.sl1", "t", layers)
    tpl = read_template(str(tmp_path / "t.sl1"), "p", (0, 0), threads=2)
    assert tpl.crop == (100, 200, 140, 310) and tpl.layers[2] is None
    for i in (0, 1, 3):
        assert tpl.layers[i].shape == (40, 110) and np.array_equal(tpl.layers[i], layers[i][100:140, 200:310])


def test_template_outline_and_copy_clearance():
    from sla_autoprep.prep.composite import check_copy_clearance, template_outline
    # 型（SMALL の中央付近）: 本体 20 × 10 画素（層 2〜3）、サポート 4 × 4 画素（層 0〜1。mirror_x なので列が小さい = +x 側）
    H, W = 10, 30
    body = np.zeros((H, W), bool)
    body[:, 10:30] = True
    sup = np.zeros((H, W), bool)
    sup[3:7, 0:4] = True
    mk = lambda layers, crop: Template(key="k", path="", n_layers=len(layers), center_mm=(SMALL.width_mm / 2, SMALL.height_mm / 2), crop=crop,
                                       layers=layers, config_ini="", config_json=None, prusaslicer_ini="")
    ws = mk([sup, sup, body, body], (251, 561, 261, 591))
    bs = mk([body[:, 10:30], body[:, 10:30]], (251, 571, 261, 591))      # bodies の型は本体だけの切り出し（crop が違う）
    px, py = SMALL.px_x_mm, SMALL.px_y_mm
    # 層 2 以降 = 本体だけ: 輪郭は画素の中心を通る（20 × 10 画素なら 19 × 9 画素分）ので、縦横とも max(px, py)/2 = 0.012 mm 広げる（安全側）。
    # 中心は列 580.5 / 行 255.5 の画素中心（mirror_x: x = (W − col − 0.5) px、y = (H − row − 0.5) py）
    o = template_outline(ws, SMALL, 2)
    e = max(px, py) / 2
    assert o.area == pytest.approx((19 * px + 2 * e) * (9 * py + 2 * e), rel=1e-3)
    xc = (1152 - 580.5 - 0.5) * px - SMALL.width_mm / 2
    yc = (512 - 255.5 - 0.5) * py - SMALL.height_mm / 2
    assert yc == pytest.approx(0.0, abs=1e-9)
    assert o.bounds == pytest.approx((xc - 9.5 * px - e, yc - 4.5 * py - e, xc + 9.5 * px + e, yc + 4.5 * py + e), abs=1e-6)
    # 層 0 以降 = サポート込み: +x 側へ 4 + 6（隙間）画素広がる
    o0 = template_outline(ws, SMALL, 0)
    assert o0.bounds[2] == pytest.approx(o.bounds[2] + 10 * px, abs=1e-6) and o0.bounds[0] == pytest.approx(o.bounds[0], abs=1e-6)
    assert template_outline(mk([np.zeros((H, W), bool)], (0, 0, H, W)), SMALL, 0) is None
    # コピー同士の距離: B の本体を A のサポートから 42 画素（0.798 mm）離す → OK、2 画素（0.038 mm）→ NG
    items = [dict(name="A", key="k", drow=0, dcol=0), dict(name="B", key="k", drow=0, dcol=-(31 + 40))]
    r = check_copy_clearance({"k": ws}, {"k": bs}, items, SMALL, 0.75, {"k": 0})
    assert r["violations"] == [] and r["min_mm"] == pytest.approx(42 * px, abs=1e-3) and r["nearest"] == ["A", "B"] and r["pairs_checked"] == 2
    items[1]["dcol"] = -31
    r2 = check_copy_clearance({"k": ws}, {"k": bs}, items, SMALL, 0.75, {"k": 0})
    # B のサポート込みの投影には B の本体も入るので、B → A（本体どうし 12 画素）も違反になる
    assert r2["violations"] == [dict(a="A", b="B", distance_mm=round(2 * px, 3)), dict(a="B", b="A", distance_mm=round(12 * px, 3))]
    # 外形の層を 2 以降にするとサポートは見ない（本体どうし 12 画素）
    r3 = check_copy_clearance({"k": ws}, {"k": bs}, items, SMALL, 0.75, {"k": 2})
    assert r3["min_mm"] == pytest.approx(12 * px, abs=1e-3)
