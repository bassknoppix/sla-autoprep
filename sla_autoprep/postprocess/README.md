# sla_autoprep.postprocess — Klipper (Mono) zip の後処理

UVtools が `UVtoolsCmd convert <job>.sl1 KlipperFile <job>.zip` で出した Klipper (Mono) zip を、
設定ファイル（TOML）どおりに加工して、同じ構造の zip を書き出す。現行の UVtools スクリプト
`ScriptCustomProcessing.cs`（作者の手元にある元実装。公開リポジトリには含めていない）と同じ順・同じ結果を、UVtools のスクリプト基盤を使わずに出すためのもの
（UVtoolsCmd 7.0.1 の `run` に `.cs` スクリプトを渡すと落ちるため）。

## 使い方

```sh
# コンテナ内（docker/run.sh）でも、numpy + opencv-python-headless が入った Python 3.11+ ならホストでも動く
python -m sla_autoprep.postprocess --config config/postprocess.toml in.zip out.zip
python -m sla_autoprep.postprocess --config config/postprocess.toml in.zip out.zip --summary out.json -j 16 -q
```

- `--config / -c`: 設定 TOML（必須）。`image.mask.path` の相対パスは TOML のあるディレクトリ基準。
- `--workers / -j`: 並列数（省略時は設定の `run.workers`、0 なら CPU 数）。
- `--erode N`: Erode の回数 [px]（省略時は設定の `[image.erode] iterations`。層の範囲は設定のまま、0 で Erode しない）。サポートの補正は prep 側なので、
  ふつうは `python -m sla_autoprep run --erode N` で両方に渡す。summary の `erode` に掛けた px と層の範囲を書く。
- `--summary`: 処理結果（層数、解像度、分割数、ヘッダの書き換え内容、所要時間など）を JSON で書く。省略時は標準出力に出す。
- 終了コード: 0 成功、1 処理エラー、2 設定エラー。出力は `out.zip.part` に書いてから rename するので途中で落ちても壊れた出力は残らない。

Python から: `from sla_autoprep.postprocess import load_config, run` → `run(in_zip, out_zip, load_config(path))` が `Summary` を返す。

## 入出力

- 入力: `.klipper`（空のマーカー）、`<name>.gcode`（1 個）、`1.png`〜`N.png`（1 始まり、8 bit グレー）、`preview*.png`。
  層 PNG は連番でなければエラー。gcode の層数（`;LAYER_START:n` の数）と PNG の枚数が違えばエラー。
- 出力: 同じ entry 名・同じ順序の zip（deflate）。加工しない層 PNG と preview、`.klipper` はバイトのまま複写。
- 改行コードは入力のまま（UVtools 7.0.1 Linux 版は LF、5.1.2 Windows 版の `reference.gcode` は CRLF）。
- 処理後の zip は UVtools で開ける（`UVtoolsCmd print-properties` が通り、層数・解像度が保たれる。下の「実データでの確認」）。

## 処理順と内容

層番号は 0 始まり（層 0 = `1.png`）。`end_layer = -1` は最終層。各ステップは `enabled = false` で止められる。

| 順 | ステップ | 設定 | 内容（ScriptCustomProcessing.cs との対応） |
|---|---|---|---|
| 1 | Erode | `[image.erode]` | 層 `start_layer`〜`end_layer` に 3×3 矩形カーネルで `iterations` 回収縮。`cv2.erode(..., borderType=BORDER_REFLECT_101)` ＝ `CvInvoke.Erode(..., BorderType.Reflect101)` |
| 2 | マスク乗算 | `[image.mask]` | 同じ層範囲に `path` のグレー画像を乗算。`cv2.multiply(img, mask, scale=1/255)` ＝ `CvInvoke.Multiply(mat, mask, mat, ByteScale)`。解像度が違えば `cv2.resize`（線形）＝ `CvInvoke.Resize` |
| 3 | 露光 | `[exposure]` | `M1400 S255 P<ms>;Exposure for Xs` を書き換え。`first_layer`（層 0 だけを `time_s`。節が無ければ無効）、`bottom_layers`（層 0〜`end_layer` を `time_s`）、`transition`（下の式）、`normal`（それ以外の層）。優先順は first_layer → bottom_layers / transition（どちらが勝つかは `overlap_priority`）→ normal |
| 4 | 待機 | `[[lift.ranges]]` の `wait_*` | 層範囲ごとに `G4 P<ms>;Wait after lift / before cure / after cure` を書き換え（無ければ挿入、0 なら削除。書かない項目は触らない。下の「リフト」） |
| 5 | リフト | `[lift]` | 層範囲ごとに `G1 Z<z> F<f>;Z Lift (1)` を「層の `;PositionZ` + `height_mm`」と `lift_speed` に、`G1 Z<z> F<f>;Retract (1)` の F を `retract_speed` に書き換える（Retract の Z は層の Z のまま）。現行スクリプトには無い（下の「リフト」） |
| 3.5 | 段階 Dilate | `[image.dilate]` | 層 `start_layer`〜`end_layer` に 3×3 矩形で膨張。回数は `end_layer` で 1、`start_layer` で `end-start+1`（スクリプトの `dilateEndLayer - i + 1`。最終層で切り詰める前の `end_layer` から数えるのもスクリプトと同じ） |
| 6 | M1400 分割 | `[thermal]` | `max_exposure_s` を超える `M1400 S<pwm> P<ms>` を等分し、間に `M1400 S0;LED off for cooling` と `G4 P<ms>;Wait Xs for cooling` を挿む。分割（`ceil`、余りを先頭から 1 ms ずつ）と行の書式は `gcode_thermal_slicer.py` / `reference-slice.gcode` と同一 |
| 7 | M73 / ヘッダ | `[gcode]` | 下の「判断した点」。リフトのモーター時間の増減も M73 R / PrintTime に足す |
| 8 | ラフト | `[first_layer_fill]` | 全層の論理和の外接矩形を `margin_mm` 広げた矩形（切れ目付き）を層 `layer`〜`layer+N−1`（コードの既定は 0.5 mm 分 = 層 0〜9、設定ファイルは `layers = 3` で層 0〜2）に OR で重ねる。**画像処理 1・2・3.5 の後**に行う。現行スクリプトには無い（下の「ラフト」） |
| 9 | 終了時の引き抜き | `[drain]` | 最終層の後、末尾の `PRINT_END` の直前に、加温したレジンから部品をゆっくり引き上げる行を入れる（時間は 7 の M73 / PrintTime に足す）。現行スクリプトには無い（下の「終了時の引き抜き」） |

画像の 1・2・3.5 は層ごとに独立なので、1 層につき erode → mask → dilate を 1 回の読み書きで済ませる
（スクリプトは Erode+Mask を全層に掛けてから Dilate を層 3〜19 に掛けるが、層ごとに見れば同じ順・同じ結果）。
層画像は `concurrent.futures.ProcessPoolExecutor` で並列に処理し、各ワーカーは zip から 1 層ずつ読んで PNG に戻す
（全層をメモリに載せない。ワーカー 1 つあたりの使用メモリは 11520×5120 の 8 bit 画像数枚分 ≒ 200〜300 MB）。

### 露光傾斜の式（`[exposure.transition]`）

`reference.gcode`（Chitubox Transition Layers = 10、底 120 s × 1 層、通常 16 s）の実測
層 0 = 120000 ms、層 1〜10 = 110550, 101090, 91640, 82180, 72730, 63270, 53820, 44360, 34910, 25450 ms、層 11 = 16000 ms
に一致する式は、傾斜層 `start_layer`〜`end_layer`（n 層）について

```
step   = (from_s - to_s) / (n + 1)
層 i   = from_s - (i - start_layer + 1) * step      を 0.01 s に四捨五入
```

つまり `from_s` は `start_layer` の 1 つ下の層、`to_s` は `end_layer` の 1 つ上の層の露光で、
傾斜層はその両端を含まない (n+1) 等分の内分点（120 → 16、10 層なら step = 104/11 = 9.4545 s）。
「層 1 から 10 層で 120 → 16 の等分（step = 104/10）」ではない。`tests/test_postprocess_gcode.py` で実測値との一致を確かめている。

現行は Chitubox が層 1〜10 に傾斜を付けた後、UVtools スクリプトが層 0〜2 を 120 s に上書きしていたので、既定は
`overlap_priority = "bottom"`（結果: 層 0〜2 = 120 s、層 3〜10 = 91.64 … 25.45 s、層 11 以降 = 16 s）。

### 層 0 だけの露光（`[exposure.first_layer]`）

設定ファイルの値: **層 0 = 120 s、層 1〜2 = 100 s、傾斜の `from_s` = 100 s**。`bottom_layers` は層 0〜`end_layer` を一律にするので、
層 0 だけ別の値にするための段を足した。

- `[exposure.first_layer]` の `time_s` を層 0（`1.png`）に当てる。`bottom_layers` / `transition`（`overlap_priority` に依らず）/ `normal` より優先する。
- 節が無ければ無効（従来どおり層 0 も `bottom_layers` などで決まる）。節があれば `enabled` の既定は true（`[drain]` と同じ流儀）。`time_s` は 0 より大きい値。
- 設定ファイルの結果（`overlap_priority = "bottom"`、傾斜 層 1〜10・`from_s` 100 → `to_s` 16）:
  層 0 = 120 s（8 分割）、層 1〜2 = 100 s（7 分割）、層 3〜10 = 77.09, 69.45, 61.82, 54.18, 46.55, 38.91, 31.27, 23.64 s、層 11 以降 = 16 s。
  傾斜の式は `from_s` を `start_layer` の 1 つ下（層 0）の露光として引く（step = 84/11 = 7.64 s）ので、層 2 → 3 は 100 → 77.09 s（3 段分）下がる。
  層 3 から 1 段ずつ下げたいなら `start_layer = 3` にする（層 3〜10 = 90.67 … 25.33 s、step = 84/9 = 9.33 s。未決定）。
- 分割（`[thermal]`）、M73 R、`;PrintTime:`、`estimated first layer printing time` は層ごとの増減から自動で追従する（コードは露光の段の追加だけ）。
- ヘッダ: UVtools の規則（下の「判断した点」）で `;BottomLayerCount:` = **1**（層 0 と露光が違う最初の層）、`;BottomExposureTime:` = 120（層 0）、
  `;ExposureTime:` = 16、`;Bottom*WaitTime*:` は層 0 の値になる。UVtools の表示でも層 1〜2 は「通常層」になる（`print-properties` の FirstNormalLayer = 層 1、
  100.01 s 表示は分割した区間ごとの丸め）。**Klipper はヘッダのコメントを読まず各層のコマンドで動くので造形には影響しない**（仕様として受け入れる）。

### リフト（`[lift]`）

**リフトは後処理が全層を明示的に決める。** PrusaSlicer 側の `faded_layers` や `config/printer.ini` の `printer_notes`
（`BottomLiftHeight_*` / `LiftHeight_*` / 速度）には依存しない。UVtools の printer_notes は底層／通常の 2 段しか表せず、
3 段（層 0 = 15 mm、層 1〜19 = 12 mm、層 20 以降 = 8 mm）が書けないため。

- 設定は `[[lift.ranges]]` の配列。各範囲は `start_layer` / `end_layer`（省略または -1 で最終層）/ `height_mm` / `lift_speed` / `retract_speed`（G1 の F 値 [mm/min]）。
  既定は上の 3 範囲（全層を覆う）。
- 書き換え: `G1 Z<z> F<f>;Z Lift (1)` → Z = 層の `;PositionZ:<z>mm` + `height_mm`、F = `lift_speed`。`G1 Z<z> F<f>;Retract (1)` → F = `retract_speed`（Z は元の表記のまま）。
  Z / F の書式は UVtools（C# float）と同じく末尾の 0 を落とす（`Z12.1`、`Z13`、`F10`）。
- 範囲が重なる設定は設定エラー（終了コード 2）。どの範囲にも入らない層があれば警告を出し、その層はリフトも待機も UVtools が書いた値（printer.ini 由来）のまま。
  2 段目リフト（`Z Lift (2)` / `Retract (2)`）のある入力、`;PositionZ` やリフト行の無い層は処理エラー（1 段リフトの入力だけを扱う）。
- 時間: 上昇 `height / lift_speed × 60` s、下降 `height / retract_speed × 60` s を層ごとに新旧で差し取り、露光・待機の増減と同じ経路で
  M73 の `R`（その層以降の合計）、`;PrintTime:`、末尾の `estimated printing time` / `estimated first layer printing time` に足す
  （UVtools の見積りも同じ式: 参考 gcode `reference_print.gcode`（実機の印刷データ。公開リポジトリには含めていない）で R(n) − R(n+1) = 露光 + 待機 + 180 s（層 0、15 mm）/ 96 s（層 1 以降、8 mm）を確認）。
  summary の `lift_layers_set`（書き換えた層数）と `lift_delta_s`（リフトの時間増減。`total_delta_s` に含まれる）に出す。
- **リフトの真の値は各層の `G1` 行。ヘッダは参考値。** `;BottomLiftHeight:` / `;LiftHeight:` / `;BottomLiftSpeed:` / `;LiftSpeed:` /
  `;RetractSpeed:` などは 2 段でしか表せないので触らない（UVtools が読み込み時に層から再計算する値でもある）。
  3 段目（層 1〜19 = 12 mm）はヘッダに現れないので、確認は gcode の層ブロックを見ること（`tests/test_e2e_slow.py` の `_lift_profile` が全層走査する）。
- **加速度**: 範囲ごとの `lift_acceleration` / `retract_acceleration`（`M204 S` の値 [mm/s²]。省略または 0 で入れない）。
  UVtools と同じく `M204 S<a>;Set acceleration` を `Z Lift (1)` / `Retract (1)` の直前に、直前に出した値と違うときだけ入れる（全層 S1 なら層 0 の最初のリフトの前に 1 行）。
  Klipper は M204 の値を再起動まで持ち越すので、指定しないと前の印刷の値か printer.cfg の `max_accel` で動く（PrusaSlicer 経由の入力は加速度 0 で UVtools が M204 を書かず、
  参考 gcode `reference_print` にも無かったが、過去の印刷データの大半は冒頭に `M204 S1` が 1 行）。加速度を指定する層の元の M204 は消して入れ直し、
  範囲外・加速度 0 の層の M204 は残してその値を引き継ぐ。時間の見積り（M73 / PrintTime）には加速度を入れない（F10 = 0.167 mm/s に S1 で達するのは 0.17 s）。
  ヘッダの `;LiftAcceleration:` などは触らない（0 のまま）。summary の `accel_lines`（入れた行数）。
- **待機**: 範囲ごとの `wait_after_lift_s`（上がりきった所 = `Z Lift (1)` の後）/
  `wait_before_cure_s`（下降の後、露光の前）/ `wait_after_cure_s`（露光の後）[s]。`G4 P<ms>;Wait after lift` などを置き換え、無ければ UVtools と同じ位置に挿入、
  0 なら行を消す（待たない）。**書かない項目は触らない**（UVtools が書いた値のまま。PrusaSlicer 経由の入力では printer.ini 由来の 0 / 0.5 / 0 s）。
  リフトと待機を同じ範囲で決める。旧形式の `[wait]` / `[wait.rest]` を書くと設定エラー（移行先を案内）。
  元の後処理スクリプトの値は 層 0〜19 = 5 / 30 / 10 s（`ScriptCustomProcessing.cs`）、層 20 以降 = 0.5 / 12 / 0.5 s（.goo ヘッダ）。いまの値は `config/postprocess.toml` を見る。
  `[lift] enabled = false` にすると待機も書き換えない（2 段リフトの入力は待機も含めて扱えない）。summary の `wait_layers_set` は待機を 1 つ以上書いた範囲の層数。

### ラフト（`[first_layer_fill]`）

PrusaSlicer のパッドをやめ（prep 側が `--pad-enable=0`）、後処理がラフトを作る。層 `layer`（既定 0 = `1.png`）から **N 層**（`layer`〜`layer+N−1`）の画像に、
同じラフト領域を **OR** で重ねる（元の画像にあるサポートの足＝細い柱の断面は残る）。節名 `[first_layer_fill]` は互換のため据え置き。

- N は `thickness_mm`（コードの既定 0.5）/ 層厚（gcode の `;LayerHeight:`、四捨五入、最低 1。0.05 mm なら 10 層）か、`layers`（設定ファイルは 3）のどちらか一方で指定（両方書くと設定エラー。
  `thickness_mm` を使うのに `;LayerHeight:` が無い gcode は処理エラー）。層数を超えるときは最終層までにして警告。
- **順序**: ラフトの OR は層ごとの画像処理（Erode → マスク → 段階 Dilate）の**後**に行う。ラフト層のうち層 3 以降には Erode＋マスク＋段階 Dilate が掛かるが、
  OR はその結果に対して行うので矩形の縁は 1 px 縮まず、切れ目の幅も保たれる（Dilate が切れ目を埋めることもない）。
  層ごとの非ラフト画素（サポートの足）は加工後の値（マスクで減光）のまま、ラフト部分は 255。
- ラフト層の露光・待機・リフトは変えない（`[exposure]` / `[lift]` の設定どおり。層 0〜19 は長い待機と 15 / 12 mm リフト）。

- ラフト領域 = 「すべてのサポートが乗る範囲」= **全層の画像の論理和（モデル＋サポートの投影）の外接矩形**を各辺 `margin_mm`（既定 5.0）
  広げ、表示領域の内側にクリップした矩形（`shape = "bbox"`。今はこれのみ）。
- mm → px は gcode の `MSLA_DISPLAY_VALIDATE ... PIXEL=0.019,0.024`（Saturn 4: 19×24 µm）で**縦横別**に換算し四捨五入（5 mm → X 263 px、Y 208 px）。
  PIXEL= が無い gcode はエラー。
- 切れ目（**全ラフト層**に入れる）: 幅 `cut_width_mm`（コードの既定 0.5、設定ファイルは 1.0）の帯を 1 本、矩形の端から端まで黒（未露光）にする。
  `cut_through_existing = true`（既定）なら OR の後に帯（矩形の X 範囲）の**全画素を 0** にする＝サポートの足も切る（造形に支障なしとの判断）。
  `false` ならラフト部分だけ切り、元の画素（足）は残す。どちらも帯は矩形の X 範囲だけで、矩形が帯と交わらなければ何もしない（警告）。`cut_axis = "x"`（既定）なら帯は
  X 方向（画像の長辺方向）に走る（幅は Y 方向: 1.0 / 0.024 = 41.7 → 42 px = 1.008 mm。0.5 mm なら 21 px = 0.504 mm）。`"y"` ならその逆（幅 1.0 / 0.019 → 53 px）。
  位置 `cut_position`: `"display_center"`（既定）= **印刷領域全体（表示領域 122.88 mm）の Y 中央 61.44 mm に固定**。
  `"rect_center"` = ベタ塗り矩形の中央（旧仕様）。帯が矩形と交わらなければ切れ目なし（警告を出し、矩形はそのまま塗る）。交わる場合は矩形の X 範囲で帯を黒にする（部分的に交わるなら交わる部分だけ）。
  丸め規則: 中央 = 表示の高さ px / 2（5120 / 2 = 2560、連続座標）または矩形の `(y0 + y1 + 1) / 2`、幅 px = 四捨五入（最低 1）、帯の開始 = `floor(中央 − 幅/2 + 0.5)`、帯 = [開始, 開始 + 幅)。
  Saturn 4 の既定（1.0 mm）では **行 2539〜2580（42 px）= 60.94〜61.94 mm、中心 61.44 mm**（0.5 mm のときは行 2550〜2570（21 px）= 61.20〜61.70 mm、中心 61.452 mm）。`cut_width_mm = 0` で切れ目なし。
- 処理の流れ: 1 パス目で全層（**入力画像**）の非 0 画素の外接矩形を並列に集め（`worker_layer_bbox`）、2 パス目（既存の画像処理）でラフト層を書くときに
  加工後の画像に OR して書き直す。zip の entry 順は変わらない。
  増分は summary の `seconds_fill`（実測: 529 層・32 並列で 8.6 s。大半が全層 PNG のデコード。下の「実データでの確認」）。
- summary の `first_layer_fill`（`layers`（N）、`layer_range`、`layer_height_mm`、`thickness_mm`（N × 層厚）、`bbox_px`、`margin_px`、`rect_px`、`rect_mm`、`size_mm`、`cut`（axis / position / applied / width_px / start_px / end_px / width_mm / start_mm / end_mm / center_mm。mm は表示座標）、
  `cut.through_existing` / `cut.removed_pixels`（切れ目で消した元画素＝足の合計）/ `cut.removed_pixels_per_layer`、
  `fill_pixels`（1 層あたりの塗り領域の画素数）、`added_pixels`（全ラフト層で増えた画素の合計 = 出力の非 0 − (入力の非 0 − 消した元画素)）、`added_pixels_per_layer`、`seconds`）と
  CLI の「ラフト 層 0〜9 (10 層 = 0.50 mm): 矩形 … 切れ目 …, 切れ目で消した元画素 N px（足）, 塗り … px/層 (追加 合計 … px)」行に出す。

**前提と暫定の決め**:
1. 切れ目はラフト層ではサポートの足ごと切る（`cut_through_existing = true`）。旧解釈（ラフト部分だけ切る）は `false` で残してある。
2. 外接矩形は入力画像（Erode / マスク / Dilate 前）で取る。Dilate で広がる最大 17 px（≒ 0.4 mm）は margin 5 mm に比べ無視できるとした。
3. 切れ目の幅・位置の丸めは px 単位の四捨五入（1.0 mm → 42 px = 1.008 mm、表示中央なら行 2539〜2580。0.5 mm → 21 px、行 2550〜2570）。
4. 全層が空（非 0 画素なし）のときは警告だけ出して塗らない。
5. ラフト層数は `thickness_mm / 層厚` を四捨五入（0.5 / 0.05 = 10）。ラフト層の露光・待機・リフトは他の設定のまま（ラフト専用の露光は設けていない）。
6. ラフト層にも Erode / マスク / 段階 Dilate を（設定どおり層 3 以降に）掛けた**後**で OR する。ラフトの縁を縮めない・切れ目を保つための順序で、
   サポートの足の加工（層 3〜9 のマスク減光・Dilate）は従来どおり。

### 終了時の引き抜き（`[drain]`）

印刷が終わったら、加温したレジンから部品を時間を掛けて引き抜き、部品に付いたレジンをできるだけ槽へ戻す。
試験用 gcode（入出力フォルダの `out/drain_test.gcode`。公開リポジトリには含めていない。プレートの下面を液面に置いて開始）で確認した動きをそのまま入れる。

- **入れる場所**: gcode 末尾の `PRINT_END` の直前（`;START_GCODE_END` の後）。`PRINT_END`（klipper-msla-macros `start_end.cfg`）は `TURN_OFF_HEATERS` でヒーターを切り、
  `G0 Z5 F1200`（10 mm/s）→ `PARK` で上げるので、その前に加温したまま済ませる（入れないと最終層の剥がしも液面からの引き抜きも 10 mm/s）。
- **動き**: 最終層で最後に指令した Z（`Retract (1)` = 層の Z）から、`distance_mm = resin_level_mm + resin_level_tol_mm + clear_margin_mm`（既定 30 + 5 + 5 = **40 mm**）を
  `step_mm`（0.5）ずつ `G1 Z<絶対> F<speed>`（F1 = 1 mm/min、1 回 30 s）で上げ、1 回ごとに `G4`（移動時間 × `pause_ratio` = 30 s）止める。
  最終層では部品の先端が FEP のすぐ上にあるので、**モデルの高さに依らず**この距離で先端が液面（最大 35 mm）を抜ける。最終層の剥がしも同じ F1 で行う（別の剥がし段は無い）。
  上げ切ったら `drip_s`（300 s）を `drip_chunk_s`（60 s）ごとの `G4` で止めて液を落とす。既定で **80 回 × (30 + 30 s) + 300 s = 5100 s（85 分）**。
  距離が `step_mm` で割り切れなければ最後の 1 回が短い。
- **書き方**: Z は**絶対座標**（最終層の Z に足した値。`G90` を明示し、`G91` は使わない＝中止しても相対モードが残らない）。先頭に `M1401`（UV LED 消灯、念のため）、
  `M204 S<acceleration>`（既定 S1、0 なら入れない）。1 mm を越えるたびに `M117 Drain <mm>/<距離>mm`（画面表示。Klipper は M117 の行をコメントごと表示するので
  コメントを付けない）と、`update_m73` なら `M73 P<最終層の P> R<残り分>` を出す。全体を `;DRAIN_START` 〜 `;DRAIN_END` で囲む。
  移動・停止を短く分けるのは、Klipper が出した移動・待機を最後まで実行するため（中止・一時停止は最大 30 s / 液切り中は 60 s 待つ）。
- **時間**: 引き抜きの時間を全層の M73 `R`、`;PrintTime:`、末尾の `estimated printing time` に足す（全層の後なので全層に同じ値。`estimated first layer printing time` は不変）。
  summary の `total_delta_s` に含み、内訳は `drain`（`start_z_mm` / `end_z_mm` / `distance_mm` / `steps` / `step_mm` / `last_step_mm` / `speed` / `move_ms` / `pause_ms` / `drip_s` / `total_ms` / `lines`、液面の設定値）。
  CLI に「引き抜き（PRINT_END の前）: Z… → Z…（40 mm = 80 回 × 0.5 mm を F1、1 回ごとに 30 s 停止）、液切り 300 s、計 85.0 分」。
- **エラー**（処理エラー＝そのプレートの zip は出ない）: 末尾に `PRINT_END` が無い（ヒーターを切る前に入れられない）、`;DRAIN_START` が既に入っている（二重に付けない）、
  上げ切った Z が `;MachineZ:` を超える。`;MachineZ:` が無ければ警告だけ。
- **設定**: 節が無ければ無効。有効にするなら液面の深さ `resin_level_mm` / `resin_level_tol_mm` は**設定ファイルに必ず書く**（無いと設定エラー。液量を変えたら直す）。
- ヒーターの設定は触らない（印刷中の値のまま。`PRINT_END` が切る）。UVtools で開いて保存し直すとこの行は消える（分割と同じ）。

## 設定項目（`config/postprocess.toml`）

「既定」はコードの既定値で、元の後処理スクリプト（ScriptCustomProcessing.cs の入力の既定値と定数）と、Chitubox が出した .goo のヘッダ値から取った。
設定ファイルで値を変えている項目は「由来」の列に書いた。
各項目の意味と根拠は TOML のコメントに書いてある。概要:

| 節 | 項目 | 既定 | 由来 |
|---|---|---|---|
| `image` | `enabled`, `png_compression` | true, 6 | 圧縮レベルは速度と容量の実測から（TOML のコメント） |
| `image.erode` | `start_layer`, `end_layer`, `iterations` | 3, -1, 1 | `ImageProcessStartLayer = 3`, `ErodeIterations = 1` |
| `image.mask` | `path`, `start_layer`, `end_layer` | mask_strength_0.4.png, 3, -1 | 現行の後処理で使っているマスク, 同上 |
| `image.dilate` | `start_layer`, `end_layer` | 3, 19 | `dilateStartLayer = 3`, `dilateEndLayer = 19` |
| `exposure` | `overlap_priority` | "bottom" | 現行の処理順 |
| `exposure.first_layer` | `enabled`, `time_s` | 節なし = 無効（節があれば true）, 120 | 設定ファイルでは有効、120（上の「層 0 だけの露光」） |
| `exposure.bottom_layers` | `end_layer`, `time_s` | 2, 120 | `ExposureEndLayer = 2`, `BottomExposureTime = 120`（設定ファイルの `time_s` は 100。層 0 は first_layer） |
| `exposure.transition` | `start_layer`, `end_layer`, `from_s`, `to_s` | 1, 10, 120, 16 | Chitubox Transition 10 層（reference.gcode 実測）。設定ファイルの `from_s` は 100 |
| `exposure.normal` | `time_s` | 16 | .goo ヘッダの通常露光（スクリプトは触っていない。下の注意） |
| `lift` | `enabled`, `[[lift.ranges]]` = `start_layer`, `end_layer`, `height_mm`, `lift_speed`, `retract_speed`, `lift_acceleration`, `retract_acceleration` | 層 0 = 15 / 層 1〜19 = 12 / 層 20〜-1 = 8 mm。上昇 / 下降の F と加速度は層 0〜19 が F10 / F10・S1 / S1、層 20 以降が F10 / F120・S1 / S25 | 15 / 8 mm と F10 は現行 .goo と参考 gcode。12 mm の 3 段目は新規（上の「リフト」） |
| `lift`（待機） | `[[lift.ranges]]` の `wait_after_lift_s`, `wait_before_cure_s`, `wait_after_cure_s` | 層 0〜19 = 5 / 30 / 10 s、層 20〜-1 = 0.5 / 24 / 0.5 s（省略 = 触らない） | 層 0〜19: `WaitTimeEndLayer = 19`, `WaitAfterLift/BeforeCure/AfterCure`。層 20 以降: .goo ヘッダの待機（スクリプトは触っていない。下の注意） |
| `first_layer_fill` | `layer`, `thickness_mm` / `layers`, `margin_mm`, `cut_width_mm`, `cut_axis`, `cut_position`, `cut_through_existing`, `shape` | 0, 0.5 / -, 5.0, 0.5, "x", "display_center", true, "bbox" | 設定ファイルは `layers = 3`、`cut_width_mm = 1.0`（上の「ラフト」） |
| `thermal` | `max_exposure_s`, `cooling_s` | 16, 16 | `MaxExposureTime = 16`, `CoolingTime = 16` |
| `drain` | `enabled`, `resin_level_mm`, `resin_level_tol_mm`, `clear_margin_mm`, `step_mm`, `speed`, `pause_ratio`, `drip_s`, `drip_chunk_s`, `acceleration` | true, 30, 5, 5, 0.5, 1, 1.0, 300, 60, 1 | 液面 30 ± 5、F1 ＋ 同じ時間停止。余裕・刻み・液切りは仮（試験で良好）。節が無ければ無効、液面の 2 項目は必須（上の「終了時の引き抜き」） |
| `gcode` | `update_header`, `update_m73` | true, true | 下の「判断した点」 |
| `run` | `workers` | 0（CPU 数） | |

**注意（`exposure.normal` と層 20 以降の待機）**: 現行スクリプトはこれらを設定しない。現行では Chitubox が通常露光 16 s と待機
12 / 0.5 / 0.5 s を入れていたからで、PrusaSlicer 経由の入力には PrusaSlicer の既定（露光 10 s）と `config/printer.ini` の
`printer_notes`（`WaitTimeBeforeCure_0.5` など）由来の値が入っている。「現行と同じ結果」にするためにここでそろえている。
printer.ini 側（`printer_notes` の `START_CUSTOM_VALUES`）でそろえるなら、`exposure.normal` は `enabled = false`、待機は層 20 以降の範囲から `wait_*` を消す。

## UVtools の gcode 書式の前提（7.0.1 の `KlipperFile.cs` / `GCodeBuilder.cs` を読んで確認。実例 `reference.gcode`、試作のプレートの zip）

- 層ブロックは `;LAYER_START:n` 〜 `;LAYER_END`（n は 0 始まりの連番）。ブロック間に空行が 1 つ。
- ブロック内の順: `M73 P<%> R<残り分>;Set print progress` → `M1451 F"<n>.png";Show image` → `G1 Z.. F..;Z Lift (1)`（2 段なら `(2)`）
  → `G4 P..;Wait after lift` → `G1 Z.. F..;Retract (1)` → `G4 P..;Wait before cure` → `M1400 S<pwm> P<ms>;Exposure for <s>s` → `G4 P..;Wait after cure`。
  **値が 0 の待機行は書かれない**（`GCodeBuilder.AppendWaitG4` は 0 を省く）ので、このツールは無い行を上の位置に挿入し、0 にするときは行を消す。
  `Wait after lift` はリフト行が無い層には挿入しない（UVtools も書かない）。
- 露光は層に 1 行の `M1400 S>0 P>0`。分割済みの gcode（M1400 が複数ある層）を露光ステップの入力にするとエラーにする。
- 時間は ms（`GCodeTimeUnit = Milliseconds`）、露光・待機は 0.01 s 単位に丸められる（`KlipperFile` の setter `MathF.Round(value, 2)`）。
  このツールも秒 → ms の変換で 0.01 s に四捨五入する。
- UVtools が zip を**読む**ときは、ヘッダの `;Key:Value` を読んだ後、層ごとの値を gcode から解析し直し
  （`GCodeBuilder.ParseLayersFromGCode`）、さらに全体値を層から再計算する（`FileFormat.UpdateGlobalPropertiesFromLayers`）。
  分割後の層は「M1400 の P の合計 = 露光」「冷却の G4 = Wait after cure に加算」と解釈される（下の実データで確認: 層 0 の
  WaitTimeAfterCure が 10 + 7×16 = 122 s と表示される）。**処理後の zip を UVtools で開いて保存し直すと、UVtools が gcode を
  作り直して分割が消える**（露光 120 s + 待機 122 s になる）ので、UVtools では見るだけにする。
- Klipper（プリンタ側）が読むのは先頭の `MSLA_DISPLAY_VALIDATE` / `SET_PRINT_STATS_INFO` / `PRINT_START` と各層のコマンド
  （`M1451`, `G1`, `G4`, `M1400`, `M73`, `SET_PRINT_STATS_INFO`, `BEFORE/AFTER_LAYER_CHANGE`）で、`;` のコメント行は読まないと**推定**
  している（Klipper 側のソースは未確認）。

## 判断した点

- **ヘッダのコメント値（`update_header`）は書き直す。** 対象は `;BottomLayerCount:`, `;BottomExposureTime:`, `;ExposureTime:`,
  `;Bottom/WaitTimeBeforeCure:`, `;Bottom/WaitTimeAfterCure:`, `;Bottom/WaitTimeAfterLift:`, `;PrintTime:` と末尾の
  `; estimated printing time`, `; estimated first layer printing time`。
  規則は UVtools が読み込み時に層から全体値を再計算する `UpdateGlobalPropertiesFromLayers` と同じにした
  （BottomLayerCount = 露光が層 0 と 0.01 s 超 違う最初の層番号、通常値 = 通常層のうち値 > 0 の最後の層、底値 = 値 > 0 の最初の層）。
  理由: UVtools はヘッダ値を信用せず層から計算し直すので、ヘッダは人が読むためのもの。古い値（PrusaSlicer の 15 s × 10 層など）を
  残すと処理内容と食い違って紛らわしく、UVtools の規則で書けば UVtools の表示と一致する（実データで一致を確認）。
  `[exposure.first_layer]` で層 0 だけ露光を変えると BottomLayerCount = 1、BottomExposureTime = 層 0 の値になる（層 1〜2 の 100 s は
  ヘッダに現れない）。Klipper はヘッダのコメントを読まないので造形には影響しない。仕様としてそのままにする（コードは変えない）。
  `;TransitionLayerCount:` は触らない（UVtools も読み込み時に再計算せず、このツールの傾斜は bottom の上書きで UVtools の
  Transition の定義と一致しないため、どの値を書いても嘘になる。未確認: UVtools がこの値を何かに使うか）。
- **M73 の残り時間 `R`（`update_m73`）は更新する。** UVtools の `R` は「その層以降の各層の印刷時間（露光 + 待機 + モーター移動の推定）の合計 [分]」
  （`GCodeBuilder.RebuildGCode` の `remainingPrintTimeSeconds`。`reference.gcode` で R(n) − R(n+1) = 露光 + 待機 + 180 s の移動と確認）。
  モーター移動の推定は再現せず、**元の `R` に、このツールが変えた露光・待機・冷却 [ms] とリフトのモーター時間（上の「リフト」）の
  層ごとの増減をその層以降で合計して足す**。
  `;PrintTime:` も合計の増減を足す（UVtools の PrintTime は層の合計 + 固定 300 s で、`reference.gcode` / 試作のプレートの zip の両方で
  PrintTime − R(0)×60 = 300 s）。`P`（進捗 %）は層番号由来なので触らない。
  Klipper が `R` を使うかは未確認（標準の Klipper の `M73` は `P` だけを見る。mSLA 版は未確認）。
- **PNG の圧縮レベルは 6**。1 だと出力 zip が 111 MB（入力 60 MB）、6 で 81 MB、時間は 23 → 25 s（32 並列）。マスク乗算で
  階調が付くぶん入力より大きくなるのは避けられない。
- **出力 zip の entry 順は入力と同じ**（`.klipper`, gcode, preview, 1.png …）。UVtools の `CanProcess` は `.klipper` と `.gcode` の存在だけを見る。
- `reference-slice.gcode` にある「全行の間の空行」は元スクリプトが text モードで読んだ行に `\n` を足した副産物なので再現しない
  （M1400 と冷却行の書式だけを合わせる。テストでは空行を無視して全行一致を確認）。

## 実データでの確認（2026-10-02、コンテナ、初期の試作（公開リポジトリには含めていない）で作ったダミー部品のプレートの SL1 → `UVtoolsCmd convert ... KlipperFile` → このツール）

- 入力: 529 層、11520×5120、Png8、60.1 MB（LF）。
- 処理: 32 並列で画像 526 層（層 0〜2 は無加工で複写）。所要 **約 23 s**（圧縮 1）/ **約 25 s**（圧縮 6、81 MB）。8 並列だと約 40 s。
- `UVtoolsCmd print-properties out.zip`: 成功。LayerCount 529、Resolution 11520×5120、LayerImageFormat Png8。
  BottomLayerCount 3、BottomExposureTime 120、ExposureTime 16、WaitTimeRepresentation `30/122/5s|12/0.5/0.5s`（122 = 10 + 冷却 7×16。上記）。
  層 3 の ExposureTime 表示は 91.62 s（gcode は 15274+15274+15273×4 = 91640 ms。UVtools が区間ごとに 0.01 s に丸めて足すため）。
- 層 0 の `M1400 S255 P120000` は `P15000` × 8 分割、間に `M1400 S0;LED off for cooling` / `G4 P16000;Wait 16.0s for cooling`。
  層 3（91640 ms）は 15274, 15274, 15273, 15273, 15273, 15273 の 6 分割（`gcode_thermal_slicer.py` と同一）。
- 露光: 層 0〜2 = 120 s、層 3〜10 = 91.64 … 25.45 s、層 11 以降 16 s。待機: 層 0〜19 = 30/10/5 s、層 20 以降 = 12/0.5/0.5 s。
- 層 0 の NonZeroPixelCount は入出力で同じ（無加工）。層 3 は 6092067 → 8363253（erode 1 → mask → dilate 17）。

### 実データでの確認（ラフト。切れ目は表示中央固定）

切れ目の帯（既定）: 行 2550〜2570 = 21 px = **61.20〜61.70 mm、中心 61.452 mm**（表示中央 61.44 mm）。矩形がこの帯と交わるときだけ、全ラフト層に入る。
検証はいずれも raw zip に後処理だけを掛け、同じ raw に `[first_layer_fill] enabled = false` で掛けた出力と比較した（ラフト層 = OR(画像処理後, 矩形マスク) が全層で一致、層 10 以降はバイト一致）。

- **パッド無し（prep の `--pad-enable=0`）のダミー 10 個**（526 層、block:2 knob:3 bracket_tilt:2 ring:3）:
  全層の論理和 bbox px (422, 1326, 11327, 4988) → 矩形 px X 159〜11519 × Y 1118〜5119 = **X 3.02〜218.88 mm × Y 26.83〜122.88 mm（215.86×96.05 mm）**（右端・下端は画面でクリップ）。
  **ラフト 層 0〜9（10 層 = 0.50 mm）、切れ目あり: 行 2550〜2570（21 px = 0.504 mm）が全 10 層で矩形の X 範囲で全列 0**、帯の中は画像処理後の元画素（サポートの足）だけ。
  塗り 45,228,141 px/層、追加 合計 361,944,735 px（層 0: 36,223,372 … 層 9: 36,718,196。層 3〜9 は Erode＋マスク＋Dilate 後に OR）。
  増分 `seconds_fill` **20.3 s**（後処理合計 33.8 s。ラフト無しの同じ raw は 25.3 s → 全体で +8.5 s。bbox 収集の並列パスと、ラフト層 10 枚の再エンコードが直列なのが内訳）。
- **切れ目で足ごと切る（`cut_through_existing = true`）の確認**:
  - パッド無しダミー（上と同じ raw）: 全 10 層で帯 行 2550〜2570 × 列 159〜11519 が**全列 0**、帯以外の矩形は全部 255。消した元画素 **0 px**（prep が中央帯を避けて配置しているので入力画像にも帯内の画素が無い）。増分 21.1 s（合計 34.6 s）。
  - 足が帯に掛かるケース（パッドありの raw、検証用 `cut_position = "rect_center"` → 帯 行 3904〜3924 = 93.70〜94.20 mm）: 全 10 層で帯が全列 0、**消した元画素 合計 887,009 px**（層 0〜2: 各 117,392 px＝入力の帯内画素と一致、層 3〜9: 81,116 → 72,335 px＝Erode＋マスク＋Dilate 後の足）。層 10（ラフト外）は帯内に 71,242 px の足が残る。
- **パッドありのダミー 10 個**（529 層）: 矩形 X 0〜218.88 × Y 65.02〜122.88 mm → 帯と交わらず切れ目なし＋警告「ラフト（層 0〜9）の矩形（Y 65.02〜122.88 mm）が切れ目の帯（61.20〜61.70 mm、2550〜2570 px）と交わらないので切れ目を入れない」。
  追加 合計 174,155,427 px、増分 25.7 s（合計 45.0 s。ラフト無し 29.9 s）。同じ raw に検証用 margin 10 mm を掛けると矩形 Y 60.00〜 となり全 10 層に行 2550〜2570 の切れ目（増分 22.0 s）。

## テスト

```sh
pytest tests/test_postprocess_gcode.py tests/test_postprocess_pipeline.py     # numpy, opencv-python-headless, pytest が要る
```

- 分割関数が元実装 `gcode_thermal_slicer.py` と同じ出力（元関数を import して比較）。元実装と `reference.gcode` / `reference-slice.gcode` は公開リポジトリには無い
  （場所は環境変数 `SLA_SNIPET_DIR` で指定し、未設定なら比較しない。参考 gcode のファイル名は `SLA_SNIPET_REF_GCODE` /
  `SLA_SNIPET_REF_SLICE_GCODE` で変えられ、既定 `reference.gcode` / `reference-slice.gcode`）。あれば比較テストが走り、無ければ skip。
- `reference.gcode` を分割すると `reference-slice.gcode` と全行一致（空行を除く）。傾斜の式が `reference.gcode` の実測を再現。
- 64×64 の合成 zip（25 層、CRLF と LF）で全処理を通し、層数・解像度・entry 順・改行コード、画像の収縮/マスク/膨張量、
  露光・待機・リフト・分割・M73・ヘッダを確認。全ステップ無効なら入力とバイト一致。
- 待機（`[[lift.ranges]]`）: 書いた項目だけ置き換え・挿入・削除し、書かない範囲・範囲外の層は不変、時間の増減が M73 R / PrintTime に入る。
  省略は None、負はエラー、旧 `[wait]` / `[wait.rest]` はエラー。既定の 3 範囲は移す前と同じ値。設定ファイルの範囲は層 0 から最終層まで隙間なく続き、各範囲に待機の 3 項目を明示してある。
- 層 0 だけの露光: `plan_exposures` で first_layer が bottom_layers / transition（`overlap_priority` の両方）/ normal より優先、節が無い・`enabled = false` なら従来と同じ計画、
  設定エラー（`time_s` ≤ 0、節でない書き方）。合成 zip で層 0 = 120 / 層 1〜2 = 100 s の分割数（8 / 7）とヘッダ（BottomLayerCount 1、BottomExposureTime 120）。
- リポジトリの `config/postprocess.toml`（`test_default_config_file_loads`）は**値を固定しない**。読めて検証を通ること、露光の 4 段が設定ファイルに明示してあること、
  整合性（`transition.from_s` = `bottom_layers.time_s`、`thermal.max_exposure_s` = `normal.time_s`、`config/rules.toml` とラフトの層数・切れ目の幅・向き・位置が一致）だけを見る。
  `tests/test_e2e_slow.py` の露光・分割・ヘッダ・時間の増減も、設定ファイルから `plan_exposures` で導出した期待値と比べる（設定を変えてもテストを直さなくてよい）。
- ラフト: 合成 zip（層 0 だけ小さい正方形）で、ラフト層数（thickness 0.5 / LayerHeight 0.05 = 10 層、`layers` 指定、両方指定はエラー）、層 N 以降の不変、切れ目が全ラフト層に入ること、
  Erode を層 0 から掛けても矩形が縮まず切れ目の幅が保たれること（OR が画像処理の後）、`cut_through_existing` true で帯内の元画素（足）が消え false で残ること、全層の論理和の外接矩形、非正方画素の縦横別換算（0.1 mm → 5 / 4 px）、画面へのクリップ、
  切れ目の幅と位置（`cut_axis` x / y、`cut_position` display_center / rect_center、表示中央の帯が矩形と交わらないときは切れ目なし＋警告、交わるときは矩形の X 範囲だけ）、
  OR で元の画素が残ること、`enabled = false` と `cut_width_mm = 0` を確認。
- リフト: 合成 zip（7 mm F70 / F100 → 15 / 12 / 8 mm F10）で Z と F、M73 R / PrintTime の増減、範囲外の層の不変と警告、
  範囲の重なり（設定エラー）、2 段目リフト（処理エラー）。参考 gcode `reference_print.gcode`（実機の印刷データ。公開リポジトリには含めていない。場所は環境変数 `SLA_REFERENCE_PRINT_GCODE`、既定 リポジトリ直下。無ければ skip）に既定を当てると
  層 1〜19 だけ 8 → 12 mm になり、R(0) と PrintTime が +912 s（48 s × 19）、他の行は不変。

- 引き抜き: 合成 gcode で、`PRINT_END` の直前に入ること、Z が最終層の Z から 0.5 mm 刻みの絶対座標（G91 なし）、停止と液切りの G4、1 mm ごとの M117（コメントなし）と
  減っていく M73 R、全層の M73 R と PrintTime・末尾の推定時間に 85 分、端数の最後の 1 回・停止 0・加速度 0・M73 なし、
  `PRINT_END` が無い／二重／`;MachineZ:` 超えのエラーと `;MachineZ:` 無しの警告、開始位置（最後に指令した Z、無ければ `;PositionZ`）、設定（節が無ければ無効、液面の 2 項目は必須、値の範囲）。
  合成 zip で出力 zip の gcode に入ること（CRLF のまま）。

## 未確認・注意

- Klipper（mSLA 版）が実際に読むコマンドと、`M73 R` の扱いは未確認（推定）。
- 末尾の `; estimated printing time` の書式（`02h49m` / `05m45s` / `26s`）は実例からの推定。
- リフトは `[lift]` で全層を書き換える（上の「リフト」）。ヘッダの `;BottomLiftHeight:` / `;LiftHeight:` / 速度は触らないので
  3 段目（層 1〜19 = 12 mm）はヘッダに現れない。リフトの真の値は各層の `G1` 行。
  Klipper（mSLA 版）が `G1 Z.. F..` の F をそのまま速度に使うかは未確認。加速度は `M204 S1` などを明示する（上の「リフト」）。
- 層 PNG が 8 bit グレー以外（UVtools の Png24 RGB-AA など）ならエラーにする。Klipper (Mono) では Png8 だった。
- 露光が 0 の層（`M1400` が無い層）は露光・待機の対象にできず警告を出す。UVtools の出力には無かった。
