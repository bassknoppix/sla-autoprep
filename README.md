# sla-autoprep

光造形（mSLA）3D プリンタ用のスライスデータを、STL から人手なしで作るツールです。

STL と個数を渡すと、部品をプレートに並べ、樹状サポートを付けてスライスし、結果を検査して、プリンタ用のファイルまで 1 コマンドで作ります。検査に通らなかったプレートはファイルを出しません。

![樹状サポートを付けたダミー部品](docs/prusaslicer_branching_test.png)

## できること

- **配置**: 部品どうしの間隔、プレート端の余白、露光面積の上限を守って自動で並べます。入りきらない分は次のプレートに回します。
- **サポート**: サポートを付ける位置を自前のルールで決めます。断面積あたりの本数、支えの無い下向き面を残さないこと、研磨で跡を消しにくい凹部を避けること、などです。サポートの形は PrusaSlicer の樹状（Branching）サポートです。
- **検査**: スライス結果の層画像を実際に測ります。サポートが計画どおりに立ったか、部品どうしが近すぎないか、空の層が無いか、などを確かめます。立たなかったサポートは位置を変えてやり直します。
- **後処理**: 露光時間、待機、リフト、ラフト、印刷終了時の引き抜きなどを設定ファイルどおりに書き込みます。
- **プリンタへの転送**（任意）: できたファイルを ssh でプリンタに送って展開します。印刷は開始しません。

処理の流れは次のとおりです。

```
STL ─▶ 配置とサポート位置の計画 ─▶ PrusaSlicer でスライス ─▶ 検査
    ─▶ UVtools でプリンタ形式に変換 ─▶ 後処理 ─▶ プリンタ用 zip とレポート
```

## 前提

- **プリンタ**: ELEGOO Saturn 4 の表示系（11520×5120 画素、218.88×122.88 mm）を Klipper 系のファームウェアで動かす機体を想定しています。出力は UVtools の Klipper (Mono) 形式の zip です。
- **実行環境**: Docker が動く Linux。WSL2 上の Docker で動作を確認しています。
- **外部プログラム**: PrusaSlicer 2.9.6 と UVtools 7.0.1 を使います。どちらも Docker イメージのビルド時に公式の配布元から取得するので、自分で入れる必要はありません。

別の機体で使う場合は、`config/printer.ini` と `config/postprocess.toml` を機体に合わせて書き換えてください。

> **安全上の注意**
>
> - 出力されるファイルは、Z 軸の移動、UV 露光、ヒーターで加温したままの長時間の動作（印刷終了時の引き抜き。既定で約 85 分）を含む gcode です。
> - 設定の既定値、特に `config/postprocess.toml` の露光・リフト・`[drain]`（引き抜き）と、マスク画像 `config/mask_strength_0.4.png` は作者の機体専用です。他の機体ではそのまま使わないでください。
> - 設定ファイルの数値（サポートの密度、間隔、露光時間など）は、作者の機体と樹脂で試した値です。造形の成功を保証するものではありません。
> - 検査に通ったファイルでも、印刷の前に UVtools などで中身を確かめてください。最初の印刷には立ち会ってください。
> - このツールの使用による機器の破損、樹脂や材料の損失、その他の損害について、作者は責任を負いません。

## はじめ方

イメージをビルドします（最初の 1 回だけ）。

```sh
docker/build.sh
```

ビルド済みのイメージは配布していません。各自でビルドしてください。イメージには PrusaSlicer、UVtools などのソフトウェアが含まれるので、イメージを再配布する場合は、それぞれのライセンスの義務を自分で満たしてください。

同梱のダミー部品で試します。

```sh
docker/run.sh python -m sla_autoprep run --out out/job samples/block.stl:2 samples/knob.stl:3
```

`ファイル名:個数` の形で部品を並べます。数分で `out/` に次のファイルができます。

| ファイル | 内容 |
|---|---|
| `job_p1.zip` | プリンタ用のファイル。プレートが複数なら `_p2`、`_p3` と続きます |
| `job_p1_report.md` | 検査の結果。サポートの本数、間隔、露光面積、使ったプログラムの版など |
| `job_summary.json` | ジョブ全体のまとめ。プレートごとの合否とファイルの場所 |
| `work/job/` | 中間ファイル。`--clean` を付けると最後に削除します |

検査に通らなかったプレートは zip を出さず、理由をレポートと画面に出します。全プレートが通ったときだけ終了コードが 0 になります。

## 自分の STL で使う

### 入出力フォルダを決める

STL を置くフォルダと結果を受け取るフォルダを用意し、その場所を `docker/local.env` に書きます。このフォルダはコンテナの中から `/data` として見えます。

```sh
cp docker/local.env.example docker/local.env
# docker/local.env を開いて SLA_DATA_DIR を書き換える
# 例: SLA_DATA_DIR=/mnt/c/Users/<ユーザー名>/Documents/sla-autoprep
```

```
<入出力フォルダ>/
├─ in/     STL とジョブ設定を置く
└─ out/    結果が出る
```

`docker/local.env` は git の管理外です。環境変数 `SLA_DATA_DIR` を指定すると、そちらが優先されます。

### ジョブ設定を書いて実行する

`in/` に STL と `job.toml` を置きます。書式の見本は `config/job.example.toml` です。

```toml
[job]
name = "myjob"        # 出力ファイルの名前

[[parts]]
file = "part_a.stl"
count = 20

[[parts]]
file = "part_b.stl"
count = 5
```

```sh
docker/run.sh python -m sla_autoprep run --job /data/in/job.toml
```

結果は `out/` に出ます。日本語のファイル名も使えます。

部品の向きは STL のまま使います。向きの調整は、このツールに渡す前に済ませてください。

### 主なオプション

| オプション | 意味 |
|---|---|
| `--job job.toml` | ジョブ設定を指定します |
| `--out DIR/NAME` | 出力先と名前を指定します。ジョブ設定の値より優先されます |
| `--rules FILE` | 配置・サポート・検査の設定。既定は `config/rules.toml` |
| `--postprocess FILE` | 後処理の設定。既定は `config/postprocess.toml` |
| `--erode N` | 層画像の輪郭を N 画素削ります（既定 1）。サポートは同じ分だけ太らせるので、細くなるのはモデルだけです |
| `--workers N` | 後処理の並列数。0 で CPU の数 |
| `--clean` | 中間ファイルを最後に削除します |

使っているプログラムの版は `docker/run.sh python -m sla_autoprep versions` で確認できます。

## 設定ファイル

| ファイル | 内容 |
|---|---|
| `config/rules.toml` | 部品の間隔、余白、露光面積の上限、サポートの密度と形、検査の許容差 |
| `config/postprocess.toml` | 露光時間、待機、リフト、ラフト、印刷終了時の引き抜き |
| `config/printer.ini` / `print.ini` | PrusaSlicer に渡すプリンタとスライスの設定 |
| `config/upload.toml` | プリンタへの転送先 |

各項目の意味は、設定ファイル内のコメントと次の文書に書いてあります。

- 配置・サポート・検査: [sla_autoprep/prep/README.md](sla_autoprep/prep/README.md)
- 後処理: [sla_autoprep/postprocess/README.md](sla_autoprep/postprocess/README.md)

## プリンタへ送る（任意）

Klipper と Moonraker が動いているプリンタへ、できた zip を ssh で送って展開できます。印刷は開始しません。

`~/.ssh/config` にプリンタを `sla-printer` という名前で登録し、パスワードなしで接続できるようにしておきます。

```
Host sla-printer
    HostName printer.local
    User <ユーザー名>
    IdentityFile ~/.ssh/<鍵ファイル>
```

作成から転送までを続けて行うには、次のコマンドを使います。

```sh
docker/run_and_upload.sh --job /data/in/job.toml
```

作成済みのジョブを送るだけなら、次のようにします。こちらはコンテナの外で動きます。

```sh
python3 -m sla_autoprep.upload --summary /data/out/job_summary.json
```

| オプション | 意味 |
|---|---|
| `--replace` | プリンタに同じ名前のフォルダがあるとき、置き換えます。付けなければ止まります |
| `--subdir DIR` | 置き場所のフォルダ。既定は `tests`（`gcodes/tests/<プレート名>/` に置きます） |
| `--dry-run` | 確認だけ行い、送りません |

印刷中または一時停止中のフォルダは、`--replace` を付けても置き換えません。転送先などの設定は `config/upload.toml` にあります。

## テスト

```sh
docker/run.sh python -m pytest tests/ -m "not slow"   # 速いテスト（約 3 分）
docker/run.sh python -m pytest tests/                 # 全部（PrusaSlicer と UVtools を実際に動かすテストを含む。約 15 分）
```

50 件ほどのテストが skip されますが、正常です。作者の手元にある旧スクリプトと結果を比べるテストで、そのスクリプトが無い環境では実行されません。

回帰テストは `config/` の値ではなく、テスト用に固定した `tests/data/rules_regression.toml` を読みます。`config/` の値を変えてもテストには影響しません。

## リポジトリの構成

| 場所 | 内容 |
|---|---|
| `sla_autoprep/prep/` | 配置、サポート位置の計画、スライス、検査 |
| `sla_autoprep/postprocess/` | プリンタ用 zip の後処理 |
| `sla_autoprep/pipeline/` | 全体を 1 コマンドにまとめる部分 |
| `sla_autoprep/upload.py` | プリンタへの転送 |
| `config/` | 設定ファイル |
| `docker/` | 実行環境のイメージと起動用のスクリプト |
| `tests/` | テスト |
| `samples/` | ダミー部品の STL と生成スクリプト（`make_samples.py`） |

## 文書やコメントの読み方

このリポジトリは、作者が自分の業務用に作ったものを公開したものです。モジュールごとの README やコメントには、設計の理由とダミー部品での試行の記録が残っています。読むときは次の点に注意してください。

- 実際の部品で試した記録は公開版から除いてあります。結果の例はダミー部品（`samples/`）のものです。
- 「仮」「暫定」と書かれた値や解釈は、まだ十分に検証していないものです。

## ライセンス

- `config/printer.ini` と `config/print.ini` 以外のファイル（自作のコード、文書、`samples/` のダミー部品、画像）は MIT ライセンスです（[LICENSE](LICENSE)）。
- `config/printer.ini` と `config/print.ini` の 2 つは、[UVtools](https://github.com/sn4k3/UVtools) に同梱されている PrusaSlicer 用プロファイルを改変したもので、AGPL-3.0 です。全文は [LICENSES/AGPL-3.0.txt](LICENSES/AGPL-3.0.txt) にあります。出典と改変点は各ファイルの冒頭に書いてあります。
- PrusaSlicer と UVtools（どちらも AGPL-3.0）は外部プログラムとして呼び出すだけで、このリポジトリには含めていません。

ELEGOO、Saturn、PrusaSlicer、UVtools、CHITUBOX、Klipper などの名称は、それぞれの権利者の商標です。本プロジェクトは ELEGOO、Prusa Research、UVtools、CHITUBOX、Klipper とは無関係で、これらの公認を受けたものではありません。
