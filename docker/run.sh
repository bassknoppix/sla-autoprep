#!/bin/sh
# 作業ディレクトリ（このスクリプトの 1 つ上）を /work にバインドマウントして、コンテナ内で任意のコマンドを実行する。
#   docker/run.sh                                 -> bash
#   docker/run.sh prusa-slicer --help-sla
#   docker/run.sh python -m sla_autoprep run --job /data/in/job.toml
#   docker/run.sh python -m pytest tests/
# ホストのユーザー ID で動かすので、生成ファイルはホストのユーザー所有になる。
#
# 入出力フォルダ（in/ と out/。例: Windows の C:\Users\<ユーザー名>\Documents\sla-autoprep）を /data にマウントする。
# 場所は環境変数 SLA_DATA_DIR → docker/local.env（git 管理外。見本 docker/local.env.example）の SLA_DATA_DIR の順で決める。
#   手元の既定にする: docker/local.env に SLA_DATA_DIR=/mnt/c/Users/<ユーザー名>/Documents/sla-autoprep と書く
#   その場で変える:   SLA_DATA_DIR=/path/to/sla-autoprep docker/run.sh ...
#   止める:           SLA_DATA_DIR= docker/run.sh ...   （空にする。どちらにも書いていないとき、ディレクトリが無いときもマウントしない）
# WSL 側の python3 -m sla_autoprep.upload も同じ順で /data の対応を決める（sla_autoprep/upload.py data_dir）。
# 追加のマウントなどは環境変数 SLA_EXTRA_DOCKER_ARGS に "-v /path:/io" のように入れる。
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# 環境変数が無ければ（空は「止める」の指定なので読まない）docker/local.env の SLA_DATA_DIR=…（最後の行、前後の引用符は外す）
if [ -z "${SLA_DATA_DIR+x}" ] && [ -f "$ROOT/docker/local.env" ]; then
    SLA_DATA_DIR="$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}SLA_DATA_DIR[[:space:]]*=[[:space:]]*//p' "$ROOT/docker/local.env" \
        | tail -n 1 | sed 's/[[:space:]]*$//; s/^"\(.*\)"$/\1/; s/^'"'"'\(.*\)'"'"'$/\1/')"
fi
: "${SLA_DATA_DIR=}"
DATA_DIR=""
if [ -n "$SLA_DATA_DIR" ]; then
    if [ -d "$SLA_DATA_DIR" ]; then
        DATA_DIR="$SLA_DATA_DIR"
    else
        echo "run.sh: 入出力フォルダ $SLA_DATA_DIR が無いので /data はマウントしない（SLA_DATA_DIR か docker/local.env で変更可）" >&2
    fi
fi
TTY=""
if [ -t 0 ] && [ -t 1 ]; then TTY="-it"; fi
exec docker run --rm $TTY \
    --user "$(id -u):$(id -g)" \
    -v "$ROOT:/work" -w /work \
    ${DATA_DIR:+-v "$DATA_DIR:/data"} \
    $SLA_EXTRA_DOCKER_ARGS \
    sla-autoprep:latest "$@"
