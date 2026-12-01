#!/bin/bash
# python -m sla_autoprep run（コンテナ）→ 検査 OK のプレートをプリンタへアップロードして展開（WSL 側の python3 -m sla_autoprep.upload）。
#   docker/run_and_upload.sh --job /data/in/job.toml
#   docker/run_and_upload.sh --job /data/in/job.toml --replace              # 同名のフォルダを置き換える
#   docker/run_and_upload.sh --job /data/in/job.toml --subdir "" --replace  # gcodes 直下へ置き換え
# upload の引数（--replace / --dry-run / --subdir / --host / --config）はそのまま書けば upload に回す（それ以外は run へ）。
# -- の後ろはすべて upload の引数（従来の書き方。--subdir "" --replace を -- の後ろに書いても同じ）。
# 生成（数分かかる）の前に、プリンタに同じジョブのプレートのフォルダ（<ベース名>_p<番号>）があるかを確かめ（upload --precheck）、
# --replace なしで同名がある、または置き換えるフォルダを印刷中なら生成を始めずに止める。ssh で接続できないときは警告して生成は続ける。
# ssh はコンテナではなく WSL 側で使う（~/.ssh/config の Host sla-printer。config/upload.toml）。
# /data のマウント元は run.sh と upload が同じ順で決める（環境変数 SLA_DATA_DIR → docker/local.env）。
# run の最後の行「[job] … → <まとめ>_summary.json」からまとめを取り、検査 OK のプレートの zip だけ送る（NG のプレートは zip が無い）。
# 終了コード: 事前確認で止めたらそのコード、run が 0 以外ならそれ（OK のプレートは送る）、run が 0 なら upload の終了コード。
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
run_args=()
up_args=()
pre_args=()
need_value() {
    if [ "$1" -lt 2 ]; then
        echo "run_and_upload: $2 に値が要る" >&2
        exit 2
    fi
}
while [ $# -gt 0 ]; do
    case $1 in
    --)
        shift
        up_args+=("$@")
        break
        ;;
    --replace|--dry-run)
        up_args+=("$1")
        ;;
    --subdir|--host|--config)
        need_value $# "$1"
        up_args+=("$1" "$2")
        shift
        ;;
    --subdir=*|--host=*|--config=*)
        up_args+=("$1")
        ;;
    --job|--out)
        need_value $# "$1"
        run_args+=("$1" "$2")
        pre_args+=("$1" "$2")
        shift
        ;;
    --job=*|--out=*)
        run_args+=("$1")
        pre_args+=("$1")
        ;;
    *)
        run_args+=("$1")
        ;;
    esac
    shift
done

if [ ${#pre_args[@]} -gt 0 ]; then
    (cd "$ROOT" && python3 -m sla_autoprep.upload --precheck "${pre_args[@]}" "${up_args[@]}")
    pre=$?
    case $pre in
    0) ;;
    3) echo "run_and_upload: プリンタの事前確認ができなかったが、生成は続ける（送るときにもう一度確かめる）" >&2 ;;
    *)
        echo "run_and_upload: 生成を始めずに止めた（終了コード $pre）" >&2
        exit "$pre"
        ;;
    esac
fi

log="$(mktemp)"
trap 'rm -f "$log"' EXIT

"$ROOT/docker/run.sh" python -m sla_autoprep run "${run_args[@]}" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}

summary="$(sed -n 's/^\[job\] .*→ \(.*_summary\.json\)$/\1/p' "$log" | tail -n 1)"
if [ -z "$summary" ]; then
    echo "run_and_upload: まとめ（*_summary.json）が出力に無いのでアップロードしない（run の終了コード $rc）" >&2
    exit $(( rc == 0 ? 1 : rc ))
fi
cd "$ROOT" && python3 -m sla_autoprep.upload --summary "$summary" "${up_args[@]}"
up=$?
if [ "$rc" -ne 0 ]; then
    exit "$rc"
fi
exit "$up"
