"""スライスデータ（Klipper (Mono) zip）をプリンタへアップロードして展開する。WSL 側で実行する（標準ライブラリだけで動く）。

  python3 -m sla_autoprep.upload --summary /data/out/job_summary.json    # 検査 OK のプレートの zip をすべて
  python3 -m sla_autoprep.upload /mnt/c/Users/<ユーザー名>/Documents/sla-autoprep/out/job_p1.zip [--subdir DIR] [--replace]
  docker/run_and_upload.sh --job /data/in/job.toml                        # run（コンテナ）→ upload（WSL）
  python3 -m sla_autoprep.upload --precheck --job /data/in/job.toml [--replace]   # 生成の前の確認（run_and_upload.sh が使う）

置き方: <remote_dir>[/<subdir>]/<zip の名前（拡張子なし）>/ に zip を展開する（gcode・連番 PNG・.klipper。keep_zip なら zip も）。
1 枚ごとの手順:
  1. 手元で zip の中身を確かめる（gcode が 1 つ、gcode が参照する層画像がすべてある、フォルダや .. を含まない）
  2. プリンタで事前確認（置き場所・unzip の有無、同名のフォルダ、印刷中か、空き容量）
  3. rsync で staging へ送る
  4. プリンタで unzip -t → staging に展開 → ファイル数を確かめる → 置き場所へ mv
     （展開途中のフォルダは gcodes に現れない。同じファイルシステムなら mv は一瞬）
同名のフォルダがあれば止める（replace で置き換え。Moonraker の print_stats で印刷中・一時停止中か、状態が取れないときは置き換えない）。
ssh は ~/.ssh/config の Host（既定 sla-printer）を BatchMode で使う（パスワードを聞かない）。印刷は開始しない。

--summary に渡すまとめの中のパスはコンテナのパス（/data/…、/work/…）なので、docker/run.sh と同じ対応で WSL のパスに直す。
/data のマウント元は docker/run.sh と同じ順で決める: 環境変数 SLA_DATA_DIR → docker/local.env（git 管理外）の SLA_DATA_DIR → 無し。

--precheck: 生成（数分かかる）を始める前に、置き場所に同じジョブのプレートのフォルダ（<ベース名>_p<番号>）が
あるかを確かめる。ベース名は run と同じ規則（--out の最後の部分 → job.toml の [job] name → job.toml のファイル名）。
終了コード: 0 = 進めてよい（同名なし、または --replace で置き換えられる）、1 = 同名があり --replace なし、または置き換える
フォルダを印刷中・一時停止中、2 = 設定・引数のエラー、3 = 確かめられなかった（ssh で接続できない、印刷の状態が取れない）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import tomllib
import zipfile
from dataclasses import dataclass, field, fields
from pathlib import Path, PurePosixPath
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "upload.toml"
# 手元の設定（git 管理外。見本 docker/local.env.example）。docker/run.sh も同じファイルを読む
LOCAL_ENV = REPO_ROOT / "docker" / "local.env"
LAYER_REF = re.compile(r'^M1451\s+F"([^"]+)"', re.M)   # UVtools の Klipper gcode: M1451 F"1.png";Show image
FREE_MARGIN = 1.05                                       # 空き容量の判定: (zip ＋ 展開後) × これ


class UploadError(RuntimeError):
    pass


@dataclass
class UploadCfg:
    host: str = "sla-printer"
    remote_dir: str = "printer_data/gcodes"
    subdir: str = "tests"
    staging_dir: str = "printer_data/.sla_autoprep_staging"
    keep_zip: bool = True
    replace: bool = False
    moonraker_url: str = "http://localhost:7125"
    connect_timeout_s: int = 10


def load_config(path: str | os.PathLike | None = None) -> UploadCfg:
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.is_file():
        raise UploadError(f"設定ファイルが見つからない: {p}")
    with open(p, "rb") as f:
        raw = tomllib.load(f)
    unknown = set(raw) - {"upload"}
    if unknown:
        raise UploadError(f"{p.name}: 不明な節 {sorted(unknown)}（使えるのは [upload]）")
    sec = raw.get("upload", {})
    names = {f.name: f for f in fields(UploadCfg)}
    unknown = set(sec) - set(names)
    if unknown:
        raise UploadError(f"{p.name}: [upload] に不明な項目 {sorted(unknown)}")
    cfg = UploadCfg()
    for k, v in sec.items():
        want = type(getattr(cfg, k))
        if isinstance(v, bool) != (want is bool) or not isinstance(v, want):
            raise UploadError(f"{p.name}: upload.{k} は {want.__name__}: {v!r}")
        setattr(cfg, k, v)
    check_config(cfg)
    return cfg


def check_config(cfg: UploadCfg) -> None:
    if not cfg.host:
        raise UploadError("upload.host が空")
    for k in ("remote_dir", "staging_dir"):
        if not getattr(cfg, k).strip("/"):
            raise UploadError(f"upload.{k} が空")
    if cfg.subdir and (cfg.subdir.startswith("/") or ".." in PurePosixPath(cfg.subdir).parts):
        raise UploadError(f"upload.subdir は gcodes からの相対パス（/ で始めない、.. を含まない）: {cfg.subdir!r}")
    if cfg.connect_timeout_s < 1:
        raise UploadError("upload.connect_timeout_s は 1 以上")


# ----------------------------------------------------------------------------------------------- 入力

def read_local_env(path: str | os.PathLike | None = None) -> dict[str, str]:
    """docker/local.env（KEY=値。# で始まる行はコメント、先頭の export と値の前後の引用符は外す）を読む。無ければ空。
    同じ KEY が複数あれば最後の行（docker/run.sh の読み方と同じ）。"""
    p = Path(path) if path else LOCAL_ENV
    out: dict[str, str] = {}
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[len("export "):].strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k] = v
    return out


def data_dir() -> str:
    """/data のマウント元（docker/run.sh と同じ）: 環境変数 SLA_DATA_DIR（空でも優先。空 = マウントしない）→ docker/local.env → 空。"""
    if "SLA_DATA_DIR" in os.environ:
        return os.environ["SLA_DATA_DIR"]
    return read_local_env().get("SLA_DATA_DIR", "")


def host_path(p: str | os.PathLike) -> Path:
    """コンテナのパス（/data/…、/work/…）を WSL のパスに直す（docker/run.sh のマウントと同じ対応）。それ以外はそのまま。"""
    s = str(p)
    for prefix, base in (("/data", data_dir()), ("/work", str(REPO_ROOT))):
        if base and (s == prefix or s.startswith(prefix + "/")):
            return Path(base + s[len(prefix):])
    return Path(s)


def zips_from_summary(path: str | os.PathLike) -> tuple[list[Path], list[str]]:
    """まとめ（<job>_summary.json）から検査 OK のプレートの zip を返す。2 つ目は送らないプレートの説明。"""
    p = host_path(path)
    if not p.is_file():
        raise UploadError(f"まとめが見つからない: {p}")
    with open(p, encoding="utf8") as f:
        d = json.load(f)
    zips, skipped = [], []
    for pl in d.get("plates", []):
        name = pl.get("plate") or "?"
        if pl.get("ok") and pl.get("output_zip"):
            zips.append(host_path(pl["output_zip"]))
        else:
            skipped.append(f"{name}: {pl.get('stage') or 'NG'}（zip なし）")
    if d.get("error"):
        skipped.append(f"ジョブ: {d['error']}")
    return zips, skipped


@dataclass
class ZipCheck:
    path: Path
    name: str                      # 置き場所のフォルダ名（zip の名前から拡張子を除いたもの）
    files: int                     # zip の中のファイル数
    gcode: str
    layers: int                    # gcode が参照する層画像の数
    zip_bytes: int
    unpacked_bytes: int


def inspect_zip(path: str | os.PathLike) -> ZipCheck:
    """プリンタ用 zip の中身を確かめる。直下だけのファイル、gcode が 1 つ、gcode が参照する層画像がすべてある。"""
    p = Path(path)
    if not p.is_file():
        raise UploadError(f"zip が見つからない: {p}")
    if p.suffix.lower() != ".zip":
        raise UploadError(f"zip ではない: {p.name}")
    try:
        with zipfile.ZipFile(p) as z:
            infos = [i for i in z.infolist() if not i.is_dir()]
            bad = [i.filename for i in z.infolist() if "/" in i.filename.rstrip("/") or i.is_dir() or i.filename.startswith(("/", ".."))]
            if bad:
                raise UploadError(f"{p.name}: zip の中にフォルダやパス付きの名前がある（Klipper zip は直下だけ）: {bad[:3]}")
            names = {i.filename for i in infos}
            gcodes = sorted(n for n in names if n.lower().endswith(".gcode"))
            if len(gcodes) != 1:
                raise UploadError(f"{p.name}: gcode が 1 つではない: {gcodes}")
            text = z.read(gcodes[0]).decode("utf8", "replace")
    except zipfile.BadZipFile as e:
        raise UploadError(f"{p.name}: zip として読めない: {e}") from None
    refs = list(dict.fromkeys(LAYER_REF.findall(text)))
    if not refs:
        raise UploadError(f"{p.name}: gcode に層画像の参照（M1451 F\"…\"）が無い")
    missing = [r for r in refs if r not in names]
    if missing:
        raise UploadError(f"{p.name}: gcode が参照する層画像が zip に無い（{len(missing)} 枚）: {missing[:3]}")
    return ZipCheck(path=p, name=p.stem, files=len(infos), gcode=gcodes[0], layers=len(refs),
                    zip_bytes=p.stat().st_size, unpacked_bytes=sum(i.file_size for i in infos))


# ----------------------------------------------------------------------------------------------- プリンタ側

# プリンタ上で sh -c で動かす（Debian の dash で動く POSIX sh。標準入力は使わない）。
# 引数: mode root rel staging moonraker replace keep_zip expect gcode settle
#   check:   置き場所と unzip の有無、同名のフォルダ、印刷の状態、空き容量を key=value で返す（staging を作る）
#   plates:  rel = [subdir/]<ベース名>。置き場所にある <ベース名>_p<番号> のフォルダを 1 つ 1 行 "plate=<印刷の状態> <フォルダ名>" で返す
#            （生成の前の事前確認。zip に関わる引数は使わない）
#   install: staging の zip を検査・展開して置き場所へ mv し、Moonraker の metascan でメタデータを作らせる。
#            失敗したら staging の zip と展開途中のものを消す
# 印刷の状態: print_stats.filename（gcodes からの相対）が rel の下で state が printing / paused なら busy。取れなければ unknown。
# 置き換えの待ち（settle 秒）: Moonraker は gcodes の外へ移されたフォルダを 1 秒後（INOTIFY_MOVE_TIME）に削除として処理し、
#   そのパスのメタデータと監視を消す。1 秒以内に同じ名前の新しいフォルダを入れると新しい方のメタデータと監視が消える（実測）。
REMOTE_SH = r'''set -eu
mode=$1 root=$2 rel=$3 staging=$4 moonraker=$5 replace=$6 keep_zip=$7 expect=$8 gcode=$9 settle=${10}
name=${rel##*/}
dest=$root/$rel
zip=$staging/$name.zip
die() { echo "error=$*"; exit 3; }
print_state() {
    target=${1:-$rel}
    curl -s -m 5 "$moonraker/printer/objects/query?print_stats=state,filename" 2>/dev/null | python3 -c "
import json, sys
rel = sys.argv[1]
try:
    s = json.load(sys.stdin)['result']['status']['print_stats']
except Exception:
    print('unknown')
else:
    f = s.get('filename') or ''
    print('busy' if s.get('state') in ('printing', 'paused') and (f == rel or f.startswith(rel + '/')) else 'idle')
" "$target" 2>/dev/null || echo unknown
}
metascan() {
    python3 -c "
import json, sys, urllib.parse, urllib.request
base, fn = sys.argv[1], sys.argv[2]
try:
    req = urllib.request.Request(base + '/server/files/metascan?filename=' + urllib.parse.quote(fn), method='POST')
    m = json.load(urllib.request.urlopen(req, timeout=120))['result']
    print('meta=ok')
    print('meta_layers=%s' % m.get('layer_count'))
    print('meta_time=%s' % m.get('estimated_time'))
except Exception as e:
    print('meta=%s: %s' % (type(e).__name__, e))
" "$moonraker" "$rel/$gcode" </dev/null 2>/dev/null || echo "meta=python3 で失敗"
}
[ -d "$root" ] || die "置き場所が無い: $root"
case $mode in
check)
    command -v unzip >/dev/null || die "プリンタに unzip が無い"
    mkdir -p "$staging"
    if [ -e "$dest" ]; then echo exists=1; else echo exists=0; fi
    echo "print=$(print_state)"
    echo "free_kb=$(df -Pk "$staging" | awk 'NR == 2 {print $4}')"
    ;;
plates)
    case $rel in */*) pre=${rel%/*}/ ;; *) pre= ;; esac
    for d in "${dest%/*}/${name}_p"*; do
        [ -d "$d" ] || continue
        k=${d##*/}
        n=${k#"${name}_p"}
        case $n in ''|*[!0-9]*) continue ;; esac
        echo "plate=$(print_state "$pre$k") $k"
    done
    ;;
install)
    [ -f "$zip" ] || die "送った zip が無い: $zip"
    tmp=$staging/$name.tmp.$$
    old=
    trap 'rm -rf "$tmp" "$zip"' EXIT
    unzip -tq "$zip" </dev/null >/dev/null 2>&1 || die "zip の検査（unzip -t）で失敗: $zip"
    mkdir "$tmp"
    unzip -q "$zip" -d "$tmp" </dev/null || die "展開に失敗: $zip"
    n=$(find "$tmp" -type f | wc -l)
    [ "$n" -eq "$expect" ] || die "展開したファイル数が合わない: $n（zip の中は $expect）"
    [ -f "$tmp/$gcode" ] || die "展開したフォルダに gcode が無い: $gcode"
    if [ "$keep_zip" = 1 ]; then mv "$zip" "$tmp/$name.zip"; else rm -f "$zip"; fi
    chmod 755 "$tmp"
    find "$tmp" -type f -exec chmod 644 {} +
    mkdir -p "${dest%/*}"
    if [ -e "$dest" ]; then
        [ "$replace" = 1 ] || die "同名のフォルダがある: $dest"
        st=$(print_state)
        [ "$st" = idle ] || die "置き換えない（印刷の状態: $st）: $dest"
        old=$staging/$name.old.$$
        mv "$dest" "$old"
        sleep "$settle"
    fi
    if ! mv "$tmp" "$dest"; then
        [ -z "$old" ] || mv "$old" "$dest"
        die "置き場所へ移せない: $dest"
    fi
    [ -z "$old" ] || rm -rf "$old"
    echo "installed=$dest"
    echo "files=$(find "$dest" -type f | wc -l)"
    metascan
    ;;
*)
    die "不明な mode: $mode"
    ;;
esac
'''
REPLACE_SETTLE_S = 2      # 置き換えで古いフォルダを退避してから新しいフォルダを入れるまでの待ち（Moonraker の INOTIFY_MOVE_TIME 1 秒 ＋ 余裕）

Runner = Callable[[list[str]], subprocess.CompletedProcess]


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdin=subprocess.DEVNULL, text=True, capture_output=True)


def _kv(out: str) -> dict[str, str]:
    d = {}
    for line in out.splitlines():
        k, sep, v = line.partition("=")
        if sep:
            d[k.strip()] = v.strip()
    return d


@dataclass
class UploadResult:
    zip: str
    dest: str | None = None
    ok: bool = False
    replaced: bool = False
    files: int | None = None
    layers: int | None = None
    bytes: int | None = None
    seconds: float = 0.0
    error: str | None = None
    dry_run: bool = False
    meta_layers: int | None = None          # Moonraker の metascan が読んだ層数（gcode の層数と照合）
    meta_time_s: float | None = None        # 同 推定時間
    warnings: list[str] = field(default_factory=list)


@dataclass
class Uploader:
    cfg: UploadCfg
    runner: Runner = _default_runner
    settle_s: float = REPLACE_SETTLE_S

    def ssh_base(self) -> list[str]:
        return ["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={self.cfg.connect_timeout_s}", self.cfg.host]

    def rel(self, name: str) -> str:
        return f"{self.cfg.subdir.strip('/')}/{name}" if self.cfg.subdir.strip("/") else name

    def _run_remote(self, mode: str, rel: str, expect: str = "0", gcode: str = "-") -> str:
        """プリンタで REMOTE_SH を動かして標準出力を返す。失敗（error= の行、終了コード ≠ 0）は UploadError。"""
        args = [mode, self.cfg.remote_dir.rstrip("/"), rel, self.cfg.staging_dir.rstrip("/"),
                self.cfg.moonraker_url.rstrip("/"), "1" if self.cfg.replace else "0", "1" if self.cfg.keep_zip else "0",
                expect, gcode, f"{self.settle_s:g}"]
        cmd = self.ssh_base() + [" ".join(shlex.quote(a) for a in ["sh", "-c", REMOTE_SH, "sh", *args])]
        r = self.runner(cmd)
        kv = _kv(r.stdout or "")
        if r.returncode != 0 or "error" in kv:
            msg = kv.get("error") or (r.stderr or "").strip() or f"終了コード {r.returncode}"
            if r.returncode == 255:
                msg = f"ssh で接続できない（{self.cfg.host}）: {msg}"
            raise UploadError(msg)
        return r.stdout or ""

    def remote(self, mode: str, zc: ZipCheck) -> dict[str, str]:
        return _kv(self._run_remote(mode, self.rel(zc.name), str(zc.files), zc.gcode))

    def existing_plates(self, base: str) -> list[tuple[str, str]]:
        """置き場所にある <base>_p<番号> のフォルダ（フォルダ名, 印刷の状態 idle / busy / unknown）を番号順に。"""
        found = []
        for line in self._run_remote("plates", self.rel(base)).splitlines():
            k, sep, v = line.partition("=")
            if k == "plate" and sep:
                state, _, folder = v.partition(" ")
                found.append((folder, state))
        return sorted(found, key=lambda t: int(t[0].rpartition("_p")[2]))

    def send(self, zc: ZipCheck) -> None:
        ssh_e = " ".join(shlex.quote(a) for a in self.ssh_base()[:-1])
        dst = f"{self.cfg.host}:{self.cfg.staging_dir.rstrip('/')}/{zc.name}.zip"
        r = self.runner(["rsync", "--partial", "--times", "--protect-args", "-e", ssh_e, str(zc.path), dst])
        if r.returncode != 0:
            raise UploadError(f"rsync で失敗（終了コード {r.returncode}）: {(r.stderr or '').strip()}")

    def upload(self, path: str | os.PathLike, dry_run: bool = False) -> UploadResult:
        t0 = time.perf_counter()
        res = UploadResult(zip=str(path), dry_run=dry_run)
        try:
            zc = inspect_zip(path)
            res.layers, res.bytes = zc.layers, zc.zip_bytes
            res.dest = f"{self.cfg.remote_dir.rstrip('/')}/{self.rel(zc.name)}"
            pre = self.remote("check", zc)
            exists = pre.get("exists") == "1"
            if exists and not self.cfg.replace:
                raise UploadError(f"同名のフォルダがある: {res.dest}（置き換えるなら --replace）")
            if exists and pre.get("print") != "idle":
                raise UploadError(f"置き換えない（印刷の状態: {pre.get('print')}）: {res.dest}")
            need_kb = (zc.zip_bytes + zc.unpacked_bytes) * FREE_MARGIN / 1024
            free_kb = int(pre["free_kb"]) if pre.get("free_kb", "").isdigit() else 0
            if free_kb < need_kb:
                raise UploadError(f"プリンタの空き容量が足りない: 空き {free_kb / 1024:.0f} MB、要る {need_kb / 1024:.0f} MB")
            res.replaced = exists
            if dry_run:
                res.ok = True
                return res
            self.send(zc)
            kv = self.remote("install", zc)
            res.files = int(kv["files"]) if kv.get("files", "").isdigit() else None
            res.ok = True
            meta = kv.get("meta", "")
            if meta != "ok":
                res.warnings.append(f"Moonraker のメタデータを作れなかった（印刷はできるが、一覧の層数・推定時間・サムネイルが出ない）: {meta}")
            else:
                res.meta_layers = int(kv["meta_layers"]) if kv.get("meta_layers", "").isdigit() else None
                try:
                    res.meta_time_s = float(kv.get("meta_time", ""))
                except ValueError:
                    pass
                if res.meta_layers != zc.layers:
                    res.warnings.append(f"Moonraker が読んだ層数 {res.meta_layers} が gcode の層画像の数 {zc.layers} と違う")
        except UploadError as e:
            res.error = str(e)
        finally:
            res.seconds = time.perf_counter() - t0
        return res


# ----------------------------------------------------------------------------------------------- 生成の前の事前確認

def job_base_name(job: str | None = None, out: str | None = None) -> str:
    """run と同じ規則でジョブのベース名（プレートは <ベース名>_p<番号>）を決める: --out の最後の部分 → job.toml の [job] name
    → job.toml のファイル名（sla_autoprep/pipeline/job.py の load_job / job_from_args と同じ。pipeline は numpy を読み込むので使わない）。"""
    if out:
        name = PurePosixPath(out).name
        if not name or name in (".", ".."):
            raise UploadError(f"--out は出力ディレクトリ＋ベース名（例 out/job）: {out!r}")
        return name
    if not job:
        raise UploadError("--precheck には --job か --out が要る")
    p = host_path(job)
    if not p.is_file():
        raise UploadError(f"ジョブ設定が見つからない: {p}")
    try:
        with open(p, "rb") as f:
            sec = tomllib.load(f).get("job", {})
    except tomllib.TOMLDecodeError as e:
        raise UploadError(f"{p.name}: TOML として読めない: {e}") from None
    return str((sec.get("name") if isinstance(sec, dict) else None) or p.stem)


def precheck(u: Uploader, base: str) -> int:
    """生成の前に、置き場所に同じジョブのプレートのフォルダがあるか確かめる（終了コードはモジュールの説明のとおり）。"""
    where = f"{u.cfg.host}:{u.cfg.remote_dir.rstrip('/')}/{u.rel(base)}_p*"
    try:
        found = u.existing_plates(base)
    except UploadError as e:
        print(f"[upload] 事前確認できない（{where}）: {e}", flush=True)
        return 3
    if not found:
        print(f"[upload] 事前確認 OK: 同名のフォルダなし（{where}）", flush=True)
        return 0
    names = ", ".join(f for f, _ in found)
    if not u.cfg.replace:
        print(f"[upload] NG: 同名のフォルダがある: {names}（{where}。置き換えるなら --replace）", flush=True)
        return 1
    busy = [f for f, st in found if st == "busy"]
    if busy:
        print(f"[upload] NG: 印刷中・一時停止中なので置き換えられない: {', '.join(busy)}（{where}）", flush=True)
        return 1
    unknown = [f for f, st in found if st != "idle"]
    if unknown:
        print(f"[upload] 事前確認できない: 印刷の状態が取れない（置き換えるときにもう一度確かめる）: {', '.join(unknown)}", flush=True)
        return 3
    print(f"[upload] 事前確認 OK: 同名のフォルダを置き換える: {names}（{where}）", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m sla_autoprep.upload", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zips", nargs="*", help="プリンタ用 zip（<job>_p1.zip。コンテナのパス /data/… も可）")
    ap.add_argument("--summary", help="まとめ <job>_summary.json（検査 OK のプレートの zip をすべて送る）")
    ap.add_argument("--config", help=f"設定ファイル（既定 {DEFAULT_CONFIG.relative_to(REPO_ROOT)}）")
    ap.add_argument("--host", help="~/.ssh/config の Host 名（設定の upload.host より優先）")
    ap.add_argument("--subdir", help="gcodes の下のフォルダ（既定は設定の upload.subdir = tests。空文字で直下）")
    ap.add_argument("--replace", action="store_true", help="同名のフォルダを置き換える（印刷中は置き換えない）")
    ap.add_argument("--dry-run", action="store_true", help="zip の確認とプリンタの事前確認だけ行い、送らない")
    ap.add_argument("--precheck", action="store_true",
                    help="生成の前の確認: 置き場所に同じジョブのプレートのフォルダがあるか（--job か --out でジョブを指定。zip は送らない）")
    ap.add_argument("--job", help="--precheck: ジョブ設定 TOML（run の --job と同じ。コンテナのパス /data/… も可）")
    ap.add_argument("--out", help="--precheck: 出力ディレクトリ＋ベース名（run の --out と同じ。--job の name より優先）")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
        if a.host:
            cfg.host = a.host
        if a.subdir is not None:
            cfg.subdir = a.subdir
        if a.replace:
            cfg.replace = True
        check_config(cfg)
        if a.precheck:
            if a.zips or a.summary:
                raise UploadError("--precheck と zip / --summary は同時に使えない")
            base = job_base_name(a.job, a.out)
        elif a.job or a.out:
            raise UploadError("--job / --out は --precheck と一緒に使う")
        zips = [host_path(z) for z in a.zips]
        if a.summary:
            more, skipped = zips_from_summary(a.summary)
            for s in skipped:
                print(f"[upload] 送らない: {s}", flush=True)
            zips += more
    except UploadError as e:
        print(f"[upload] 設定エラー: {e}", file=sys.stderr)
        return 2
    if a.precheck:
        return precheck(Uploader(cfg), base)
    if not zips:
        print("[upload] 送る zip が無い", file=sys.stderr)
        return 1
    up = Uploader(cfg)
    results = []
    for z in zips:
        print(f"[upload] {z.name} → {cfg.host}:{cfg.remote_dir.rstrip('/')}/{up.rel(z.stem)}/{'（確認だけ）' if a.dry_run else ''}", flush=True)
        r = up.upload(z, dry_run=a.dry_run)
        results.append(r)
        if not r.ok:
            print(f"[upload] NG: {z.name}: {r.error}", flush=True)
        elif r.dry_run:
            print(f"[upload] 確認 OK: {z.name}（{r.layers} 層、{r.bytes / 1e6:.1f} MB{'、置き換え' if r.replaced else ''}）", flush=True)
        else:
            meta = f"、Moonraker {r.meta_layers} 層・推定 {r.meta_time_s / 3600:.1f} h" if r.meta_time_s is not None else ""
            print(f"[upload] OK: {r.dest}/（{r.files} ファイル、{r.layers} 層、{r.bytes / 1e6:.1f} MB、"
                  f"{r.seconds:.0f} 秒{'、置き換えた' if r.replaced else ''}{meta}）", flush=True)
        for w in r.warnings:
            print(f"[upload] 警告: {z.name}: {w}", flush=True)
    n_ok = sum(r.ok for r in results)
    print(f"[upload] {n_ok}/{len(results)} 件 {'確認' if a.dry_run else 'アップロード'} OK", flush=True)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
