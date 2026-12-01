# sla-autoprep 実行環境
#   - PrusaSlicer 2.9.6 Linux 版（Flathub の公式 flatpak から取り出したもの。2.9.0 以降 Linux の公式配布は Flathub のみで、
#     GitHub の releases/tag/version_2.9.6 には Windows (.exe/.zip) と macOS (.dmg) しかない）
#   - UVtools 7.0.1 Linux 版（UVtools_linux-x64_v7.0.1.zip、.NET 自己完結）
#   - Python 3 + numpy / opencv / trimesh / shapely など（+ trimesh が必要とする scipy / networkx）
#
# 使い方: docker/build.sh でビルド、docker/run.sh <コマンド> で作業ディレクトリを /work にマウントして実行。

# ---------------------------------------------------------------- 1. 取得ステージ
FROM ubuntu:24.04 AS fetch
ARG DEBIAN_FRONTEND=noninteractive
# Flathub の app/com.prusa3d.PrusaSlicer/x86_64/stable。版が変わっていたらこのコミットに合わせる（2.9.6 = 2026-06-25）
ARG PRUSASLICER_VERSION=2.9.6
ARG PRUSASLICER_FLATPAK_COMMIT=bf3534e4ffc688bbaf625206f27f9333b1b8820d3425dae19d3083b47e08ce79
ARG PRUSASLICER_RUNTIME=org.gnome.Platform/x86_64/50
ARG UVTOOLS_VERSION=7.0.1
ARG UVTOOLS_URL=https://github.com/sn4k3/UVtools/releases/download/v7.0.1/UVtools_linux-x64_v7.0.1.zip

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl unzip flatpak patchelf \
    && rm -rf /var/lib/apt/lists/*

# PrusaSlicer: flatpak の中身（/app と runtime の /usr 相当）を取り出す。コンテナ内では bwrap（flatpak run）が使えないので
# 実行ファイルの interpreter と rpath を runtime 側に書き換えて直接起動する。
RUN flatpak remote-add --if-not-exists --system flathub https://dl.flathub.org/repo/flathub.flatpakrepo \
    && flatpak install -y --system --noninteractive --no-related flathub com.prusa3d.PrusaSlicer//stable \
    && ver="$(flatpak info com.prusa3d.PrusaSlicer | sed -n 's/^ *Version: *//p')" \
    && if [ "$ver" != "$PRUSASLICER_VERSION" ]; then \
         echo "Flathub stable is $ver, pinning to commit $PRUSASLICER_FLATPAK_COMMIT"; \
         flatpak update -y --system --noninteractive --no-related --commit="$PRUSASLICER_FLATPAK_COMMIT" com.prusa3d.PrusaSlicer//stable; \
       fi \
    && ver="$(flatpak info com.prusa3d.PrusaSlicer | sed -n 's/^ *Version: *//p')" \
    && test "$ver" = "$PRUSASLICER_VERSION" \
    && flatpak info com.prusa3d.PrusaSlicer | tee /opt/prusaslicer-flatpak-info.txt \
    && mkdir -p /opt/prusaslicer /opt/prusaslicer-runtime \
    && cp -a /var/lib/flatpak/app/com.prusa3d.PrusaSlicer/x86_64/stable/active/files/. /opt/prusaslicer/ \
    && cp -a /var/lib/flatpak/runtime/${PRUSASLICER_RUNTIME}/active/files/. /opt/prusaslicer-runtime/ \
    && rm -rf /var/lib/flatpak \
    && rm -rf /opt/prusaslicer-runtime/share/locale /opt/prusaslicer-runtime/share/doc /opt/prusaslicer-runtime/share/man \
              /opt/prusaslicer-runtime/share/icons /opt/prusaslicer-runtime/share/help /opt/prusaslicer-runtime/lib/debug \
    && patchelf --set-interpreter /opt/prusaslicer-runtime/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2 \
                --force-rpath --set-rpath /opt/prusaslicer/lib:/opt/prusaslicer-runtime/lib/x86_64-linux-gnu \
                /opt/prusaslicer/bin/prusa-slicer \
    && /opt/prusaslicer/bin/prusa-slicer --help-sla | grep -q support-tree-type

# UVtools 7.0.1（.NET 自己完結。libcvextern.so は OpenCV を静的リンク済みで、追加の apt 依存は不要だった）
RUN mkdir -p /opt/uvtools && curl -fsSL -o /tmp/uvtools.zip "$UVTOOLS_URL" \
    && unzip -q /tmp/uvtools.zip -d /opt/uvtools && rm /tmp/uvtools.zip \
    && chmod +x /opt/uvtools/UVtoolsCmd /opt/uvtools/UVtools

# ---------------------------------------------------------------- 2. 実行イメージ
FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
# libicu74 は UVtoolsCmd（.NET）に必須（無いと "Couldn't find a valid ICU package" で落ちる）。libfontconfig1 は SkiaSharp 用。
# unzip / curl は tests/test_upload.py がプリンタ側のスクリプトを手元で動かすのに使う（アップロード自体は WSL 側で行う）。
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-venv python3-pip libicu74 libfontconfig1 unzip curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=fetch /opt/prusaslicer /opt/prusaslicer
COPY --from=fetch /opt/prusaslicer-runtime /opt/prusaslicer-runtime
COPY --from=fetch /opt/prusaslicer-flatpak-info.txt /opt/prusaslicer-flatpak-info.txt
COPY --from=fetch /opt/uvtools /opt/uvtools

# PrusaSlicer は runtime 側の glibc で動くので、ラッパーで環境変数だけ整える（LD_LIBRARY_PATH は使わない: 他のプログラムが壊れる）
COPY prusa-slicer.sh /usr/local/bin/prusa-slicer
RUN chmod +x /usr/local/bin/prusa-slicer

# Python: 本体の依存（numpy、opencv、trimesh、shapely、rtree、manifold3d、mapbox_earcut）+ trimesh の graph engine（scipy / networkx が無いと footprint() が落ちる）+ pytest（tests/ をコンテナ内で回す）
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir \
        numpy opencv-python-headless trimesh shapely rtree manifold3d mapbox_earcut scipy networkx \
        pytest

ENV PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
    PRUSA_SLICER=/usr/local/bin/prusa-slicer \
    UVTOOLS_CMD=/opt/uvtools/UVtoolsCmd \
    LC_ALL=C.UTF-8 \
    LANG=C.UTF-8 \
    HOME=/tmp \
    DOTNET_CLI_TELEMETRY_OPTOUT=1

RUN mkdir -p /work && chmod 1777 /work /tmp
# 動作確認（ビルド時）: 版が合っていなければ失敗させる
RUN prusa-slicer --help-sla | grep -q support-tree-type \
    && test "$(prusa-slicer --help 2>/dev/null | head -1 | grep -o '2\.9\.6')" = "2.9.6" \
    && test "$("$UVTOOLS_CMD" --core-version)" = "7.0.1" \
    && "$UVTOOLS_CMD" print-formats | grep -q KlipperFile

WORKDIR /work
CMD ["bash"]
