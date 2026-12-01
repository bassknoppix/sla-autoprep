#!/bin/sh
# PrusaSlicer 2.9.6（Flathub の flatpak から取り出した実行ファイル）のラッパー。
# 実行ファイル本体は /opt/prusaslicer/bin/prusa-slicer（interpreter / rpath を /opt/prusaslicer-runtime に向けて patchelf 済み）。
# resources は実行ファイルの位置から相対で探されるので、ここでは exec するだけ。
export GCONV_PATH=/opt/prusaslicer-runtime/lib/x86_64-linux-gnu/gconv
export LOCPATH=/opt/prusaslicer-runtime/lib/locale
: "${LC_ALL:=C.UTF-8}"; export LC_ALL
: "${HOME:=/tmp}"; export HOME
[ -w "$HOME" ] || export HOME=/tmp
exec /opt/prusaslicer/bin/prusa-slicer "$@"
