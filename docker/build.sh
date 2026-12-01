#!/bin/sh
# イメージをビルドする。使い方: docker/build.sh [docker build の追加引数...]
set -e
cd "$(dirname "$0")"
exec docker build -t sla-autoprep:latest "$@" .
