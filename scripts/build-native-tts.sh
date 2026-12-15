#!/bin/sh
set -eu

project_dir=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
model_dir=${1:-"$project_dir/models"}
mkdir -p "$model_dir"
build_dir=$(mktemp -d "$model_dir/.native-tts.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT

/usr/bin/swiftc -O -module-cache-path "$build_dir/cache" \
  -o "$build_dir/webcall-native-tts" "$project_dir/scripts/native-tts.swift"
mv -f -- "$build_dir/webcall-native-tts" "$model_dir/webcall-native-tts"
