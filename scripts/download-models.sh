#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p models
model=sherpa-onnx-streaming-zipformer-small-ctc-zh-int8-2025-04-01
scratch=$(mktemp -d models/.download.XXXXXX)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM

valid() {
    [ -f "$1" ] && [ "$(shasum -a 256 "$1" | cut -d ' ' -f 1)" = "$2" ]
}

download() {
    url=$1
    target=$2
    expected=$3
    if valid "$target" "$expected"; then
        return
    fi
    curl --fail --location --retry 2 --connect-timeout 15 "$url" -o "$scratch/file"
    if ! valid "$scratch/file" "$expected"; then
        printf >&2 'Model checksum mismatch: %s\n' "$target"
        exit 1
    fi
    mv "$scratch/file" "$target"
}

case "${1:-}" in
    --fusion)
        mkdir -p models/fireredchat-turn
        base="${HF_ENDPOINT:-https://huggingface.co}/FireRedTeam/FireRedChat-turn-detector/resolve/1a53b21"
        download "$base/chinese_best_model_q8.onnx" models/fireredchat-turn/chinese_best_model_q8.onnx e0738b2d2f8cf17ee75fc8ac8a36f2b0a9dcb29f288387df4ab7554f0c3f6317
        download "$base/tokenizer/tokenizer.json" models/fireredchat-turn/tokenizer.json bf1b59b7b11c95f194f51708d918eea378e09d05f84c0e1656dc5180e8117088
        exit
        ;;
    "") ;;
    *) printf >&2 'Usage: %s [--fusion]\n' "$0"; exit 2 ;;
esac

download https://raw.githubusercontent.com/snakers4/silero-vad/5cd7945676eb32225748052e2e6a0580e4686a08/src/silero_vad/data/silero_vad.onnx models/silero-vad.onnx 1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3
download https://raw.githubusercontent.com/pipecat-ai/pipecat/1e9aed1bf2bea867c41260bda059b60cccd268e1/src/pipecat/audio/turn/smart_turn/data/smart-turn-v3.2-cpu.onnx models/smart-turn-v3.2-cpu.onnx 2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f
download "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$model.tar.bz2" models/zipformer-ctc.tar.bz2 b3b309f7ce4a737195fcc6963ea19b0653a7d3401580af5ae0d3e284cbb71f0b
if ! valid "models/$model/model.int8.onnx" 68c9c943840f7d9cf3e8a4970ba50f404feb5277f611fa82b7e72267786fa84a ||
   ! valid "models/$model/tokens.txt" 6fed8c6c248516f38e7faa19404b57413e8ce259f1cbc1fa4aebc86eac32fdfd; then
    tar -xf models/zipformer-ctc.tar.bz2 -C "$scratch" "$model/model.int8.onnx" "$model/tokens.txt"
    mkdir -p "models/$model"
    mv "$scratch/$model/model.int8.onnx" "$scratch/$model/tokens.txt" "models/$model/"
fi
