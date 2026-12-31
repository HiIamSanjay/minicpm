#!/usr/bin/env bash
# Downloads (resumable) and checksum-verifies the MiniCPM-o 4.5 GGUF files. QUANT=Q4_K_M|Q6_K|Q8_0...
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
QUANT="${QUANT:-Q8_0}"; REPO=openbmb/MiniCPM-o-4_5-gguf; DEST=models/MiniCPM-o-4_5-gguf
FILES=(MiniCPM-o-4_5-$QUANT.gguf vision/MiniCPM-o-4_5-vision-F16.gguf audio/MiniCPM-o-4_5-audio-F16.gguf
 tts/MiniCPM-o-4_5-tts-F16.gguf tts/MiniCPM-o-4_5-projector-F16.gguf
 token2wav-gguf/{encoder,flow_extra,flow_matching,hifigan2,prompt_cache}.gguf)
SUMS=$(curl -fsSL -m 30 "https://huggingface.co/api/models/$REPO/tree/main?recursive=true" |
  python3 -I -c 'import json,sys
for f in json.load(sys.stdin):
    if f.get("lfs"): print(f["lfs"]["oid"], f["path"])')
get(){ local f=$1 out="$DEST/$1" sum
  sum=$(awk -v p="$f" '$2==p{print $1}' <<<"$SUMS"); mkdir -p "$(dirname "$out")"
  [ -f "$out" ] && { echo "have $f"; return; }
  curl -fsSL --retry 5 --retry-delay 3 -C - -o "$out.part" "https://huggingface.co/$REPO/resolve/main/$f"
  echo "$sum  $out.part" | sha256sum -c --quiet - || { rm -f "$out.part"; echo "BAD CHECKSUM $f"; return 1; }
  mv "$out.part" "$out"; echo "ok $f"; }
pids=(); for f in "${FILES[@]}"; do get "$f" & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; [ $rc = 0 ] && echo ALL_DONE; exit $rc
