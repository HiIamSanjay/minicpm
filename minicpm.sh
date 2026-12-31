#!/usr/bin/env bash
# MiniCPM-o 4.5, fully local.   ./minicpm.sh start | stop | status | logs
# Optional: QUANT=Q4_K_M ./minicpm.sh start   (smaller model; run QUANT=Q4_K_M ./download_models.sh first)
set -euo pipefail
ROOT="$(dirname "$(readlink -f "$0")")"; DEMO="$ROOT/MiniCPM-o-Demo"; PY="$DEMO/.venv/base/bin/python"
QUANT="${QUANT:-Q8_0}"; PORT="${PORT:-8006}"; WPORT=22400; CPORT=19080; RUN="$DEMO/tmp"; URL="http://localhost:$PORT"
mkdir -p "$RUN"

alive(){ # pidfile, script name: true only if that pid is still our process
  local p; p=$(cat "$1" 2>/dev/null) || return 1
  [ -n "$p" ] && [ "$(readlink "/proc/$p/cwd" 2>/dev/null)" = "$DEMO" ] && tr '\0' ' ' <"/proc/$p/cmdline" | grep -q "$2"; }

stop(){
  local p kids=""
  if alive "$RUN/gateway.pid" gateway.py; then kill "$(cat "$RUN/gateway.pid")"; fi
  if alive "$RUN/worker.pid" worker.py; then
    p=$(cat "$RUN/worker.pid"); kids=$(pgrep -P "$p" -f build/bin/llama-server || true); kill "$p"
    for _ in $(seq 20); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done; kill -9 "$p" 2>/dev/null || true
    for k in $kids; do kill "$k" 2>/dev/null || true; done
    for k in $kids; do for _ in $(seq 20); do kill -0 "$k" 2>/dev/null || break; sleep 0.5; done; kill -9 "$k" 2>/dev/null || true; done
  fi
  rm -f "$RUN/gateway.pid" "$RUN/worker.pid"; echo "Stopped."; }

start(){
  if alive "$RUN/gateway.pid" gateway.py && alive "$RUN/worker.pid" worker.py; then echo "Already running: $URL"; return; fi
  stop >/dev/null
  for p in "$PORT" $WPORT $CPORT; do
    if ss -ltnH "sport = :$p" | grep -q .; then echo "Port $p is used by another program."; exit 1; fi; done
  # Stop early with a clear message if something else is using the GPU memory this needs.
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "${NGL:-99}" -ge 99 ] && [ "$QUANT" = Q8_0 ] && [ "$free" -lt 14800 ]; then
    echo "Only ${free} MB of GPU memory is free; about 14800 MB is needed. Close other GPU programs first:"
    nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader | cut -c1-150; exit 1; fi
  [ -f "$ROOT/models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-$QUANT.gguf" ] || { echo "Model missing. Run: QUANT=$QUANT ./download_models.sh"; exit 1; }
  # Regenerated on every start so the folder can be moved.
  "$PY" - "$ROOT" "$QUANT" "$PORT" "$WPORT" "$CPORT" "${CTX:-8192}" "${NGL:-99}" <<'P'
import json,sys
root,q,port,wport,cport,ctx,ngl=sys.argv[1:]
c=json.load(open(f"{root}/MiniCPM-o-Demo/config.example.json"))
c["backend"]="cpp"
c["service"].update(gateway_port=int(port),worker_base_port=int(wport),num_workers=1)
c["audio"]["ref_audio_path"]=f"{root}/MiniCPM-o-Demo/assets/ref_audio/ref_minicpm_signature.wav"  # engine needs an absolute path
c["recording"]={"enabled":False}   # upstream default saves every chat and image to disk
c["cpp_backend"]={"llamacpp_root":f"{root}/engine","model_dir":f"{root}/models/MiniCPM-o-4_5-gguf",
  "llm_model":f"MiniCPM-o-4_5-{q}.gguf","cpp_server_port":int(cport),"ctx_size":int(ctx),"n_gpu_layers":int(ngl)}
json.dump(c,open(f"{root}/MiniCPM-o-Demo/config.json","w"),indent=2)
P
  cd "$DEMO"; export PYTHONPATH=. LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64"  # ignore ROS and other CUDA versions
  setsid nohup env CUDA_VISIBLE_DEVICES=0 "$PY" worker.py --host 127.0.0.1 --port $WPORT --gpu-id 0 >"$RUN/worker.log" 2>&1 </dev/null & echo $! >"$RUN/worker.pid"
  echo "Loading the model onto the GPU..."
  for i in $(seq 180); do
    curl -s -m 2 "http://127.0.0.1:$WPORT/health" | grep -Eq '"model_loaded": ?true' && break
    alive "$RUN/worker.pid" worker.py || [ "$i" -lt 3 ] || { echo "Worker failed:"; tail -20 "$RUN/worker.log"; exit 1; }
    [ "$i" = 180 ] && { echo "Timed out:"; tail -20 "$RUN/worker.log"; stop; exit 1; }
    sleep 1; done
  setsid nohup "$PY" gateway.py --host 127.0.0.1 --port "$PORT" --workers 127.0.0.1:$WPORT --http --lang en >"$RUN/gateway.log" 2>&1 </dev/null & echo $! >"$RUN/gateway.pid"
  for i in $(seq 30); do curl -sf -m 2 "$URL/health" >/dev/null && { echo "Ready: $URL"; echo "Chat with images: $URL/turnbased"; return; }; sleep 1; done
  echo "Web app failed:"; tail -20 "$RUN/gateway.log"; exit 1; }

case "${1:-start}" in
  start) start;; stop) stop;;
  status) alive "$RUN/gateway.pid" gateway.py && alive "$RUN/worker.pid" worker.py && echo "Running: $URL" || echo "Not running.";;
  logs) tail -n 60 "$RUN/worker.log" "$RUN/gateway.log";;
  *) echo "Usage: $0 start|stop|status|logs"; exit 2;;
esac
