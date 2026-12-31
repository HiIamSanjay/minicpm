#!/usr/bin/env python3
"""Ask the running local model about an image from the terminal.
   MiniCPM-o-Demo/.venv/base/bin/python ask_image.py photo.jpg "What is in this picture?" [--voice reply.wav] [--follow-up "..."]"""
import argparse, asyncio, base64, io, json, time, wave
import numpy as np, websockets
from PIL import Image, ImageOps

async def ask(url, messages, voice):
    t0 = time.time(); first = None; text = ""; pcm = []
    async with websockets.connect(url, max_size=None, proxy=None) as ws:
        await ws.send(json.dumps({"messages": messages, "streaming": True, "lang": "en",
            "generation": {"max_new_tokens": 1024}, "tts": {"enabled": bool(voice)}}))
        async for raw in ws:
            m = json.loads(raw)
            if m.get("text_delta"):
                first = first or time.time() - t0; text += m["text_delta"]; print(m["text_delta"], end="", flush=True)
            if m.get("audio_data"): pcm.append(np.frombuffer(base64.b64decode(m["audio_data"]), np.float32))
            if m["type"] == "error": raise SystemExit("Error: " + str(m.get("error")))
            if m["type"] == "done": text = text or m.get("text", ""); break
    print(f"\n[first text {first or 0:.1f}s, total {time.time()-t0:.1f}s]")
    if voice and pcm:
        a = np.concatenate(pcm)
        with wave.open(voice, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
            w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
        print(f"[voice saved: {voice}, {len(a)/24000:.1f}s]")
    elif voice: print("[no voice returned]")
    return text

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image"); p.add_argument("question", nargs="?", default="Describe this image.")
    p.add_argument("--voice"); p.add_argument("--follow-up"); p.add_argument("--port", type=int, default=8006)
    a = p.parse_args()
    buf = io.BytesIO(); ImageOps.exif_transpose(Image.open(a.image)).convert("RGB").save(buf, "PNG")
    msgs = [{"role": "user", "content": [{"type": "image", "data": base64.b64encode(buf.getvalue()).decode()},
                                         {"type": "text", "text": a.question}]}]
    url = f"ws://127.0.0.1:{a.port}/ws/chat"
    r = asyncio.run(ask(url, msgs, a.voice))
    if a.follow_up:
        msgs += [{"role": "assistant", "content": r}, {"role": "user", "content": a.follow_up}]
        asyncio.run(ask(url, msgs, None))
main()
