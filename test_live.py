"""Checks the voice-call pages' connections: speaks a question in real time and listens to the reply."""
import asyncio, base64, io, json, os, sys, time, wave
import numpy as np, websockets, librosa
from PIL import Image, ImageDraw
OUT=sys.argv[1]; ONLY=sys.argv[2:]; PORT=int(os.environ.get("PORT",8006)); U=f"ws://127.0.0.1:{PORT}"
b64=lambda a: base64.b64encode(np.asarray(a,np.float32).tobytes()).decode()
dec=lambda s: np.frombuffer(base64.b64decode(s),np.float32)
conn=lambda p: websockets.connect(U+p,max_size=None,proxy=None,ping_interval=None)
SYS="You are a helpful assistant. Answer in English."
res={}
def check(n,ok): res[n]=bool(ok); print(("  PASS " if ok else "  FAIL ")+n,flush=True)
def save(n,a):
    with wave.open(f"{OUT}/{n}.wav","wb") as w: w.setparams((1,2,24000,0,"NONE","")); w.writeframes((np.clip(a,-1,1)*32767).astype(np.int16).tobytes())
def frame():
    im=Image.new("RGB",(640,480),"white"); ImageDraw.Draw(im).ellipse((180,100,460,380),fill="red")
    b=io.BytesIO(); im.save(b,"JPEG",quality=92); return base64.b64encode(b.getvalue()).decode()
async def chat(content,tts=False):
    text="";pcm=[]
    async with conn("/ws/chat") as ws:
        await ws.send(json.dumps({"messages":[{"role":"system","content":[{"type":"text","text":SYS}]},{"role":"user","content":content}],"streaming":True,"tts":{"enabled":tts}}))
        async for r in ws:
            m=json.loads(r); text+=m.get("text_delta") or ""
            if m.get("audio_data"): pcm.append(dec(m["audio_data"]))
            if m["type"]=="error": raise RuntimeError(m["error"])
            if m["type"]=="done": break
    return text,(np.concatenate(pcm) if pcm else np.zeros(0,np.float32))
async def speak(q):
    _,a=await chat([{"type":"text","text":"Say exactly this sentence: "+q}],True)
    return librosa.resample(a,orig_sr=24000,target_sr=16000)
async def transcribe(a):
    return (await chat([{"type":"text","text":"Transcribe the following audio."},{"type":"audio","data":b64(librosa.resample(a,orig_sr=24000,target_sr=16000))}]))[0]
async def call(path,prep,q,step,listen_s,video=False,half=False):
    t0=t=time.time(); text="";pcm=[];walls=[];first=None;done=asyncio.Event();ready=asyncio.Event();asked=None
    async with conn(path) as ws:
        async def rx():
            nonlocal text,first
            async for r in ws:
                m=json.loads(r); k=m["type"]
                if k=="prepared": ready.set()
                if k=="generating": print(f"  server heard {m['speech_duration_ms']/1000:.1f}s of speech, {time.time()-t:.1f}s into the call")
                if k=="error": print("  server error:",m["error"]); done.set(); ready.set()
                if k=="result":
                    walls.append(m.get("wall_clock_ms") or 0)
                    if not m["is_listen"]: text+=m.get("text") or ""
                text+=(m.get("text_delta") or "") if k=="chunk" else ""
                if m.get("audio_data"):
                    if first is None and asked: first=time.time()-asked
                    pcm.append(dec(m["audio_data"]))
                if k=="turn_done": done.set()
        rxt=asyncio.create_task(rx()); await ws.send(json.dumps(prep)); await asyncio.wait_for(ready.wait(),60); prep_s=time.time()-t0
        rng=np.random.default_rng(0); n=int(16000*step)
        lead=3.5 if not half else 1.0
        s=np.concatenate([np.zeros(int(16000*lead)),q,np.zeros(int(16000*listen_s))]).astype(np.float32); s+=rng.normal(0,2e-4,len(s)).astype(np.float32)
        save("sent_question",librosa.resample(s,orig_sr=16000,target_sr=24000)); end_q=(lead*16000+len(q))/16000; t=time.time()
        for i in range(0,len(s)-n+1,n):
            m={"type":"audio_chunk","audio_base64":b64(s[i:i+n])}
            if video: m["frame_base64_list"]=[frame()]
            try: await ws.send(json.dumps(m))
            except websockets.ConnectionClosed: break
            if asked is None and (i+n)/16000>=end_q: asked=time.time()
            await asyncio.sleep(max(0,t+(i+n)/16000-time.time()))
            if done.is_set(): break
        if half:
            try: await asyncio.wait_for(done.wait(),30)
            except asyncio.TimeoutError: print("  no reply finished within 30s")
        try: await ws.send(json.dumps({"type":"stop"}))
        except websockets.ConnectionClosed: pass
        await asyncio.sleep(.5); rxt.cancel()
    a=np.concatenate(pcm) if pcm else np.zeros(0,np.float32)
    w=f", per-second step median {np.median(walls):.0f} ms, worst {max(walls):.0f} ms" if walls else ""
    print(f"  ready {prep_s:.1f}s, voice {first if first is None else round(first,1)}s after the question, {len(a)/24000:.1f}s of speech{w}\n  > {text.strip()[:400]}",flush=True)
    return text,a
async def main():
    print("making spoken questions"); q1=await speak("What is the capital of France?"); q2=await speak("What color is the circle you can see?"); q3=await speak("Which animal says meow?"); q4=await speak("What is two plus three?")
    gap=np.zeros(16000*9,np.float32); many=np.concatenate([q1,gap,q3,gap,q4])  # several questions in one call
    print(f"  {len(q1)/16000:.1f}s and {len(q2)/16000:.1f}s")
    hp={"type":"prepare","system_content":[{"type":"text","text":SYS}],"config":{"tts":{"enabled":True}}}
    dp={"type":"prepare","system_prompt":"Streaming Duplex Conversation! You are a helpful assistant.","config":{}}
    T=[("half","push-free voice chat",f"/ws/half_duplex/hdx_t{int(time.time())}",hp,q1,.5,3,False,True,"paris"),
       ("audio","live voice call",f"/ws/duplex/adx_t{int(time.time())}",dp,q1,1,14,False,False,"paris"),
       ("many","several questions in one call",f"/ws/duplex/adx_m{int(time.time())}",dp,many,1,10,False,False,("paris","cat","five|5")),
       ("video","live video call",f"/ws/duplex/omni_t{int(time.time())}",dp,q2,1,9,True,False,"red")]
    for key,name,path,prep,q,step,ls,vid,half,want in T:
        if ONLY and key not in ONLY: continue
        print(name)
        try:
            t,a=await call(path,prep,q,step,ls,vid,half); save("live_"+key,a); check(name+": right answer",all(any(o in t.lower() for o in w.split("|")) for w in ([want] if isinstance(want,str) else want))); check(name+": spoken reply",len(a)>12000)
            if key=="audio":
                h=await transcribe(a); w=lambda x: "".join(c for c in x.lower() if c.isalnum()); check(name+": last words spoken",w(t)[-6:] in w(h)[-16:])
        except Exception as e: print("  ",type(e).__name__,e); check(name,False)
        await asyncio.sleep(1)
    print("normal chat still works after calls"); t,a=await chat([{"type":"text","text":"Say exactly this sentence: The sky is blue."}],True)
    h=await transcribe(a) if len(a) else ""; print("  heard:",h); check("chat after calls","blue" in h.lower() and "paris" not in h.lower())
    print("RESULT",res); sys.exit(0 if res and all(res.values()) else 1)
asyncio.run(main())
