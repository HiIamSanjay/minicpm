"""End-to-end checks against the running web app, using inputs with known answers."""
import asyncio, base64, io, json, os, sys, time, wave
import numpy as np, websockets, librosa
from PIL import Image, ImageDraw, ImageFont
OUT=sys.argv[1]; PORT=int(os.environ.get("PORT",8006)); REF=os.path.join(os.path.dirname(os.path.abspath(__file__)),"MiniCPM-o-Demo/assets/ref_audio/ref_minicpm_signature.wav")
SYS={"role":"system","content":[{"type":"text","text":"You are a helpful assistant. Answer in English."}]}
def b64(a): return base64.b64encode(np.asarray(a,np.float32).tobytes()).decode()
def image():
    f=lambda s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",s)
    im=Image.new("RGB",(1000,700),"white"); d=ImageDraw.Draw(im)
    d.text((60,40),"INVOICE #4729-KX",font=f(60),fill="black"); d.text((60,130),"Total due: $318.45",font=f(44),fill="black")
    d.ellipse((80,300,320,540),fill="red")
    for i in range(3): d.rectangle((420+i*180,350,550+i*180,480),fill="blue")
    b=io.BytesIO(); im.save(b,"PNG"); im.save(f"{OUT}/test.png"); return base64.b64encode(b.getvalue()).decode()
async def chat(msgs,tts=False,name=None):
    t=time.time(); text=""; pcm=[]; first=None; af=None
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/ws/chat",max_size=None,proxy=None) as ws:
        await ws.send(json.dumps({"messages":msgs,"streaming":True,"image":{"max_slice_nums":2},"tts":{"enabled":tts}}))
        async for r in ws:
            m=json.loads(r)
            if m.get("text_delta"): first=first or time.time()-t; text+=m["text_delta"]
            if m.get("audio_data"): af=af or time.time()-t; pcm.append(np.frombuffer(base64.b64decode(m["audio_data"]),np.float32))
            if m["type"]=="error": raise RuntimeError(m["error"])
            if m["type"]=="done": break
    a=np.concatenate(pcm) if pcm else np.zeros(0,np.float32)
    if name and len(a):
        with wave.open(f"{OUT}/{name}.wav","wb") as w: w.setparams((1,2,24000,0,"NONE","")); w.writeframes((np.clip(a,-1,1)*32767).astype(np.int16).tobytes())
    if len(a) and time.time()-t > len(a)/24000+3: res["speech fast enough"]=False
    elif len(a): res.setdefault("speech fast enough",True)
    print(f"  text {first or 0:.1f}s, voice {af or 0:.1f}s, done {time.time()-t:.1f}s, {len(a)/24000:.1f}s of speech\n  > {text.strip()[:500]}",flush=True); return text,a
def user(*c): return {"role":"user","content":[({"type":"text","text":x} if isinstance(x,str) else x) for x in c]}
res={}
def check(n,ok): res[n]=ok; print(("  PASS " if ok else "  FAIL ")+n,flush=True)
async def main():
    img={"type":"image","data":image()}
    print("1 image, first message"); q=user(img,"What is the invoice number, and what is the total due?"); t,_=await chat([SYS,q]); check("image read", "4729" in t and ("318.45" in t or "three hundred" in t.lower() and "forty" in t.lower()))
    print("2 follow-up"); t2,_=await chat([SYS,q,{"role":"assistant","content":t},user("How many blue squares are in the picture? Answer with a number.")]); check("follow-up", "3" in t2 or "three" in t2.lower())
    print("3 new chat forgets the old one"); t,_=await chat([SYS,user("What was the invoice number? If there is no invoice in this conversation, say NO INVOICE.")]); check("clean new chat","4729" not in t)
    print("4 text in, voice out"); t,a=await chat([SYS,user("Say exactly this sentence: The capital of France is Paris.")],True,"voice"); check("voice length plausible", 1<len(a)/24000<5)
    if len(a):
        sp={"type":"audio","data":b64(librosa.resample(a,orig_sr=24000,target_sr=16000))}
        print("5 speech in: transcribe that voice clip"); t,_=await chat([SYS,user("Transcribe the following audio.",sp)]); check("voice says only its own reply","paris" in t.lower() and "france" in t.lower() and "invoice" not in t.lower() and len(t.split())<14)
        print("6 speech as the very first item"); t,_=await chat([SYS,user(sp,"Which country is mentioned in the recording?")]); check("first speech heard","france" in t.lower())
    print("7 spoken question about an image"); t,a=await chat([SYS,user("Say exactly this: What color is the circle in this picture?")],True,"question")
    if len(a):
        sp={"type":"audio","data":b64(librosa.resample(a,orig_sr=24000,target_sr=16000))}; t,a=await chat([SYS,user(img,sp)],True,"answer"); check("image + spoken question -> spoken answer","red" in t.lower() and len(a)>12000)
    print("RESULT",res); sys.exit(0 if all(res.values()) and len(res)==8 else 1)
asyncio.run(main())
