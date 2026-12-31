# MiniCPM-o 4.5 on your own PC

Runs [MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5-gguf) on a single NVIDIA graphics card, with a web page for:

- **Chat** with text, images, audio and video files
- **Live voice calls**: talk to it and hear it answer
- **Live video calls**: it also sees your camera

The model runs on your PC, and the web page only accepts connections from that PC.

This repository holds the setup scripts, the tests and our fixes. The model and the two upstream projects are downloaded during setup.

## What you need

| | |
|---|---|
| System | Linux (tested on Ubuntu 22.04) |
| Graphics card | NVIDIA with 16 GB of memory; about 14.8 GB must be free (tested on an RTX 5060 Ti) |
| Disk | About 20 GB |
| Software | CUDA 12.8 in `/usr/local/cuda-12.8`, CMake, a C++ compiler, Git, curl, FFmpeg, Python 3.10 with `venv` |

If CUDA is somewhere else, run the build with `CUDA_DIR=/your/path ./build_engine.sh` and change the same path in `minicpm.sh`.

## Set up

**1. Get this repository**

```bash
git clone https://github.com/HiIamSanjay/minicpm.git
cd minicpm
```

**2. Get the engine and the web app, and apply the fixes**

The patches fit these exact versions.

```bash
git init -q engine
git -C engine fetch -q --depth 1 https://github.com/tc-mb/llama.cpp-omni.git 89caceb77a7e54838952e796c817d6993ad09906
git -C engine checkout -q FETCH_HEAD
git -C engine apply "$PWD"/patches/engine/*.patch

git init -q MiniCPM-o-Demo
git -C MiniCPM-o-Demo fetch -q --depth 1 https://github.com/OpenBMB/MiniCPM-o-Demo.git 9af4308a93ca889ddf5c7c7bde1bcfbb6ff9b147
git -C MiniCPM-o-Demo checkout -q FETCH_HEAD
git -C MiniCPM-o-Demo apply "$PWD"/patches/MiniCPM-o-Demo/*.patch
```

**3. Install the Python packages**

PyTorch is the CPU version on purpose: the engine does the graphics card work.

```bash
unset PYTHONPATH
python3.10 -m venv MiniCPM-o-Demo/.venv/base
MiniCPM-o-Demo/.venv/base/bin/pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
MiniCPM-o-Demo/.venv/base/bin/pip install 'transformers==4.51.0' 'fastapi>=0.128' 'uvicorn>=0.40' 'httpx>=0.28' 'websockets>=16' python-multipart 'pydantic>=2.11' 'numpy>=2.2' tqdm librosa soundfile pillow requests pyyaml onnxruntime
```

**4. Build the engine and download the model** (about 12 GB; an interrupted download resumes)

```bash
./build_engine.sh
./download_models.sh
```

## Use it

```bash
./minicpm.sh start
```

| Page | Address |
|---|---|
| Chat with images | http://localhost:8006/turnbased |
| Live voice call | http://localhost:8006/audio_duplex |
| Live video call | http://localhost:8006/omni |

`./minicpm.sh stop` frees the graphics card, `status` shows whether it is running, and `logs` shows the latest messages.

Ask about an image from the terminal:

```bash
MiniCPM-o-Demo/.venv/base/bin/python ask_image.py photo.jpg "What is in this picture?" --voice reply.wav
```

### Settings

Put these before `./minicpm.sh start`, for example `PORT=9000 ./minicpm.sh start`.

| Setting | Default | What it does |
|---|---|---|
| `PORT` | `8006` | Web page port |
| `QUANT` | `Q8_0` | Model size. `Q4_K_M` is smaller; download it first with `QUANT=Q4_K_M ./download_models.sh` (not tested here) |
| `CTX` | `8192` | How much of the conversation it remembers, in tokens |
| `MINICPM_TEMP` | `0.2` | Higher gives more varied answers but misreads images more often |
| `MINICPM_NUDGE` | `1` | How strongly it leans towards answering in live calls after you stop talking; `0` turns this off |

## What we fixed

| Problem | Fix |
|---|---|
| Images were ignored in chat, and the page had no upload button | Images reach the model, and the button is back |
| Speech was slow or left over from an earlier reply | The engine restarts when switching between chat and calls, and unfinished speech is cleared |
| Live calls went silent after one reply | It leans towards answering once you have spoken and paused |
| Spoken replies lost their last words | Text keeps pace with the voice, and the last part gets the time it needs |
| Calls ended after about 7 minutes | It forgets the oldest part and keeps going |

Each fix is a separate file in [`patches/`](patches). `patches/llama.cpp-omni` belongs to an engine version we tried first and is not needed.

## Tests

With the app running:

```bash
mkdir -p /tmp/minicpm-test
MiniCPM-o-Demo/.venv/base/bin/python test_stack.py /tmp/minicpm-test
MiniCPM-o-Demo/.venv/base/bin/python test_live.py /tmp/minicpm-test
```

`test_stack.py` checks chat, images and speech. `test_live.py` makes real voice and video calls.

## Good to know

- Only one chat or call can run at a time.
- In a live call it sometimes answers during a short pause in the middle of your sentence.
- For short spoken answers, add "Keep answers to one or two sentences" to the system prompt under **Advanced**.
- If it says a port is in use or the graphics card is too full, close the other program and start again.

## Credits

- Model: [openbmb/MiniCPM-o-4_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-4_5-gguf) (Apache 2.0)
- Engine: [tc-mb/llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) (MIT), based on [llama.cpp](https://github.com/ggml-org/llama.cpp)
- Web app: [OpenBMB/MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo)
