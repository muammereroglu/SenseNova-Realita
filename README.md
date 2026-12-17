<h1 align="center">SenseNova-Realita</h1>

<p align="center">
  <strong>English</strong> | <a href="README_zh-CN.md">简体中文</a>
</p>

<p align="center">
  <strong>Real-Time Streaming Audio-Video Generation for Interactive Digital Humans</strong>
</p>

<p align="center">
  <a href="https://www.sensenova.ai/realita"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Homepage-3B82B6.svg" alt="Homepage" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/sensenova/SenseNova-Realita-V1.0"><img src="https://img.shields.io/badge/Model-V1.0-yellow?logo=huggingface" alt="SenseNova-Realita V1.0 model" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/ModelTC/LightX2V"><img src="https://img.shields.io/badge/Inference-%E2%9A%A1%20LightX2V-181717.svg" alt="LightX2V GitHub repository" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8"><img src="https://img.shields.io/badge/Model-LightX2V--FP8-yellow?logo=huggingface" alt="LightX2V FP8 model weights" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF"><img src="https://img.shields.io/badge/Model-LightX2V--GGUF-yellow?logo=huggingface" alt="LightX2V GGUF model weights" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://nia.sensetime.com/"><img src="https://img.shields.io/badge/Product-NIA-blueviolet.svg" alt="Product: NIA" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://discord.com/invite/BuTXPHmQub"><img src="https://img.shields.io/badge/Discord-Join-5865F2.svg?logo=discord&logoColor=white" alt="Discord" height="21"></a>
  &nbsp;&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0" height="21"></a>
</p>

<p align="justify"><strong>SenseNova-Realita</strong> is a digital human generation model that produces video and audio together. It is designed to power interactive avatars and long-form character performances. Built on <strong>MiniMax-H3</strong>, SenseNova-Realita generates video and audio as a continuous stream, one chunk at a time. A persistent <strong>global prompt</strong> anchors the subject and scene throughout the stream, while segment-level <strong>motion prompts</strong> guide the character's actions over time.</p>

### ✨ Key Features

- **Interactive Control.** SenseNova-Realita drives a character with audio or text. Motion prompts can change as often as every 17 frames (about 0.71 s at 24 fps), and most motions start responding to a new prompt within a single 17-frame chunk. See the [Switch Every 0.71 s demo](#per-chunk-switching-every-17-frames).
- **Long-Horizon Generation.** SenseNova-Realita keeps the character's appearance and the scene consistent over time. Set the character once at the start, and the model can generate up to 24 hours of continuous video, as shown in the [RefA2V demo](#refa2v--audio-driven-video-long-horizon-generation-up-to-24-hours).
- **Real-Time Streaming.** In offline benchmarks on consumer-grade RTX 5090 GPUs, [LightX2V](https://github.com/ModelTC/LightX2V) generated video in real time at 24 fps using eight GPUs for 768p and four for 544p. See the [SenseNova-Realita guide](https://github.com/ModelTC/LightX2V/tree/main/scripts/minimax_h3_causal). Both [FP8 weights](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8) (recommended) and [GGUF weights](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF) are available.

### 📣 Latest News

- **[2026-12-10]** Public release of the SenseNova-Realita-V1.0 inference codebase.
- **[2026-12-11]** You can now run RefA2V and RefA2VA on a **single RTX 5090 (32 GB)** using the [LightX2V FP8 presets](#-inference-with-lightx2v).

### 🎬 Demo

> GitHub mutes embedded videos by default. **Unmute the player** to evaluate generated speech, voice consistency, and lip sync.

#### Per-Chunk Switching (every 17 frames)

<table>
<tbody>
<tr>
<td align="center" valign="top">

https://github.com/user-attachments/assets/f6a005bf-3a7f-4735-90f0-41705f688acd

</td>
<td align="left" valign="middle">
<p>31 motion prompts in a row, one every 17 frames. The top bar shows the active prompt so each switch can be checked against the motion; the bottom bar shows elapsed time. Most motions start responding to a new prompt within a single 17-frame chunk (see notes for common failure cases).</p>
<ul>
<li><b>Switch interval:</b> 1 chunk (17 frames, about 0.71 s at 24 fps)</li>
<li><b>Schedule:</b> 31 consecutive motion prompts (22.2 s)</li>
<li><b>Usage &amp; observations:</b> See <a href="docs/prompt_switching.md">Prompt Switching Notes</a> for segment intervals, JSON examples, hit criteria, and common failure cases.</li>
</ul>
</td>
</tr>
</tbody>
</table>

#### RefA2V · Audio-Driven Video (Long-Horizon Generation, Up to 24 Hours)

The demo plays four 6-second excerpts in sequence at their original speed. The clips were sampled at **0 h · 8 h · 16 h · 24 h** from a single continuous 24-hour `RefA2V` run. The character was set once at the start of the full run.

https://github.com/user-attachments/assets/6058aece-c840-4f80-bb7b-6ed92b62ed71

#### RefA2VA · Audio–Video Generation from Text and a Reference Voice

Given a reference image, generate audio and video from text and a reference voice across diverse styles and languages. Text specifies the new utterance and the audio reference conditions its vocal characteristics.

<table>
<thead>
<tr>
<th align="center" width="33%">Skiing</th>
<th align="center" width="33%">Illustrated Character</th>
<th align="center" width="33%">Polish Speech</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" valign="top" width="33%">

https://github.com/user-attachments/assets/fe7ca8b0-630c-4b35-a5e8-439e61dbed33

</td>
<td align="center" valign="top" width="33%">

https://github.com/user-attachments/assets/d0362eda-2d42-4474-a529-3ea1b1ab6366

</td>
<td align="center" valign="top" width="33%">

https://github.com/user-attachments/assets/57eeffad-1192-47eb-9905-982a87a3e137

</td>
</tr>
</tbody>
</table>

#### Ref2VA · Audio–Video Generation from Text

Given a reference image, generate audio and video from text, with the voice described in the prompt (21 s, 1344 × 768).

https://github.com/user-attachments/assets/ecbaaa2d-ac74-427e-93cc-aa27262e8ebf

### 🔍 Method Overview

<p align="center">
  <img src="https://github.com/user-attachments/assets/1328584f-f8ac-404b-ba76-235c6bfd50b9" alt="SenseNova-Realita method illustration" width="100%">
</p>

The figure shows how SenseNova-Realita generates video and audio one chunk at a time. A reference image and global prompt establish the character and scene. Each chunk builds on the audio and video already generated while following the motion prompt for that segment, and four-step distillation keeps chunk synthesis fast enough for streaming.

### 🚀 Quick Start

#### 🛠️ Installation

<p align="justify">The runtime requires Linux, Python 3.11–3.12 (3.11.13 recommended), an NVIDIA driver supporting CUDA 13.2+ (including CUDA 13.3), and PyTorch 2.13.0 (<code>cu132</code> wheels). PyTorch's native SDPA backend is enabled by default with no custom CUDA compilation, supporting Turing (<code>sm_75</code>) through Blackwell GPUs. FlashAttention-3 (<code>--extra fa3</code>, Hopper/Ampere) and FlashAttention-4 (<code>--extra fa4</code>, Hopper/Blackwell datacenter) are available as optional extras.</p>

```bash
git clone https://github.com/OpenSenseNova/SenseNova-Realita.git
cd SenseNova-Realita
```

<details>
<summary>Install uv</summary>

```bash
uv --version
```

<p align="justify">If uv is not installed, install the latest stable release with the official standalone installer:</p>

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

<p align="justify">Use uv 0.8.12 or newer. Upgrade standalone installations with:</p>

```bash
uv self update
```

</details>

**Install the Python environment with uv**

<p align="justify">Run the following commands from the repository root:</p>

```bash
uv python install 3.11.13
uv sync
source .venv/bin/activate
```

<p align="justify"><code>uv sync</code> installs the CUDA 13.2 PyTorch packages (<code>torch==2.13.0+cu132</code>, <code>torchvision==0.28.0+cu132</code>, <code>torchaudio==2.11.1+cu132</code>), which run natively on CUDA 13.2 and CUDA 13.3 systems without compiling custom CUDA extensions.</p>

<p align="justify">If you are running on Hopper GPUs (H100/H200/H800) and want FlashAttention-3 built against your local CUDA 13 toolkit, or on Hopper/Blackwell datacenter GPUs with FlashAttention-4:</p>

```bash
# Optional: FlashAttention-3 (Hopper/Ampere, builds against local CUDA 13.x toolkit)
export CUDA_HOME="/usr/local/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
uv sync --extra fa3

# Optional: FlashAttention-4 CuTeDSL (Hopper / datacenter Blackwell B200/GB200)
uv sync --extra fa4
```

<details>
<summary>Verify the Environment</summary>

<p align="justify">Run the checks below from the repository root to verify the runtime dependencies.</p>

```bash
# Check PyTorch CUDA 13 runtime and visible GPUs.
python -c 'import torch; print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())'

# Check the Transformers APIs used by the prompt encoder.
python -c 'import transformers; from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor; print("transformers:", transformers.__version__); print("Transformers API: OK")'

# Check the MiniMax-H3 classes supplied by Diffusers.
python -c 'import diffusers; from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Transformer3DModel; print("diffusers:", diffusers.__version__); print("MiniMax-H3 Diffusers API: OK")'

# Check which attention backend auto-selects on this GPU.
python -c 'from sensenova_realita.models.transformer import resolve_attention_backend; print("Attention backend:", resolve_attention_backend("auto"))'
```

<p align="justify">All commands must exit successfully. These are import and capability checks; they do not validate multi-GPU communication, available memory, or a complete inference run.</p>

</details>

#### 📥 Model Preparation

<p align="justify">Run the following command from the repository root to download the checkpoint. If the Hugging Face repository requires authentication, run <code>hf auth login</code> first with an account that has access.</p>

```bash
hf download sensenova/SenseNova-Realita-V1.0 \
  --local-dir ./checkpoints/SenseNova-Realita-V1.0
```

<p align="justify">This directory matches the default <code>model.repo_path</code> in <a href="configs/inference.yaml"><code>configs/inference.yaml</code></a>.</p>

<p align="justify">The model directory must contain the five shared MiniMax-H3 subfolders alongside <code>transformer_realita/</code>, which holds the Realita Diffusers configuration and safetensors weights. The base MiniMax-H3 checkpoint alone does not supply the Realita transformer. A sharded checkpoint has the following layout:</p>

```text
./checkpoints/SenseNova-Realita-V1.0/
├── audio_vae/
├── processor/
├── text_encoder/
├── tokenizer/
├── transformer_realita/
│   ├── config.json
│   ├── diffusion_pytorch_model-*.safetensors
│   └── diffusion_pytorch_model.safetensors.index.json
└── vae/
```

#### 🧾 Input Manifest

<p align="justify">The default configuration reads all nine samples in <a href="examples/examples.json"><code>examples/examples.json</code></a>. Each manifest entry contains prompts, one reference image, and any required audio. Media and text-file paths inside the manifest are resolved relative to the manifest file. Paths in the YAML configuration are resolved from the working directory, so run commands from the repository root.</p>

```json
[
  {
    "sample_id": "01_refa2va",
    "height": 768,
    "width": 1344,
    "fps": 24,
    "task": "RefA2VA",
    "reference_image": ["01_refa2va/reference.jpg"],
    "ref_audio_path": "01_refa2va/audio.wav",
    "global_text": "A single person speaks to the camera ...",
    "segments": [
      {
        "end_frame": 84,
        "motion_text": "The person speaks calmly."
      },
      {
        "end_frame": 174,
        "motion_text": "The person becomes more expressive."
      }
    ]
  }
]
```

<p align="justify">Choose the task according to the audio input:</p>

| Task | Required audio field | Behavior |
|---|---|---|
| `Ref2VA` | None | Audio–video generation from text, with the voice described in the prompt. |
| `RefA2V` | `audio_path` | Video generation driven by audio. Driving audio supplies the spoken content. |
| `RefA2VA` | `ref_audio_path` | Audio–video generation from text and a reference voice. Text specifies the new utterance and the audio reference conditions its vocal characteristics. |

| Field | Constraint |
|---|---|
| `sample_id` | Optional nonempty output identifier; defaults to the reference image's filename stem. |
| `task` | One of the three task names above, defined at the sample level. |
| `global_text` | Nonempty sample-level text, provided inline or as an existing UTF-8 file path. |
| `segments` | A nonempty ordered list of segments, each with `end_frame` and `motion_text`. |
| `motion_text` | Nonempty segment-level text, provided inline or as an existing UTF-8 file path. |
| `fps` | Positive, finite source frame rate used to interpret `end_frame`; defaults to 24. Output is always 24 fps. |
| `end_frame` | Inclusive, zero-based end-frame index at the source `fps`. Values must be strictly increasing integers. The first segment starts at frame 0; each later segment starts at the previous end + 1. |
| `reference_image` | Exactly one path, supplied as a string or a one-element list. Empty lists and multiple images are rejected. |
| `height`, `width` | Positive integer multiples of 32; 768p output is recommended. |
| `output_frames` | Optional positive integer that trims the exported video at 24 fps. It must not exceed the scheduled generation length and does not reduce generation work. Audio is trimmed or padded with silence to match the exported video. |

#### ▶️ Inference

<p align="justify">For multi-GPU inference (four GPUs with four-way sequence parallelism, SP4), run from the repository root:</p>

```bash
torchrun --standalone --nproc_per_node=4 \
  -m sensenova_realita.infer --config configs/inference.yaml
```

<p align="justify">For single-GPU inference on CUDA 13 (including 24 GB Turing/Ampere/Ada/Blackwell GPUs using <code>fp16</code>, PyTorch SDPA, and sequential CPU offloading), select the target GPU with <code>CUDA_VISIBLE_DEVICES</code> and run without <code>torchrun</code>:</p>

```bash
CUDA_VISIBLE_DEVICES=0 python -m sensenova_realita.infer \
  --config configs/inference_cuda13_single_gpu.yaml
```

<p align="justify">Each sample produces one <code>.mp4</code> file containing the generated video and audio in <code>output_dir</code>.</p>

> **Tip.** In [`configs/inference.yaml`](configs/inference.yaml) (or [`configs/inference_cuda13_single_gpu.yaml`](configs/inference_cuda13_single_gpu.yaml)), `input.manifests` selects the input manifests and `output_dir` sets where videos are saved (`results/` by default). For a quick smoke test, copy one entry from [`examples/examples.json`](examples/examples.json) into a JSON array in `examples/smoke_test.json`, then set `input.manifests` to `["examples/smoke_test.json"]` and rerun the command above.

### ⚡ Inference with LightX2V

For SenseNova-Realita, LightX2V accelerates video generation through FP8 quantization, operator fusion, reuse of intermediate results, and optimized inter-GPU communication. Its WebSocket streaming interface and buffer-aware scheduling keep audio and video playback smooth during interactive sessions.

Its CLI and HTTP server expose video generation driven by audio as `refa2v` (RefA2V) and audio–video generation from text and a reference voice as `refa2av` (RefA2VA).

In offline benchmarks on consumer-grade RTX 5090 GPUs, both tasks achieved steady-state frame rates above the 24 fps required for real-time playback.

| Resolution | NVIDIA GeForce RTX 5090 GPUs | RefA2V (fps) | RefA2VA (fps) |
|---|---:|---:|---:|
| 544p | 4 | 27.35 | 27.77 |
| 768p | 8 | 24.78 | 25.34 |

**Single-GPU inference.** To run SenseNova-Realita on a single RTX 5090 (32 GB), use the FP8 preset for [RefA2V](https://github.com/ModelTC/LightX2V/blob/main/configs/minimax_h3_causal/5090/refa2v_fp8_1gpu.json) or [RefA2VA](https://github.com/ModelTC/LightX2V/blob/main/configs/minimax_h3_causal/5090/refa2av_fp8_1gpu.json).

- **Model weights on Hugging Face** · [Standard checkpoint](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0) · [FP8](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8) · [GGUF](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF)
- **Deployment** · [LightX2V repository](https://github.com/ModelTC/LightX2V) · [SenseNova-Realita inference guide](https://github.com/ModelTC/LightX2V/tree/main/scripts/minimax_h3_causal)

### 💬 Community

<table>
<thead>
<tr>
<th align="center">WeChat</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" valign="middle">
  <img src="https://github.com/user-attachments/assets/4db8e1aa-d582-478c-8eb2-be0c48588227" alt="WeChat Group QR Code" width="200">
</td>
</tr>
</tbody>
</table>

### Contributing

For local checks and pull request guidance, see [CONTRIBUTING.md](CONTRIBUTING.md).

### 🤝 Acknowledgements

<p align="justify">The native SenseNova-Realita runtime builds on the MiniMax-H3 Ref2VA Diffusers model, <a href="https://github.com/huggingface/diffusers">Diffusers</a>, and <a href="https://github.com/Dao-AILab/flash-attention/tree/main/hopper">FlashAttention-3</a>. The distillation method builds on <a href="https://github.com/zhuang2002/Self_Gradient_Forcing">Self Gradient Forcing (SGF)</a>.</p>

We thank the ModelTC team for adapting and optimizing SenseNova-Realita inference in [LightX2V](https://github.com/ModelTC/LightX2V).

### 📚 Citation

If you use SenseNova-Realita in your research, please cite this software release.

```bibtex
@misc{opensensenova2026realita,
  author = {{OpenSenseNova}},
  title  = {{SenseNova-Realita}},
  year   = {2026},
  note   = {Version 1.0.0},
  url    = {https://github.com/OpenSenseNova/SenseNova-Realita}
}
```

### ⚖️ License

<p align="justify">The code in this repository is released under the <a href="LICENSE">Apache License 2.0</a>. Third-party dependencies retain their own licenses. Model weights are distributed separately and are governed by the terms accompanying the relevant checkpoint; the code license does not grant a license to those weights.</p>

<p align="justify">The code license alone does not establish rights to third-party reference images, audio recordings, or demo content. Check the applicable permissions before reusing or redistributing those materials, including permissions for any depicted person's likeness or recorded voice.</p>
