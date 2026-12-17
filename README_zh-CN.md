<h1 align="center">SenseNova-Realita</h1>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <strong>面向交互式数字人的实时流式音视频生成模型</strong>
</p>

<p align="center">
  <a href="https://www.sensenova.cn/realita"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Homepage-3B82B6.svg" alt="项目主页" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/sensenova/SenseNova-Realita-V1.0"><img src="https://img.shields.io/badge/Model-V1.0-yellow?logo=huggingface" alt="SenseNova-Realita V1.0 模型" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://github.com/ModelTC/LightX2V"><img src="https://img.shields.io/badge/Inference-%E2%9A%A1%20LightX2V-181717.svg" alt="LightX2V GitHub 仓库" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8"><img src="https://img.shields.io/badge/Model-LightX2V--FP8-yellow?logo=huggingface" alt="LightX2V FP8 模型权重" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF"><img src="https://img.shields.io/badge/Model-LightX2V--GGUF-yellow?logo=huggingface" alt="LightX2V GGUF 模型权重" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://nia.sensetime.com/"><img src="https://img.shields.io/badge/Product-NIA-blueviolet.svg" alt="产品体验：NIA" height="21"></a>
  &nbsp;&nbsp;
  <a href="https://discord.com/invite/BuTXPHmQub"><img src="https://img.shields.io/badge/Discord-Join-5865F2.svg?logo=discord&logoColor=white" alt="Discord" height="21"></a>
  &nbsp;&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="许可证：Apache-2.0" height="21"></a>
</p>

<p align="justify"><strong>SenseNova-Realita</strong> 是一个支持音视频联合生成的数字人生成模型，适用于虚拟角色交互和长时间连续表演。它基于 <strong>MiniMax-H3</strong> 进行训练，以分块方式持续生成音视频。我们使用<strong>全局提示词（global prompt）</strong>贯穿生成过程，用于保持角色与场景的一致性；<strong>动作提示词（motion prompts）</strong>则按分段设置，用于控制角色在不同时段的动作。</p>

### ✨ 核心特性

- **交互式控制。** SenseNova-Realita 支持通过音频或文本驱动角色，动作提示词最快可每 **17 帧**切换一次（24 fps 下约 **0.71 秒**），多数动作可在单个 17 帧片段内开始响应新的提示词。参见[每 0.71 秒切换一次的演示](#prompt-switching)。
- **长时生成。** SenseNova-Realita 能够长时间保持人物外观与场景的一致。只需在开始时设定一次人物，模型可连续生成视频，时长可达 **24 小时**，效果见 [RefA2V 演示](#long-horizon-generation)。
- **实时流式生成。** 实测表明，借助 [LightX2V](https://github.com/ModelTC/LightX2V) 推理加速，采用消费级 RTX 5090 的 8 卡和 4 卡，可分别在 768p 和 544p 分辨率下实现 24 fps 实时视频生成。详见 [SenseNova-Realita 推理指南](https://github.com/ModelTC/LightX2V/tree/main/scripts/minimax_h3_causal)，提供 [FP8 权重](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8)（推荐）和 [GGUF 权重](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF)。

### 📣 最新动态

- **[2026-12-10]** 公开发布 SenseNova-Realita-V1.0 推理代码。
- **[2026-12-11]** 现在使用 [LightX2V 的 FP8 配置](#-使用-lightx2v-推理)，在**单张 RTX 5090（32 GB）** 上即可运行 RefA2V 和 RefA2VA 推理。

### 🎬 演示

> GitHub 内嵌视频默认静音。请**开启播放器声音**，以体验生成的语音，并评估声音一致性和口型同步效果。

<a id="prompt-switching"></a>

#### 逐块切换（每 17 帧）

<table>
<tbody>
<tr>
<td align="center" valign="top">

https://github.com/user-attachments/assets/f6a005bf-3a7f-4735-90f0-41705f688acd

</td>
<td align="left" valign="middle">
<p>演示连续使用 31 条动作提示词，每 17 帧切换一次。顶部显示当前提示词，方便对照角色的动作变化；底部显示已播放的时间。对于大多数动作，角色都能在一个 17 帧的视频块内开始响应新的提示词；常见失败情况见下方说明。</p>
<ul>
<li><b>切换间隔：</b>1 个视频块（17 帧，在 24 fps 下约为 0.71 秒）</li>
<li><b>提示词序列：</b>连续 31 条动作提示词，共 22.2 秒</li>
<li><b>使用说明与效果分析：</b>分段区间、JSON 示例、动作命中标准及常见失败情况，详见<a href="docs/prompt_switching.md">提示词切换说明（英文）</a>。</li>
</ul>
</td>
</tr>
</tbody>
</table>

<a id="long-horizon-generation"></a>

#### RefA2V · 音频驱动视频（长时生成，最长 24 小时）

演示包含四段各 6 秒的视频，分别截取自同一次连续 24 小时的 `RefA2V` 生成过程中的 **0 小时 · 8 小时 · 16 小时 · 24 小时**，并按原速依次播放。整个生成过程只在开始时设置一次角色。

https://github.com/user-attachments/assets/6058aece-c840-4f80-bb7b-6ed92b62ed71

#### RefA2VA · 基于文本和参考声音的音视频生成

输入一张参考图像，结合文本和参考声音，即可生成多种风格、不同语言的音视频。文本指定要说的内容，参考音频用于引导生成语音的声音特征。

<table>
<thead>
<tr>
<th align="center" width="33%">滑雪</th>
<th align="center" width="33%">插画角色</th>
<th align="center" width="33%">波兰语语音</th>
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

#### Ref2VA · 基于文本的音视频生成

输入一张参考图像，通过文本提示词生成音视频，声音特征也由提示词描述。以下演示时长为 21 秒，分辨率为 1344 × 768。

https://github.com/user-attachments/assets/ecbaaa2d-ac74-427e-93cc-aa27262e8ebf

### 🔍 方法概述

<p align="center">
  <img src="https://github.com/user-attachments/assets/1328584f-f8ac-404b-ba76-235c6bfd50b9" alt="SenseNova-Realita 方法示意图" width="100%">
</p>

上图展示了 SenseNova-Realita 分块生成音视频的过程：参考图像与全局提示词确定角色和场景，模型结合已生成的音视频内容，按照当前分段的动作提示词继续生成下一个块。通过蒸馏，模型仅需四步去噪即可完成每个块的生成，从而满足流式生成的速度要求。

### 🚀 快速开始

#### 🛠️ 安装

<p align="justify">运行环境要求：Linux、Python 3.11–3.12（推荐 3.11.13）、支持 CUDA 13.2+（含 CUDA 13.3）的 NVIDIA 驱动和 PyTorch 2.13.0（<code>cu132</code> 预编译包）。默认使用 PyTorch 原生 SDPA 注意力后端，无需编译自定义 CUDA 扩展，支持 Turing（<code>sm_75</code>）至 Blackwell 架构 GPU；FlashAttention-3（<code>--extra fa3</code>，Hopper/Ampere）与 FlashAttention-4（<code>--extra fa4</code>，Hopper/Blackwell 数据中心卡）作为可选扩展提供。</p>

```bash
git clone https://github.com/OpenSenseNova/SenseNova-Realita.git
cd SenseNova-Realita
```

<details>
<summary>安装 uv</summary>

```bash
uv --version
```

<p align="justify">如果尚未安装 uv，请使用官方独立安装程序安装最新稳定版：</p>

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

<p align="justify">请使用 uv 0.8.12 或更新版本。如果通过独立安装程序安装，可用以下命令升级：</p>

```bash
uv self update
```

</details>

**使用 uv 配置 Python 环境**

<p align="justify">在仓库根目录执行以下命令：</p>

```bash
uv python install 3.11.13
uv sync
source .venv/bin/activate
```

<p align="justify"><code>uv sync</code> 会安装适用于 CUDA 13.2 的 PyTorch 包（<code>torch==2.13.0+cu132</code>、<code>torchvision==0.28.0+cu132</code>、<code>torchaudio==2.11.1+cu132</code>），可直接运行在 CUDA 13.2/13.3 环境。若使用 Hopper 或数据中心 Blackwell GPU，可按需安装 FlashAttention 可选扩展：</p>

```bash
# 可选：FlashAttention-3（Hopper/Ampere，使用本机 CUDA 13.x 工具包构建）
export CUDA_HOME="/usr/local/cuda"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
uv sync --extra fa3

# 可选：FlashAttention-4 CuTeDSL（Hopper / Blackwell B200/GB200）
uv sync --extra fa4
```

<details>
<summary>验证环境</summary>

<p align="justify">在仓库根目录运行以下命令，检查所需依赖能否正常加载。</p>

```bash
# 检查 PyTorch CUDA 13 运行时与 GPU 状态。
python -c 'import torch; print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())'

# 检查提示词编码器使用的 Transformers API。
python -c 'import transformers; from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor; print("transformers:", transformers.__version__); print("Transformers API: OK")'

# 检查 Diffusers 提供的 MiniMax-H3 类。
python -c 'import diffusers; from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio, MiniMaxH3Transformer3DModel; print("diffusers:", diffusers.__version__); print("MiniMax-H3 Diffusers API: OK")'

# 检查当前 GPU 自动选择的注意力后端。
python -c 'from sensenova_realita.models.transformer import resolve_attention_backend; print("Attention backend:", resolve_attention_backend("auto"))'
```

<p align="justify">以上命令均应成功执行。这些命令仅检查模块能否导入，不检查多 GPU 通信、可用显存或完整推理流程。</p>

</details>

#### 📥 模型准备

<p align="justify">在仓库根目录执行以下命令下载模型权重。如果 Hugging Face 仓库需要身份验证，请先运行 <code>hf auth login</code>，登录具有访问权限的账号。</p>

```bash
hf download sensenova/SenseNova-Realita-V1.0 \
  --local-dir ./checkpoints/SenseNova-Realita-V1.0
```

<p align="justify">该目录与 <a href="configs/inference.yaml"><code>configs/inference.yaml</code></a> 中 <code>model.repo_path</code> 的默认值一致。</p>

<p align="justify">模型目录必须包含五个与 MiniMax-H3 共用的子目录，以及 <code>transformer_realita/</code> 目录。后者存放 Realita 的 Diffusers 配置和 safetensors 权重。基础 MiniMax-H3 权重不包含 Realita transformer，因此不能单独用于运行本模型。分片权重的目录结构如下：</p>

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

#### 🧾 输入清单

<p align="justify">默认配置会读取 <a href="examples/examples.json"><code>examples/examples.json</code></a> 中的全部九个样例。输入清单中的每条记录包含提示词、一张参考图像和任务所需的音频。其中，媒体文件和文本文件的相对路径以清单文件所在目录为基准；YAML 配置中的相对路径则以当前工作目录为基准，因此请在仓库根目录运行命令。</p>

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

<p align="justify">根据音频输入选择任务：</p>

| 任务 | 必需的音频字段 | 功能 |
|---|---|---|
| `Ref2VA` | 无 | 根据文本生成音视频，声音特征由提示词描述。 |
| `RefA2V` | `audio_path` | 由音频驱动视频生成，语音内容来自驱动音频。 |
| `RefA2VA` | `ref_audio_path` | 根据文本和参考声音生成音视频。文本指定要说的内容，参考音频用于引导生成语音的声音特征。 |

| 字段 | 约束 |
|---|---|
| `sample_id` | 可选的输出标识符，填写时不能为空。默认使用参考图像的文件名（不含扩展名）。 |
| `task` | 从上述三种任务中选择一种，在样例级别设置。 |
| `global_text` | 整个样例共用的非空文本。可直接填写文本，也可提供已有 UTF-8 文本文件的路径。 |
| `segments` | 非空的有序分段列表，每段包含 `end_frame` 和 `motion_text`。 |
| `motion_text` | 当前分段使用的非空文本。可直接填写文本，也可提供已有 UTF-8 文本文件的路径。 |
| `fps` | 解释 `end_frame` 时使用的源帧率，必须为有限正数，默认为 24。输出帧率固定为 24 fps。 |
| `end_frame` | 按源 `fps` 定义的分段结束帧索引。索引从 0 开始，分段包含结束帧；各段的结束帧索引必须为严格递增的整数。第一段从第 0 帧开始，后续每段从上一段结束帧的下一帧开始。 |
| `reference_image` | 只能指定一张参考图像，路径可写为字符串或仅含一个元素的列表。不接受空列表或多张图像。 |
| `height`、`width` | 必须为 32 的正整数倍，推荐使用 768p 输出分辨率。 |
| `output_frames` | 可选的正整数，指定按 24 fps 导出的视频帧数，不得超过计划生成的总帧数。该参数仅裁剪导出结果，不会减少生成时的计算量。音频会相应裁剪或补充静音，使其时长与导出视频一致。 |

#### ▶️ 推理

<p align="justify">仓库提供的推理配置使用单节点四张 NVIDIA Hopper GPU，采用四路序列并行（SP4）和 FlashAttention-3。请在仓库根目录运行：</p>

```bash
torchrun --standalone --nproc_per_node=4 \
  -m sensenova_realita.infer --config configs/inference.yaml
```
<p align="justify">每个样例的生成结果会保存为一个包含音频和视频的 <code>.mp4</code> 文件，存放在 <code>output_dir</code> 指定的目录中。</p>

> **提示。** 在 [`configs/inference.yaml`](configs/inference.yaml) 中，通过 `input.manifests` 指定输入清单，通过 `output_dir` 设置视频保存目录（默认为 `results/`）。如需快速验证推理流程，可从 [`examples/examples.json`](examples/examples.json) 中复制一条记录，将其放入 JSON 数组并保存为 `examples/smoke_test.json`，然后将 `input.manifests` 设置为 `["examples/smoke_test.json"]`，重新执行上述命令。

<a id="lightx2v-inference"></a>

### ⚡ 使用 LightX2V 推理

LightX2V 通过 FP8 量化、算子融合、中间结果复用和 GPU 间通信优化，加速 SenseNova-Realita 的视频生成。它提供 WebSocket 流式接口，并根据缓冲状态进行调度，使交互过程中的音视频播放保持流畅。

在 LightX2V 的命令行接口（CLI）和 HTTP 服务中，音频驱动视频生成任务使用 `refa2v`（RefA2V），基于文本和参考声音的音视频生成任务使用 `refa2av`（RefA2VA）。

在消费级 RTX 5090 GPU 上的离线基准测试中，两项任务的稳态生成帧率均高于实时播放所需的 24 fps。

| 分辨率 | NVIDIA GeForce RTX 5090 数量 | RefA2V (fps) | RefA2VA (fps) |
|---|---:|---:|---:|
| 544p | 4 | 27.35 | 27.77 |
| 768p | 8 | 24.78 | 25.34 |

**单卡推理。** 使用一张 RTX 5090（32 GB）即可运行 SenseNova-Realita。请按任务选择 [RefA2V](https://github.com/ModelTC/LightX2V/blob/main/configs/minimax_h3_causal/5090/refa2v_fp8_1gpu.json) 或 [RefA2VA](https://github.com/ModelTC/LightX2V/blob/main/configs/minimax_h3_causal/5090/refa2av_fp8_1gpu.json) 配置。

- **Hugging Face 模型权重** · [标准权重](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0) · [FP8](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8) · [GGUF](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-GGUF)
- **部署** · [LightX2V 仓库](https://github.com/ModelTC/LightX2V) · [SenseNova-Realita 推理指南](https://github.com/ModelTC/LightX2V/tree/main/scripts/minimax_h3_causal)

### 💬 社区交流

<table>
<thead>
<tr>
<th align="center">微信交流群</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" valign="middle">
  <img src="https://github.com/user-attachments/assets/4db8e1aa-d582-478c-8eb2-be0c48588227" alt="微信交流群二维码" width="200">
</td>
</tr>
</tbody>
</table>

### 参与贡献

本地检查与 PR 提交流程见[贡献指南](CONTRIBUTING.md)。

### 🤝 致谢

<p align="justify">SenseNova-Realita 的原生推理实现基于 MiniMax-H3 Ref2VA Diffusers 模型、<a href="https://github.com/huggingface/diffusers">Diffusers</a> 和 <a href="https://github.com/Dao-AILab/flash-attention/tree/main/hopper">FlashAttention-3</a> 构建，蒸馏方法基于 <a href="https://github.com/zhuang2002/Self_Gradient_Forcing">Self Gradient Forcing（SGF）</a>。</p>

感谢 ModelTC 团队在 [LightX2V](https://github.com/ModelTC/LightX2V) 中完成 SenseNova-Realita 的推理适配与优化。

### 📚 引用

如果您的研究使用了 SenseNova-Realita，请按以下格式引用本软件版本。

```bibtex
@misc{opensensenova2026realita,
  author = {{OpenSenseNova}},
  title  = {{SenseNova-Realita}},
  year   = {2026},
  note   = {Version 1.0.0},
  url    = {https://github.com/OpenSenseNova/SenseNova-Realita}
}
```

### ⚖️ 许可证

<p align="justify">本仓库代码采用 <a href="LICENSE">Apache License 2.0</a> 许可证发布，第三方依赖仍遵循各自的许可证。模型权重单独分发，使用时须遵守相应权重附带的条款；代码许可证不包含对模型权重的授权。</p>

<p align="justify">代码许可证也不涵盖第三方参考图像、录音或演示内容的相关授权。复用或重新分发这些材料前，请确认已获得所需授权，包括人物肖像和录制声音的相关授权。</p>
