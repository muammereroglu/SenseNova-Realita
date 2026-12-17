from __future__ import annotations

import contextlib
import gc
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id
from PIL import Image
from tqdm import tqdm

from sensenova_realita.config import InferenceConfig
from sensenova_realita.data import H3Task
from sensenova_realita.distributed.runtime import RUNTIME, shard_module
from sensenova_realita.models import REALITA_TRANSFORMER_SUBFOLDER
from sensenova_realita.models.kv_cache import KVCache
from sensenova_realita.models.text_encoder import PromptEncoder
from sensenova_realita.models.transformer import CausalTransformer
from sensenova_realita.models.vae import CausalAudioEncoder, VAEHandler
from sensenova_realita.packing import (
    PIXEL_MEAN,
    PIXEL_STD,
    ImageReferenceGeometry,
    PackedSequence,
    audio_latent_num_frames,
    build_row_timesteps,
    patchify_video_latents,
    video_latent_num_frames,
)
from sensenova_realita.scheduler import H3Sigma, H3State, RenoiseScheduler
from sensenova_realita.streaming import (
    GLOBAL_KEY,
    REFERENCE_KEY,
    CacheKey,
    StreamingPlan,
    build_streaming_plan,
    chunk_key,
    prompt_key,
)

LOGGER = logging.getLogger(__name__)

REFERENCE_NOISE_AUGMENTATION = 0.999
VIDEO_LATENT_CHANNELS = 24
AUDIO_LATENT_CHANNELS = 32
_DTYPE_MAP: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def _attach_block_cpu_offload(
    blocks: tuple[nn.Module, ...], device: torch.device
) -> None:
    """Stream heavy transformer blocks one at a time between CPU RAM and GPU."""

    def move_to_device(module: nn.Module, _inputs: tuple) -> None:
        module.to(device, non_blocking=True)

    def move_to_cpu(module: nn.Module, _inputs: tuple, _output: object) -> None:
        module.to("cpu", non_blocking=True)

    for block in blocks:
        block.to("cpu")
        block.register_forward_pre_hook(move_to_device)
        block.register_forward_hook(move_to_cpu)


def _move_non_offloaded(
    module: nn.Module,
    offloaded_blocks: tuple[nn.Module, ...],
    device: torch.device | str,
) -> None:
    """Move only parameters and buffers outside the sequentially offloaded blocks."""
    target = torch.device(device)
    excluded = {id(sub) for block in offloaded_blocks for sub in block.modules()}
    for sub in module.modules():
        if id(sub) in excluded:
            continue
        for param in sub.parameters(recurse=False):
            if param.device != target:
                param.data = param.data.to(device=target)
        for name, buf in sub.named_buffers(recurse=False):
            if buf is not None and buf.device != target:
                sub._buffers[name] = buf.to(device=target)


def _main_revision(repo_id: str) -> str:
    result: list[str | None] = [None, None]
    try:
        if RUNTIME.is_main:
            config_path = hf_hub_download(
                repo_id,
                "config.json",
                subfolder=REALITA_TRANSFORMER_SUBFOLDER,
                revision="main",
                local_files_only=HF_HUB_OFFLINE,
            )
            # Keep the snapshot path so the parent directory identifies the commit.
            commit = Path(config_path).parents[1].name
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise RuntimeError(
                    f"invalid commit SHA in Hub cache path: {config_path}"
                )
            result[0] = commit
    except Exception as error:
        result[1] = str(error)
        raise
    finally:
        if RUNTIME.world_size > 1:
            dist.broadcast_object_list(result, src=0, group=RUNTIME.group)

    commit, error_message = result
    if commit is None:
        raise RuntimeError(f"could not resolve main for {repo_id}: {error_message}")
    return commit


def _model_source(
    repo_path: str | Path, revision: str | None
) -> tuple[str, str | None]:
    local_path = Path(repo_path).expanduser()
    if local_path.is_dir():
        return str(local_path.resolve()), None
    if local_path.exists() or local_path.is_symlink():
        raise NotADirectoryError(f"model repository is not a directory: {local_path}")
    if isinstance(repo_path, Path):
        raise FileNotFoundError(f"local model repository not found: {local_path}")
    try:
        validate_repo_id(repo_path)
    except HFValidationError as error:
        raise FileNotFoundError(
            f"local model repository not found: {local_path}"
        ) from error
    if revision is None:
        revision = _main_revision(repo_path)
    return repo_path, revision.lower()


@dataclass
class PreparedInput:
    prompt_embeds: torch.Tensor
    tag_blocks: tuple[torch.Tensor, ...]
    geometry: torch.Tensor
    references: list[ImageReferenceGeometry]
    clean_reference_video: torch.Tensor
    reference_audio: torch.Tensor | None
    segment_starts: tuple[int, ...]
    num_frames: int
    task: H3Task
    target_audio: torch.Tensor


class SenseNovaRealitaPipeline:
    """SenseNova-Realita inference pipeline."""

    @classmethod
    def from_pretrained(
        cls, repo_path: str | Path, *, config: InferenceConfig
    ) -> SenseNovaRealitaPipeline:
        """Load a local model directory or a Hugging Face model repository."""
        return cls(config, repo_path=repo_path)

    def __init__(
        self, config: InferenceConfig, *, repo_path: str | Path | None = None
    ) -> None:
        if not RUNTIME.initialized:
            raise RuntimeError("distributed runtime must be initialized first")
        self.config = config
        self.device = RUNTIME.device
        self.dtype = _DTYPE_MAP[config.model.dtype]
        self.offload = config.model.offload
        if self.offload != "none" and RUNTIME.world_size > 1:
            raise ValueError(
                "model.offload is only supported for single-GPU (sp_size=1) inference"
            )
        if (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and self.dtype == torch.bfloat16
        ):
            major, minor = torch.cuda.get_device_capability(self.device)
            if major < 8 and RUNTIME.is_main:
                LOGGER.warning(
                    "GPU compute capability sm_%d%d lacks native BF16 Tensor Cores; "
                    "consider setting model.dtype: fp16 for faster Turing inference.",
                    major,
                    minor,
                )

        source, revision = _model_source(
            config.model.repo_path if repo_path is None else repo_path,
            config.model.revision,
        )
        if revision is None:
            transformer_config = Path(
                source, REALITA_TRANSFORMER_SUBFOLDER, "config.json"
            )
            if not transformer_config.is_file():
                raise FileNotFoundError(
                    f"Realita transformer config not found: {transformer_config}"
                )

        self.prompt_encoder = PromptEncoder(
            source, self.dtype, self.device, revision=revision
        )
        self._prompt_offload_blocks: tuple[nn.Module, ...] = ()
        if self.offload == "none":
            self.prompt_encoder.encoder = shard_module(
                self.prompt_encoder.encoder, dtype=self.dtype
            )
        elif self.offload == "sequential":
            self._prompt_offload_blocks = tuple(
                self.prompt_encoder.encoder.get_fsdp_wrap_module_list()
            )
            _attach_block_cpu_offload(self._prompt_offload_blocks, self.device)

        self.vae = VAEHandler(
            source,
            self.device,
            revision=revision,
            move_to_device=self.offload == "none",
        )

        transformer, loading_info = CausalTransformer.from_pretrained(
            source,
            subfolder=REALITA_TRANSFORMER_SUBFOLDER,
            revision=revision,
            dtype=self.dtype,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            local_files_only=revision is None or HF_HUB_OFFLINE,
            output_loading_info=True,
        )
        if any(loading_info.values()):
            raise RuntimeError(
                f"Realita transformer weights do not match: {loading_info}"
            )
        transformer.requires_grad_(False).eval()
        self.attention_backend = transformer.set_attention_backend(
            config.attention.backend, device=self.device
        )
        self._transformer_offload_blocks: tuple[nn.Module, ...] = ()
        if self.offload == "none":
            self.transformer = shard_module(
                transformer, dtype=self.dtype, reduce_dtype=torch.float32
            )
        else:
            if self.offload == "sequential":
                self._transformer_offload_blocks = tuple(
                    transformer.get_fsdp_wrap_module_list()
                )
                _attach_block_cpu_offload(self._transformer_offload_blocks, self.device)
            self.transformer = transformer

        if RUNTIME.is_main:
            LOGGER.info(
                "pipeline ready: dtype=%s attention=%s offload=%s sp_size=%d",
                config.model.dtype,
                self.attention_backend,
                self.offload,
                RUNTIME.sp_size,
            )
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _empty_cuda_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    @contextlib.contextmanager
    def _activate_module(
        self, module: nn.Module, offloaded_blocks: tuple[nn.Module, ...]
    ) -> Iterator[None]:
        if self.offload == "none":
            yield
            return
        if self.offload == "model":
            module.to(self.device)
        else:
            _move_non_offloaded(module, offloaded_blocks, self.device)
        try:
            yield
        finally:
            if self.offload == "model":
                module.to("cpu")
            else:
                _move_non_offloaded(module, offloaded_blocks, "cpu")
            self._empty_cuda_cache()

    @contextlib.contextmanager
    def _activate_vae_component(self, component: nn.Module) -> Iterator[None]:
        if self.offload == "none":
            yield
            return
        component.to(self.device)
        try:
            yield
        finally:
            component.to("cpu")
            self._empty_cuda_cache()

    @staticmethod
    def _reference_images(batch: dict) -> list[Image.Image]:
        values = batch.get("reference_image")
        if not isinstance(values, list) or len(values) != 1:
            raise ValueError("reference_image must contain exactly one tensor")
        images = []
        for value in values:
            if not torch.is_tensor(value) or value.ndim != 4 or value.shape[0] != 1:
                raise ValueError("reference images must have shape [1,3,H,W]")
            pixels = value[0].detach().to("cpu")
            if pixels.shape[0] != 3 or pixels.shape[-2] % 32 or pixels.shape[-1] % 32:
                raise ValueError("prepared reference images must be RGB and 32-aligned")
            if pixels.dtype != torch.uint8:
                pixels = pixels.float()
                if pixels.min() < 0:
                    pixels = pixels.add(1).div(2)
                if pixels.max() <= 1:
                    pixels = pixels.mul(255)
                pixels = pixels.round().clamp(0, 255).to(torch.uint8)
            array = pixels.permute(1, 2, 0).contiguous().numpy()
            images.append(Image.fromarray(array, mode="RGB"))
        return images

    @torch.no_grad()
    def _encode_reference_images(
        self, images: list[Image.Image]
    ) -> tuple[torch.Tensor, list[ImageReferenceGeometry]]:
        video_vae = self.vae.vae
        pixel_mean = torch.tensor(PIXEL_MEAN, device=self.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(PIXEL_STD, device=self.device).view(1, -1, 1, 1, 1)
        latent_mean = torch.tensor(video_vae.config.latents_mean).view(1, -1, 1, 1, 1)
        latent_std = torch.tensor(video_vae.config.latents_std).view(1, -1, 1, 1, 1)
        rows = []
        geometries = []
        for image in images:
            pixels = torch.from_numpy(np.asarray(image).copy()).to(self.device)
            pixels = pixels.permute(2, 0, 1)[None, :, None].float().div(255)
            moments = video_vae._encode_clip((pixels - pixel_mean) / pixel_std)
            posterior = DiagonalGaussianDistribution(moments)
            latents = posterior.sample(generator=torch.Generator().manual_seed(42))
            latents = latents.to(torch.float16).float().cpu()
            if latents.shape[2] != 1:
                raise RuntimeError("reference image VAE must emit one latent frame")
            geometry = ImageReferenceGeometry(
                latent_height=latents.shape[3], latent_width=latents.shape[4]
            )
            geometries.append(geometry)
            rows.append(patchify_video_latents((latents - latent_mean) / latent_std))
        return torch.cat(rows)[None].to(self.device), geometries

    @torch.no_grad()
    def _encode_reference_audio(self, batch: dict) -> torch.Tensor:
        audio = batch.get("ref_audio_array")
        if (
            not torch.is_tensor(audio)
            or audio.ndim not in (2, 3)
            or audio.shape[0] != 1
        ):
            raise ValueError("RefA2VA requires ref_audio_array shaped [1,S] or [1,C,S]")
        audio = audio if audio.ndim == 2 else audio[0]
        if audio.shape[0] not in (1, 2) or not audio.shape[-1]:
            raise ValueError("reference audio must be nonempty mono or stereo")
        audio = audio.to(self.device, torch.float32)
        if audio.shape[0] == 1:
            audio = audio.expand(2, -1)
        return self.vae.encode_audio_rows(audio.unsqueeze(1).contiguous())

    def _normalize_target_audio(
        self, batch: dict, task: H3Task, num_audio_latents: int
    ) -> torch.Tensor:
        if task != H3Task.refa2v:
            return torch.empty(0, device=self.device)
        audio = batch.get("audio_array")
        if (
            not torch.is_tensor(audio)
            or audio.ndim not in (2, 3)
            or audio.shape[0] != 1
        ):
            raise ValueError("RefA2V requires audio_array shaped [1,S] or [1,C,S]")
        audio = audio[0].unsqueeze(0) if audio.ndim == 2 else audio[0]
        if audio.shape[0] == 0:
            raise ValueError("target audio is empty")
        target_samples = num_audio_latents * self.vae.audio_vae.hop_length
        audio = audio[..., :target_samples].to(self.device, torch.float32)
        audio = F.pad(audio, (0, target_samples - audio.shape[-1]))
        audio = audio.expand(2, -1) if audio.shape[0] == 1 else audio[:2]
        return audio.unsqueeze(1).contiguous()

    @torch.no_grad()
    def preprocess(self, batch: dict) -> PreparedInput:
        shape = batch.get("video_shape")
        if not torch.is_tensor(shape) or shape.shape != (1, 3):
            raise ValueError("video_shape must have shape [1,3]")
        num_frames, height, width = map(int, shape[0].tolist())
        if num_frames % 17 != 5 or height % 32 or width % 32:
            raise ValueError("target must have 17*n+5 frames and a 32-aligned canvas")

        prompts = batch.get("prompt")
        motions = batch.get("motion_prompts")
        starts = batch.get("motion_segment_starts")
        tasks = batch.get("task")
        if not isinstance(prompts, list) or len(prompts) != 1 or not prompts[0].strip():
            raise ValueError("prompt must contain one nonempty string")
        if (
            not isinstance(motions, list)
            or not motions
            or not all(isinstance(text, str) and text.strip() for text in motions)
        ):
            raise ValueError("motion_prompts must contain nonempty strings")
        if not torch.is_tensor(starts) or starts.ndim != 1:
            raise ValueError("motion_segment_starts must be one-dimensional")
        segment_starts = tuple(map(int, starts.tolist()))
        if len(segment_starts) != len(motions):
            raise ValueError("motion prompts and segment starts differ in length")
        if not isinstance(tasks, list) or len(tasks) != 1:
            raise ValueError("task must contain exactly one value")
        task = H3Task(tasks[0])

        images = self._reference_images(batch)
        with self._activate_module(
            self.prompt_encoder.encoder, self._prompt_offload_blocks
        ):
            global_block = self.prompt_encoder.encode_reference_prompt(
                prompts[0], images, int(task == H3Task.refa2va)
            )
            motion_blocks = [self.prompt_encoder.encode_text(text) for text in motions]
        blocks = (global_block, *motion_blocks)
        prompt_embeds = torch.cat([block[0] for block in blocks], dim=1).to(self.dtype)
        tag_blocks = tuple(block[1].cpu() for block in blocks)

        with self._activate_vae_component(self.vae.vae):
            clean_reference, references = self._encode_reference_images(images)
        if task == H3Task.refa2va:
            with self._activate_vae_component(self.vae.audio_vae):
                reference_audio = self._encode_reference_audio(batch)
        else:
            reference_audio = None
        geometry = torch.tensor(
            [
                video_latent_num_frames(num_frames),
                height // 16,
                width // 16,
                audio_latent_num_frames(num_frames),
            ],
            device=self.device,
            dtype=torch.long,
        )
        target_audio = self._normalize_target_audio(batch, task, int(geometry[3]))
        return PreparedInput(
            prompt_embeds=prompt_embeds,
            tag_blocks=tag_blocks,
            geometry=geometry,
            references=references,
            clean_reference_video=clean_reference,
            reference_audio=reference_audio,
            segment_starts=segment_starts,
            num_frames=num_frames,
            task=task,
            target_audio=target_audio,
        )

    def _noise_state(
        self, prepared: PreparedInput, generator: torch.Generator
    ) -> tuple[H3State, torch.Tensor]:
        reference_noise = []
        for reference in prepared.references:
            noise = torch.randn(
                (
                    1,
                    VIDEO_LATENT_CHANNELS,
                    reference.num_latent_frames,
                    reference.latent_height,
                    reference.latent_width,
                ),
                generator=generator,
                device=self.device,
            )
            reference_noise.append(patchify_video_latents(noise))
        condition_noise = torch.cat(reference_noise)[None]
        condition = (
            REFERENCE_NOISE_AUGMENTATION * prepared.clean_reference_video
            + (1.0 - REFERENCE_NOISE_AUGMENTATION) * condition_noise
        )
        nlf, height, width, audio = map(int, prepared.geometry.tolist())
        video = torch.randn(
            (1, VIDEO_LATENT_CHANNELS, nlf, height, width),
            generator=generator,
            device=self.device,
        )
        state = H3State(
            patchify_video_latents(video)[None],
            torch.randn(
                (1, 2 * audio, AUDIO_LATENT_CHANNELS),
                generator=generator,
                device=self.device,
            ),
        )
        return H3State(state.video.cpu(), state.audio.cpu()), condition

    def _plan(self, prepared: PreparedInput) -> StreamingPlan:
        nlf, height, width, audio = map(int, prepared.geometry.tolist())
        reference_audio_latents = (
            0
            if prepared.reference_audio is None
            else prepared.reference_audio.shape[1] // 2
        )
        return build_streaming_plan(
            text_token_tags=prepared.tag_blocks,
            references=prepared.references,
            num_reference_audio_latents=reference_audio_latents,
            num_latent_frames=nlf,
            latent_height=height,
            latent_width=width,
            num_audio_latents=audio,
            segment_starts=prepared.segment_starts,
            policy=self.config.attention,
        )

    @staticmethod
    def _layout_to_device(
        layout: PackedSequence, device: torch.device
    ) -> PackedSequence:
        return PackedSequence(
            sequence_length=layout.sequence_length,
            position_ids=layout.position_ids.to(device),
            token_tags=layout.token_tags.to(device),
            video_indices=layout.video_indices.to(device),
            audio_indices=layout.audio_indices.to(device),
            text_indices=layout.text_indices.to(device),
            num_condition_video_rows=layout.num_condition_video_rows,
            num_condition_audio_rows=layout.num_condition_audio_rows,
        )

    def _prefill(
        self,
        cache: KVCache,
        layout_cpu: PackedSequence,
        *,
        entry_key: CacheKey,
        prefix_keys: tuple[CacheKey, ...],
        prompt_embeds: torch.Tensor,
        video: torch.Tensor | None = None,
        audio: torch.Tensor | None = None,
    ) -> None:
        timesteps, indices = build_row_timesteps(
            layout_cpu,
            video_timestep=1.0,
            audio_timestep=1.0,
            condition_video_timestep=REFERENCE_NOISE_AUGMENTATION,
            condition_audio_timestep=1.0,
        )
        layout = self._layout_to_device(layout_cpu, self.device)
        cache.prepare(entry_key, prefix_keys, persist=True)
        self.transformer(
            hidden_states=None,
            audio_hidden_states=None,
            condition_video_states=video,
            condition_audio_states=audio,
            encoder_hidden_states=prompt_embeds,
            timestep=timesteps.to(self.device),
            timestep_indices=indices.to(self.device),
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            kv_cache=cache,
            streaming_mode="condition",
        )

    def _forward_chunk(
        self,
        cache: KVCache,
        plan: StreamingPlan,
        state: H3State,
        sigma: H3Sigma,
        chunk_index: int,
        *,
        clean: bool,
        empty_prompt: torch.Tensor,
    ) -> H3State:
        layout_cpu = plan.chunk_layout(chunk_index)
        video_t = 1.0 if clean else 1.0 - float(sigma.video[0])
        audio_t = 1.0 if clean else 1.0 - float(sigma.audio[0])
        timesteps, indices = build_row_timesteps(
            layout_cpu,
            video_timestep=video_t,
            audio_timestep=audio_t,
        )
        layout = self._layout_to_device(layout_cpu, self.device)
        entry_key = chunk_key(chunk_index) if clean else ("noisy", chunk_index)
        prefix_keys = (
            plan.clean_prefix_keys(chunk_index)
            if clean
            else plan.noisy_prefix_keys(chunk_index)
        )
        cache.prepare(entry_key, prefix_keys, persist=clean)
        output = self.transformer(
            hidden_states=state.video,
            audio_hidden_states=state.audio,
            encoder_hidden_states=empty_prompt,
            timestep=timesteps.to(self.device),
            timestep_indices=indices.to(self.device),
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            kv_cache=cache,
            streaming_mode="chunk",
            chunk_index=chunk_index,
        )
        if output is None:
            raise RuntimeError("transformer returned no chunk output")
        return H3State(video=-output.sample, audio=-output.audio_sample)

    @torch.no_grad()
    def generate(
        self, prepared: PreparedInput, scheduler: RenoiseScheduler, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Generate jointly across ranks and return decoded media on rank 0."""
        plan = self._plan(prepared)
        lengths = tuple(tags.numel() for tags in prepared.tag_blocks)
        blocks = torch.split(prepared.prompt_embeds, lengths, dim=1)
        empty_prompt = blocks[0][:, :0]
        cache = KVCache(
            num_blocks=len(self.transformer.transformer_blocks),
            plan=plan,
            offload_to_cpu=self.offload == "sequential",
        )
        generator = torch.Generator(self.device).manual_seed(seed)
        noise, condition_video = self._noise_state(prepared, generator)
        scheduler.set_timesteps(self.config.num_inference_steps, self.device)

        use_clean_audio = prepared.task == H3Task.refa2v
        if use_clean_audio != bool(prepared.target_audio.numel()):
            raise ValueError("only RefA2V accepts target audio")
        audio_encoder = (
            CausalAudioEncoder(self.vae.audio_vae, prepared.target_audio)
            if use_clean_audio
            else None
        )
        total_audio = plan.num_audio_latents
        video_outputs = []
        audio_outputs = []
        generated_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
        active_segment = None
        defer_decode = self.offload != "none"

        output_decoders = None
        if RUNTIME.is_main:
            output_decoders = (
                self.vae.create_video_decoder(prepared.geometry, prepared.num_frames),
                self.vae.create_audio_decoder(total_audio),
            )

        try:
            with self._activate_module(
                self.transformer, self._transformer_offload_blocks
            ):
                self._prefill(
                    cache,
                    plan.global_layout(),
                    entry_key=GLOBAL_KEY,
                    prefix_keys=(),
                    prompt_embeds=blocks[0],
                )
                self._prefill(
                    cache,
                    plan.reference_layout(),
                    entry_key=REFERENCE_KEY,
                    prefix_keys=(GLOBAL_KEY,),
                    prompt_embeds=empty_prompt,
                    video=condition_video,
                    audio=prepared.reference_audio,
                )
                cache.finalize_condition()

                for chunk_index in tqdm(
                    range(plan.num_chunks),
                    disable=not RUNTIME.is_main,
                    desc="generating",
                ):
                    segment = plan.segment_index(chunk_index)
                    if segment != active_segment:
                        self._prefill(
                            cache,
                            plan.prompt_layout(segment),
                            entry_key=prompt_key(segment),
                            prefix_keys=plan.fixed_keys(),
                            prompt_embeds=blocks[segment + 1],
                        )
                        active_segment = segment

                    video_slice, audio_slice = plan.chunk_slices(chunk_index)
                    video_state = noise.video[:, video_slice].to(self.device)
                    if audio_encoder is None:
                        left = noise.audio[:, audio_slice]
                        right_slice = slice(
                            total_audio + audio_slice.start,
                            total_audio + audio_slice.stop,
                        )
                        right = noise.audio[:, right_slice]
                        audio_state = torch.cat((left, right), dim=1).to(self.device)
                    else:
                        with self._activate_vae_component(self.vae.audio_vae):
                            audio_state = audio_encoder.encode_until(audio_slice.stop)
                    state = H3State(video_state, audio_state)

                    for step_index in range(self.config.num_inference_steps):
                        sigma = scheduler.sigma_at(step_index, 1)
                        next_sigma = scheduler.sigma_at(step_index + 1, 1)
                        if use_clean_audio:
                            zero = torch.zeros_like(sigma.audio)
                            sigma = H3Sigma(sigma.video, zero)
                            next_sigma = H3Sigma(next_sigma.video, zero)
                        prediction = self._forward_chunk(
                            cache,
                            plan,
                            state,
                            sigma,
                            chunk_index,
                            clean=False,
                            empty_prompt=empty_prompt,
                        )
                        step_noise = H3State(
                            torch.randn(
                                state.video.shape,
                                generator=generator,
                                device=self.device,
                            ),
                            torch.randn(
                                state.audio.shape,
                                generator=generator,
                                device=self.device,
                            ),
                        )
                        state = scheduler.step(
                            state, prediction, sigma, next_sigma, step_noise
                        )
                        if use_clean_audio:
                            state = H3State(state.video, audio_state)

                    clean_sigma = H3Sigma(
                        torch.zeros(1, device=self.device),
                        torch.zeros(1, device=self.device),
                    )
                    self._forward_chunk(
                        cache,
                        plan,
                        state,
                        clean_sigma,
                        chunk_index,
                        clean=True,
                        empty_prompt=empty_prompt,
                    )
                    cache.finish_chunk(chunk_index)
                    if output_decoders is not None:
                        if defer_decode:
                            generated_chunks.append(
                                (
                                    state.video.detach().cpu(),
                                    state.audio.detach().cpu(),
                                )
                            )
                        else:
                            video_decoder, audio_decoder = output_decoders
                            video_outputs.extend(
                                frames.cpu()
                                for frames in video_decoder.push(state.video)
                            )
                            audio_outputs.extend(
                                audio.cpu()
                                for _, audio in audio_decoder.push(state.audio)
                            )
        finally:
            cache.clear()
            self._empty_cuda_cache()

        if output_decoders is None:
            return None
        video_decoder, audio_decoder = output_decoders
        if defer_decode:
            with self._activate_vae_component(self.vae.vae):
                for chunk_video, _ in generated_chunks:
                    video_outputs.extend(
                        frames.cpu()
                        for frames in video_decoder.push(chunk_video.to(self.device))
                    )
                video_outputs.append(video_decoder.finish().cpu())
            with self._activate_vae_component(self.vae.audio_vae):
                for _, chunk_audio in generated_chunks:
                    audio_outputs.extend(
                        audio.cpu()
                        for _, audio in audio_decoder.push(chunk_audio.to(self.device))
                    )
                _, audio_tail = audio_decoder.finish()
                audio_outputs.append(audio_tail.cpu())
        else:
            video_outputs.append(video_decoder.finish().cpu())
            _, audio_tail = audio_decoder.finish()
            audio_outputs.append(audio_tail.cpu())
        return (
            torch.cat(video_outputs, dim=2),
            torch.cat(audio_outputs, dim=-1),
        )
