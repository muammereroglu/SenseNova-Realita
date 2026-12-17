from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers.utils.export_utils import encode_video

from sensenova_realita.config import InferenceConfig
from sensenova_realita.data import build_batch, load_manifests
from sensenova_realita.distributed.broadcast import broadcast_batch
from sensenova_realita.distributed.runtime import barrier, initialize
from sensenova_realita.packing import FPS
from sensenova_realita.pipeline import SenseNovaRealitaPipeline
from sensenova_realita.scheduler import RenoiseScheduler

LOGGER = logging.getLogger(__name__)


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return name or "sample"


def _output_frame_count(
    sample_id: str, output_frames: int | None, generated_frames: int
) -> int:
    if output_frames is None:
        return generated_frames
    if type(output_frames) is not int or not 1 <= output_frames <= generated_frames:
        raise ValueError(
            f"{sample_id}: invalid output_frames {output_frames!r} "
            f"for {generated_frames} generated frames"
        )
    return output_frames


def _save_result(
    output_dir: str | Path,
    *,
    sample_id: str,
    video: torch.Tensor,
    audio: torch.Tensor,
    audio_sample_rate: int,
    output_frames: int | None = None,
) -> Path:
    if video.ndim != 5 or video.shape[0] != 1 or video.shape[1] != 3:
        raise ValueError(f"video must have shape [1,3,T,H,W], got {video.shape}")
    if audio.ndim != 3 or audio.shape[0] != 1:
        raise ValueError(f"audio must have shape [1,C,S], got {audio.shape}")
    frame_count = _output_frame_count(sample_id, output_frames, video.shape[2])
    audio_samples = round(frame_count * audio_sample_rate / FPS)
    directory = Path(output_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    video_path = directory / f"{_safe_name(sample_id)}.mp4"

    frames = (
        video[0, :, :frame_count]
        .permute(1, 2, 3, 0)
        .mul(255)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .cpu()
    )
    waveform = audio[0, :, :audio_samples].float().cpu()
    if waveform.shape[-1] < audio_samples:
        waveform = F.pad(waveform, (0, audio_samples - waveform.shape[-1]))
    encode_video(
        frames,
        fps=FPS,
        output_path=str(video_path),
        audio=waveform,
        audio_sample_rate=audio_sample_rate,
    )
    return video_path


def run(config: InferenceConfig) -> None:
    runtime = initialize(config.sp_size)
    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format=f"%(asctime)s | rank {runtime.rank} | %(levelname)s | %(message)s",
    )
    items = load_manifests(config.input.manifests)
    output_dir = config.output_dir.expanduser().resolve()
    if runtime.is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("loaded %d sample(s)", len(items))
    barrier()

    pipeline = SenseNovaRealitaPipeline.from_pretrained(
        config.model.repo_path, config=config
    )
    scheduler = RenoiseScheduler(
        video_shift=config.video_flow_shift,
        audio_shift=config.audio_flow_shift,
    )
    for sample_index, item in enumerate(items):
        local_batch = build_batch(item, config.input) if runtime.is_main else None
        batch = broadcast_batch(local_batch)
        prepared = pipeline.preprocess(batch)
        sample_id = batch["video_name"][0]
        output_frames = _output_frame_count(
            sample_id, item.value.get("output_frames"), prepared.num_frames
        )
        del batch, local_batch
        torch.cuda.empty_cache()
        if runtime.is_main:
            LOGGER.info(
                "generating sample %d/%d: %s (seed=%d)",
                sample_index + 1,
                len(items),
                sample_id,
                config.seed,
            )
        result = pipeline.generate(prepared, scheduler, config.seed)
        if runtime.is_main:
            if result is None:
                raise RuntimeError("rank 0 did not decode the generated output")
            video, audio = result
            video_path = _save_result(
                output_dir,
                sample_id=f"{sample_index:06d}_{sample_id}",
                video=video,
                audio=audio,
                audio_sample_rate=config.input.audio_sample_rate,
                output_frames=output_frames,
            )
            LOGGER.info("saved %s", video_path)
            del video, audio
        del result
        barrier()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="SenseNova-Realita inference runtime")
    parser.add_argument(
        "--config", default="configs/inference.yaml", help="inference YAML path"
    )
    args = parser.parse_args()
    run(InferenceConfig.load(args.config))


if __name__ == "__main__":
    main()
