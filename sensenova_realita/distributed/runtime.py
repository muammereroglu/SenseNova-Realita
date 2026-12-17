from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard


@dataclass
class DistributedRuntime:
    initialized: bool = False
    rank: int = 0
    world_size: int = 1
    sp_size: int = 1
    sp_rank: int = 0
    device: torch.device = torch.device("cpu")
    mesh: DeviceMesh | None = None
    group: dist.ProcessGroup | None = None

    @property
    def sequence_parallel(self) -> bool:
        return self.sp_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


RUNTIME = DistributedRuntime()


def initialize(sp_size: int) -> DistributedRuntime:
    if not torch.cuda.is_available():
        raise RuntimeError("SenseNova-Realita inference requires CUDA")

    distributed_env = "WORLD_SIZE" in os.environ and "RANK" in os.environ
    if sp_size == 1 and not dist.is_initialized() and not distributed_env:
        local_rank_raw = os.environ.get("LOCAL_RANK", "0")
        try:
            local_rank = int(local_rank_raw)
        except ValueError as error:
            raise RuntimeError(
                f"invalid LOCAL_RANK value: {local_rank_raw!r}"
            ) from error
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        RUNTIME.initialized = True
        RUNTIME.rank = 0
        RUNTIME.world_size = 1
        RUNTIME.sp_size = 1
        RUNTIME.sp_rank = 0
        RUNTIME.device = device
        RUNTIME.mesh = None
        RUNTIME.group = None
        return RUNTIME

    if not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size != sp_size:
        raise ValueError(
            "this minimal runtime uses one sequence-parallel group; "
            f"world_size ({world_size}) must equal sp_size ({sp_size})"
        )
    try:
        local_rank = int(os.environ["LOCAL_RANK"])
    except (KeyError, ValueError) as error:
        raise RuntimeError("torchrun must provide a valid LOCAL_RANK") from error
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("sp",))
    RUNTIME.initialized = True
    RUNTIME.rank = rank
    RUNTIME.world_size = world_size
    RUNTIME.sp_size = sp_size
    RUNTIME.sp_rank = rank
    RUNTIME.device = device
    RUNTIME.mesh = mesh
    RUNTIME.group = mesh.get_group()
    return RUNTIME


def barrier() -> None:
    if RUNTIME.world_size > 1 and dist.is_initialized():
        dist.barrier(group=RUNTIME.group)


def shard_module(
    model: nn.Module,
    *,
    dtype: torch.dtype,
    reduce_dtype: torch.dtype | None = None,
) -> nn.Module:
    if not RUNTIME.initialized:
        raise RuntimeError("distributed runtime is not initialized")
    if RUNTIME.world_size == 1:
        return model.to(device=RUNTIME.device, dtype=dtype)
    if RUNTIME.mesh is None:
        raise RuntimeError("distributed runtime mesh is not initialized")
    policy = MixedPrecisionPolicy(
        param_dtype=dtype,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    kwargs = {
        "mesh": RUNTIME.mesh,
        "reshard_after_forward": True,
        "mp_policy": policy,
    }
    for block in model.get_fsdp_wrap_module_list():  # type: ignore[attr-defined]
        fully_shard(block, **kwargs)
    fully_shard(model, **kwargs)
    return model
