from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from sensenova_realita.distributed.runtime import RUNTIME


def _tensor_spec(batch: dict[str, Any]) -> tuple[dict, dict, dict]:
    tensors: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    tensor_lists: dict[str, list[tuple[tuple[int, ...], torch.dtype]]] = {}
    objects: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            tensors[key] = (tuple(value.shape), value.dtype)
        elif (
            isinstance(value, list)
            and value
            and all(torch.is_tensor(item) for item in value)
        ):
            tensor_lists[key] = [(tuple(item.shape), item.dtype) for item in value]
        else:
            objects[key] = value
    return tensors, tensor_lists, objects


def broadcast_batch(batch: dict[str, Any] | None) -> dict[str, Any]:
    """Broadcast one rank-0 input batch without serializing tensor payloads."""
    if not RUNTIME.initialized:
        raise RuntimeError("distributed runtime is not initialized")
    if RUNTIME.world_size == 1:
        if batch is None:
            raise ValueError("rank 0 must provide a batch")
        tensors, tensor_lists, objects = _tensor_spec(batch)
        result = dict(objects)
        for key in tensors:
            result[key] = batch[key].to(RUNTIME.device).contiguous()
        for key in tensor_lists:
            result[key] = [
                tensor.to(RUNTIME.device).contiguous() for tensor in batch[key]
            ]
        return result
    if RUNTIME.is_main:
        if batch is None:
            raise ValueError("rank 0 must provide a batch")
        tensors, tensor_lists, objects = _tensor_spec(batch)
        metadata = [tensors, tensor_lists, objects]
    else:
        metadata = [None, None, None]
    dist.broadcast_object_list(metadata, src=0, group=RUNTIME.group)
    tensors, tensor_lists, objects = metadata
    result = dict(objects)
    for key, (shape, dtype) in tensors.items():
        tensor = (
            batch[key].to(RUNTIME.device).contiguous()
            if RUNTIME.is_main
            else torch.empty(shape, dtype=dtype, device=RUNTIME.device)
        )
        dist.broadcast(tensor, src=0, group=RUNTIME.group)
        result[key] = tensor
    for key, specs in tensor_lists.items():
        values = []
        for index, (shape, dtype) in enumerate(specs):
            tensor = (
                batch[key][index].to(RUNTIME.device).contiguous()
                if RUNTIME.is_main
                else torch.empty(shape, dtype=dtype, device=RUNTIME.device)
            )
            dist.broadcast(tensor, src=0, group=RUNTIME.group)
            values.append(tensor)
        result[key] = values
    return result
