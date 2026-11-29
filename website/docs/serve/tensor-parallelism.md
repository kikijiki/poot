---
id: tensor-parallelism
title: Tensor parallelism
sidebar_position: 12
---

# Tensor parallelism

`--placement tensor:ORD,ORD,...` asks for one tensor-parallel rank per GPU ordinal. `--placement pipeline:ORD,ORD,...` splits the layers across GPUs instead. No environment variable selects either.

## Which backends can group

A backend runs a group only if its devices can copy values to one another and order each other's work. Today only `ptx` devices report that capability. A group on `wgpu`, `rocm` or `vulkan` is refused at startup, naming the missing peer copy, before any GPU opens. The ROCm backend drives the first GPU only. With `--backend auto`, a group opens on `ptx`.

## Adapters

A tensor group serves no LoRA adapter: a request naming one is refused.

## Timing

With `--device-timing`, each GPU of a group measures its own stages. The step's device time is the sum over all stages. GPU clocks are not comparable, so a group reports no span across them. This counts every GPU's work, including work that ran at the same time on different GPUs.

## What a rank holds

- Weights are divided by role (Q, K, V, gate and up by output; O and down by input), and every rank loads only its share.
- The paged KV pool is divided by KV heads, so each rank holds its own heads of every pool.
- The memory fit checks each rank against its own GPU, including its pool and state bytes. A short rank stops startup naming it.
- A head count that does not divide over the ranks is refused at startup by name.

## What is verified

Verified on NVIDIA GPUs joined by NVLink:

- Tensor groups and layer pipelines served requests on two GPUs of one node. Greedy requests matched the single-GPU result to rounding, and sampled requests matched the single-GPU sampler's tokens.
- A tensor group of four GPUs decoded a tiny model to the single-GPU logits, every rank summing the partials of all four.

Not covered: serving a group of four, a real checkpoint, and GPUs that reach each other only across CPU sockets. At startup the server copies test patterns through each peer link and reads them back; a link whose direct copy delivers other bytes than it was given (seen on PCIe pairs that report peer access) is refused with `PeerCopyUndelivered` instead of serving corrupted output.

Design: [Serving design](../architecture/serving-design.mdx).
