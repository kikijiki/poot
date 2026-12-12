# Pre-baked benchmark image

A public Docker image that bakes the five baseline engines and the harness so a RunPod pod boots ready in about
a minute instead of spending an hour and a half on installs. It is pushed to GHCR as a **public** package (free
storage and egress) and pulled by the standard RunPod MCP `create-pod` via `imageName`, with no registry
credential and no network volume.

The image holds the benchmark tooling and the public engine installs only. Model weights are fetched on the pod,
and the poot binary changes every version, so it is scp'd fresh per run and then `patchelf`'d.

## Build it

From the bench devshell (`nix develop ./benchmarks`, which provides podman, skopeo and gh):

```bash
just image-build        # build docker/Dockerfile locally, for validating it (a long CUDA compile)
just image-smoke        # check a locally built image's imports, baked binaries and Vulkan tools (needs no GPU)
just image-build-push   # build, smoke and push ghcr.io/<owner>/poot-bench:latest (podman login ghcr.io first)
just sweep-image --tag latest --push   # the same build and push, driven through the orchestrator
```

There is no CI workflow that builds the image. The tag is always `latest`, so the digest is the version: record
every pushed build in [RELEASES.md](RELEASES.md). The first push creates the GHCR package private; flip it once
to Public in the package settings, and pods then pull it with no credential.

## Use it in a sweep

`create-pod` with `imageName: ghcr.io/<owner>/poot-bench:latest`, an RTX 3090, `ports: ["22/tcp"]` and
`env: { PUBLIC_KEY: <pubkey> }`. SSH in, fetch the eval models, scp and `patchelf` the fresh poot binary, set
the runner env vars and run `uv run bench run ...`. Detach long runs with `tmux`, not `nohup`.

## Full documentation

Engine installs, the image layout and the gotchas behind each stage live in the private project notes:
Backstage `projects/poot/docs/benchmarks.md#the-pre-baked-image`.
