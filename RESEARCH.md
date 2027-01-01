# How others integrate DLSS 5 neural rendering, and what we can copy

The original integration survey dates to 1 January 2027. The GPU kernel sources below were checked on 2 January 2027. Where only a secondary source was readable, the entry says so. Nothing here shows that our output matches NVIDIA's product. The [paper](paper/main.pdf) uses the same sources.

## Workgroup layout and timing, 2 January 2027

- NVIDIA describes how row padding can change shared-memory bank conflicts. We tested eight extra FP16 elements per row in the score matrix, Q/K/V, the fused hidden tile and staged projections. The bank model motivates the layout. The experiment measures time without bank counters. [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) · [Dawn matrix strides](https://dawn.googlesource.com/dawn/+/refs/heads/main/docs/dawn/features/subgroup_matrix.md)
- FlashAttention-2 divides queries among warps that share keys and values. Our four subgroups use that partition and materialise the entire 64 × 64 score matrix. CUTLASS describes the reuse and occupancy trade-off behind the new tile selection and 64-channel staging limit. [Dao, §3.3](https://arxiv.org/pdf/2307.08691) · [NVIDIA CUTLASS](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html)
- A network timestamp covers the compute pass. The wall clock also covers the rest of rendering through queue completion, excluding display refresh. The distinction matters when the network fits in 20 ms and the frame misses. [WebGPU queue semantics](https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone) · [Measurements](TUNING.md)

## What to copy, in order

1. **Put the pass after temporal upscaling and before bloom, motion blur, final tone mapping and the HUD.** NVIDIA's own RTX Remix code does this. Longshot also runs after the upscaler and before the HUD.
2. **Feed a display-encoded SDR image, then carry only the model's edit back to HDR.** Remix applies exposure, an ACES curve and gamma, runs the network, inverts the curve per pixel, then restores the original HDR where the curve had crushed it.
3. **Run the network below output resolution and add the scaled edit to the full-size picture.** Longshot's default is 65% per axis, about 42% of the pixels. This is the cheapest large saving and keeps texture and text sharp.
4. **Limit the edit.** Longshot caps the change in luminance at 1.7x. Remix masks by material and fades the effect in fog and behind transparent surfaces.
5. **Expose structure and tone separately.** Remix defaults are structure 0.7, tone 0.3 and overall intensity 1. Our benchmarks used the port's defaults of 1 and 1 with an overall blend of 0.35.
6. **Look at the small network.** A patch author reports 2.95 ms against 5.57 ms for the full network. We have no weights with clear rights for either.

## Native integration

| Source | Place in frame | Inputs | Colour | Controls and cost |
|---|---|---|---|---|
| [NVIDIA article](https://www.nvidia.com/en-us/geforce/news/dlss-5-3d-guided-neural-rendering/) and [developer post](https://developer.nvidia.com/blog/?p=122769) | "Final rendering stage" | Colour and motion vectors. Trained to recognise albedo, lighting and normals, but these are not listed as inputs | Not stated | Model choice, structure, tone, automatic and engine masks. No milliseconds given |
| [RTX Remix source](https://github.com/NVIDIAGameWorks/dxvk-remix/blob/fd5615daa85c9710af4ceeeadaba1296958ce308/src/dxvk/rtx_render/rtx_dlss_neural_rendering.cpp) (NVIDIA, MIT) | [After upscaling, before bloom](https://github.com/NVIDIAGameWorks/dxvk-remix/blob/fd5615daa85c9710af4ceeeadaba1296958ce308/src/dxvk/rtx_render/rtx_context.cpp) | Colour, motion, depth, RGBA8 control mask, jitter offset, reset flag. No albedo or normals | Exposure, ACES, gamma in RGBA16F, then inverse | Intensity, structure, tone, character strength, three models |
| [Longshot](https://git.magicbean.dev/MagicBeanDev/Longshot/src/branch/main/docs/user/dlss5.md) (Ocarina of Time, commit `6ce9a3b2`) | After the upscaler, before the HUD | Colour, depth, motion, reset. No jitter, because the upscaled picture has none | Square-root encoded; a proxy for HDR or reduced size | Detail, colour, style, structure, tone, skin, mask, guard. 8.9 ms at 3416x1440 on an RTX 5090, by its own account |
| [DLSS5-Feeder](https://github.com/jlrouzies-fr/DLSS5-Feeder) (ReShade) | Inside the ReShade chain, on the finished frame | Frame, ReShade depth, estimated optical flow | Depends on the neural add-on | HUD is processed with the scene |
| [dlss5-bridge](https://github.com/NIGos/dlss5-bridge) (ReShade) | Mirrors the game's own DLSS call on a private D3D12 device | The game's colour, depth and motion | The game's | A substitute path exists; its author says text softens and foliage smears |
| [DLSS5ForUE5](https://github.com/praveenkumarappu/DLSS5ForUE5) (unofficial) | Unreal editor and render queue | Depth, dense motion, jitter, pre-exposure, camera cuts | Not checked | 1 to 4 passes. Author reports less flicker with scene guides |

**SDK status.** NVIDIA staff wrote on 9 November 2026 that the [DLSS 5 SDK is not public](https://forums.developer.nvidia.com/t/official-dlss-5-neural-rendering-plugin-access-for-unreal-engine-5-8-2/382731) and that no evaluation release exists. Public [Streamline 2.14.16](https://github.com/NVIDIA-RTX/Streamline) reserves `kFeatureDLSS_NR = 1004`, but has no neural rendering header or guide. Integrations outside partner studios therefore rely on reverse-engineered parameter names and, in several cases, modified NVIDIA files. Do not copy that part.

**The two Ocarina of Time projects.**
- Hookshot: [GameGPU](https://en.gamegpu.com/news/igry/the-legend-of-zelda-ocarina-of-time-zapustili-na-pk-s-dlss-5-v-4k-pri-180-fps-na-rtx-5090) says DLSS 5 ran through ReShade, at 45 to 60 fps in native 4K on an RTX 5090 without frame generation. The repository now returns 404, so its buffers and HUD order could not be checked.
- Longshot: built into the renderer, with the code readable. [Version 4.0](https://git.magicbean.dev/MagicBeanDev/Longshot) added DLSS 5 and experimental ray tracing. Streamline is used there for frame generation; the neural pass calls NGX directly.

**Reported problems.** [IEEE Spectrum](https://spectrum.ieee.org/neural-rendering-nvidia-dlss-5) relays a Digital Foundry figure of 40 to 60% lower performance in NBA 2K27, and criticism of over-glamorous faces. On the ReShade route, softened text, HUD processing and ghosting come from estimated motion and late placement.

## The open implementations

**[OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR)** (commit `9d08f41`, MIT, no weights)
- A 71-block U-net. Shifted 8x8 window attention at most levels, global attention at the bottom, six pooling levels, FP8 E4M3 activations with FP16 accumulation, 141 MiB of weights.
- [16 input lanes](https://github.com/maanHimself/OpenDLSS-NR/blob/9d08f41/docs/network.md): three noise, one constant, three current colour, three reprojected previous output, five controls, one zero. **Depth, albedo and normals are not network inputs.**
- Output: an RGB residual and a blend logit. History is the previous output, sampled with a [five-tap Catmull-Rom filter](https://github.com/maanHimself/OpenDLSS-NR/blob/9d08f41/docs/frame.md). Disocclusion is left to the logit.
- Author's timings on an RTX 4070 SUPER: 2.8 ms at 768x768, 7.8 ms at 1080p, 29.3 ms at 4K. Its WebGPU port takes 72 ms at 512x512.
- A closed, unmerged [patch](https://github.com/maanHimself/OpenDLSS-NR/pull/12) adds the 31-block network from build 310.9.16: 2.95 ms against 5.57 ms at 1486x836 on an RTX 5070.
- An open [issue](https://github.com/maanHimself/OpenDLSS-NR/issues/14) reports GPU faults when kernels exceed the shared memory limit inside a game.

**[three-dlss-nr](https://github.com/bhouston/three-dlss-nr)** (commit `caaf519`, MIT, no weights)
- The same network as Three.js nodes, plus the upstream WGSL backend that our lab uses. It takes linear colour and velocity from the scene. No depth is passed.
- Author's timings on an RTX 3060 Ti at 512x512: 201.2 ms for TSL and 123.4 ms for WGSL, with synthetic weights.
- October 2026 changes: pipeline reuse, [shared-memory padding](https://github.com/bhouston/three-dlss-nr/pull/12) and [exact half rounding](https://github.com/bhouston/three-dlss-nr/pull/15). The pull requests claim correctness only, not a speedup.

## Academic background

| Topic | Source | Use to us |
|---|---|---|
| Photorealism enhancement | [Richter et al.](https://arxiv.org/abs/2105.04619) | Uses G-buffers and an adversarial objective. Half a second per frame on an RTX 3090, unoptimised |
| Neural temporal reconstruction | [Xiao et al.](https://research.facebook.com/blog/2020/7/introducing-neural-supersampling-for-real-time-rendering/) (authors' post; the paper itself was not read) | Colour, depth and motion over several frames. Motion vectors mattered most among the extra inputs |
| Window attention | [Swin](https://arxiv.org/abs/2103.14030), [Swin V2](https://arxiv.org/abs/2111.09883) | Shifted windows and cosine attention, both present in OpenDLSS-NR |
| Transformer U-nets | [Swin-Unet](https://arxiv.org/abs/2105.05537), [Uformer](https://arxiv.org/abs/2106.03106), [U-ViT](https://arxiv.org/abs/2209.12152) | Same family of encoder, decoder and skip connections |
| FP8 | [Micikevicius et al.](https://arxiv.org/abs/2209.05433) | Defines E4M3 |
| Texture baking | [Paint3D](https://arxiv.org/abs/2312.13913) | Projects several generated views into one texture, then removes baked lighting. A screen-space edit baked naively would keep the lighting |
| Perceptual distance | [LPIPS](https://arxiv.org/abs/1801.03924) | PSNR and SSIM miss much of what people see, so our mean errors are not quality scores |

Abstracts were read for all arXiv entries. The full text was consulted only for Richter et al. and the FP8 paper.

## What is unknown or blocked

- **NVIDIA's technical report.** [The PDF](https://research.nvidia.com/labs/adlr/DLSS5/files/DLSS5_Report.pdf) returned HTTP 403 to us. We read only the [project page](https://research.nvidia.com/labs/adlr/DLSS5/), which calls the model a one-step pixel-space diffusion model conditioned on the frame, motion vectors, temporal state and artistic controls.
- **What depth does.** Remix and Longshot pass depth to the SDK call, yet the reconstructed network has no depth lane. We found no explanation.
- **Official cost in milliseconds per GPU.** No NVIDIA figure was found.
- **RenoDX's neural add-on.** It is distributed on Discord. We found no public source for it and did not inspect it.
- **Preset names for the small network.** The OpenDLSS-NR patch says preset 0 selects it. Remix's comment says preset B does. We could not reconcile the two.
- **Guru3D and DSOGaming** blocked automated reading and are not used.
- **Our checkpoint.** Its [public page](https://huggingface.co/alpindale/open-dlss5-nr) declares a licence but says only "Coming soon". It does not say how the weights were made. three-dlss-nr describes the trained weights for this architecture as NVIDIA's proprietary model. A licence tag from a third party does not settle that.
