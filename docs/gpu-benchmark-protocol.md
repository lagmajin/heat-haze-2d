# GPU benchmark protocol

This protocol is for the first real HLSL performance comparison. CPU models, shader binary sizes, instruction callsites and dispatch counts are useful hypotheses, but they are not GPU timings.

## Required runs

- Primary backend: D3D12 with DXIL on a physical GPU. Secondary backend: Vulkan with SPIR-V on the same adapter where available.
- Compare the existing full-screen composite with copy + tile cull + indirect tile composite. Record copy, cull and composite separately and as one end-to-end total.
- Use the same 960×540 and 1920×1080 inputs, source image, heat mask, depth map, time, noise scale, strength, color-space path and output format for every variant. Include road, thin-wave and dispersed-dot masks.
- Sweep 8/16/32px tiles, exact cull threshold 0 and optional 1/255, and full noise versus 3 horizontal components with vertical wobble disabled. Keep each variant's DXIL/SPIR-V hash beside the timing.
- Initialize indirect arguments, execute the documented UAV/indirect barriers, and time list generation and consumer work together. Also record active tile count so sparse and dense cases can be compared.

## Measurement method

1. Select a physical GPU adapter explicitly. Do not use a CPU Vulkan implementation for GPU performance claims. Record adapter, driver, API, compiler version, timestamp frequency/valid bits, validation-layer state and power/clock mode.
2. Compile all shaders before timing. Validate one output image per scene/variant against the full-screen reference. Record changed pixels, RGB MAE/RMSE/max code difference and active tile count.
3. Warm up 100 frames. Measure at least 300 frames per variant after warmup, interleaving variants in randomized blocks. Repeat the run in five fresh sessions. Use GPU timestamps around each pass; avoid CPU submission duration as the timing source.
4. Report per-pass and end-to-end median, p95 and median absolute deviation. Each randomized block contains a full-screen sample and one sample of every tiled configuration; pair on scene, resolution, session, block and sample ID. Compare total latency using paired blocks and a bootstrap 95% interval for the median speedup. Retain raw samples; do not report only the fastest run.
5. Capture adapter clocks/temperature when available. If the device throttles, loses timestamp queries or fails image parity, mark the run invalid and preserve its log with the reason.

## CSV input for the analyzer

The analyzer expects `scene,width,height,variant,tile_edge,threshold_code,octaves,vertical_wave,session,block,sample,warmup,copy_ns,cull_ns,composite_ns,total_ns,active_tiles,changed_pixels,mae_rgb_code,max_rgb_difference`. `variant` is `fullscreen` or `tiled`. A block is one randomized paired comparison block. Use zero for absent pass durations; total time must include every GPU pass that contributes to output.

Run `python3 experiments/analyze_gpu_benchmark.py run.csv --baseline fullscreen --output summary.json`. Keep the original CSV and hardware metadata with the output. This repository currently has no GPU device node, Vulkan ICD or D3D12 runtime, so no GPU measurements have been generated here.
