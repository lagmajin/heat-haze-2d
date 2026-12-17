// Consumer pass for heat_haze_tile_cull.hlsl.
// Each active tile dispatches one HEAT_TILE_EDGE × HEAT_TILE_EDGE group.
// Use the same HEAT_TILE_EDGE, HEAT_TILE_LIST_LINEAR_INDEX, and output dimensions as the cull shader.
// Initialize OutputColor from the unmodified background before this pass.

#ifndef HEAT_TILE_EDGE
#define HEAT_TILE_EDGE 16
#endif
#ifndef HEAT_TILE_LIST_LINEAR_INDEX
#define HEAT_TILE_LIST_LINEAR_INDEX 0
#endif
#ifndef HEAT_HAZE_FAST_SIN_DEGREE
#define HEAT_HAZE_FAST_SIN_DEGREE 0
#endif
#ifndef HEAT_HAZE_UNIFORM_UPDRAFT
#define HEAT_HAZE_UNIFORM_UPDRAFT 0
#endif
#ifndef HEAT_HAZE_UPDRAFT_SMOOTHSTEP
#define HEAT_HAZE_UPDRAFT_SMOOTHSTEP 0
#endif
#ifndef HEAT_HAZE_PERIODIC_TIME
#define HEAT_HAZE_PERIODIC_TIME 0
#endif
#ifndef HEAT_HAZE_LOOP_SECONDS
#define HEAT_HAZE_LOOP_SECONDS 2.0
#endif
#ifndef HEAT_HAZE_UV_BOUNDARY_MODE
#define HEAT_HAZE_UV_BOUNDARY_MODE 0
#endif
#ifndef HEAT_HAZE_MIN_NOISE_SCALE
#define HEAT_HAZE_MIN_NOISE_SCALE 0.45
#endif
#ifndef HEAT_HAZE_NOISE_OCTAVES
#define HEAT_HAZE_NOISE_OCTAVES 3
#endif
#ifndef HEAT_HAZE_VERTICAL_WAVE
#define HEAT_HAZE_VERTICAL_WAVE 1
#endif
#ifndef HEAT_HAZE_DERIVE_GRADIENT
#define HEAT_HAZE_DERIVE_GRADIENT 0
#endif
#ifndef HEAT_HAZE_SHARED_GRADIENT
#define HEAT_HAZE_SHARED_GRADIENT 0
#endif
#ifndef HEAT_HAZE_GRADIENT_UNORM_BIASED
#define HEAT_HAZE_GRADIENT_UNORM_BIASED 0
#endif

#ifdef HEAT_HAZE_VULKAN
[[vk::binding(0, 0)]]
#endif
Texture2D<float4> SourceColor : register(t0); // SRGB SRV; samples return linear RGB
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(1, 0)]]
#endif
Texture2D<float> HeatMask : register(t1);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(2, 0)]]
#endif
Texture2D<float> DepthMap : register(t2);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(3, 0)]]
#endif
Texture2D<float2> HeatGradient : register(t3);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(4, 0)]]
#endif
#if HEAT_TILE_LIST_LINEAR_INDEX
StructuredBuffer<uint> ActiveTileList : register(t4);
#else
StructuredBuffer<uint2> ActiveTileList : register(t4);
#endif
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(5, 0)]]
#endif
SamplerState LinearClamp : register(s0);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(6, 0)]]
#endif
RWTexture2D<float4> OutputColor : register(u0); // UNORM UAV; RGB is encoded below
#if HEAT_HAZE_SHARED_GRADIENT
groupshared float SharedHeat[HEAT_TILE_EDGE + 2][HEAT_TILE_EDGE + 2];
#endif

#ifdef HEAT_HAZE_VULKAN
[[vk::binding(7, 0)]]
#endif
cbuffer HeatHazeParams : register(b0)
{
    float4 OutputSize;
    float4 Motion;
    float4 Effect;
};

float HeatSin(float x)
{
#if HEAT_HAZE_FAST_SIN_DEGREE == 0
    return sin(x);
#else
    const float INV_TWO_PI = 0.15915494309189535;
    const float TWO_PI = 6.283185307179586;
    const float PI = 3.141592653589793;
    const float HALF_PI = 1.570796326794897;
    float wrapped = x - TWO_PI * floor(x * INV_TWO_PI + 0.5);
    float absolute = abs(wrapped);
    float folded = absolute > HALF_PI ? PI - absolute : absolute;
    float z = folded * folded;
#if HEAT_HAZE_FAST_SIN_DEGREE == 7
    float polynomial = 0.999996615891125 + z * (-0.166648283779685
        + z * (0.0083063252003073 - z * 0.000183636534159));
#else
    float polynomial = 0.999999976466414 + z * (-0.16666647577746
        + z * (0.00833289904134553 + z * (-0.000198008569357463
        + z * 0.00000259041671721725)));
#endif
    return (wrapped < 0.0 ? -1.0 : 1.0) * folded * polynomial;
#endif
}

float SmoothNoise(float x, float y, float phase)
{
    float value = HeatSin(x * 0.017 + y * 0.011 + phase);
#if HEAT_HAZE_NOISE_OCTAVES >= 2
    value += 0.55 * HeatSin(x * 0.043 - y * 0.019 - phase * 0.72);
#endif
#if HEAT_HAZE_NOISE_OCTAVES >= 3
    value += 0.27 * HeatSin(x * 0.009 + y * 0.038 + phase * 1.31);
#endif
    return value;
}

float3 LinearToSRGB(float3 value)
{
    float3 lo = value * 12.92;
    float3 hi = 1.055 * pow(max(value, 0.0), 1.0 / 2.4) - 0.055;
    return lerp(hi, lo, value <= 0.0031308);
}

float2 LoadHeatGradient(uint2 pixelIndex, uint2 groupThreadId, float heat)
{
#if HEAT_HAZE_SHARED_GRADIENT
    uint2 local = groupThreadId + 1;
    return float2(
        (SharedHeat[local.y][local.x + 1] - SharedHeat[local.y][local.x - 1]) * 0.5,
        (SharedHeat[local.y + 1][local.x] - SharedHeat[local.y - 1][local.x]) * 0.5);
#elif HEAT_HAZE_DERIVE_GRADIENT
    uint2 leftCoord = uint2(pixelIndex.x > 0 ? pixelIndex.x - 1 : pixelIndex.x, pixelIndex.y);
    uint2 rightCoord = uint2(min(pixelIndex.x + 1, (uint)OutputSize.x - 1), pixelIndex.y);
    uint2 upCoord = uint2(pixelIndex.x, pixelIndex.y > 0 ? pixelIndex.y - 1 : pixelIndex.y);
    uint2 downCoord = uint2(pixelIndex.x, min(pixelIndex.y + 1, (uint)OutputSize.y - 1));
    float left = pixelIndex.x > 0 ? HeatMask.Load(int3(leftCoord, 0)) : heat;
    float right = pixelIndex.x + 1 < (uint)OutputSize.x ? HeatMask.Load(int3(rightCoord, 0)) : heat;
    float up = pixelIndex.y > 0 ? HeatMask.Load(int3(upCoord, 0)) : heat;
    float down = pixelIndex.y + 1 < (uint)OutputSize.y ? HeatMask.Load(int3(downCoord, 0)) : heat;
    return float2((right - left) * 0.5, (down - up) * 0.5);
#elif HEAT_HAZE_GRADIENT_UNORM_BIASED
    return HeatGradient.Load(int3(pixelIndex, 0)) - (128.0 / 255.0);
#else
    return HeatGradient.Load(int3(pixelIndex, 0));
#endif
}

[numthreads(HEAT_TILE_EDGE, HEAT_TILE_EDGE, 1)]
void CSMain(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID,
            uint groupIndex : SV_GroupIndex)
{
#if HEAT_TILE_LIST_LINEAR_INDEX
    uint tileColumns = ((uint)OutputSize.x + HEAT_TILE_EDGE - 1) / HEAT_TILE_EDGE;
    uint linearTileIndex = ActiveTileList[groupId.x];
    uint2 tile = uint2(linearTileIndex % tileColumns, linearTileIndex / tileColumns);
#else
    uint2 tile = ActiveTileList[groupId.x];
#endif
#if HEAT_HAZE_SHARED_GRADIENT
    const uint SharedSide = HEAT_TILE_EDGE + 2;
    for (uint sharedIndex = groupIndex; sharedIndex < SharedSide * SharedSide;
         sharedIndex += HEAT_TILE_EDGE * HEAT_TILE_EDGE)
    {
        uint2 local = uint2(sharedIndex % SharedSide, sharedIndex / SharedSide);
        int2 global = int2(tile * HEAT_TILE_EDGE) + int2(local) - 1;
        global = clamp(global, int2(0, 0), int2((uint)OutputSize.x, (uint)OutputSize.y) - 1);
        SharedHeat[local.y][local.x] = HeatMask.Load(int3(global, 0));
    }
    GroupMemoryBarrierWithGroupSync();
#endif
    uint2 pixelIndex = tile * HEAT_TILE_EDGE + groupThreadId.xy;
    if (pixelIndex.x >= (uint)OutputSize.x || pixelIndex.y >= (uint)OutputSize.y)
        return;

    int3 pixelCoord = int3(pixelIndex, 0);
#if HEAT_HAZE_SHARED_GRADIENT
    float heat = SharedHeat[groupThreadId.y + 1][groupThreadId.x + 1];
#else
    float heat = HeatMask.Load(pixelCoord);
#endif
    float2 gradient = LoadHeatGradient(pixelIndex, groupThreadId.xy, heat);
    if (Motion.y == 0.0 || (heat <= 0.0 && all(gradient == 0.0)))
        return; // Keep the background copied into the output UAV.

    float2 pixel = float2(pixelIndex);
    float2 uv = (pixel + 0.5) * OutputSize.zw;
    float depth = Effect.w > 0.5
        ? DepthMap.Load(pixelCoord)
        : saturate((pixel.y - 260.0) / 280.0);
    float depthScale = 1.0 - Effect.x * (1.0 - (0.34 + 0.66 * depth));
    float mask = heat * depthScale;
    gradient *= depthScale;

    float gradientLengthSquared = dot(gradient, gradient);
    float lensGain = max(Effect.z, 0.0);
    float2 lensOffset = 0.0;
    if (gradientLengthSquared > 1e-16)
    {
        if (gradientLengthSquared * lensGain * lensGain <= 1.0)
            lensOffset = gradient * lensGain;
        else
            lensOffset = gradient * rsqrt(gradientLengthSquared);
    }

    float2 noiseOffset = 0.0;
    if (Effect.y < 1.0 && mask > 0.0)
    {
        float time = Motion.x;
#if HEAT_HAZE_PERIODIC_TIME
        const float TWO_PI = 6.283185307179586;
        float loopPhase = frac(time / HEAT_HAZE_LOOP_SECONDS) * TWO_PI;
        time = sin(loopPhase) * (HEAT_HAZE_LOOP_SECONDS / TWO_PI);
#endif
        float noiseScale = max(HEAT_HAZE_MIN_NOISE_SCALE, Motion.z / 28.0);
#if HEAT_HAZE_UNIFORM_UPDRAFT
        float flowY = time * 34.0;
#else
        float flowHeat = heat;
#if HEAT_HAZE_UPDRAFT_SMOOTHSTEP
        flowHeat = heat * heat * (3.0 - 2.0 * heat);
#endif
        float flowY = time * 34.0 * flowHeat;
#endif
        float noiseX = clamp(SmoothNoise(pixel.x / noiseScale,
                                         pixel.y - flowY,
                                         time * 1.25) * mask, -1.0, 1.0);
#if HEAT_HAZE_VERTICAL_WAVE
        float noiseY = clamp(HeatSin(pixel.x * 0.025 + time * 1.8) * 0.12 * mask,
                             -1.0, 1.0);
#else
        float noiseY = 0.0;
#endif
        noiseOffset = float2(noiseX, noiseY);
    }

    float2 displacement = Motion.y * lerp(noiseOffset, lensOffset, saturate(Effect.y));
    float2 candidateUv = uv + displacement * OutputSize.zw;
#if HEAT_HAZE_UV_BOUNDARY_MODE == 1
    float2 directionalRoom = lerp(pixel + 0.5, OutputSize.xy - pixel - 0.5, step(0.0, displacement));
    float2 safeRatio = directionalRoom / max(abs(displacement), 1e-6);
    displacement *= saturate(min(safeRatio.x, safeRatio.y));
    candidateUv = uv + displacement * OutputSize.zw;
#elif HEAT_HAZE_UV_BOUNDARY_MODE == 2
    if (any(candidateUv < 0.0) || any(candidateUv > 1.0))
        candidateUv = uv;
#endif
    float2 sourceUv = saturate(candidateUv);
    float4 linearColor = SourceColor.SampleLevel(LinearClamp, sourceUv, 0.0);
    OutputColor[pixelIndex] = float4(LinearToSRGB(saturate(linearColor.rgb)), linearColor.a);
}
