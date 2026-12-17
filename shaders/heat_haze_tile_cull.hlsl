// Optional active-tile compaction prepass for sparse heat-haze masks.
// Dispatch one HEAT_TILE_EDGE × HEAT_TILE_EDGE group per output tile.
// Dispatch ceil(OutputSize / HEAT_TILE_EDGE) groups in X/Y.
// Initialize the 12-byte DispatchArguments buffer to {0, 1, 1}; x is atomically incremented here.
// ActiveTileList must hold at least ceil(width/edge) * ceil(height/edge) entries: uint2 coordinates by default, or uint row-major indices with HEAT_TILE_LIST_LINEAR_INDEX=1.
// The resulting list can drive an indirect tiled composite/field pass, but the
// list-build and indirect-dispatch cost must be measured on target hardware.

#ifndef HEAT_TILE_EDGE
#define HEAT_TILE_EDGE 16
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
#ifndef HEAT_HAZE_CULL_MIN_CODE
#define HEAT_HAZE_CULL_MIN_CODE 0
#endif
#ifndef HEAT_TILE_LIST_LINEAR_INDEX
#define HEAT_TILE_LIST_LINEAR_INDEX 0
#endif

#ifdef HEAT_HAZE_VULKAN
[[vk::binding(0, 0)]]
#endif
Texture2D<float> HeatMask : register(t0);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(1, 0)]]
#endif
Texture2D<float2> HeatGradient : register(t1);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(2, 0)]]
#endif
#if HEAT_TILE_LIST_LINEAR_INDEX
RWStructuredBuffer<uint> ActiveTileList : register(u0);
#else
RWStructuredBuffer<uint2> ActiveTileList : register(u0);
#endif
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(3, 0)]]
#endif
RWByteAddressBuffer DispatchArguments : register(u1);

cbuffer TileCullParams : register(b0)
{
    uint2 OutputSize;
    uint2 Padding;
};

#if HEAT_HAZE_SHARED_GRADIENT
groupshared float SharedHeat[HEAT_TILE_EDGE + 2][HEAT_TILE_EDGE + 2];
#endif
groupshared uint GroupHasEffect;

[numthreads(HEAT_TILE_EDGE, HEAT_TILE_EDGE, 1)]
void CSMain(uint3 dispatchId : SV_DispatchThreadID,
            uint3 groupId : SV_GroupID,
            uint3 groupThreadId : SV_GroupThreadID,
            uint groupIndex : SV_GroupIndex)
{
    const float supportThreshold = HEAT_HAZE_CULL_MIN_CODE / 255.0;
    if (groupIndex == 0)
        GroupHasEffect = 0;
    GroupMemoryBarrierWithGroupSync();
#if HEAT_HAZE_SHARED_GRADIENT
    const uint SharedSide = HEAT_TILE_EDGE + 2;
    for (uint sharedIndex = groupIndex; sharedIndex < SharedSide * SharedSide;
         sharedIndex += HEAT_TILE_EDGE * HEAT_TILE_EDGE)
    {
        uint2 local = uint2(sharedIndex % SharedSide, sharedIndex / SharedSide);
        int2 global = int2(groupId.xy * HEAT_TILE_EDGE) + int2(local) - 1;
        global = clamp(global, int2(0, 0), int2(OutputSize) - 1);
        SharedHeat[local.y][local.x] = HeatMask.Load(int3(global, 0));
    }
    GroupMemoryBarrierWithGroupSync();
#endif

    if (dispatchId.x < OutputSize.x && dispatchId.y < OutputSize.y)
    {
#if HEAT_HAZE_SHARED_GRADIENT
        uint2 sharedCenter = groupThreadId.xy + 1;
        float heat = SharedHeat[sharedCenter.y][sharedCenter.x];
        float left = SharedHeat[sharedCenter.y][sharedCenter.x - 1];
        float right = SharedHeat[sharedCenter.y][sharedCenter.x + 1];
        float up = SharedHeat[sharedCenter.y - 1][sharedCenter.x];
        float down = SharedHeat[sharedCenter.y + 1][sharedCenter.x];
#if HEAT_HAZE_CULL_MIN_CODE == 0
        bool hasGradient = (right != left) || (down != up);
#else
        bool hasGradient = (abs(right - left) * 0.5 > supportThreshold)
                        || (abs(down - up) * 0.5 > supportThreshold);
#endif
#elif HEAT_HAZE_DERIVE_GRADIENT
        float heat = HeatMask.Load(int3(dispatchId.xy, 0));
        uint2 leftCoord = uint2(dispatchId.x > 0 ? dispatchId.x - 1 : dispatchId.x, dispatchId.y);
        uint2 rightCoord = uint2(min(dispatchId.x + 1, OutputSize.x - 1), dispatchId.y);
        uint2 upCoord = uint2(dispatchId.x, dispatchId.y > 0 ? dispatchId.y - 1 : dispatchId.y);
        uint2 downCoord = uint2(dispatchId.x, min(dispatchId.y + 1, OutputSize.y - 1));
        float left = dispatchId.x > 0 ? HeatMask.Load(int3(leftCoord, 0)) : heat;
        float right = dispatchId.x + 1 < OutputSize.x ? HeatMask.Load(int3(rightCoord, 0)) : heat;
        float up = dispatchId.y > 0 ? HeatMask.Load(int3(upCoord, 0)) : heat;
        float down = dispatchId.y + 1 < OutputSize.y ? HeatMask.Load(int3(downCoord, 0)) : heat;
#if HEAT_HAZE_CULL_MIN_CODE == 0
        bool hasGradient = (right != left) || (down != up);
#else
        bool hasGradient = (abs(right - left) * 0.5 > supportThreshold)
                        || (abs(down - up) * 0.5 > supportThreshold);
#endif
#elif HEAT_HAZE_GRADIENT_UNORM_BIASED
        float heat = HeatMask.Load(int3(dispatchId.xy, 0));
        float2 gradient = HeatGradient.Load(int3(dispatchId.xy, 0)) - (128.0 / 255.0);
#if HEAT_HAZE_CULL_MIN_CODE == 0
        bool hasGradient = any(gradient != 0.0);
#else
        bool hasGradient = any(abs(gradient) > supportThreshold);
#endif
#else
        float heat = HeatMask.Load(int3(dispatchId.xy, 0));
        float2 gradient = HeatGradient.Load(int3(dispatchId.xy, 0));
#if HEAT_HAZE_CULL_MIN_CODE == 0
        bool hasGradient = any(gradient != 0.0);
#else
        bool hasGradient = any(abs(gradient) > supportThreshold);
#endif
#endif
#if HEAT_HAZE_CULL_MIN_CODE == 0
        if (heat > 0.0 || hasGradient)
#else
        if (heat > supportThreshold || hasGradient)
#endif
            InterlockedOr(GroupHasEffect, 1);
    }

    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0 && GroupHasEffect != 0)
    {
        uint listIndex;
        DispatchArguments.InterlockedAdd(0, 1, listIndex);
#if HEAT_TILE_LIST_LINEAR_INDEX
        uint tileColumns = (OutputSize.x + HEAT_TILE_EDGE - 1) / HEAT_TILE_EDGE;
        ActiveTileList[listIndex] = groupId.y * tileColumns + groupId.x;
#else
        ActiveTileList[listIndex] = groupId.xy;
#endif
    }
}
