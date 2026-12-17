// Optional active-tile compaction prepass for sparse heat-haze masks.
// Dispatch one HEAT_TILE_EDGE × HEAT_TILE_EDGE group per output tile.
// Dispatch ceil(OutputSize / HEAT_TILE_EDGE) groups in X/Y.
// Initialize the 12-byte DispatchArguments buffer to {0, 1, 1}; x is atomically incremented here.
// ActiveTileList must hold at least ceil(width/edge) * ceil(height/edge) uint2 entries.
// The resulting list can drive an indirect tiled composite/field pass, but the
// list-build and indirect-dispatch cost must be measured on target hardware.

#ifndef HEAT_TILE_EDGE
#define HEAT_TILE_EDGE 16
#endif
#ifndef HEAT_HAZE_DERIVE_GRADIENT
#define HEAT_HAZE_DERIVE_GRADIENT 0
#endif
#ifndef HEAT_HAZE_GRADIENT_UNORM_BIASED
#define HEAT_HAZE_GRADIENT_UNORM_BIASED 0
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
RWStructuredBuffer<uint2> ActiveTileList : register(u0);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(3, 0)]]
#endif
RWByteAddressBuffer DispatchArguments : register(u1);

cbuffer TileCullParams : register(b0)
{
    uint2 OutputSize;
    uint2 Padding;
};

groupshared uint GroupHasEffect;

[numthreads(HEAT_TILE_EDGE, HEAT_TILE_EDGE, 1)]
void CSMain(uint3 dispatchId : SV_DispatchThreadID,
            uint3 groupId : SV_GroupID,
            uint groupIndex : SV_GroupIndex)
{
    if (groupIndex == 0)
        GroupHasEffect = 0;
    GroupMemoryBarrierWithGroupSync();

    if (dispatchId.x < OutputSize.x && dispatchId.y < OutputSize.y)
    {
        float heat = HeatMask.Load(int3(dispatchId.xy, 0));
#if HEAT_HAZE_DERIVE_GRADIENT
        uint2 leftCoord = uint2(dispatchId.x > 0 ? dispatchId.x - 1 : dispatchId.x, dispatchId.y);
        uint2 rightCoord = uint2(min(dispatchId.x + 1, OutputSize.x - 1), dispatchId.y);
        uint2 upCoord = uint2(dispatchId.x, dispatchId.y > 0 ? dispatchId.y - 1 : dispatchId.y);
        uint2 downCoord = uint2(dispatchId.x, min(dispatchId.y + 1, OutputSize.y - 1));
        float left = dispatchId.x > 0 ? HeatMask.Load(int3(leftCoord, 0)) : heat;
        float right = dispatchId.x + 1 < OutputSize.x ? HeatMask.Load(int3(rightCoord, 0)) : heat;
        float up = dispatchId.y > 0 ? HeatMask.Load(int3(upCoord, 0)) : heat;
        float down = dispatchId.y + 1 < OutputSize.y ? HeatMask.Load(int3(downCoord, 0)) : heat;
        float2 gradient = float2((right - left) * 0.5, (down - up) * 0.5);
#elif HEAT_HAZE_GRADIENT_UNORM_BIASED
        float2 gradient = HeatGradient.Load(int3(dispatchId.xy, 0)) - (128.0 / 255.0);
#else
        float2 gradient = HeatGradient.Load(int3(dispatchId.xy, 0));
#endif
        if (heat > 0.0 || any(gradient != 0.0))
            InterlockedOr(GroupHasEffect, 1);
    }

    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0 && GroupHasEffect != 0)
    {
        uint listIndex;
        DispatchArguments.InterlockedAdd(0, 1, listIndex);
        ActiveTileList[listIndex] = groupId.xy;
    }
}
