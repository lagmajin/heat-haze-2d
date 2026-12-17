// Initialize the UNORM output from the encoded source before active-tile dispatch.
// Bind SourceColor through a non-sRGB UNORM SRV and OutputColor as matching UNORM UAV
// so the encoded channel values are copied without a color-space conversion.

#ifdef HEAT_HAZE_VULKAN
[[vk::binding(0, 0)]]
#endif
Texture2D<float4> SourceColor : register(t0);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(1, 0)]]
#endif
RWTexture2D<float4> OutputColor : register(u0);
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(2, 0)]]
#endif
cbuffer CopyParams : register(b0)
{
    uint2 OutputSize;
    uint2 Padding;
};

[numthreads(16, 16, 1)]
void CSMain(uint3 dispatchId : SV_DispatchThreadID)
{
    if (dispatchId.x >= OutputSize.x || dispatchId.y >= OutputSize.y)
        return;
    OutputColor[dispatchId.xy] = SourceColor.Load(int3(dispatchId.xy, 0));
}
