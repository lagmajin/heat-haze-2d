// Full-screen reference pass for the heat-haze Canvas study.
// SourceColor must be bound through an sRGB SRV and the output through an
// sRGB render target for linear-light filtering and display encoding.

#ifdef HEAT_HAZE_VULKAN
[[vk::binding(0, 0)]]
#endif
Texture2D<float4> SourceColor : register(t0);

#ifdef HEAT_HAZE_VULKAN
[[vk::binding(1, 0)]]
#endif
Texture2D<float> HeatMask : register(t1);

#ifdef HEAT_HAZE_VULKAN
[[vk::binding(2, 0)]]
#endif
Texture2D<float> DepthMap : register(t2);

// RG stores the mask's central-difference gradient in mask-value / pixel.
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(3, 0)]]
#endif
Texture2D<float2> HeatGradient : register(t3);

#ifdef HEAT_HAZE_VULKAN
[[vk::binding(4, 0)]]
#endif
SamplerState LinearClamp : register(s0);

// All fields occupy 16-byte lanes for matching D3D12 and Vulkan layouts.
// OutputSize = (width, height, 1/width, 1/height)
// Motion     = (timeSeconds, maxDisplacementPixels, noiseScalePixels, unused)
// Effect     = (depthWeight, lensMix, gradientGain, hasDepthMap[0 or 1])
#ifdef HEAT_HAZE_VULKAN
[[vk::binding(5, 0)]]
#endif
cbuffer HeatHazeParams : register(b0)
{
    float4 OutputSize;
    float4 Motion;
    float4 Effect;
};

struct FullscreenVertex
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

FullscreenVertex VSMain(uint vertexId : SV_VertexID)
{
    FullscreenVertex output;
    float2 uv = float2((vertexId << 1) & 2, vertexId & 2);

#ifdef HEAT_HAZE_VULKAN
    output.position = float4(uv * float2(2.0, 2.0) + float2(-1.0, -1.0), 0.0, 1.0);
#else
    output.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
#endif

    output.uv = uv;
    return output;
}

float SmoothNoise(float x, float y, float phase)
{
    return sin(x * 0.017 + y * 0.011 + phase)
         + 0.55 * sin(x * 0.043 - y * 0.019 - phase * 0.72)
         + 0.27 * sin(x * 0.009 + y * 0.038 + phase * 1.31);
}

float4 PSMain(FullscreenVertex input) : SV_Target0
{
    float2 uv = input.uv;
    // UV addresses texel centers at index + 0.5; Canvas evaluates the same
    // field using integer texel indices, so subtract the half-pixel offset.
    float2 pixel = uv * OutputSize.xy - 0.5;
    float heat = HeatMask.SampleLevel(LinearClamp, uv, 0.0);
    float2 gradient = HeatGradient.SampleLevel(LinearClamp, uv, 0.0).rg;

    // Sparse masks can avoid the noise and displaced source sample outside
    // their active area. Measure branch divergence on the target GPU.
    if (Motion.y == 0.0 || (heat <= 0.0 && all(gradient == 0.0)))
        return SourceColor.SampleLevel(LinearClamp, uv, 0.0);

    float depth;
    if (Effect.w > 0.5)
        depth = DepthMap.SampleLevel(LinearClamp, uv, 0.0);
    else
        depth = saturate((pixel.y - 260.0) / 280.0);

    float depthScale = 1.0 - Effect.x * (1.0 - (0.34 + 0.66 * depth));
    float mask = heat * depthScale;
    gradient *= depthScale;

#ifdef HEAT_HAZE_REFERENCE_LENS
    // Reference form retained for controlled shader variants.
    float gradientLength = length(gradient);
    float gradientAmplitude = saturate(gradientLength * Effect.z);
    float2 lensOffset = gradientLength > 1e-8
        ? gradient / gradientLength * gradientAmplitude
        : 0.0;
#else
    // For |gradient| * gain <= 1, normalize(gradient) * (|gradient| * gain)
    // simplifies to gradient * gain and avoids length/reciprocal-square-root.
    float gradientLengthSquared = dot(gradient, gradient);
    float lensGain = max(Effect.z, 0.0);
    float2 lensOffset;
    if (gradientLengthSquared <= 1e-16)
        lensOffset = 0.0;
    else if (gradientLengthSquared * lensGain * lensGain <= 1.0)
        lensOffset = gradient * lensGain;
    else
        lensOffset = gradient * rsqrt(gradientLengthSquared);
#endif

    float2 noiseOffset = 0.0;
    if (Effect.y < 1.0 && mask > 0.0)
    {
        float time = Motion.x;
        float noiseScale = max(0.45, Motion.z / 28.0);
        float flowY = time * 34.0 * heat;
        float noiseX = clamp(SmoothNoise(pixel.x / noiseScale,
                                         pixel.y - flowY,
                                         time * 1.25) * mask, -1.0, 1.0);
        float noiseY = clamp(sin(pixel.x * 0.025 + time * 1.8) * 0.12 * mask,
                             -1.0, 1.0);
        noiseOffset = float2(noiseX, noiseY);
    }

    float2 displacement = Motion.y * lerp(noiseOffset, lensOffset, saturate(Effect.y));
    float2 sourceUv = saturate(uv + displacement * OutputSize.zw);
    return SourceColor.SampleLevel(LinearClamp, sourceUv, 0.0);
}
