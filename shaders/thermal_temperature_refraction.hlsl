// First GPU path from a normalized temperature-rise texture to a thin-screen
// refracted image. Prototype only: DXC compilation is not device execution.
#ifndef HEAT_INDEX_LINEARIZED
#define HEAT_INDEX_LINEARIZED 0
#endif
Texture2D<float4> SourceColor : register(t0); // sRGB SRV, samples are linear RGB
Texture2D<float> TemperatureRise : register(t1); // linear UNORM/FP texture, normalized deltaT/maxRise
SamplerState LinearClamp : register(s0);
RWTexture2D<float4> OutputColor : register(u0); // UNORM UAV; shader encodes sRGB explicitly

cbuffer ThermalRefractionParams : register(b0)
{
    float4 OutputSize;   // width, height, 1/width, 1/height
    float4 Thermal;      // ambient K, maximum rise K, ambient refractivity (n-1), world m/output pixel
    float4 Projection;   // focal pixels, screen-to-background factor, path length m, max shift px
    float4 Approximation; // x = ambient linearized index slope, n-units/K; reserved yzw
};

float3 LinearToSRGB(float3 value)
{
    float3 lo = value * 12.92;
    float3 hi = 1.055 * pow(max(value, 0.0), 1.0 / 2.4) - 0.055;
    return lerp(hi, lo, value <= 0.0031308);
}

float RefractiveIndex(float normalizedRise)
{
    float deltaTK = saturate(normalizedRise) * Thermal.y;
#if HEAT_INDEX_LINEARIZED
    // First-order expansion around ambient; no temperature reciprocal.
    return 1.0 + Thermal.z - Approximation.x * deltaTK;
#else
    float temperatureK = Thermal.x + deltaTK;
    // Constant-pressure ideal-gas density and Gladstone-Dale approximation.
    return 1.0 + Thermal.z * Thermal.x / max(temperatureK, 1.0);
#endif
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dispatchId : SV_DispatchThreadID)
{
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= (uint)OutputSize.x || pixel.y >= (uint)OutputSize.y)
        return;

    float2 uv = (float2(pixel) + 0.5) * OutputSize.zw;
    float2 duv = OutputSize.zw;
    float riseL = TemperatureRise.SampleLevel(LinearClamp, uv - float2(duv.x, 0.0), 0.0);
    float riseR = TemperatureRise.SampleLevel(LinearClamp, uv + float2(duv.x, 0.0), 0.0);
    float riseU = TemperatureRise.SampleLevel(LinearClamp, uv - float2(0.0, duv.y), 0.0);
    float riseD = TemperatureRise.SampleLevel(LinearClamp, uv + float2(0.0, duv.y), 0.0);

    float2 gradN = 0.5 * float2(RefractiveIndex(riseR) - RefractiveIndex(riseL),
                                RefractiveIndex(riseD) - RefractiveIndex(riseU));
    gradN /= max(Thermal.w, 1e-8); // world-space transverse index gradient
    float projection = Projection.x * Projection.y * Projection.z;
    float2 displacementPx = gradN * projection;
    float displacementLength = length(displacementPx);
    if (displacementLength > Projection.w && displacementLength > 1e-8)
        displacementPx *= Projection.w / displacementLength;

    float2 sourceUv = saturate(uv + displacementPx * OutputSize.zw);
    float4 color = SourceColor.SampleLevel(LinearClamp, sourceUv, 0.0);
    OutputColor[pixel] = float4(LinearToSRGB(saturate(color.rgb)), color.a);
}
