// Two-plane 2.5D thermal refraction prototype. Compile-only until dispatched
// by a D3D12/Vulkan host with the documented bindings and formats.
#ifndef HEAT_PRECOMPUTED_LAYER_FACTORS
#define HEAT_PRECOMPUTED_LAYER_FACTORS 0
#endif
#ifndef HEAT_PAIRWISE_INDEX_DIFFERENCE
#define HEAT_PAIRWISE_INDEX_DIFFERENCE 1
#endif
Texture2D<float4> BackgroundColor : register(t0); // sRGB SRV
Texture2D<float4> ForegroundColor : register(t1); // sRGB SRV, straight RGB
Texture2D<float> ForegroundMask : register(t2);   // linear mask
Texture2D<float> TemperatureRise : register(t3);  // linear deltaT/maxRise
SamplerState LinearClamp : register(s0);
RWTexture2D<float4> OutputColor : register(u0);   // RGBA8_UNORM, explicit sRGB encode

cbuffer LayeredThermalParams : register(b0)
{
    float4 OutputSize; // width, height, 1/width, 1/height
    float4 Thermal;    // ambient K, maximum rise K, ambient refractivity, world m/output pixel
    float4 Optical;    // focal pixels, path length m, heat layer depth m, max shift px
    float4 LayerDepths;// depths in default mode; precomputed projection factors in optimized mode
};

float RefractiveIndex(float normalizedRise)
{
    float temperatureK = Thermal.x + saturate(normalizedRise) * Thermal.y;
    return 1.0 + Thermal.z * Thermal.x / max(temperatureK, 1.0);
}

float2 RefractionOffset(float2 gradN, float layerDepth)
{
#if HEAT_PRECOMPUTED_LAYER_FACTORS
    float projectionFactor = layerDepth; // host supplies max(0, 1 - heatDepth/layerDepth)
#else
    float projectionFactor = max(0.0, 1.0 - Optical.z / max(layerDepth, Optical.z + 1e-4));
#endif
    float2 offsetPx = gradN * (Optical.x * Optical.y * projectionFactor);
    float magnitude = length(offsetPx);
    if (magnitude > Optical.w && magnitude > 1e-8)
        offsetPx *= Optical.w / magnitude;
    return offsetPx;
}

float3 LinearToSRGB(float3 value)
{
    float3 lo = value * 12.92;
    float3 hi = 1.055 * pow(max(value, 0.0), 1.0 / 2.4) - 0.055;
    return lerp(hi, lo, value <= 0.0031308);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dispatchId : SV_DispatchThreadID)
{
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= (uint)OutputSize.x || pixel.y >= (uint)OutputSize.y)
        return;

    float2 uv = (float2(pixel) + 0.5) * OutputSize.zw;
    float2 duv = OutputSize.zw;
    float riseL = TemperatureRise.SampleLevel(LinearClamp, uv - float2(duv.x, 0), 0);
    float riseR = TemperatureRise.SampleLevel(LinearClamp, uv + float2(duv.x, 0), 0);
    float riseU = TemperatureRise.SampleLevel(LinearClamp, uv - float2(0, duv.y), 0);
    float riseD = TemperatureRise.SampleLevel(LinearClamp, uv + float2(0, duv.y), 0);
#if HEAT_PAIRWISE_INDEX_DIFFERENCE
    // Exact reciprocal-difference identity, with two divisions rather than
    // evaluating four refractive indices independently.
    float tempL = Thermal.x + saturate(riseL) * Thermal.y;
    float tempR = Thermal.x + saturate(riseR) * Thermal.y;
    float tempU = Thermal.x + saturate(riseU) * Thermal.y;
    float tempD = Thermal.x + saturate(riseD) * Thermal.y;
    float refractivityScale = Thermal.z * Thermal.x;
    float2 gradN = 0.5 * refractivityScale * float2(
        (tempL - tempR) / max(tempL * tempR, 1.0),
        (tempU - tempD) / max(tempU * tempD, 1.0));
#else
    float2 gradN = 0.5 * float2(RefractiveIndex(riseR) - RefractiveIndex(riseL),
                                RefractiveIndex(riseD) - RefractiveIndex(riseU));
#endif
    gradN /= max(Thermal.w, 1e-8);

    float2 bgUv = saturate(uv + RefractionOffset(gradN, LayerDepths.x) * OutputSize.zw);
    float2 fgUv = saturate(uv + RefractionOffset(gradN, LayerDepths.y) * OutputSize.zw);
    float4 bg = BackgroundColor.SampleLevel(LinearClamp, bgUv, 0);
    float4 fg = ForegroundColor.SampleLevel(LinearClamp, fgUv, 0);
    float alpha = saturate(ForegroundMask.SampleLevel(LinearClamp, fgUv, 0));
    float3 linearColor = lerp(bg.rgb, fg.rgb, alpha);
    float outAlpha = lerp(bg.a, fg.a, alpha);
    OutputColor[pixel] = float4(LinearToSRGB(saturate(linearColor)), outAlpha);
}
