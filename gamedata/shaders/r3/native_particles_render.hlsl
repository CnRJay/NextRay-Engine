// ============================================================================
// Native DX12 GPU Compute Particles — Bindless Indirect Rendering (SM 6.6)
//   - VSMain (vs_6_6): Instanced quad expansion (camera billboard or velocity-
//                      stretched spark streak) driven by ExecuteIndirect
//   - PSMain (ps_6_6): Bindless texture or procedural SDF, soft depth-fade,
//                      sun + hemi + clustered point/spot lighting, exp fog
// ============================================================================

#define PARTICLE_SHADER_RENDER
#include "native_particles_common.hlsli"

struct PSIn
{
    float4 pos       : SV_Position;
    float3 worldPos  : TEXCOORD0;
    float  viewZ     : TEXCOORD1;
    float2 uv        : TEXCOORD2;
    float4 color     : COLOR0;
    nointerpolation uint texSrvIdx : TEXCOORD3;
    nointerpolation uint flags     : TEXCOORD4;
};

PSIn VSMain(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
    StructuredBuffer<SGpuParticle> g_Particles   = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(0)];
    StructuredBuffer<uint>         g_AliveBucket = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(1)];

    uint pIdx = g_AliveBucket[instanceID];
    SGpuParticle p = g_Particles[pIdx];

    float lifeT = saturate(p.age / max(p.lifetime, 1e-4f));
    float fadeIn  = smoothstep(0.0f, 0.12f, lifeT);
    float fadeOut = 1.0f - smoothstep(0.72f, 1.0f, lifeT);

    float size = lerp(p.sizeStartEnd.x, p.sizeStartEnd.y, lifeT);
    float4 col = lerp(UnpackParticleRGBA8(p.colorStartRGBA), UnpackParticleRGBA8(p.colorEndRGBA), lifeT);
    col.rgb *= UnpackParticleHdrScale(p.flags);
    col.a   *= fadeIn * fadeOut;

    // Static 6-index quad IB {0,1,2, 2,1,3} -> 4 unique corners
    float2 corner = float2(
        ((vertexID & 2u) != 0u) ? 1.0f : -1.0f,
        ((vertexID & 1u) != 0u) ? 1.0f : -1.0f);
    float2 uv = float2(corner.x * 0.5f + 0.5f, 0.5f - corner.y * 0.5f);

    float3 axisX = vCameraRight.xyz;
    float3 axisY = vCameraUp.xyz;
    float  sizeX = size;
    float  sizeY = size;

    bool usedStretch = false;
    if ((p.flags & PARTICLE_FLAG_VEL_STRETCH) != 0u)
    {
        float3 toCam = vCameraPos.xyz - p.pos;
        float camLenSq = dot(toCam, toCam);
        toCam = (camLenSq > 1e-6f) ? (toCam * rsqrt(camLenSq)) : float3(0.0f, 0.0f, 1.0f);

        float3 vProj = p.vel - toCam * dot(p.vel, toCam);
        float  vLenSq = dot(vProj, vProj);
        if (vLenSq > 0.0625f) // > 0.25 m/s projected speed
        {
            float vLen = sqrt(vLenSq);
            axisY = vProj / vLen;
            float3 side = cross(toCam, axisY);
            float sideLenSq = dot(side, side);
            if (sideLenSq > 1e-6f)
            {
                axisX = side * rsqrt(sideLenSq);
                sizeX = size * 0.65f;
                sizeY = size * clamp(1.0f + vLen * 0.35f, 1.0f, 5.5f);
                usedStretch = true;
            }
        }
    }

    if (!usedStretch)
    {
        float s, c;
        sincos(p.rot, s, c);
        axisX =  vCameraRight.xyz * c + vCameraUp.xyz * s;
        axisY = -vCameraRight.xyz * s + vCameraUp.xyz * c;
    }

    float3 worldPos = p.pos + axisX * (corner.x * sizeX) + axisY * (corner.y * sizeY);

    PSIn o;
    o.pos       = mul(float4(worldPos, 1.0f), mViewProj);
    o.worldPos  = worldPos;
    o.viewZ     = mul(float4(worldPos, 1.0f), mView).z;
    o.uv        = uv;
    o.color     = col;
    o.texSrvIdx = p.texSrvIdx;
    o.flags     = p.flags;
    return o;
}

float4 PSMain(PSIn i) : SV_Target0
{
    if (i.viewZ <= 0.05f)
        discard;

    Texture2D<float4>                     tPosition       = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(2)];
    StructuredBuffer<SNativeClusterLight> tClusterLights  = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(3)];
    StructuredBuffer<uint2>               tClusterGrid    = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(4)];
    StructuredBuffer<uint>                tClusterIndices = ResourceDescriptorHeap[NATIVE_BINDLESS_IDX(5)];
    SamplerState                          sLinearClamp    = SamplerDescriptorHeap[NATIVE_BINDLESS_IDX(6)];

    float4 col = i.color;

    if (i.texSrvIdx != PARTICLE_INVALID_SRV)
    {
        Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(i.texSrvIdx)];
        col *= tex.Sample(sLinearClamp, i.uv);
    }
    else
    {
        float2 d  = i.uv * 2.0f - 1.0f;
        float  r2 = dot(d, d);
        if (r2 >= 1.0f)
            discard;

        if ((i.flags & PARTICLE_FLAG_VEL_STRETCH) != 0u)
        {
            // Crisp hot spark streak with glowing core
            float halo = saturate(1.0f - r2);
            halo *= halo;
            float core = exp(-r2 * 7.5f);
            col.rgb *= (1.0f + core * 1.4f);
            col.a   *= halo;
        }
        else if ((i.flags & PARTICLE_FLAG_ADDITIVE) != 0u)
        {
            // Glowing ember / anomaly mote
            float falloff = saturate(1.0f - r2);
            float core    = exp(-r2 * 5.0f);
            col.rgb *= (0.75f + core * 1.25f);
            col.a   *= falloff * falloff;
        }
        else
        {
            // Soft wispy lit smoke / dust puff
            float r    = sqrt(r2);
            float puff = saturate(1.0f - r);
            puff = puff * puff * (3.0f - 2.0f * puff);
            float ang  = atan2(d.y, d.x);
            float wisp = 0.88f + 0.12f * sin(ang * 3.0f + vFogParams.z * 0.7f);
            col.a *= puff * wisp;
        }
    }

    // Soft depth-fade against scene linear view-Z (rt_Position.z)
    int2 maxPix = int2(vScreenParams.xy) - 1;
    int2 px     = clamp(int2(i.pos.xy), int2(0, 0), maxPix);
    float sceneZ = tPosition.Load(int3(px, 0)).z;
    bool isSky   = (sceneZ <= 0.001f || sceneZ >= (HIZ_SKY_DEPTH - 1.0f) || isnan(sceneZ) || isinf(sceneZ));
    if (!isSky)
    {
        float softRange = max(vCameraRight.w, 0.05f);
        float depthFade = saturate((sceneZ - i.viewZ) / softRange);
        col.a *= depthFade;
    }

    if (col.a <= 0.002f)
        discard;

    // Lit smoke / dust evaluation: sun directional + hemisphere ambient + clustered point/spot lights
    if ((i.flags & PARTICLE_FLAG_LIT_SMOKE) != 0u)
    {
        float2 d  = i.uv * 2.0f - 1.0f;
        float  nz = sqrt(saturate(1.0f - dot(d, d)));
        float3 toCam = vCameraPos.xyz - i.worldPos;
        float  camLenSq = dot(toCam, toCam);
        toCam = (camLenSq > 1e-6f) ? (toCam * rsqrt(camLenSq)) : float3(0.0f, 0.0f, 1.0f);

        float3 puffN = normalize(vCameraRight.xyz * d.x - vCameraUp.xyz * d.y + toCam * nz);

        // Ambient + sky hemisphere
        float3 lightAccum = vAmbientColor.rgb + vHemiColor.rgb * (0.55f + 0.45f * saturate(puffN.y * 0.5f + 0.5f));

        // Sun directional wrap + forward Mie scattering
        if (vSunDirWorld.w > 0.5f)
        {
            float3 toSun = -vSunDirWorld.xyz;
            float  ndl   = saturate(dot(puffN, toSun) * 0.5f + 0.5f);
            float  mie   = 0.35f + 0.65f * pow(saturate(dot(-toCam, toSun) * 0.5f + 0.5f), 3.0f);
            lightAccum  += vSunColor.rgb * (ndl * 0.65f + mie * 0.35f);
        }

        // Direct Clustered Point/Spot Lighting (16x9x24 grid)
        if (vAmbientColor.w > 0.5f && vClusterParams.w > 0.5f)
        {
            float2 screenUv = i.pos.xy * vScreenParams.zw;
            uint gx = (uint)vClusterParams.x;
            uint gy = (uint)vClusterParams.y;
            uint gz = (uint)vClusterParams.z;
            uint cx = min((uint)(screenUv.x * float(gx)), gx - 1u);
            uint cy = min((uint)(screenUv.y * float(gy)), gy - 1u);
            uint cz = min((uint)max(floor(log(max(i.viewZ, vClusterDepth.x)) * vClusterDepth.z + vClusterDepth.w), 0.0f), gz - 1u);

            uint clusterIdx = cx + cy * gx + cz * (gx * gy);
            uint2 grid = tClusterGrid[clusterIdx];
            uint count = min(grid.y, 24u);

            if (count > 0u)
            {
                float3 posView = mul(float4(i.worldPos, 1.0f), mView).xyz;
                float3 viewRay = normalize(posView);
                float3 clusterSum = float3(0.0f, 0.0f, 0.0f);

                [loop]
                for (uint k = 0u; k < count; ++k)
                {
                    uint lightIdx = tClusterIndices[grid.x + k];
                    SNativeClusterLight L = tClusterLights[lightIdx];

                    float3 toLight = L.posRange.xyz - posView;
                    float  distSq  = dot(toLight, toLight);
                    float  range   = L.posRange.w;
                    float  rangeSq = range * range;
                    if (distSq >= rangeSq)
                        continue;

                    float  invDist = rsqrt(max(distSq, 1e-4f));
                    float3 lDir    = toLight * invDist;

                    float atten = saturate(1.0f - distSq / max(rangeSq, 1e-4f));
                    atten = (atten * atten) / (1.0f + distSq * 0.35f);

                    if (L.colorType.w > 0.5f)
                    {
                        float cosAng = dot(-lDir, L.dirCone.xyz);
                        if (cosAng <= L.dirCone.w)
                            continue;
                        float cone = saturate((cosAng - L.dirCone.w) * L.spotExtra.x);
                        atten *= cone * cone;
                    }

                    // Dual-lobe Mie forward + isotropic smoke scattering
                    float cosTheta = dot(viewRay, lDir);
                    float phase    = 0.50f + 0.55f * pow(saturate(cosTheta * 0.5f + 0.5f), 2.5f);
                    clusterSum    += min(L.colorType.rgb * (atten * phase), float3(1.5f, 1.5f, 1.5f));
                }

                // Soft-compress bright point-light clusters to preserve color hue
                float cLuma = dot(clusterSum, float3(0.2126f, 0.7152f, 0.0722f));
                if (cLuma > 1.25f)
                    clusterSum *= (1.25f + (cLuma - 1.25f) / (1.0f + (cLuma - 1.25f) * 1.2f)) / cLuma;

                lightAccum += clusterSum;
            }
        }

        col.rgb *= max(lightAccum, float3(0.02f, 0.02f, 0.02f));
    }

    // Exponential distance fog matching active environment
    float fogT = saturate((i.viewZ - vFogColor.w) * vFogParams.x);
    float fogFactor = 1.0f - exp(-fogT * fogT * 1.85f);
    if (vCameraPos.w > 0.5f)
        col.rgb *= (1.0f - fogFactor);
    else
        col.rgb = lerp(col.rgb, vFogColor.rgb, fogFactor);

    return float4(max(col.rgb, 0.0f), saturate(col.a));
}
