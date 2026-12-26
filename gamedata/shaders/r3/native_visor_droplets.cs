// ============================================================================
// NextRay-Engine — Physical GPU Gas-Mask / Visor Contact-Angle Droplets
//   (Adapted from matthewthedude/rallybench, MIT, for R5 DX12 SM 6.6 Bindless)
// ============================================================================
// Compute passes (RootSig B: b0 = 16 bindless indices, b1 = SVisorCB):
//   CSClear           : Clear exchange buffer + 6 mm spatial grid heads/next (and drop pool on reset)
//   CSBirths          : Spawn raindrops on dead slots + trailing micro-beads from sliding drops
//   CSGridInsert      : Insert live droplets into 6 mm spatial linked-list grid
//   CSTouch           : Walk neighbor cells; larger drops claim overlapping smaller drops via InterlockedMax
//   CSDrain           : Claimed drops transfer volume & momentum to owner via fixed-point InterlockedAdd
//   CSMove            : Contact-angle hysteresis (stick/slip), meandering slide, wiper sweep & evaporation
//   CSSplatRefraction : Half-res analytical dome + curved tail splat -> RGBA16F (dh/dx, dh/dy, mask, h_mm)

cbuffer VisorBindlessIndices : register(b0)
{
    uint4 g_VisorBindless[4];
};
#define VISOR_BINDLESS_IDX(i) (g_VisorBindless[uint(i) >> 2u][uint(i) & 3u])

// Exact 160-byte parity with CVisorRainDX12::SVisorCB
cbuffer SVisorCB : register(b1)
{
    float4 vPaneParams;     // x = paneW (mm), y = paneH (mm), z = cellSize (6.0), w = invCellSize
    float4 vScreenParams;   // x = fullW, y = fullH, z = 1/fullW, w = 1/fullH
    float4 vHalfParams;     // x = halfW, y = halfH, z = 1/halfW, w = 1/halfH
    float4 vSimParams;      // x = substepDt (h), y = totalDt, z = engineTime, w = rainSpawnRate
    float4 vAccelParams;    // x = gx (mm/s^2), y = gy (mm/s^2), z = windPushX (mm/s^2), w = evapRate
    float4 vControlParams;  // x = dropsControl (0..1), y = maskDirt (0..1), z = wiperPrev (0..1), w = wiperCurr (0..1)
    float4 vLightDir;       // xyz = view-space dir toward primary light, w = sunIntensity
    float4 vLightColor;     // rgb = primary light color, w = skyBrightness
    float4 vHemiColor;      // rgb = hemi ambient color, w = isHdr10 (0/1)
    uint4  vGridParams;     // x = gridW, y = gridH, z = frameSeed, w = flags (bit0=resetPool, bit1=wiperActive, bit2=clearGridOnly)
};

// 32-byte motion & trail state (matches CVisorRainDX12::SVisorMotionGPU)
struct SVisorMotionGPU
{
    float4 velTail; // xy = (vx, vy) mm/s, zw = (tailX, tailY) mm
    float4 state;   // x = runDist (mm), y = nextBeadDist (mm), z = kick [0..1], w = seed [0..1]
};

// 32-byte per-substep merge exchange (matches CVisorRainDX12::SVisorExchangeGPU)
struct SVisorExchangeGPU
{
    uint ownerClaim;      // (uint(clamp(r * 64.0, 1.0, 65535.0)) << 16) | (ownerIdx & 0xFFFF)
    uint receivedVolFixed;
    uint receivedMomXPos;
    uint receivedMomXNeg;
    uint receivedMomYPos;
    uint receivedMomYNeg;
    uint receivedCount;
    uint beadClaimLock;
};

static const uint  VISOR_MAX_DROPS     = 8192u;
static const uint  VISOR_PRIMARY_SLOTS = 6144u;
static const uint  VISOR_BEAD_SLOTS    = 2048u;
static const uint  VISOR_MAX_CELLS     = 2048u;
static const float VISOR_FIXED_SCALE   = 2048.0f;
static const float VISOR_INV_FIXED     = 1.0f / 2048.0f;
static const float VISOR_FOUR_OVER_PI  = 1.2732395f;

uint VisorHashU32(uint x)
{
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

float VisorHash01(uint x)
{
    return float(VisorHashU32(x) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float VisorCapRadius(float V, float tau)
{
    return pow(max(VISOR_FOUR_OVER_PI * V / max(tau, 0.1f), 1e-6f), 1.0f / 3.0f);
}

// ============================================================================
// Pass 0: Clear per-substep exchange buffer & 6 mm spatial grid
// ============================================================================
[numthreads(64, 1, 1)]
void CSClear(uint3 dtid : SV_DispatchThreadID)
{
    uint id = dtid.x;
    if (id >= VISOR_MAX_DROPS)
        return;

    RWStructuredBuffer<int> gCellHeads = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(3)];
    RWStructuredBuffer<int> gCellNext  = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(4)];

    gCellNext[id] = -1;
    if (id < VISOR_MAX_CELLS)
        gCellHeads[id] = -1;

    // Grid-only clear mode (post-move rebuild): skip touching exchange, head & motion buffers
    if ((vGridParams.w & 4u) != 0u)
        return;

    RWStructuredBuffer<float4>            gHead     = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(0)];
    RWStructuredBuffer<SVisorMotionGPU>   gMotion   = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(1)];
    RWStructuredBuffer<SVisorExchangeGPU> gExchange = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(2)];

    SVisorExchangeGPU zeroEx;
    zeroEx.ownerClaim       = 0u;
    zeroEx.receivedVolFixed = 0u;
    zeroEx.receivedMomXPos  = 0u;
    zeroEx.receivedMomXNeg  = 0u;
    zeroEx.receivedMomYPos  = 0u;
    zeroEx.receivedMomYNeg  = 0u;
    zeroEx.receivedCount    = 0u;
    zeroEx.beadClaimLock    = 0u;
    gExchange[id] = zeroEx;

    if ((vGridParams.w & 1u) != 0u)
    {
        gHead[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        SVisorMotionGPU zeroMot;
        zeroMot.velTail = float4(0.0f, 0.0f, 0.0f, 0.0f);
        zeroMot.state   = float4(0.0f, 0.0f, 0.0f, 0.0f);
        gMotion[id] = zeroMot;
    }
}

// ============================================================================
// Pass 1: Raindrop impacts onto dead primary slots + trailing micro-beads
// ============================================================================
[numthreads(64, 1, 1)]
void CSBirths(uint3 dtid : SV_DispatchThreadID)
{
    uint id = dtid.x;
    if (id >= VISOR_PRIMARY_SLOTS)
        return;

    RWStructuredBuffer<float4>            gHead     = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(0)];
    RWStructuredBuffer<SVisorMotionGPU>   gMotion   = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(1)];
    RWStructuredBuffer<SVisorExchangeGPU> gExchange = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(2)];

    float4 head = gHead[id];
    uint seedKey = id * 1664525u + vGridParams.z * 1013904223u + 374761393u;

    // 1a. Dead primary slot -> spawn new raindrop impact
    if (head.w <= 0.0f)
    {
        float pSpawn = vSimParams.w * vSimParams.x;
        if (pSpawn <= 0.0f)
            return;

        float r0 = VisorHash01(seedKey);
        if (r0 >= pSpawn)
            return;

        float rx = VisorHash01(seedKey + 1u);
        float ry = VisorHash01(seedKey + 2u);
        float rs = VisorHash01(seedKey + 3u);
        float rt = VisorHash01(seedKey + 4u);
        float rk = VisorHash01(seedKey + 5u);

        // Keep new impacts away from the freshly wiped zone during an active wiper sweep
        bool wiperActive = ((vGridParams.w & 2u) != 0u);
        if (wiperActive)
        {
            float bladePos = rx * 0.88f + (1.0f - ry) * 0.12f;
            if (bladePos <= vControlParams.w * 1.05f)
                return;
        }

        // Realistic raindrop size spectrum: mostly small/medium beads + occasional large splashes
        float a;
        if (rs < 0.55f)
            a = lerp(0.38f, 0.92f, rs / 0.55f);
        else if (rs < 0.90f)
            a = lerp(0.92f, 1.85f, (rs - 0.55f) / 0.35f);
        else
            a = lerp(1.85f, 2.65f, (rs - 0.90f) / 0.10f);

        // Slightly larger drops in heavier downpours
        float intensityBoost = lerp(0.85f, 1.12f, saturate(vControlParams.x));
        a = clamp(a * intensityBoost, 0.32f, 2.85f);

        float tauInit = lerp(0.72f, 0.96f, rt);
        float V = (tauInit * a * a * a) / VISOR_FOUR_OVER_PI;

        float2 pos = float2(rx * vPaneParams.x, ry * vPaneParams.y);
        gHead[id] = float4(pos.x, pos.y, a, V);

        SVisorMotionGPU mot;
        mot.velTail = float4(0.0f, 0.0f, pos.x, pos.y);
        mot.state   = float4(0.0f, 3.2f + 4.8f * rk, 0.12f + 0.24f * rt, VisorHash01(seedKey + 6u));
        gMotion[id] = mot;
        return;
    }

    // 1b. Live sliding drop -> shed tiny trailing micro-beads into dedicated bead pool [6144..8191]
    SVisorMotionGPU mot = gMotion[id];
    if (mot.state.x >= mot.state.y && mot.state.y > 0.0f && head.w > 0.95f)
    {
        float beadV = clamp(head.w * 0.032f, 0.035f, 0.20f);
        uint baseProbe = VisorHashU32(seedKey + 17u);

        [unroll]
        for (uint attempt = 0u; attempt < 6u; ++attempt)
        {
            uint cand = VISOR_PRIMARY_SLOTS + ((baseProbe + attempt * 131u) & (VISOR_BEAD_SLOTS - 1u));
            if (gHead[cand].w > 0.0f)
                continue;

            uint prevLock = 0u;
            InterlockedCompareExchange(gExchange[cand].beadClaimLock, 0u, 1u, prevLock);
            if (prevLock == 0u)
            {
                float beadTau = 0.72f;
                float beadA = VisorCapRadius(beadV, beadTau);
                float2 beadPos = mot.velTail.zw;

                gHead[cand] = float4(beadPos.x, beadPos.y, beadA, beadV);

                SVisorMotionGPU bMot;
                bMot.velTail = float4(0.0f, 0.0f, beadPos.x, beadPos.y);
                bMot.state   = float4(0.0f, 999.0f, 0.0f, VisorHash01(seedKey + 23u + attempt));
                gMotion[cand] = bMot;

                head.w = max(head.w - beadV, 0.05f);
                gHead[id] = head;
                mot.state.x = 0.0f;
                mot.state.y = 3.0f + 4.5f * VisorHash01(seedKey + 31u);
                gMotion[id] = mot;
                break;
            }
        }
    }
}

// ============================================================================
// Pass 2: Insert every live droplet into 6 mm spatial linked-list grid
// ============================================================================
[numthreads(64, 1, 1)]
void CSGridInsert(uint3 dtid : SV_DispatchThreadID)
{
    uint id = dtid.x;
    if (id >= VISOR_MAX_DROPS)
        return;

    StructuredBuffer<float4> gHead      = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(0)];
    RWStructuredBuffer<int>  gCellHeads = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(1)];
    RWStructuredBuffer<int>  gCellNext  = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(2)];

    float4 head = gHead[id];
    if (head.w <= 0.0f)
        return;

    int maxCx = max(int(vGridParams.x) - 1, 0);
    int maxCy = max(int(vGridParams.y) - 1, 0);
    int2 cell = clamp(int2(floor(head.xy * vPaneParams.w)), int2(0, 0), int2(maxCx, maxCy));
    uint cellIdx = uint(cell.y) * vGridParams.x + uint(cell.x);
    if (cellIdx >= VISOR_MAX_CELLS)
        return;

    int prevHead = -1;
    InterlockedExchange(gCellHeads[cellIdx], int(id), prevHead);
    gCellNext[id] = prevHead;
}

// ============================================================================
// Pass 3: Neighbor touch detection & larger-claims-smaller InterlockedMax
// ============================================================================
[numthreads(64, 1, 1)]
void CSTouch(uint3 dtid : SV_DispatchThreadID)
{
    uint id = dtid.x;
    if (id >= VISOR_MAX_DROPS)
        return;

    StructuredBuffer<float4>              gHead      = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(0)];
    StructuredBuffer<int>                 gCellHeads = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(1)];
    StructuredBuffer<int>                 gCellNext  = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(2)];
    RWStructuredBuffer<SVisorExchangeGPU> gExchange  = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(3)];

    float4 head = gHead[id];
    if (head.w <= 0.0f)
        return;

    int maxCx = max(int(vGridParams.x) - 1, 0);
    int maxCy = max(int(vGridParams.y) - 1, 0);
    int2 cell = clamp(int2(floor(head.xy * vPaneParams.w)), int2(0, 0), int2(maxCx, maxCy));

    int searchRad = clamp(int(ceil((head.z + 5.8f) * vPaneParams.w)), 1, 3);
    int x0 = max(cell.x - searchRad, 0);
    int x1 = min(cell.x + searchRad, maxCx);
    int y0 = max(cell.y - searchRad, 0);
    int y1 = min(cell.y + searchRad, maxCy);

    uint rPacked = (uint)clamp(round(head.z * 64.0f), 1.0f, 65535.0f);
    uint claimVal = (rPacked << 16u) | (id & 0xFFFFu);

    uint walks = 0u;
    for (int cy = y0; cy <= y1 && walks < 96u; ++cy)
    {
        uint rowBase = uint(cy) * vGridParams.x;
        for (int cx = x0; cx <= x1 && walks < 96u; ++cx)
        {
            uint cellIdx = rowBase + uint(cx);
            int cur = gCellHeads[cellIdx];
            while (cur >= 0 && walks < 96u)
            {
                ++walks;
                uint other = uint(cur);
                if (other != id)
                {
                    float4 oHead = gHead[other];
                    if (oHead.w > 0.0f)
                    {
                        float2 diff = oHead.xy - head.xy;
                        float rSum = (head.z + oHead.z) * 1.05f;
                        if (dot(diff, diff) < rSum * rSum)
                        {
                            bool iAmLarger = (head.w > oHead.w) || (head.w == oHead.w && id > other);
                            if (iAmLarger)
                            {
                                InterlockedMax(gExchange[other].ownerClaim, claimVal);
                            }
                        }
                    }
                }
                cur = gCellNext[other];
            }
        }
    }
}

// ============================================================================
// Pass 4: Drain claimed smaller droplets into their claiming owner
// ============================================================================
[numthreads(64, 1, 1)]
void CSDrain(uint3 dtid : SV_DispatchThreadID)
{
    uint id = dtid.x;
    if (id >= VISOR_MAX_DROPS)
        return;

    RWStructuredBuffer<float4>            gHead     = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(0)];
    StructuredBuffer<SVisorMotionGPU>     gMotion   = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(1)];
    RWStructuredBuffer<SVisorExchangeGPU> gExchange = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(2)];

    float4 head = gHead[id];
    if (head.w <= 0.0f)
        return;

    uint claim = gExchange[id].ownerClaim;
    if (claim == 0u)
        return;

    uint owner = claim & 0xFFFFu;
    if (owner >= VISOR_MAX_DROPS || owner == id)
        return;

    // Prevent concurrent RW race on gHead[owner] and 3-drop merge chain (A->B->C) volume loss:
    // ownerClaim is strictly read-only during CSDrain; defer A->B when B is itself draining into C.
    if (gExchange[owner].ownerClaim != 0u)
        return;

    float4 ownerHead = gHead[owner];
    if (ownerHead.w <= 0.0f)
        return;

    float h = vSimParams.x;
    float a = max(head.z, 0.1f);
    float f = 1.0f - exp(-h / (0.004f + 0.005f * a));
    float dV = head.w * f;
    float rem = head.w - dV;

    if (rem < 0.03f || rem < 0.04f * ownerHead.w)
    {
        dV = head.w;
        rem = 0.0f;
    }

    if (dV > 0.0f)
    {
        uint dVFixed = (uint)clamp(round(dV * VISOR_FIXED_SCALE), 1.0f, 16777216.0f);
        InterlockedAdd(gExchange[owner].receivedVolFixed, dVFixed);
        InterlockedAdd(gExchange[owner].receivedCount, 1u);

        float2 vel = gMotion[id].velTail.xy;
        float mx = clamp(dV * vel.x, -40000.0f, 40000.0f);
        float my = clamp(dV * vel.y, -40000.0f, 40000.0f);

        if (mx >= 0.0f)
            InterlockedAdd(gExchange[owner].receivedMomXPos, (uint)round(mx * VISOR_FIXED_SCALE));
        else
            InterlockedAdd(gExchange[owner].receivedMomXNeg, (uint)round(-mx * VISOR_FIXED_SCALE));

        if (my >= 0.0f)
            InterlockedAdd(gExchange[owner].receivedMomYPos, (uint)round(my * VISOR_FIXED_SCALE));
        else
            InterlockedAdd(gExchange[owner].receivedMomYNeg, (uint)round(-my * VISOR_FIXED_SCALE));
    }

    if (rem <= 0.0f)
    {
        gHead[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    else
    {
        // Smoothly pull partially draining drop toward owner while shrinking
        float2 newPos = lerp(head.xy, ownerHead.xy, clamp(f * 0.45f, 0.0f, 0.45f));
        float newA = lerp(head.z, VisorCapRadius(rem, 0.8f), 0.35f);
        gHead[id] = float4(newPos.x, newPos.y, max(newA, 0.15f), rem);
    }
}

// ============================================================================
// Pass 5: Contact-angle hysteresis, stick/slip motion, wiper & evaporation
// ============================================================================
[numthreads(64, 1, 1)]
void CSMove(uint3 dtid : SV_DispatchThreadID)
{
    uint id = dtid.x;
    if (id >= VISOR_MAX_DROPS)
        return;

    RWStructuredBuffer<float4>          gHead     = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(0)];
    RWStructuredBuffer<SVisorMotionGPU> gMotion   = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(1)];
    StructuredBuffer<SVisorExchangeGPU> gExchange = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(2)];

    float4 head = gHead[id];
    if (head.w <= 0.0f)
        return;

    SVisorMotionGPU mot = gMotion[id];
    SVisorExchangeGPU ex = gExchange[id];

    float h = vSimParams.x;
    float V = head.w;
    float a = max(head.z, 0.15f);
    float2 pos = head.xy;
    float2 vel = mot.velTail.xy;
    float2 tail = mot.velTail.zw;
    float runDist = mot.state.x;
    float nextBeadDist = mot.state.y;
    float kick = mot.state.z;
    float seed = mot.state.w;

    // 5a. Apply merged volume & momentum from drained neighbors
    if (ex.receivedVolFixed > 0u)
    {
        float received = float(ex.receivedVolFixed) * VISOR_INV_FIXED;
        float dMx = (float(ex.receivedMomXPos) - float(ex.receivedMomXNeg)) * VISOR_INV_FIXED;
        float dMy = (float(ex.receivedMomYPos) - float(ex.receivedMomYNeg)) * VISOR_INV_FIXED;
        float newV = min(V + received, 80.0f);
        vel = (vel * V + float2(dMx, dMy)) / max(newV, 1e-4f);
        kick = max(kick, min(1.0f, 6.0f * received / max(V, 1e-4f)));
        V = newV;
    }

    // 5b. Analytic wiper-blade sweep clearing (gasmask wipe action)
    bool wiperActive = ((vGridParams.w & 2u) != 0u);
    if (wiperActive)
    {
        float u = pos.x / max(vPaneParams.x, 1.0f);
        float v = pos.y / max(vPaneParams.y, 1.0f);
        float bladePos = u * 0.88f + (1.0f - v) * 0.12f;
        float wCurr = vControlParams.w * 1.05f;

        if (bladePos <= wCurr - 0.020f)
        {
            gHead[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        else if (bladePos <= wCurr + 0.025f)
        {
            // Shove droplets right on the wiper lip forward before clearing
            vel += float2(340.0f, -55.0f) * h * 18.0f;
            kick = 1.0f;
        }
    }

    // 5c. Exact contact-angle hysteresis (rallybench)
    float ac = VisorCapRadius(V, 0.8f);
    float hold = 73500.0f * 2.0f * ac * 0.92f;
    float dirt = saturate(vControlParams.y);
    float start = (0.48f + 0.45f * pow(max(ac, 0.25f), -2.5f))
                * (1.0f + 0.42f * dirt / (1.0f + 0.25f * ac))
                * (1.0f - 0.6f * kick);

    float2 extAcc = vAccelParams.xy + float2(vAccelParams.z, 0.0f);
    float2 Fdrive = V * extAcc;
    float Fmag = length(Fdrive);
    float speed = length(vel);
    bool moving = (speed > 1.5f);
    float pinForce = hold * start;

    if (!moving)
    {
        if (Fmag > pinForce)
        {
            float2 dir = Fdrive / max(Fmag, 1e-4f);
            float excess = max(Fmag - pinForce * 0.62f, 0.0f);
            vel += dir * (excess / max(V, 0.05f)) * h;
            moving = true;
        }
        else
        {
            vel *= exp(-45.0f * h);
        }
    }

    if (moving)
    {
        speed = length(vel);
        float2 velDir = (speed > 1e-4f) ? (vel / speed) : (Fdrive / max(Fmag, 1e-4f));
        float2 perp = float2(-velDir.y, velDir.x);

        // Subtle meandering across visor surface micro-roughness
        float phase = pos.y * 0.26f + pos.x * 0.13f + seed * 62.8318f;
        float meander = sin(phase) * 0.65f + sin(phase * 2.37f + seed * 19.3f) * 0.35f;
        float2 Fmeander = perp * (meander * hold * 0.14f);

        float runFactor = 0.25f * (1.0f + 0.35f * dirt / (1.0f + 0.25f * ac));
        float2 Ftot = Fdrive + Fmeander;
        float maxStopForce = length(Ftot) + (speed * V) / max(h, 1e-4f);
        float2 Fret = -velDir * min(hold * runFactor, maxStopForce);
        float2 aNet = (Ftot + Fret) / max(V, 0.05f);

        // Unconditionally stable exponential viscous drag integration
        float dragRate = (330.0f * a) / max(V, 0.05f);
        float damp = exp(-dragRate * h);
        vel = vel * damp + aNet * ((1.0f - damp) / max(dragRate, 1e-4f));

        float newSpeed = length(vel);
        if (newSpeed > 440.0f)
            vel *= (440.0f / newSpeed);
        else if (newSpeed < 1.2f && Fmag <= pinForce)
        {
            vel = float2(0.0f, 0.0f);
            moving = false;
        }
    }

    // 5d. Advance position & smooth curved tail
    float2 oldPos = pos;
    pos += vel * h;
    float stepDist = length(pos - oldPos);
    if (moving)
        runDist += stepDist;

    float curSpeed = length(vel);
    float2 toTail = tail - pos;
    float tailLen = length(toTail);
    float maxTail = clamp(a * (0.35f + curSpeed * 0.022f), 0.05f, min(a * 2.4f, 11.5f));
    if (tailLen > maxTail && tailLen > 1e-4f)
        tail = pos + toTail * (maxTail / tailLen);
    float tailRelax = 1.0f - exp(-h * (moving ? 5.5f : 14.0f));
    tail = lerp(tail, pos, tailRelax);

    // 5e. Advancing / receding contact-angle relaxation
    float tau = VISOR_FOUR_OVER_PI * V / max(a * a * a, 1e-6f);
    if (moving)
    {
        float targetA = VisorCapRadius(V, 0.80f);
        a = lerp(a, targetA, 1.0f - exp(-h / 0.010f));
    }
    else if (tau > 1.077f)
    {
        float targetA = VisorCapRadius(V, 1.077f);
        a = lerp(a, targetA, 1.0f - exp(-h / 0.007f));
    }
    else if (tau < 0.452f)
    {
        float targetA = VisorCapRadius(V, 0.452f);
        a = lerp(a, targetA, 1.0f - exp(-h / 0.012f));
    }
    a = clamp(a, 0.15f, 5.8f);

    // 5f. Kick decay, drying evaporation & off-pane despawn
    kick *= exp(-h / 0.18f);

    if (vAccelParams.w > 0.0f)
    {
        V -= vAccelParams.w * max(a * a, 0.20f) * h;
        if (V < 0.015f)
            V = 0.0f;
    }

    float margin = a * 2.5f + 1.0f;
    if (pos.x < -margin || pos.x > vPaneParams.x + margin ||
        pos.y < -margin || pos.y > vPaneParams.y + margin)
    {
        V = 0.0f;
    }

    if (V <= 0.0f)
    {
        gHead[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    gHead[id] = float4(pos.x, pos.y, a, V);
    mot.velTail = float4(vel.x, vel.y, tail.x, tail.y);
    mot.state   = float4(runDist, nextBeadDist, kick, seed);
    gMotion[id] = mot;
}

// ============================================================================
// Pass 6: Half-Res Analytical Splat into RGBA16F Refraction Map
//   Output: (dh/dx, dh/dy, coverageMask, height_mm)
//   Zero atomic float writes: each pixel walks 3x3 6mm grid cells (max 48)
// ============================================================================
[numthreads(8, 8, 1)]
void CSSplatRefraction(uint3 dtid : SV_DispatchThreadID)
{
    uint halfW = uint(vHalfParams.x);
    uint halfH = uint(vHalfParams.y);
    if (dtid.x >= halfW || dtid.y >= halfH)
        return;

    StructuredBuffer<float4>          gHead       = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(0)];
    StructuredBuffer<SVisorMotionGPU> gMotion     = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(1)];
    StructuredBuffer<int>             gCellHeads  = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(2)];
    StructuredBuffer<int>             gCellNext   = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(3)];
    RWTexture2D<float4>               uRefractMap = ResourceDescriptorHeap[VISOR_BINDLESS_IDX(4)];

    float2 uv = (float2(dtid.xy) + 0.5f) * vHalfParams.zw;
    float2 pMm = uv * vPaneParams.xy;

    int maxCx = max(int(vGridParams.x) - 1, 0);
    int maxCy = max(int(vGridParams.y) - 1, 0);
    int2 cell = clamp(int2(floor(pMm * vPaneParams.w)), int2(0, 0), int2(maxCx, maxCy));

    float  bestH    = 0.0f;
    float2 bestGrad = float2(0.0f, 0.0f);
    float  coverage = 0.0f;

    // Ring-prioritized 5x5 cell search (center -> ring 1 -> ring 2, capped at 128 walks)
    // so inner nearby droplets are always visited first and curved tails up to 11.5 mm never clip.
    uint walks = 0u;
    for (int ring = 0; ring <= 2 && walks < 128u; ++ring)
    {
        int x0 = max(cell.x - ring, 0);
        int x1 = min(cell.x + ring, maxCx);
        int y0 = max(cell.y - ring, 0);
        int y1 = min(cell.y + ring, maxCy);

        for (int cy = y0; cy <= y1 && walks < 128u; ++cy)
        {
            uint rowBase = uint(cy) * vGridParams.x;
            for (int cx = x0; cx <= x1 && walks < 128u; ++cx)
            {
                if (ring > 0 && abs(cx - cell.x) < ring && abs(cy - cell.y) < ring)
                    continue;

                uint cellIdx = rowBase + uint(cx);
                int cur = gCellHeads[cellIdx];
                while (cur >= 0 && walks < 128u)
                {
                    ++walks;
                    uint idx = uint(cur);
                    float4 head = gHead[idx];
                    if (head.w > 0.0f)
                    {
                        float a = max(head.z, 0.15f);
                        float a2 = a * a;
                        float tau = clamp(VISOR_FOUR_OVER_PI * head.w / max(a2 * a, 1e-5f), 0.30f, 1.85f);
                        float h0 = clamp(0.62f * a * sqrt(tau / 0.80f), 0.10f, 2.80f);

                        float localH = 0.0f;
                        float2 localG = float2(0.0f, 0.0f);
                        float localCov = 0.0f;

                        // 1. Analytical spherical-cap dome
                        float2 dHead = pMm - head.xy;
                        float r2 = dot(dHead, dHead);
                        if (r2 < a2)
                        {
                            float s = max(1.0f - r2 / a2, 0.0f);
                            float denom = sqrt(s + 0.045f);
                            localH = h0 * max(denom - 0.212132f, 0.0f) * 1.269f;
                            localG = (-h0 * 1.269f / (a2 * denom)) * dHead;
                            localCov = smoothstep(0.0f, 0.12f, s);
                        }

                        // 2. Curved sliding tail capsule (when drop is sliding)
                        float2 tail = gMotion[idx].velTail.zw;
                        float2 seg = tail - head.xy;
                        float segLen2 = dot(seg, seg);
                        if (segLen2 > (0.04f * a2))
                        {
                            float t = saturate(dot(pMm - head.xy, seg) / segLen2);
                            float rTail = a * lerp(0.84f, 0.22f, t);
                            float rTail2 = rTail * rTail;
                            float2 dTail = pMm - (head.xy + seg * t);
                            float dTail2 = dot(dTail, dTail);
                            if (dTail2 < rTail2)
                            {
                                float st = max(1.0f - dTail2 / rTail2, 0.0f);
                                float hTailAmp = h0 * lerp(0.58f, 0.15f, t);
                                float tDenom = sqrt(st + 0.08f);
                                float hTail = hTailAmp * max(tDenom - 0.282842f, 0.0f) * 1.39f;
                                if (hTail > localH)
                                {
                                    localH = hTail;
                                    localG = (-hTailAmp * 1.39f / (rTail2 * tDenom)) * dTail;
                                    localCov = max(localCov, smoothstep(0.0f, 0.15f, st) * lerp(0.95f, 0.55f, t));
                                }
                            }
                        }

                        if (localH > 0.0f)
                        {
                            // Smooth blending when droplets touch/overlap
                            if (localH > bestH)
                            {
                                float blend = saturate((localH - bestH) / max(localH * 0.35f, 0.05f));
                                bestGrad = lerp(bestGrad, localG, blend);
                                bestH = max(bestH, localH);
                            }
                            else if (bestH > 0.0f)
                            {
                                float w = saturate(localH / max(bestH, 0.05f)) * 0.25f;
                                bestGrad = lerp(bestGrad, localG, w);
                            }
                            coverage = max(coverage, localCov);
                        }
                    }
                    cur = gCellNext[idx];
                }
            }
        }
    }

    // Clamp gradient to keep FP16 finite and avoid extreme wild offsets on sub-pixel edges
    bestGrad = clamp(bestGrad, float2(-6.0f, -6.0f), float2(6.0f, 6.0f));
    uRefractMap[dtid.xy] = float4(bestGrad.x, bestGrad.y, saturate(coverage), bestH);
}
