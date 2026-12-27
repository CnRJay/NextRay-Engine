<div align="center">

<br />

# NextRay Engine

### High-FPS Multithreaded DirectX 11 & DirectX 12 Engine for S.T.A.L.K.E.R. Anomaly 1.5.3

<br />

<p>
  <a href="https://github.com/CnRJay/NextRay-Engine/releases/latest">
    <img src="https://img.shields.io/github/v/release/CnRJay/NextRay-Engine?include_prereleases&style=for-the-badge&logo=github&color=2ea043&label=Latest%20Release" alt="Latest Release" />
  </a>
  <a href="https://github.com/CnRJay/NextRay-Engine/releases">
    <img src="https://img.shields.io/github/downloads/CnRJay/NextRay-Engine/total?style=for-the-badge&color=0969da&label=Downloads" alt="Downloads" />
  </a>
  <a href="https://github.com/CnRJay/NextRay-Engine/wiki">
    <img src="https://img.shields.io/badge/Wiki-Documentation-8957e5?style=for-the-badge&logo=readthedocs&logoColor=white" alt="NextRay Engine Wiki" />
  </a>
  <img src="https://img.shields.io/badge/DirectX%2011%20%2F%2012-x64-0078D4?style=for-the-badge" alt="DirectX 11 / 12 x64" />
  <a href="./License.txt">
    <img src="https://img.shields.io/badge/License-Non--Commercial-d73a49?style=for-the-badge" alt="License" />
  </a>
</p>

<p>
  <a href="https://github.com/CnRJay/NextRay-Engine/releases/latest"><b>Download</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://github.com/CnRJay/NextRay-Engine/wiki"><b>Wiki</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#features"><b>Features</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#benchmarks"><b>Benchmarks</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#installation"><b>Install</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#settings"><b>Settings</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#faq"><b>FAQ</b></a>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="./CHANGELOG.md"><b>Changelog</b></a>
</p>

<br />

Built for heavily modded Anomaly setups like **G.A.M.M.A.**<br />
High-FPS multithreaded engine with DirectX 11 today and DirectX 12, ray tracing, Frame Generation, physical sky and rain, reworked A-Life, and spatial audio coming in **2.0**.<br />
Check out the **[NextRay Engine Wiki](https://github.com/CnRJay/NextRay-Engine/wiki)** for full guides, recommended settings, console commands, and modder docs.

<br />

</div>

> [!NOTE]
> **Current release vs. upcoming 2.0:** The current public release (`1.0.x`) ships DirectX 11 (`AnomalyDX11.exe`) with the core multithreaded performance, True PIP scopes, upscaling, volumetric fog, and built-in graphics improvements. Features marked **(Upcoming in 2.0)** below (including DirectX 12 / `AnomalyDX12.exe`, hardware ray tracing, Frame Generation, physical sky/clouds/rain/puddles, the reworked A-Life system, Steam Audio with HDR mixing, and the new animation/physics upgrades) are actively in development on the `dev` branch and are **not in the current release yet**, but will be added in **version 2.0**.

---

## Features

### DirectX 12 & Ray Tracing *(Upcoming in 2.0)*
- **Native DirectX 12 renderer (`AnomalyDX12.exe`).** Runs alongside the standard DX11 build and keeps existing DX11 shader mods like SSS 24, Atmospherics 2.69, and 3DSS working out of the box.
- **Hardware ray tracing.** Ray-traced global illumination with multi-bounce light, soft sun and dynamic light shadows, ray-traced spotlight fog beams, hybrid reflections, foliage Opacity Micromaps, and moving stalkers/mutants in the ray-traced scene.
- **Frame Generation.** NVIDIA DLSS Frame Generation (including 3x/4x Multi Frame Gen on RTX 50) and AMD FSR Frame Generation (works on any DX12 GPU), with clean scope and HUD handling.
- **Faster streaming and lower VRAM.** DirectStorage NVMe texture streaming with GPU decompression, a DX12 render graph that reuses temporary GPU memory, auto-compacting PSO cache, async compute, and hardware mesh shaders.

### Sky, Weather, Graphics & Display
- **Physical sky, 3D clouds, and storm fronts *(Upcoming in 2.0, DX12)*.** Optional full physical atmosphere with 3D volumetric clouds, procedural moon and starfield, physical Blowouts/Emissions, moving cloud shadows, epipolar god rays, and rolling storm fronts driven by your existing weather configs.
- **Physical rain, puddles, and visor droplets *(Upcoming in 2.0, DX12)*.** 3D raindrops that react to wind and blasts, puddles baked from real low ground spots, roof-edge drips, individual raindrop ripples, multi-flash lightning, and simulated gas-mask droplets.
- **Anomalies, fire, and terrain effects *(Upcoming in 2.0, DX12)*.** Gravitational anomaly lensing (ghost-free with DLSS/FSR/FG), volumetric explosions and rain-quenched brush fire (safe alongside HollywoodFX), trampled grass trails, and interactive swamp ground fog.
- **Upscaling and anti-aliasing.** NVIDIA DLSS 4.5 and DLAA, AMD FSR 3.1, or built-in TAA (plus DLSS Ray Reconstruction and FSR 4.1.2 ML on DX12 in 2.0). Menus, HUD, 3D PDAs, and scopes stay at full resolution.
- **Built-in lighting, HDR10, and Photo Mode.** Ambient occlusion, contact shadows, 3D volumetric fog, reflections, bloom, auto-exposure, interior darkness, and HDR10; **2.0** adds true HDR10 peak-nit calibration, AgX/PBR Neutral/ACES 2.0 tonemapping in HDR10 and SDR, crisp 4K MSDF UI fonts, CRT monitor/PDA psy-glitch effects, and a full paused Photo Mode with converged PNG/EXR capture.

### A-Life, Stealth, AI & Combat Feel *(Upcoming in 2.0)*
- **Reworked A-Life simulation.** Squads spawn in spread-out walking formations instead of stacked on one point, walk smoothly across maps offline, detour around fresh battlefields, and remember ongoing fights across switch distance.
- **A reactive Zone.** Loud gunfire, explosions, deaths, and distress calls alert nearby roaming squads and scavenging mutants. Offline unsuppressed fights play real directional gunfire in the distance, and nearby friendly squads call out targets over radio.
- **Real offline gear evaluation and safe saves.** Offline combat checks real weapons, ammo, armor, rank, and health. World state saves to a companion `.nralife` file without changing standard `.scop` saves.
- **Stealth, crowd steering, and combat realism.** Dynamic light and DXR actor stealth exposure probing, doorway-aware stealth hearing, ORCA crowd steering so stalkers don't jam up in hallways, physical persistent shell casings with surface clinks, angled armor plate penetration (auto-yielding to GBO), plus opt-in bone-hull cloth, planar crate fracture, and safe-zone witness stealth.
- **Better hit feedback and physics.** Procedural bullet hit flinches, active-ragdoll muscle decay and stumble/wall-bracing on heavy hits, dynamic blood decals on objects, smooth stair movement, and a built-in prone fix on every outfit.

### Spatial Audio *(Upcoming in 2.0)*
- **Ready-to-play OpenAL Soft.** Automatically picks your device's native sample rate, high-quality resampling, 48 kHz mod OGG support, and an output limiter with no manual `alsoft.ini` tweaking needed.
- **Live 3D headphone audio (HRTF) and EFX.** Switch HRTF on the fly in the Sound menu, with wall and corner muffling, distance air absorption, speed-of-sound delay, and automatic indoor room reverb.
- **Steam Audio and 6-bus HDR mixing.** Optional ray-traced acoustics with baked level support and dynamic HDR audio mixing that keeps gunfire punchy, dialogue clear, and background noise balanced without clipping.

### Scopes & Tactical Optics
- **True PIP scopes.** Only the lens is zoomed while the world around it stays normal, with see-through weapon fade or full weapon hiding, optional tube illumination, and an in-game ImGui Optic Workbench (`F11`). Based on the work of TheLostInPlace.
- **Hybrid optics, NVG autogating, IR lasers, and world thermals.** Supports flip-to-side magnifiers, canted sights, and dual focal plane reticles; **2.0** adds realistic NVG brightness autogating, NVG-only IR lasers, and 3DSS-safe thermal heat emitters (campfires, lamps, generators, warm gun barrels, fresh brass and blood).

### Performance, Responsiveness & Big Modpacks
- **Zero-stutter input and quick-saves *(Upcoming in 2.0)*.** Win32 Raw Input (`WM_INPUT`), accurate NVIDIA Reflex input sampling, automatic VRR frame capping, and background async F5 quick-saves with fixed HDR10 thumbnails.
- **Dedicated render thread and smart CPU pinning.** Prepares the next frame while the current one is drawn, automatically uses AMD X3D V-Cache CCDs and Intel P-cores, and spreads AI, bones, particles, and loading across cores.
- **GPU-resident grass and fast culling.** Grass lives in a persistent GPU pool with automatic simplified LODs for distance and shadows, alongside meshlet culling (with instanced trees, GPU compute particles, and wide BVH collision raycasts arriving in 2.0).
- **Faster startup and lower VRAM.** `mimalloc` memory allocator, cached DLTX and XML string tables, mip-level texture streaming, and a background BC7 compression cache (`appdata/textures_cache`, plus DirectStorage GDeflate in 2.0) that cuts uncompressed mod texture VRAM by around 75%.
- **64-bit Lua, 1M+ object IDs, and 256-bone rigs.** Removes the old 2 GB Lua script crash, raises the object ID cap from 65,535 to over 1 million, and lifts the 64-bone skeleton limit.
- **Works with your mods.** G.A.M.M.A., MO2, DLTX, DXML, 3DSS, Screen Space Shaders 24, Atmospherics 2.69, Beef's NVG, Grok's Ballistics Overhaul, and HollywoodFX.

---

## Benchmarks

Measured in Cordon on a heavily modded G.A.M.M.A. install.

| | Before | NextRay Engine |
| :--- | :---: | :---: |
| **Average FPS** | 97 | **163 to 177** |
| **1% low FPS** | 23 | **106 to 115** |
| **Stutters over 50 ms** | 28 | **0** |
| **Mod scan at startup** | 17.5 s | **5.2 to 6.3 s** |

<sub>Ryzen 9 9950X3D, 1440p native with TAA, Atmospherics 2.69 and SSS 24, 3,000 frames per scene on v1.0.0. This is one PC, so your results will depend on your hardware, settings, and modlist.</sub>

---

## Installation

> [!IMPORTANT]
> Don't install this as an MO2 mod. The files go straight into your Anomaly folder.

1. **Back up** the `bin` and `gamedata` folders in your Anomaly folder.
2. **Delete** `ANOMALY/gamedata`, **except `gamedata/configs/axr_options.ltx`** if you have one there (that file holds your in-game and MCM settings if it isn't already stored inside an MO2 mod). Deleting the rest clears out old engine files that can cause conflicts. G.A.M.M.A. and MO2 mods are safe because they live in `GAMMA/mods`. If you put mods in `ANOMALY/gamedata` by hand, you will need to add them back afterwards.
3. **Download** `STALKER-Anomaly-DX11_<version>.zip` from the [latest release](https://github.com/CnRJay/NextRay-Engine/releases/latest) *(once **2.0** releases, `STALKER-Anomaly-DX12_<version>.zip` will also be available for DirectX 12, ray tracing, physical sky/rain, and Frame Generation)*.
4. **Extract** `bin` and `gamedata` into your Anomaly folder and overwrite when asked.
5. **Launch** `AnomalyDX11.exe` *(or `AnomalyDX12.exe` in 2.0)* through MO2 or directly (never `AnomalyDX11AVX.exe`, since AVX2 is picked up automatically).

Existing Modded Exes saves load normally, and you don't need to delete your shader cache. See the [Installation & Upgrading wiki page](https://github.com/CnRJay/NextRay-Engine/wiki/Installation-and-Upgrading) for full details.

<details>
<summary><b>Using Screen Space Shaders 24 or Atmospherics 2.69?</b></summary>
<br />

- **Screen Space Shaders 24:** install it with whatever modules you like.
- **Atmospherics 2.69:** turn on SSS 24 support and leave **Experimental Grass Instancing** off, since the engine already does this. Only tick Soundscape Overhaul support if you have that mod.
- **Older shader patches:** disable anything made for SSS 23, such as puddle or water patches, so it doesn't overwrite the newer shaders.

</details>

<details>
<summary><b>Which zip do I need?</b></summary>
<br />

- **DX11 (Current `1.0.x` release):** standard DirectX 11 build (`AnomalyDX11.exe`).
- **DX12 *(Upcoming in 2.0)*:** DirectX 12 build (`AnomalyDX12.exe`) with hardware ray tracing, Frame Generation, physical sky/clouds/rain/puddles, and DirectStorage.
- **ProfiledDX11 / ProfiledDX12 *(DX12 in 2.0)*:** side-by-side builds for performance reports (`prof_capture`). They don't overwrite your normal game exe and run a little slower.
- **Files ending in `_pdb`:** debug files for developers.

</details>

<details>
<summary><b>How do I uninstall it?</b></summary>
<br />

Delete `bin` and `gamedata` from your Anomaly folder, then put your backups back.

</details>

---

## Settings

The defaults are ready to play. Most options live under **Options > Modded Exes**:

- **Visual > Advanced Graphics:** quality presets (Off, Low, Medium, High, Ultra) and individual sliders for AO, contact shadows, fog, reflections, bloom, puddles, and interior darkness.
- **Visual > Upscaling & Anti-Aliasing:** TAA, DLSS, FSR, Reflex, low latency, and *(upcoming in 2.0, DX12)* DLSS/FSR Frame Generation and Ray Reconstruction.
- **Visual > Ray Tracing *(Upcoming in 2.0, DX12)*:** hardware ray tracing toggle, quality preset, GI, shadows, reflections, dynamic lights, and dynamic objects.
- **Visual > Picture in Picture:** True PIP scopes, weapon fade/hide, and zoom smoothing (press `F11` for the live Optic Workbench).
- **Sound > General & Modded Exes > Sound *(Upcoming in 2.0)*:** live 3D headphone audio (HRTF), EFX spatial audio, wall muffling, dynamic room reverb, and Steam Audio.

For the full list of menus and console commands, see the [Menu Reference](https://github.com/CnRJay/NextRay-Engine/wiki/Menu-Reference) on the Wiki.

<details>
<summary><b>Common console commands</b></summary>
<br />

Open the console with `~`. Commands marked `(2.0)` will be added in version 2.0 and are not in the current `1.0.x` release yet.

| Command | Range | Default | What it does |
| :--- | :---: | :---: | :--- |
| `r4_native_graphics` | 0 to 1 | 1 | Built-in graphics effects |
| `r4_native_preset` | 1 to 5 | 3 | Quality preset, 1 is Off and 5 is Ultra |
| `r4_upscaler` | 0 to 3 | 1 | 0 off, 1 TAA, 2 DLSS, 3 FSR |
| `r5_dxr` | 0 to 1 | 0 | *(2.0, DX12)* Hardware ray tracing |
| `r5_dxr_quality` | 0 to 2 | 1 | *(2.0, DX12)* Ray tracing quality: 0 Low, 1 Medium, 2 High |
| `r5_dlss_fg` / `r5_fsr_fg` | 0 to 4 / 0 to 1 | 0 | *(2.0, DX12)* DLSS Frame Gen / AMD FSR Frame Gen |
| `r5_sky_mode` | 0 to 1 | 1 | *(2.0, DX12)* 0 Legacy Atmospherics skybox, 1 Full physical sky & 3D clouds |
| `r5_rt_rain` | 0 to 1 | 1 | *(2.0, DX12)* 3D physical rain, puddles, and ripples |
| `r5_vfx_volumetric_mode` | 0 to 2 | 1 | *(2.0, DX12)* 0 Legacy particles, 1 Augment, 2 Full volumetric override |
| `r4_tonemap_mode` | 0 to 4 | 0 | *(2.0)* 0 Legacy/Mod, 1 AgX, 2 AgX Punchy, 3 PBR Neutral, 4 ACES 2.0 |
| `alife_overhaul` | 0 to 1 | 1 | *(2.0)* Reworked A-Life simulation master switch |
| `g_async_quicksave` | 0 to 1 | 1 | *(2.0)* Background async F5 quick-save compression & write |
| `g_physical_shells` | 0 to 1 | 1 | *(2.0)* Persistent physical 3D ejected shell casings |
| `snd_hrtf` | 0 to 2 | 0 | *(2.0)* 3D headphone audio: 0 Auto, 1 Headphones, 2 Speakers |
| `snd_steam_audio` | 0 to 1 | 1 | *(2.0)* Steam Audio ray-traced acoustics (uses `phonon.dll` when present) |
| `r__mt_decouple` | 0 to 1 | 1 | Dedicated render thread |
| `r4_tex_stream` | 0 to 1 | 1 | Mip-level texture streaming |
| `r4_gpu_grass_cull` | 0 to 1 | 1 | GPU grass culling and indirect draws |
| `r4_meshlets` | 0 to 1 | 1 | World geometry culling |
| `r4_volumetric_froxels` | 0 to 1 | 1 | 3D volumetric fog |

</details>

---

## Requirements

| | Minimum (DX11) | Recommended (DX11 / DX12) | DX12 + Ray Tracing |
| :--- | :--- | :--- | :--- |
| **System** | Windows 10 (1903) 64-bit | Windows 10 or 11 64-bit | Windows 10 (2004+) or 11 64-bit |
| **CPU** | Any 64-bit CPU | Multi-core with AVX2 | Modern 6+ core CPU |
| **RAM** | 8 GB | 16 to 32 GB for G.A.M.M.A. | 32 GB for large modpacks |
| **GPU** | DirectX 11 | 6 to 8 GB+ VRAM (DX11 or DX12) | DXR 1.1 + SM 6.6 GPU with 8 to 12+ GB VRAM |

You also need Anomaly 1.5.3, 3DSS (included in G.A.M.M.A.), and the [Visual C++ Redistributable](https://www.techpowerup.com/download/visual-c-redistributable-runtime-package-all-in-one/).

---

## FAQ

<details>
<summary><b>The game uses a lot of RAM. Is it a memory leak?</b></summary>
<br />

Usually not. With a big modpack, 6 to 12 GB or more is normal. The engine keeps memory ready to avoid stutters, and scripts can now use more than 2 GB.

</details>

<details>
<summary><b>My screen is black but I can see the HUD.</b></summary>
<br />

Check that both `bin` and `gamedata` were extracted into your Anomaly folder, and turn off any SSS 23 shader patches in MO2. If it's still black, delete `appdata/shaders_cache` and launch again.

</details>

<details>
<summary><b>Something looks wrong or crashes. How do I find the cause?</b></summary>
<br />

Open the console with `~` and turn these off one at a time:

- `r4_native_graphics 0` for built-in graphics effects
- `r4_upscaler 0` for TAA, DLSS, and FSR
- `r4_volumetric_froxels 0` for volumetric fog
- `r4_tex_stream 0` for texture streaming
- `r4_meshlets 0` for world geometry culling
- `r__mt_decouple 0` for the render thread
- `r5_dxr 0` / `r5_rt_rain 0` / `r5_sky_mode 0` for ray tracing, physical rain, and physical sky (DX12)
- `alife_overhaul 0` for the reworked A-Life system

If one of them fixes it, include that in your report. See the [Troubleshooting & FAQ wiki page](https://github.com/CnRJay/NextRay-Engine/wiki/Troubleshooting-Profiling-and-FAQ) for more steps (including `-dred` for DX12 GPU crash reports).

</details>

<details>
<summary><b>How do I report a bug?</b></summary>
<br />

[Open an issue](https://github.com/CnRJay/NextRay-Engine/issues) and say what happened and how to repeat it. Attach the newest `xray_*.log` from `appdata/logs`, plus the `.mdmp` file if there is one.

For low FPS or stutters, use the **ProfiledDX11** or **ProfiledDX12** zip, run `prof_capture 1000` in the console when it happens, and attach the `.opt` file from `appdata/logs`.

</details>

---

## Building from Source

<details>
<summary><b>Build steps and contributing</b></summary>
<br />

You need Git and Visual Studio 2026 with the **Desktop development with C++** workload.

1. Open `src/engine-vs2026.sln`.
2. Set the platform to **x64** and the configuration to **DX11** or **DX12** (or **ProfiledDX11** / **ProfiledDX12** for profiling).
3. Build. The exe goes to `_build/_game/bin_dbg/`.

Or from PowerShell:

```powershell
& "C:\Program Files\Microsoft Visual Studio\18\Community\MSBuild\Current\Bin\MSBuild.exe" `
  "src\engine-vs2026.sln" /p:Configuration=DX12 /p:Platform=x64 /m /nologo /v:minimal
```

**Pull requests**
- Test in-game and make sure `DX11|x64` (and `DX12|x64` for rendering changes) builds before opening one.
- Never call Lua, `_CreateShader`, or `_CreateTexture` from the render thread or TBB workers.
- Guard renderer-specific code in `src/Layers/xrRender/` with `#if RENDER == R_R4` / `#if RENDER == R_R5` or `#if defined(USE_DX11)` / `USE_DX12`.

</details>

---

## Support the Project

<div align="center">

NextRay Engine is free, and every feature stays free for everyone.<br />
If it made your time in the Zone smoother and you'd like to buy me a coffee, you can do that here.

<a href="https://ko-fi.com/cnrjay"><img src="https://storage.ko-fi.com/cdn/kofi5.png?v=6" height="40" alt="Buy me a coffee on Ko-fi" /></a>

</div>

---

## Credits & License

- **X-Ray Monolith**: [TheMrDemonized](https://github.com/themrdemonized/xray-monolith)
- **Physical Objective-Camera True PIP & Intel MOC Integration**: [TheLostInPlace](https://github.com/TheLostInPlace/xray-monolith-pip)
- **Original True PIP Concept**: [m22spencer](https://github.com/m22spencer/xray-monolith)
- **Quark Engine**: Big thanks to [Quark Engine](https://github.com/quark-engine-stalker/quark-engine) for inspiration and several of the CPU, threading, shadow caching, AI/scheduler, audio, Lua/Luabind, and SIMD performance improvements.
- **OpenXRay Team**: [OpenXRay](https://github.com/openxray)
- **Libraries**: [NVIDIA Streamline / DLSS](https://github.com/NVIDIA-RTX/Streamline), [AMD FidelityFX FSR 3.1](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK), [Intel oneTBB](https://github.com/oneapi-src/oneTBB), [Intel Masked Occlusion Culling](https://github.com/GameTechDev/MaskedOcclusionCulling), [LuaJIT](https://luajit.org/), [meshoptimizer](https://github.com/zeux/meshoptimizer), [mimalloc](https://github.com/microsoft/mimalloc), [Steam Audio](https://github.com/ValveSoftware/steam-audio), [RVO2](https://github.com/snape/RVO2), [msdfgen](https://github.com/Chlumsky/msdfgen), [Optick](https://github.com/bombomby/optick)

Contents of this repository are licensed under a custom GSC Game World proprietary license for non-commercial use. See [License.txt](./License.txt) for full terms.

<div align="center">
  <br />
  <a href="#nextray-engine">Back to top</a>
</div>
