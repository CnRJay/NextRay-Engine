#include "stdafx.h"

#if defined(USE_DX12)

#include "r5_rain_bake.h"
#include "r5_console.h"
#include "../xrRender/xrRender_console.h"
#include "../xrRenderDX12/dx12_device.h"
#include "../xrRenderDX12/dx12_allocator.h"
#include "../../xrEngine/IGame_Level.h"
#include "../../xrEngine/GameMtlLib.h"
#include "../../xrCDB/xrCDB.h"
#include "../../xrCore/profiler.h"

#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace
{
	using namespace nextray::rain_bake;

	void EnsureDirectoryExists(const char* dirPath)
	{
		if (!dirPath || !dirPath[0])
			return;
		char buf[MAX_PATH]{};
		const size_t len = (std::min)(std::strlen(dirPath), size_t(MAX_PATH - 1));
		std::memcpy(buf, dirPath, len);
		buf[len] = '\0';

		for (size_t i = 0; i < len; ++i)
		{
			if (buf[i] == '/' || buf[i] == '\\')
			{
				if (i == 0 || (i == 2 && buf[1] == ':'))
					continue;
				const char saved = buf[i];
				buf[i] = '\0';
				CreateDirectoryA(buf, nullptr);
				buf[i] = saved;
			}
		}
		CreateDirectoryA(buf, nullptr);
	}

	bool ReadWholeFile(const char* path, std::vector<uint8_t>& outBytes)
	{
		outBytes.clear();
		if (!path || !path[0])
			return false;

		FILE* fp = nullptr;
		if (fopen_s(&fp, path, "rb") != 0 || !fp)
			return false;

		if (fseek(fp, 0, SEEK_END) != 0)
		{
			fclose(fp);
			return false;
		}
		const long fileSize = ftell(fp);
		if (fileSize <= 0 || fileSize > 128L * 1024L * 1024L)
		{
			fclose(fp);
			return false;
		}
		if (fseek(fp, 0, SEEK_SET) != 0)
		{
			fclose(fp);
			return false;
		}

		outBytes.resize(static_cast<size_t>(fileSize));
		const size_t readCount = fread(outBytes.data(), 1, outBytes.size(), fp);
		fclose(fp);
		if (readCount != outBytes.size())
		{
			outBytes.clear();
			return false;
		}
		return true;
	}

	bool WriteFileAtomic(const char* dstPath, const void* data, size_t sizeBytes)
	{
		if (!dstPath || !dstPath[0] || !data || sizeBytes == 0)
			return false;

		std::string tmpPath(dstPath);
		tmpPath += ".tmp";

		FILE* fp = nullptr;
		if (fopen_s(&fp, tmpPath.c_str(), "wb") != 0 || !fp)
			return false;

		const size_t written = fwrite(data, 1, sizeBytes, fp);
		const int flushRes = fflush(fp);
		fclose(fp);

		if (written != sizeBytes || flushRes != 0)
		{
			DeleteFileA(tmpPath.c_str());
			return false;
		}

		if (!MoveFileExA(tmpPath.c_str(), dstPath, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
		{
			DeleteFileA(tmpPath.c_str());
			return false;
		}
		return true;
	}

	std::string SanitizeLevelName(const char* rawName)
	{
		std::string out;
		if (!rawName || !rawName[0])
			return "level";
		out.reserve(std::strlen(rawName));
		for (const char* p = rawName; *p; ++p)
		{
			const unsigned char c = static_cast<unsigned char>(*p);
			if (std::isalnum(c) || c == '_' || c == '-')
				out.push_back(static_cast<char>(std::tolower(c)));
			else
				out.push_back('_');
		}
		return out.empty() ? "level" : out;
	}

	struct SMtlLookupTables
	{
		std::vector<uint8_t> passable;
		std::vector<uint8_t> liquid;
		std::vector<uint8_t> roofLike;
	};

	SMtlLookupTables BuildMaterialTables()
	{
		SMtlLookupTables tbl;
		const u32 count = GMLib.CountMaterial();
		tbl.passable.assign(count, 0u);
		tbl.liquid.assign(count, 0u);
		tbl.roofLike.assign(count, 0u);
		for (u32 i = 0; i < count; ++i)
		{
			const SGameMtl* mtl = GMLib.GetMaterialByIdx(static_cast<u16>(i));
			if (!mtl)
				continue;
			tbl.passable[i] = mtl->Flags.is(SGameMtl::flPassable) ? 1u : 0u;
			tbl.liquid[i] = mtl->Flags.is(SGameMtl::flLiquid) ? 1u : 0u;
			tbl.roofLike[i] = (mtl->m_Name.size() && IsRoofLikeMaterialName(mtl->m_Name.c_str())) ? 1u : 0u;
		}
		return tbl;
	}

	// Build sky-exposed ground heightfield + permanent water mask via parallel TBB CDB downward raycasts
	bool ExtractHeightfieldFromCdb(
		const CDB::MODEL* cform,
		const Fbox& bounds,
		const SMtlLookupTables& mtlTbl,
		SRainHeightfieldInput& outHf,
		const std::atomic<bool>* cancelFlag)
	{
		if (!cform || !cform->get_tris() || !cform->get_verts())
			return false;

		outHf.grid = ComputeRainBakeGrid(bounds.min.x, bounds.min.z, bounds.max.x, bounds.max.z);
		const uint32_t W = outHf.grid.width;
		const uint32_t H = outHf.grid.height;
		const size_t N = size_t(W) * size_t(H);

		outHf.height.assign(N, -FLT_MAX);
		outHf.flags.assign(N, 0u);
		outHf.waterY.assign(N, kRainNoElevation);
		outHf.groundRefY.assign(N, kRainNoElevation);

		const float rayStartY = bounds.max.y + 10.0f;
		const float rayRange = (std::max)(bounds.max.y - bounds.min.y, 1.0f) + 25.0f;
		const Fvector rayDir{ 0.0f, -1.0f, 0.0f };
		const u32 matCount = u32(mtlTbl.passable.size());

		tbb::parallel_for(tbb::blocked_range<uint32_t>(0u, H, 16u),
			[&](const tbb::blocked_range<uint32_t>& rows)
			{
				if (cancelFlag && cancelFlag->load(std::memory_order_acquire))
					return;

				CDB::COLLIDER xrc;
				xrc.ray_options(0); // multi-hit, no backface cull, no only-first

				struct SortedHit
				{
					float range;
					u32   idx;
				};
				std::vector<SortedHit> sortedHits;
				sortedHits.reserve(16u);

				for (uint32_t z = rows.begin(); z < rows.end(); ++z)
				{
					if ((z & 7u) == 0u && cancelFlag && cancelFlag->load(std::memory_order_acquire))
						return;

					const float wz = outHf.grid.originZ + (float(z) + 0.5f) * outHf.grid.cellSize;
					const size_t rowBase = size_t(z) * size_t(W);

					for (uint32_t x = 0u; x < W; ++x)
					{
						const float wx = outHf.grid.originX + (float(x) + 0.5f) * outHf.grid.cellSize;
						const Fvector rayStart{ wx, rayStartY, wz };
						xrc.ray_query(cform, rayStart, rayDir, rayRange);

						const int hitCount = xrc.r_count();
						if (hitCount <= 0)
							continue;

						const CDB::RESULT* hits = xrc.r_begin();
						sortedHits.clear();
						for (int hi = 0; hi < hitCount; ++hi)
							sortedHits.push_back(SortedHit{ hits[hi].range, u32(hi) });

						if (sortedHits.size() > 1u)
						{
							std::sort(sortedHits.begin(), sortedHits.end(),
								[](const SortedHit& a, const SortedHit& b) { return a.range < b.range; });
						}

						bool foundFirstSolid = false;
						float firstSolidY = kRainNoElevation;
						bool hasLiquidAbove = false;
						float bestWaterY = kRainNoElevation;
						float groundRefHitY = kRainNoElevation;
						bool foundGroundRef = false;

						for (const SortedHit& sh : sortedHits)
						{
							const CDB::RESULT& R = hits[sh.idx];
							const u32 matIdx = R.material;
							if (matIdx < matCount && mtlTbl.passable[matIdx] != 0u)
								continue;

							const float hitY = rayStartY - R.range;

							if (matIdx < matCount && mtlTbl.liquid[matIdx] != 0u)
							{
								if (!foundFirstSolid)
								{
									hasLiquidAbove = true;
									if (hitY > bestWaterY)
										bestWaterY = hitY;
								}
								continue;
							}

							Fvector triN;
							triN.mknormal(R.verts[0], R.verts[1], R.verts[2]);
							const bool isRoofMat = (matIdx < matCount && mtlTbl.roofLike[matIdx] != 0u);

							if (!foundFirstSolid)
							{
								foundFirstSolid = true;
								firstSolidY = hitY;
								// Downward ray from above level AABB guarantees hit0 is sky-exposed;
								// do not restrict to a single largest sector so split outdoor courtyards stay wet.
								if (!hasLiquidAbove && triN.y > 0.78f && !isRoofMat)
								{
									outHf.height[rowBase + x] = hitY;
									outHf.flags[rowBase + x] |= kCellSkyGround;
									groundRefHitY = hitY;
									foundGroundRef = true;
								}
							}
							else if (!foundGroundRef && !isRoofMat && triN.y > 0.50f && hitY < firstSolidY - 0.10f)
							{
								// Pick the FIRST (highest) non-roof upward solid surface below the top hit
								// rather than the deepest underground basement/tunnel floor.
								groundRefHitY = hitY;
								foundGroundRef = true;
							}
						}

						if (hasLiquidAbove)
						{
							outHf.flags[rowBase + x] |= kCellPermanentWater;
							outHf.waterY[rowBase + x] = bestWaterY;
						}
						if (foundGroundRef)
							outHf.groundRefY[rowBase + x] = groundRefHitY;
					}
				}
			});

		return !(cancelFlag && cancelFlag->load(std::memory_order_acquire));
	}
} // namespace

CRainBakeManagerDX12& CRainBakeManagerDX12::Instance()
{
	static CRainBakeManagerDX12 s_instance;
	return s_instance;
}

void CRainBakeManagerDX12::SetRoofCandidates(std::vector<SRoofCandidateTri>&& candidates)
{
	// Always ensure any previous level bake is stopped before mutating staged candidates
	CancelAndWaitBake();
	m_stagedRoofCandidates = std::move(candidates);
}

void CRainBakeManagerDX12::BeginLevelBake(bool forceRebake)
{
	Device.FlushRenderThread();
	CancelAndWaitBake();
	ReleaseGpuResources();

	if (!g_pGameLevel)
		return;

	m_levelLoaded = true;
	m_bakeStarted = false;

	// Defer bake while Native Graphics or RT Rain are disabled (EnsureBakeStartedIfEnabled handles 0->1 toggles).
	// Do NOT gate on ps_ssfx_is_underground here: SSS24 updates that cvar on actor_on_first_update (after level_Load),
	// so Underground->Outdoor transitions would otherwise read stale ps_ssfx_is_underground == 1.
	if (ps_r4_native_graphics == 0 || ps_r5_rt_rain == 0)
		return;

	CDB::MODEL* cform = g_pGameLevel->ObjectSpace.GetStaticModel();
	if (!cform || cform->get_verts_count() < 4 || cform->get_tris_count() < 2)
		return;

	// Synchronize async CDB BVH4 build ONCE on the main thread before launching background TBB queries
	// (tbb::task_group::wait inside CDB::MODEL::syncronize must never be called concurrently across threads).
	cform->syncronize();

	Fbox bounds = g_pGameLevel->ObjectSpace.GetBoundingVolume();
	if (!bounds.is_valid())
		return;

	// Compute cache key & file path synchronously on the main thread (CLocatorAPI access stays on main thread)
	const shared_str levelNameShared = g_pGameLevel->name();
	const char* levelNameCStr = levelNameShared.size() ? levelNameShared.c_str() : "level";

	SRainCacheKeyInput keyIn{};
	keyIn.levelName = levelNameCStr;
	keyIn.cformVertCount = static_cast<uint32_t>(cform->get_verts_count());
	keyIn.cformFaceCount = static_cast<uint32_t>(cform->get_tris_count());
	keyIn.aabbMin[0] = bounds.min.x; keyIn.aabbMin[1] = bounds.min.y; keyIn.aabbMin[2] = bounds.min.z;
	keyIn.aabbMax[0] = bounds.max.x; keyIn.aabbMax[1] = bounds.max.y; keyIn.aabbMax[2] = bounds.max.z;
	keyIn.formatVersion = kRainCacheFormatVersion;

	string_path tmpFn{};
	if (const CLocatorAPI::file* f = FS.exist(tmpFn, "$level$", "level.cform"))
	{
		keyIn.cformSizeReal = f->size_real;
		keyIn.cformModif = f->modif;
		keyIn.cformCrc = f->crc;
	}
	if (const CLocatorAPI::file* f = FS.exist(tmpFn, "$level$", "level.geom"))
	{
		keyIn.geomSizeReal = f->size_real;
		keyIn.geomModif = f->modif;
		keyIn.geomCrc = f->crc;
	}
	if (const CLocatorAPI::file* f = FS.exist(tmpFn, "$level$", "level.geomx"))
	{
		keyIn.geomxSizeReal = f->size_real;
		keyIn.geomxModif = f->modif;
		keyIn.geomxCrc = f->crc;
	}
	if (const CLocatorAPI::file* f = FS.exist(tmpFn, "$game_data$", GAMEMTL_FILENAME))
	{
		keyIn.gamemtlSizeReal = f->size_real;
		keyIn.gamemtlModif = f->modif;
		keyIn.gamemtlCrc = f->crc;
	}

	const uint64_t cacheKey64 = ComputeRainCacheKey64(keyIn);

	string_path cacheDir{};
	FS.update_path(cacheDir, "$app_data_root$", "rain_cache\\");
	EnsureDirectoryExists(cacheDir);

	char fileNameBuf[256]{};
	const std::string safeLevel = SanitizeLevelName(levelNameCStr);
	std::snprintf(fileNameBuf, sizeof(fileNameBuf), "%s_%016llx.nrrc",
		safeLevel.c_str(), static_cast<unsigned long long>(cacheKey64));

	std::string cacheFilePath(cacheDir);
	if (!cacheFilePath.empty() && cacheFilePath.back() != '\\' && cacheFilePath.back() != '/')
		cacheFilePath.push_back('\\');
	cacheFilePath += fileNameBuf;

	// Snapshot read-only inputs for background TBB worker
	SMtlLookupTables mtlTbl = BuildMaterialTables();
	std::vector<SRoofCandidateTri> roofCandidatesCopy = m_stagedRoofCandidates;

	m_bakeStarted = true;
	m_cancelBake.store(false, std::memory_order_release);
	m_bakeComplete.store(false, std::memory_order_release);
	m_gpuUploaded.store(false, std::memory_order_release);
	m_bakeInFlight.store(true, std::memory_order_release);

	m_bakeTasks.run([this,
		cform,
		bounds,
		mtlTbl = std::move(mtlTbl),
		roofCandidates = std::move(roofCandidatesCopy),
		cacheKey64,
		cacheFilePath = std::move(cacheFilePath),
		forceRebake]()
	{
		PROF_EVENT("CRainBakeManagerDX12::BackgroundBake", PROF_CAT(Scene));
		CTimer bakeTimer;
		bakeTimer.Start();

		SRainBakeResult result{};
		bool loadedFromCache = false;

		if (!forceRebake && !m_cancelBake.load(std::memory_order_acquire))
		{
			std::vector<uint8_t> diskBytes;
			if (ReadWholeFile(cacheFilePath.c_str(), diskBytes) &&
				DeserializeRainCache(diskBytes.data(), diskBytes.size(), cacheKey64, result))
			{
				loadedFromCache = true;
			}
		}

		bool ok = loadedFromCache;
		if (!ok && !m_cancelBake.load(std::memory_order_acquire))
		{
			SRainHeightfieldInput hf;
			if (ExtractHeightfieldFromCdb(cform, bounds, mtlTbl, hf, &m_cancelBake))
			{
				SRainBakeStats stats{};
				if (BakePuddleMap(hf, result, &m_cancelBake, &stats))
				{
					// Roof-edge runoff bake using thread-local CDB collider for sky & clearance queries
					CDB::COLLIDER skyCollider;
					skyCollider.ray_options(0);
					const u32 matCount = u32(mtlTbl.passable.size());
					const float skyMaxDist = (std::max)(bounds.max.y - bounds.min.y, 1.0f) + 30.0f;

					auto isSkyClear = [&](float x, float y, float z) -> bool
					{
						// 8 mm upward offset avoids self-intersection while catching top faces of >= 1 cm roof slabs
						const Fvector start{ x, y + 0.008f, z };
						const Fvector dir{ 0.0f, 1.0f, 0.0f };
						skyCollider.ray_query(cform, start, dir, skyMaxDist);
						const int cnt = skyCollider.r_count();
						const CDB::RESULT* hits = skyCollider.r_begin();
						for (int hi = 0; hi < cnt; ++hi)
						{
							const u32 m = hits[hi].material;
							if (m < matCount && mtlTbl.passable[m] != 0u)
								continue;
							return false;
						}
						return true;
					};

					auto queryClearance = [&](float x, float y, float z) -> float
					{
						const Fvector start{ x, y - 0.05f, z };
						const Fvector dir{ 0.0f, -1.0f, 0.0f };
						skyCollider.ray_query(cform, start, dir, skyMaxDist);
						const int cnt = skyCollider.r_count();
						const CDB::RESULT* hits = skyCollider.r_begin();
						float minDist = FLT_MAX;
						for (int hi = 0; hi < cnt; ++hi)
						{
							const u32 m = hits[hi].material;
							if (m < matCount && mtlTbl.passable[m] != 0u)
								continue;
							if (hits[hi].range < minDist)
								minDist = hits[hi].range;
						}
						if (minDist < FLT_MAX)
							return minDist + 0.05f;
						float gy = 0.0f;
						if (SampleHeightfieldGroundY(hf, x, z, gy))
							return (std::max)(0.0f, y - gy);
						return 0.0f;
					};

					uint32_t roofTrisKept = 0u;
					if (BakeRoofEdges(roofCandidates, hf, isSkyClear, queryClearance, result.roofEdges, &m_cancelBake, &roofTrisKept))
					{
						ok = true;
						// Persist .nrrc cache atomically to disk
						std::vector<uint8_t> serialized;
						if (SerializeRainCache(cacheKey64, result, serialized))
						{
							WriteFileAtomic(cacheFilePath.c_str(), serialized.data(), serialized.size());
						}
						Msg("* [DX12 RainBake] Baked %ux%u (h=%.2fm): %u puddles (%u cells, %u water cells), %u roof edges (from %u/%u roof tris) in %u ms -> %s",
							result.grid.width, result.grid.height, result.grid.cellSize,
							stats.basinsAccepted, stats.acceptedPuddleCells, stats.permanentWaterCells,
							u32(result.roofEdges.size()), roofTrisKept, u32(roofCandidates.size()),
							bakeTimer.GetElapsed_ms(), cacheFilePath.c_str());
					}
				}
			}
		}

		const u32 elapsedMs = bakeTimer.GetElapsed_ms();
		if (ok && !m_cancelBake.load(std::memory_order_acquire))
		{
			if (loadedFromCache)
			{
				Msg("* [DX12 RainBake] Loaded .nrrc cache (%ux%u, h=%.2fm, %u roof edges) in %u ms: %s",
					result.grid.width, result.grid.height, result.grid.cellSize,
					u32(result.roofEdges.size()), elapsedMs, cacheFilePath.c_str());
			}
			{
				std::lock_guard<std::mutex> lock(m_resultMutex);
				m_pendingResult = std::move(result);
			}
			m_lastCacheHit.store(loadedFromCache, std::memory_order_relaxed);
			m_lastBakeMs.store(elapsedMs, std::memory_order_relaxed);
			m_bakeComplete.store(true, std::memory_order_release);
		}

		m_bakeInFlight.store(false, std::memory_order_release);
	});
}

void CRainBakeManagerDX12::EnsureBakeStartedIfEnabled()
{
	if (!m_levelLoaded || m_bakeStarted)
		return;
	if (ps_r4_native_graphics == 0 || ps_r5_rt_rain == 0)
		return;
	BeginLevelBake(false);
}

void CRainBakeManagerDX12::ForceRebakeCurrentLevel()
{
	if (!g_pGameLevel || !m_levelLoaded)
	{
		Msg("! [DX12 RainBake] Cannot rebake: no level loaded.");
		return;
	}
	BeginLevelBake(true);
}

void CRainBakeManagerDX12::CancelAndWaitBake()
{
	m_cancelBake.store(true, std::memory_order_release);
	m_bakeTasks.wait();
	m_bakeInFlight.store(false, std::memory_order_release);
	m_bakeComplete.store(false, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lock(m_resultMutex);
		m_pendingResult = SRainBakeResult{};
	}
}

void CRainBakeManagerDX12::ReleaseGpuResources()
{
	m_gpuUploaded.store(false, std::memory_order_release);
	m_puddleMapTex.Destroy();
	m_roofEdgesBuf.Destroy();
	m_grid = SRainBakeGridHeader{};
	m_roofEdgeCount = 0u;
}

void CRainBakeManagerDX12::UnloadLevel()
{
	Device.FlushRenderThread();
	CancelAndWaitBake();
	ReleaseGpuResources();
	std::vector<SRoofCandidateTri>().swap(m_stagedRoofCandidates);
	m_levelLoaded = false;
	m_bakeStarted = false;
	m_lastCacheHit.store(false, std::memory_order_relaxed);
	m_lastBakeMs.store(0u, std::memory_order_relaxed);
}

void CRainBakeManagerDX12::Destroy()
{
	UnloadLevel();
}

bool CRainBakeManagerDX12::EnsureGpuResourcesUploaded(ID3D12GraphicsCommandList* cmd)
{
	if (m_gpuUploaded.load(std::memory_order_acquire))
		return m_puddleMapTex.IsValid();

	if (!m_bakeComplete.load(std::memory_order_acquire) || !cmd)
		return false;

	std::lock_guard<std::mutex> lock(m_resultMutex);
	if (m_gpuUploaded.load(std::memory_order_acquire))
		return m_puddleMapTex.IsValid();
	if (!m_bakeComplete.load(std::memory_order_acquire))
		return false;

	auto& dev = xrDX12::CDx12Device::Instance();
	ID3D12Device* d3d = dev.GetDevice();
	if (!d3d)
		return false;

	auto abortUpload = [&]()
	{
		m_puddleMapTex.Destroy();
		m_roofEdgesBuf.Destroy();
		std::vector<uint16_t>().swap(m_pendingResult.puddleRgba16f);
		std::vector<SRoofEdgeEmitter>().swap(m_pendingResult.roofEdges);
		m_bakeComplete.store(false, std::memory_order_release);
	};

	const uint32_t w = m_pendingResult.grid.width;
	const uint32_t h = m_pendingResult.grid.height;
	if (w == 0u || h == 0u || m_pendingResult.puddleRgba16f.size() != size_t(w) * size_t(h) * 4u)
	{
		abortUpload();
		return false;
	}

	const uint64_t retireFence = dev.GetCurrentFrameFenceTarget();

	// 1. Create & upload RGBA16F Puddle Map texture
	if (!m_puddleMapTex.Create("r5_rain_puddle_map", w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, 1u, false, false, false))
	{
		Msg("! [DX12 RainBake] Failed to create r5_rain_puddle_map (%ux%u).", w, h);
		abortUpload();
		return false;
	}

	D3D12_RESOURCE_DESC texDesc = m_puddleMapTex.GetResource()->GetDesc();
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
	UINT numRows = 0u;
	UINT64 rowSizeBytes = 0u;
	UINT64 totalTexBytes = 0u;
	d3d->GetCopyableFootprints(&texDesc, 0u, 1u, 0u, &fp, &numRows, &rowSizeBytes, &totalTexBytes);

	xrDX12::SGpuAllocation texStaging;
	void* texMapped = nullptr;
	if (!xrDX12::CDx12Allocator::Instance().CreateStagingBuffer(totalTexBytes, texStaging, &texMapped) || !texMapped)
	{
		Msg("! [DX12 RainBake] Failed to create staging buffer (%llu B) for puddle map.",
			static_cast<unsigned long long>(totalTexBytes));
		abortUpload();
		return false;
	}

	const uint8_t* srcRows = reinterpret_cast<const uint8_t*>(m_pendingResult.puddleRgba16f.data());
	uint8_t* dstRows = static_cast<uint8_t*>(texMapped);
	const uint64_t srcRowPitch = uint64_t(w) * 4ull * sizeof(uint16_t);
	const uint64_t copyBytes = (std::min)(srcRowPitch, rowSizeBytes);
	for (UINT r = 0u; r < numRows; ++r)
		std::memcpy(dstRows + uint64_t(r) * fp.Footprint.RowPitch, srcRows + uint64_t(r) * srcRowPitch, static_cast<size_t>(copyBytes));
	texStaging.resource->Unmap(0, nullptr);

	m_puddleMapTex.TransitionTo(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
	dev.FlushBarriers(cmd);

	D3D12_TEXTURE_COPY_LOCATION dstLoc{};
	dstLoc.pResource = m_puddleMapTex.GetResource();
	dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
	dstLoc.SubresourceIndex = 0u;

	D3D12_TEXTURE_COPY_LOCATION srcLoc{};
	srcLoc.pResource = texStaging.resource;
	srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
	srcLoc.PlacedFootprint = fp;

	cmd->CopyTextureRegion(&dstLoc, 0u, 0u, 0u, &srcLoc, nullptr);
	m_puddleMapTex.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	dev.FlushBarriers(cmd);
	xrDX12::CDx12Allocator::Instance().DeferRelease(texStaging, retireFence);

	// 2. Create & upload StructuredBuffer<SRoofEdgeEmitter> (always >= 1 element so bindless SRV stays valid)
	const u32 liveEdgeCount = u32(m_pendingResult.roofEdges.size());
	const u32 allocCount = (std::max)(liveEdgeCount, 1u);
	if (!m_roofEdgesBuf.CreateStructured("r5_rain_roof_edges", allocCount, sizeof(SRoofEdgeEmitter), false))
	{
		Msg("! [DX12 RainBake] Failed to create r5_rain_roof_edges (%u entries).", allocCount);
		abortUpload();
		return false;
	}

	const uint64_t bufBytes = uint64_t(allocCount) * sizeof(SRoofEdgeEmitter);
	xrDX12::SGpuAllocation bufStaging;
	void* bufMapped = nullptr;
	if (!xrDX12::CDx12Allocator::Instance().CreateStagingBuffer(bufBytes, bufStaging, &bufMapped) || !bufMapped)
	{
		Msg("! [DX12 RainBake] Failed to create staging buffer (%llu B) for roof edges.",
			static_cast<unsigned long long>(bufBytes));
		abortUpload();
		return false;
	}

	if (liveEdgeCount > 0u)
		std::memcpy(bufMapped, m_pendingResult.roofEdges.data(), size_t(liveEdgeCount) * sizeof(SRoofEdgeEmitter));
	else
		std::memset(bufMapped, 0, sizeof(SRoofEdgeEmitter));
	bufStaging.resource->Unmap(0, nullptr);

	m_roofEdgesBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
	dev.FlushBarriers(cmd);
	cmd->CopyBufferRegion(m_roofEdgesBuf.GetResource(), 0u, bufStaging.resource, 0u, bufBytes);
	m_roofEdgesBuf.TransitionTo(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
	dev.FlushBarriers(cmd);
	xrDX12::CDx12Allocator::Instance().DeferRelease(bufStaging, retireFence);

	// Publish metadata and reclaim CPU staging payload
	m_grid = m_pendingResult.grid;
	m_roofEdgeCount = liveEdgeCount;
	std::vector<uint16_t>().swap(m_pendingResult.puddleRgba16f);
	std::vector<SRoofEdgeEmitter>().swap(m_pendingResult.roofEdges);

	m_gpuUploaded.store(true, std::memory_order_release);

	const double vramMb = double(totalTexBytes + bufBytes) / (1024.0 * 1024.0);
	Msg("* [DX12 RainBake] Uploaded GPU rain maps (%ux%u, h=%.2fm, %u roof edges, %.2f MB VRAM).",
		m_grid.width, m_grid.height, m_grid.cellSize, m_roofEdgeCount, vramMb);
	return true;
}

void CRainBakeManagerDX12::GetTelemetry(
	bool& outReady,
	bool& outBaking,
	bool& outCacheHit,
	u32&  outWidth,
	u32&  outHeight,
	float& outCellSize,
	u32&  outRoofEdges,
	u32&  outBakeMs) const
{
	outReady = IsReady();
	outBaking = IsBaking();
	outCacheHit = m_lastCacheHit.load(std::memory_order_relaxed);
	outWidth = outReady ? m_grid.width : 0u;
	outHeight = outReady ? m_grid.height : 0u;
	outCellSize = outReady ? m_grid.cellSize : 0.0f;
	outRoofEdges = outReady ? m_roofEdgeCount : 0u;
	outBakeMs = m_lastBakeMs.load(std::memory_order_relaxed);
}

#endif // USE_DX12
