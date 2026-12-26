#include "stdafx.h"
#pragma hdrstop

#include "SoundRender_SteamAudio.h"
#include "SoundRender_Environment.h"
#ifndef _INC_CPUID
#include "../xrCore/cpuid.h"
#endif

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>

namespace steamaudio_abi
{
	// =========================================================================
	// Minimal self-contained Valve Steam Audio v4.6.0 C ABI declarations.
	// Matches official phonon.h (v4.6.0) exact struct layouts, enums, and
	// calling conventions with zero external SDK header/lib dependencies.
	// =========================================================================

#if defined(_WIN32)
#define SA_IPLCALL __stdcall
#else
#define SA_IPLCALL
#endif

	constexpr uint32_t IPL_VERSION_MAJOR = 4u;
	constexpr uint32_t IPL_VERSION_MINOR = 6u;
	constexpr uint32_t IPL_VERSION_PATCH = 0u;
	constexpr uint32_t IPL_VERSION =
		(IPL_VERSION_MAJOR << 16) | (IPL_VERSION_MINOR << 8) | IPL_VERSION_PATCH;

	using IPLint8 = char;
	using IPLuint8 = unsigned char;
	using IPLint16 = short;
	using IPLuint16 = unsigned short;
	using IPLint32 = int32_t;
	using IPLuint32 = uint32_t;
	using IPLfloat32 = float;
	using IPLsize = size_t;

	struct _IPLContext_t;
	struct _IPLScene_t;
	struct _IPLStaticMesh_t;
	struct _IPLSimulator_t;
	struct _IPLSource_t;
	struct _IPLEmbreeDevice_t;
	struct _IPLOpenCLDevice_t;
	struct _IPLRadeonRaysDevice_t;
	struct _IPLTrueAudioNextDevice_t;
	struct _IPLReflectionEffectIR_t;
	struct _IPLHRTF_t;
	struct _IPLProbeBatch_t;

	using IPLContext = _IPLContext_t*;
	using IPLScene = _IPLScene_t*;
	using IPLStaticMesh = _IPLStaticMesh_t*;
	using IPLSimulator = _IPLSimulator_t*;
	using IPLSource = _IPLSource_t*;
	using IPLEmbreeDevice = _IPLEmbreeDevice_t*;
	using IPLOpenCLDevice = _IPLOpenCLDevice_t*;
	using IPLRadeonRaysDevice = _IPLRadeonRaysDevice_t*;
	using IPLTrueAudioNextDevice = _IPLTrueAudioNextDevice_t*;
	using IPLReflectionEffectIR = _IPLReflectionEffectIR_t*;
	using IPLHRTF = _IPLHRTF_t*;
	using IPLProbeBatch = _IPLProbeBatch_t*;

	enum IPLbool : int32_t
	{
		IPL_FALSE = 0,
		IPL_TRUE = 1
	};

	enum IPLerror : int32_t
	{
		IPL_STATUS_SUCCESS = 0,
		IPL_STATUS_FAILURE = 1,
		IPL_STATUS_OUTOFMEMORY = 2,
		IPL_STATUS_INITIALIZATION = 3
	};

	enum IPLLogLevel : int32_t
	{
		IPL_LOGLEVEL_INFO = 0,
		IPL_LOGLEVEL_WARNING = 1,
		IPL_LOGLEVEL_ERROR = 2,
		IPL_LOGLEVEL_DEBUG = 3
	};

	enum IPLSIMDLevel : int32_t
	{
		IPL_SIMDLEVEL_SSE2 = 0,
		IPL_SIMDLEVEL_SSE4 = 1,
		IPL_SIMDLEVEL_AVX = 2,
		IPL_SIMDLEVEL_AVX2 = 3,
		IPL_SIMDLEVEL_AVX512 = 4
	};

	enum IPLContextFlags : int32_t
	{
		IPL_CONTEXTFLAGS_NONE = 0,
		IPL_CONTEXTFLAGS_VALIDATION = 1 << 0,
		IPL_CONTEXTFLAGS_FORCE_32BIT = 0x7fffffff
	};

	enum IPLSceneType : int32_t
	{
		IPL_SCENETYPE_DEFAULT = 0,
		IPL_SCENETYPE_EMBREE = 1,
		IPL_SCENETYPE_RADEONRAYS = 2,
		IPL_SCENETYPE_CUSTOM = 3
	};

	enum IPLDirectEffectFlags : int32_t
	{
		IPL_DIRECTEFFECTFLAGS_APPLYDISTANCEATTENUATION = 1 << 0,
		IPL_DIRECTEFFECTFLAGS_APPLYAIRABSORPTION = 1 << 1,
		IPL_DIRECTEFFECTFLAGS_APPLYDIRECTIVITY = 1 << 2,
		IPL_DIRECTEFFECTFLAGS_APPLYOCCLUSION = 1 << 3,
		IPL_DIRECTEFFECTFLAGS_APPLYTRANSMISSION = 1 << 4
	};

	enum IPLTransmissionType : int32_t
	{
		IPL_TRANSMISSIONTYPE_FREQINDEPENDENT = 0,
		IPL_TRANSMISSIONTYPE_FREQDEPENDENT = 1
	};

	enum IPLReflectionEffectType : int32_t
	{
		IPL_REFLECTIONEFFECTTYPE_CONVOLUTION = 0,
		IPL_REFLECTIONEFFECTTYPE_PARAMETRIC = 1,
		IPL_REFLECTIONEFFECTTYPE_HYBRID = 2,
		IPL_REFLECTIONEFFECTTYPE_TAN = 3
	};

	enum IPLSimulationFlags : int32_t
	{
		IPL_SIMULATIONFLAGS_NONE = 0,
		IPL_SIMULATIONFLAGS_DIRECT = 1 << 0,
		IPL_SIMULATIONFLAGS_REFLECTIONS = 1 << 1,
		IPL_SIMULATIONFLAGS_PATHING = 1 << 2
	};

	enum IPLDirectSimulationFlags : int32_t
	{
		IPL_DIRECTSIMULATIONFLAGS_NONE = 0,
		IPL_DIRECTSIMULATIONFLAGS_DISTANCEATTENUATION = 1 << 0,
		IPL_DIRECTSIMULATIONFLAGS_AIRABSORPTION = 1 << 1,
		IPL_DIRECTSIMULATIONFLAGS_DIRECTIVITY = 1 << 2,
		IPL_DIRECTSIMULATIONFLAGS_OCCLUSION = 1 << 3,
		IPL_DIRECTSIMULATIONFLAGS_TRANSMISSION = 1 << 4
	};

	enum IPLDistanceAttenuationModelType : int32_t
	{
		IPL_DISTANCEATTENUATIONTYPE_DEFAULT = 0,
		IPL_DISTANCEATTENUATIONTYPE_INVERSEDISTANCE = 1,
		IPL_DISTANCEATTENUATIONTYPE_CALLBACK = 2
	};

	enum IPLAirAbsorptionModelType : int32_t
	{
		IPL_AIRABSORPTIONTYPE_DEFAULT = 0,
		IPL_AIRABSORPTIONTYPE_EXPONENTIAL = 1,
		IPL_AIRABSORPTIONTYPE_CALLBACK = 2
	};

	enum IPLOcclusionType : int32_t
	{
		IPL_OCCLUSIONTYPE_RAYCAST = 0,
		IPL_OCCLUSIONTYPE_VOLUMETRIC = 1
	};

	enum IPLBakedDataVariation : int32_t
	{
		IPL_BAKEDDATAVARIATION_REVERB = 0,
		IPL_BAKEDDATAVARIATION_STATICSOURCE = 1,
		IPL_BAKEDDATAVARIATION_STATICLISTENER = 2,
		IPL_BAKEDDATAVARIATION_DYNAMIC = 3
	};

	enum IPLBakedDataType : int32_t
	{
		IPL_BAKEDDATATYPE_REFLECTIONS = 0,
		IPL_BAKEDDATATYPE_PATHING = 1
	};

	struct IPLVector3
	{
		IPLfloat32 x;
		IPLfloat32 y;
		IPLfloat32 z;
	};

	struct IPLSphere
	{
		IPLVector3 center;
		IPLfloat32 radius;
	};

	struct IPLCoordinateSpace3
	{
		IPLVector3 right;
		IPLVector3 up;
		IPLVector3 ahead;
		IPLVector3 origin;
	};

	struct IPLTriangle
	{
		IPLint32 indices[3];
	};

	struct IPLMaterial
	{
		IPLfloat32 absorption[3];
		IPLfloat32 scattering;
		IPLfloat32 transmission[3];
	};

	struct IPLRay
	{
		IPLVector3 origin;
		IPLVector3 direction;
	};

	struct IPLHit
	{
		IPLfloat32 distance;
		IPLint32 triangleIndex;
		IPLint32 objectIndex;
		IPLint32 materialIndex;
		IPLVector3 normal;
		IPLMaterial* material;
	};

	using IPLLogFunction = void(SA_IPLCALL*)(IPLLogLevel level, const char* message);
	using IPLAllocateFunction = void*(SA_IPLCALL*)(IPLsize size, IPLsize alignment);
	using IPLFreeFunction = void(SA_IPLCALL*)(void* memoryBlock);

	using IPLClosestHitCallback = void(SA_IPLCALL*)(const IPLRay* ray, IPLfloat32 minDistance, IPLfloat32 maxDistance, IPLHit* hit, void* userData);
	using IPLAnyHitCallback = void(SA_IPLCALL*)(const IPLRay* ray, IPLfloat32 minDistance, IPLfloat32 maxDistance, IPLuint8* occluded, void* userData);
	using IPLBatchedClosestHitCallback = void(SA_IPLCALL*)(IPLint32 numRays, const IPLRay* rays, const IPLfloat32* minDistances, const IPLfloat32* maxDistances, IPLHit* hits, void* userData);
	using IPLBatchedAnyHitCallback = void(SA_IPLCALL*)(IPLint32 numRays, const IPLRay* rays, const IPLfloat32* minDistances, const IPLfloat32* maxDistances, IPLuint8* occluded, void* userData);

	using IPLDistanceAttenuationCallback = float(SA_IPLCALL*)(IPLfloat32 distance, void* userData);
	using IPLAirAbsorptionCallback = float(SA_IPLCALL*)(IPLfloat32 distance, IPLint32 band, void* userData);
	using IPLDirectivityCallback = float(SA_IPLCALL*)(IPLVector3 direction, void* userData);
	using IPLPathingVisualizationCallback = void(SA_IPLCALL*)(IPLVector3 from, IPLVector3 to, IPLbool occluded, void* userData);

	struct IPLContextSettings
	{
		IPLuint32 version;
		IPLLogFunction logCallback;
		IPLAllocateFunction allocateCallback;
		IPLFreeFunction freeCallback;
		IPLSIMDLevel simdLevel;
		IPLContextFlags flags;
	};

	struct IPLSceneSettings
	{
		IPLSceneType type;
		IPLClosestHitCallback closestHitCallback;
		IPLAnyHitCallback anyHitCallback;
		IPLBatchedClosestHitCallback batchedClosestHitCallback;
		IPLBatchedAnyHitCallback batchedAnyHitCallback;
		void* userData;
		IPLEmbreeDevice embreeDevice;
		IPLRadeonRaysDevice radeonRaysDevice;
	};

	struct IPLStaticMeshSettings
	{
		IPLint32 numVertices;
		IPLint32 numTriangles;
		IPLint32 numMaterials;
		IPLVector3* vertices;
		IPLTriangle* triangles;
		IPLint32* materialIndices;
		IPLMaterial* materials;
	};

	struct IPLDistanceAttenuationModel
	{
		IPLDistanceAttenuationModelType type;
		IPLfloat32 minDistance;
		IPLDistanceAttenuationCallback callback;
		void* userData;
		IPLbool dirty;
	};

	struct IPLAirAbsorptionModel
	{
		IPLAirAbsorptionModelType type;
		IPLfloat32 coefficients[3];
		IPLAirAbsorptionCallback callback;
		void* userData;
		IPLbool dirty;
	};

	struct IPLDirectivity
	{
		IPLfloat32 dipoleWeight;
		IPLfloat32 dipolePower;
		IPLDirectivityCallback callback;
		void* userData;
	};

	struct IPLBakedDataIdentifier
	{
		IPLBakedDataType type;
		IPLBakedDataVariation variation;
		IPLSphere endpointInfluence;
	};

	struct IPLSimulationSettings
	{
		IPLSimulationFlags flags;
		IPLSceneType sceneType;
		IPLReflectionEffectType reflectionType;
		IPLint32 maxNumOcclusionSamples;
		IPLint32 maxNumRays;
		IPLint32 numDiffuseSamples;
		IPLfloat32 maxDuration;
		IPLint32 maxOrder;
		IPLint32 maxNumSources;
		IPLint32 numThreads;
		IPLint32 rayBatchSize;
		IPLint32 numVisSamples;
		IPLint32 samplingRate;
		IPLint32 frameSize;
		IPLOpenCLDevice openCLDevice;
		IPLRadeonRaysDevice radeonRaysDevice;
		IPLTrueAudioNextDevice tanDevice;
	};

	struct IPLSourceSettings
	{
		IPLSimulationFlags flags;
	};

	struct IPLSimulationInputs
	{
		IPLSimulationFlags flags;
		IPLDirectSimulationFlags directFlags;
		IPLCoordinateSpace3 source;
		IPLDistanceAttenuationModel distanceAttenuationModel;
		IPLAirAbsorptionModel airAbsorptionModel;
		IPLDirectivity directivity;
		IPLOcclusionType occlusionType;
		IPLfloat32 occlusionRadius;
		IPLint32 numOcclusionSamples;
		IPLfloat32 reverbScale[3];
		IPLfloat32 hybridReverbTransitionTime;
		IPLfloat32 hybridReverbOverlapPercent;
		IPLbool baked;
		IPLBakedDataIdentifier bakedDataIdentifier;
		IPLProbeBatch pathingProbes;
		IPLfloat32 visRadius;
		IPLfloat32 visThreshold;
		IPLfloat32 visRange;
		IPLint32 pathingOrder;
		IPLbool enableValidation;
		IPLbool findAlternatePaths;
		IPLint32 numTransmissionRays;
	};

	struct IPLSimulationSharedInputs
	{
		IPLCoordinateSpace3 listener;
		IPLint32 numRays;
		IPLint32 numBounces;
		IPLfloat32 duration;
		IPLint32 order;
		IPLfloat32 irradianceMinDistance;
		IPLPathingVisualizationCallback pathingVisCallback;
		void* pathingUserData;
	};

	struct IPLDirectEffectParams
	{
		IPLDirectEffectFlags flags;
		IPLTransmissionType transmissionType;
		IPLfloat32 distanceAttenuation;
		IPLfloat32 airAbsorption[3];
		IPLfloat32 directivity;
		IPLfloat32 occlusion;
		IPLfloat32 transmission[3];
	};

	struct IPLReflectionEffectParams
	{
		IPLReflectionEffectType type;
		IPLReflectionEffectIR ir;
		IPLfloat32 reverbTimes[3];
		IPLfloat32 eq[3];
		IPLint32 delay;
		IPLint32 numChannels;
		IPLint32 irSize;
		IPLTrueAudioNextDevice tanDevice;
		IPLint32 tanSlot;
	};

	struct IPLPathEffectParams
	{
		IPLfloat32 eqCoeffs[3];
		IPLfloat32* shCoeffs;
		IPLint32 order;
		IPLbool binaural;
		IPLHRTF hrtf;
		IPLCoordinateSpace3 listener;
	};

	struct IPLSimulationOutputs
	{
		IPLDirectEffectParams direct;
		IPLReflectionEffectParams reflections;
		IPLPathEffectParams pathing;
	};

	// Exact x64 ABI layout verification against Valve Steam Audio v4.6.0 phonon.h
	static_assert(sizeof(IPLVector3) == 12, "IPLVector3 ABI mismatch");
	static_assert(sizeof(IPLTriangle) == 12, "IPLTriangle ABI mismatch");
	static_assert(sizeof(IPLMaterial) == 28, "IPLMaterial ABI mismatch");
	static_assert(sizeof(IPLCoordinateSpace3) == 48, "IPLCoordinateSpace3 ABI mismatch");
	static_assert(sizeof(IPLSourceSettings) == 4, "IPLSourceSettings ABI mismatch");
	static_assert(sizeof(IPLDirectEffectParams) == 44, "IPLDirectEffectParams ABI mismatch");
	static_assert(offsetof(IPLDirectEffectParams, occlusion) == 28, "IPLDirectEffectParams::occlusion offset mismatch");
	static_assert(offsetof(IPLDirectEffectParams, transmission) == 32, "IPLDirectEffectParams::transmission offset mismatch");
#if defined(_WIN64) || defined(__x86_64__)
	static_assert(sizeof(IPLContextSettings) == 40, "IPLContextSettings x64 ABI mismatch");
	static_assert(offsetof(IPLContextSettings, logCallback) == 8, "IPLContextSettings::logCallback offset mismatch");
	static_assert(offsetof(IPLContextSettings, simdLevel) == 32, "IPLContextSettings::simdLevel offset mismatch");
	static_assert(offsetof(IPLContextSettings, flags) == 36, "IPLContextSettings::flags offset mismatch");
	static_assert(sizeof(IPLSceneSettings) == 64, "IPLSceneSettings x64 ABI mismatch");
	static_assert(sizeof(IPLStaticMeshSettings) == 48, "IPLStaticMeshSettings x64 ABI mismatch");
	static_assert(offsetof(IPLStaticMeshSettings, vertices) == 16, "IPLStaticMeshSettings::vertices offset mismatch");
	static_assert(sizeof(IPLSimulationSettings) == 80, "IPLSimulationSettings x64 ABI mismatch");
	static_assert(offsetof(IPLSimulationSettings, openCLDevice) == 56, "IPLSimulationSettings::openCLDevice offset mismatch");
	static_assert(sizeof(IPLSimulationSharedInputs) == 88, "IPLSimulationSharedInputs x64 ABI mismatch");
	static_assert(offsetof(IPLSimulationSharedInputs, pathingVisCallback) == 72, "IPLSimulationSharedInputs::pathingVisCallback offset mismatch");
	static_assert(sizeof(IPLDistanceAttenuationModel) == 32, "IPLDistanceAttenuationModel x64 ABI mismatch");
	static_assert(sizeof(IPLAirAbsorptionModel) == 40, "IPLAirAbsorptionModel x64 ABI mismatch");
	static_assert(sizeof(IPLDirectivity) == 24, "IPLDirectivity x64 ABI mismatch");
	static_assert(sizeof(IPLBakedDataIdentifier) == 24, "IPLBakedDataIdentifier x64 ABI mismatch");
	static_assert(sizeof(IPLSimulationInputs) == 256, "IPLSimulationInputs x64 ABI mismatch");
	static_assert(offsetof(IPLSimulationInputs, occlusionType) == 152, "IPLSimulationInputs::occlusionType offset mismatch");
	static_assert(offsetof(IPLSimulationInputs, pathingProbes) == 216, "IPLSimulationInputs::pathingProbes offset mismatch");
	static_assert(offsetof(IPLSimulationInputs, numTransmissionRays) == 248, "IPLSimulationInputs::numTransmissionRays offset mismatch");
	static_assert(sizeof(IPLReflectionEffectParams) == 72, "IPLReflectionEffectParams x64 ABI mismatch");
	static_assert(offsetof(IPLReflectionEffectParams, reverbTimes) == 16, "IPLReflectionEffectParams::reverbTimes offset mismatch");
	static_assert(offsetof(IPLReflectionEffectParams, eq) == 28, "IPLReflectionEffectParams::eq offset mismatch");
	static_assert(offsetof(IPLReflectionEffectParams, delay) == 40, "IPLReflectionEffectParams::delay offset mismatch");
	static_assert(sizeof(IPLPathEffectParams) == 88, "IPLPathEffectParams x64 ABI mismatch");
	static_assert(sizeof(IPLSimulationOutputs) == 208, "IPLSimulationOutputs x64 ABI mismatch");
	static_assert(offsetof(IPLSimulationOutputs, reflections) == 48, "IPLSimulationOutputs::reflections offset mismatch");
	static_assert(offsetof(IPLSimulationOutputs, pathing) == 120, "IPLSimulationOutputs::pathing offset mismatch");
#endif

	// Function pointer signatures matching phonon.h v4.6.0
	using PFN_iplContextCreate = IPLerror(SA_IPLCALL*)(IPLContextSettings*, IPLContext*);
	using PFN_iplContextRelease = void(SA_IPLCALL*)(IPLContext*);

	using PFN_iplSceneCreate = IPLerror(SA_IPLCALL*)(IPLContext, IPLSceneSettings*, IPLScene*);
	using PFN_iplSceneRelease = void(SA_IPLCALL*)(IPLScene*);
	using PFN_iplSceneCommit = void(SA_IPLCALL*)(IPLScene);

	using PFN_iplStaticMeshCreate = IPLerror(SA_IPLCALL*)(IPLScene, IPLStaticMeshSettings*, IPLStaticMesh*);
	using PFN_iplStaticMeshAdd = void(SA_IPLCALL*)(IPLStaticMesh, IPLScene);
	using PFN_iplStaticMeshRemove = void(SA_IPLCALL*)(IPLStaticMesh, IPLScene);
	using PFN_iplStaticMeshRelease = void(SA_IPLCALL*)(IPLStaticMesh*);

	using PFN_iplSimulatorCreate = IPLerror(SA_IPLCALL*)(IPLContext, IPLSimulationSettings*, IPLSimulator*);
	using PFN_iplSimulatorRelease = void(SA_IPLCALL*)(IPLSimulator*);
	using PFN_iplSimulatorSetScene = void(SA_IPLCALL*)(IPLSimulator, IPLScene);
	using PFN_iplSimulatorCommit = void(SA_IPLCALL*)(IPLSimulator);
	using PFN_iplSimulatorSetSharedInputs = void(SA_IPLCALL*)(IPLSimulator, IPLSimulationFlags, IPLSimulationSharedInputs*);
	using PFN_iplSimulatorRunDirect = void(SA_IPLCALL*)(IPLSimulator);
	using PFN_iplSimulatorRunReflections = void(SA_IPLCALL*)(IPLSimulator);

	using PFN_iplSourceCreate = IPLerror(SA_IPLCALL*)(IPLSimulator, IPLSourceSettings*, IPLSource*);
	using PFN_iplSourceAdd = void(SA_IPLCALL*)(IPLSource, IPLSimulator);
	using PFN_iplSourceRemove = void(SA_IPLCALL*)(IPLSource, IPLSimulator);
	using PFN_iplSourceRelease = void(SA_IPLCALL*)(IPLSource*);
	using PFN_iplSourceSetInputs = void(SA_IPLCALL*)(IPLSource, IPLSimulationFlags, IPLSimulationInputs*);
	using PFN_iplSourceGetOutputs = void(SA_IPLCALL*)(IPLSource, IPLSimulationFlags, IPLSimulationOutputs*);

	struct SApiTable
	{
		PFN_iplContextCreate iplContextCreate = nullptr;
		PFN_iplContextRelease iplContextRelease = nullptr;

		PFN_iplSceneCreate iplSceneCreate = nullptr;
		PFN_iplSceneRelease iplSceneRelease = nullptr;
		PFN_iplSceneCommit iplSceneCommit = nullptr;

		PFN_iplStaticMeshCreate iplStaticMeshCreate = nullptr;
		PFN_iplStaticMeshAdd iplStaticMeshAdd = nullptr;
		PFN_iplStaticMeshRemove iplStaticMeshRemove = nullptr;
		PFN_iplStaticMeshRelease iplStaticMeshRelease = nullptr;

		PFN_iplSimulatorCreate iplSimulatorCreate = nullptr;
		PFN_iplSimulatorRelease iplSimulatorRelease = nullptr;
		PFN_iplSimulatorSetScene iplSimulatorSetScene = nullptr;
		PFN_iplSimulatorCommit iplSimulatorCommit = nullptr;
		PFN_iplSimulatorSetSharedInputs iplSimulatorSetSharedInputs = nullptr;
		PFN_iplSimulatorRunDirect iplSimulatorRunDirect = nullptr;
		PFN_iplSimulatorRunReflections iplSimulatorRunReflections = nullptr;

		PFN_iplSourceCreate iplSourceCreate = nullptr;
		PFN_iplSourceAdd iplSourceAdd = nullptr;
		PFN_iplSourceRemove iplSourceRemove = nullptr;
		PFN_iplSourceRelease iplSourceRelease = nullptr;
		PFN_iplSourceSetInputs iplSourceSetInputs = nullptr;
		PFN_iplSourceGetOutputs iplSourceGetOutputs = nullptr;
	};

	static void* win32_proc_resolver(const char* name, void* ctx)
	{
		HMODULE mod = static_cast<HMODULE>(ctx);
		return mod ? reinterpret_cast<void*>(GetProcAddress(mod, name)) : nullptr;
	}

	static bool resolve_api_table(SApiTable& api, CSteamAudioSim::ProcResolverFn resolver, void* ctx)
	{
		api = SApiTable{};
		if (!resolver)
			return false;

#define RESOLVE_SYM(fn)                                                    \
	api.fn = reinterpret_cast<PFN_##fn>(resolver(#fn, ctx));               \
	if (!api.fn)                                                           \
		return false

		RESOLVE_SYM(iplContextCreate);
		RESOLVE_SYM(iplContextRelease);
		RESOLVE_SYM(iplSceneCreate);
		RESOLVE_SYM(iplSceneRelease);
		RESOLVE_SYM(iplSceneCommit);
		RESOLVE_SYM(iplStaticMeshCreate);
		RESOLVE_SYM(iplStaticMeshAdd);
		RESOLVE_SYM(iplStaticMeshRemove);
		RESOLVE_SYM(iplStaticMeshRelease);
		RESOLVE_SYM(iplSimulatorCreate);
		RESOLVE_SYM(iplSimulatorRelease);
		RESOLVE_SYM(iplSimulatorSetScene);
		RESOLVE_SYM(iplSimulatorCommit);
		RESOLVE_SYM(iplSimulatorSetSharedInputs);
		RESOLVE_SYM(iplSimulatorRunDirect);
		RESOLVE_SYM(iplSimulatorRunReflections);
		RESOLVE_SYM(iplSourceCreate);
		RESOLVE_SYM(iplSourceAdd);
		RESOLVE_SYM(iplSourceRemove);
		RESOLVE_SYM(iplSourceRelease);
		RESOLVE_SYM(iplSourceSetInputs);
		RESOLVE_SYM(iplSourceGetOutputs);
#undef RESOLVE_SYM
		return true;
	}

	static inline bool is_finite_f32(float v)
	{
		return std::isfinite(v);
	}

	static inline void vec3_cross(const float a[3], const float b[3], float out[3])
	{
		out[0] = a[1] * b[2] - a[2] * b[1];
		out[1] = a[2] * b[0] - a[0] * b[2];
		out[2] = a[0] * b[1] - a[1] * b[0];
	}

	static inline bool vec3_normalize(float v[3])
	{
		const float len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
		if (!is_finite_f32(len_sq) || len_sq <= 1e-10f)
			return false;
		const float inv = 1.0f / std::sqrt(len_sq);
		v[0] *= inv;
		v[1] *= inv;
		v[2] *= inv;
		return true;
	}

	static IPLCoordinateSpace3 make_identity_space_at(const float origin_rh[3])
	{
		IPLCoordinateSpace3 space{};
		space.right = { 1.0f, 0.0f, 0.0f };
		space.up = { 0.0f, 1.0f, 0.0f };
		space.ahead = { 0.0f, 0.0f, -1.0f };
		space.origin = { origin_rh[0], origin_rh[1], origin_rh[2] };
		return space;
	}

	static constexpr IPLint32 kMaxOcclusionSamples = 8;
	static constexpr IPLint32 kNumTransmissionRays = 2;
	static constexpr float kDefaultOcclusionRadius = 0.35f;
	static constexpr IPLint32 kMaxSimRays = 2048;
	static constexpr IPLint32 kReflectionBounces = 4;
	static constexpr float kReflectionMaxDuration = 2.0f;
	static constexpr IPLint32 kSimSamplingRate = 48000;
	static constexpr IPLint32 kSimFrameSize = 1024;
}

struct CSteamAudioSim::SImpl
{
	HMODULE dll = nullptr;
	steamaudio_abi::SApiTable api{};
	steamaudio_abi::IPLContext context = nullptr;
	steamaudio_abi::IPLScene scene = nullptr;
	steamaudio_abi::IPLStaticMesh static_mesh = nullptr;
	steamaudio_abi::IPLSimulator simulator = nullptr;
	steamaudio_abi::IPLSource reverb_source = nullptr;
	steamaudio_abi::IPLSource direct_sources[CSteamAudioSim::kMaxSteamSources]{};
	steamaudio_abi::IPLCoordinateSpace3 listener_space = {
		{ 1.0f, 0.0f, 0.0f },
		{ 0.0f, 1.0f, 0.0f },
		{ 0.0f, 0.0f, -1.0f },
		{ 0.0f, 0.0f, 0.0f }
	};
};

CSteamAudioSim::CSteamAudioSim()
	: m_impl(nullptr)
	, m_ready(false)
	, m_has_geometry(false)
	, m_logged_missing(false)
	, m_direct_source_count(0)
	, m_last_active_direct_count(0)
	, m_simd_level(steamaudio_abi::IPL_SIMDLEVEL_SSE2)
{
}

int32_t CSteamAudioSim::select_simd_level(u32 cpu_features)
{
	using namespace steamaudio_abi;
	// Cap at AVX2 for maximum Steam Audio v4.6.0 stability across CPUs.
	if ((cpu_features & (_CPU_FEATURE_AVX2 | _CPU_FEATURE_FMA)) == (_CPU_FEATURE_AVX2 | _CPU_FEATURE_FMA))
		return static_cast<int32_t>(IPL_SIMDLEVEL_AVX2);
	if (cpu_features & _CPU_FEATURE_AVX)
		return static_cast<int32_t>(IPL_SIMDLEVEL_AVX);
	if (cpu_features & _CPU_FEATURE_SSE4_2)
		return static_cast<int32_t>(IPL_SIMDLEVEL_SSE4);
	return static_cast<int32_t>(IPL_SIMDLEVEL_SSE2);
}

const char* CSteamAudioSim::simd_level_name(int32_t simd_level)
{
	using namespace steamaudio_abi;
	switch (static_cast<IPLSIMDLevel>(simd_level))
	{
	case IPL_SIMDLEVEL_AVX2: return "AVX2";
	case IPL_SIMDLEVEL_AVX:  return "AVX";
	case IPL_SIMDLEVEL_SSE4: return "SSE4";
	case IPL_SIMDLEVEL_SSE2: return "SSE2";
	default:                 return "SSE2";
	}
}

CSteamAudioSim::~CSteamAudioSim()
{
	shutdown();
}

void CSteamAudioSim::convert_point(const Fvector& xray_pt, float out_rh[3])
{
	// X-Ray left-handed Y-up (x, y, z) -> Steam Audio / OpenAL right-handed Y-up (x, y, -z)
	out_rh[0] = steamaudio_abi::is_finite_f32(xray_pt.x) ? xray_pt.x : 0.0f;
	out_rh[1] = steamaudio_abi::is_finite_f32(xray_pt.y) ? xray_pt.y : 0.0f;
	out_rh[2] = steamaudio_abi::is_finite_f32(xray_pt.z) ? -xray_pt.z : 0.0f;
}

void CSteamAudioSim::convert_triangle_winding(u32 v0, u32 v1, u32 v2, int32_t out_indices[3])
{
	// Flip winding (0, 2, 1) after Z-negation to preserve outward counter-clockwise normals.
	out_indices[0] = static_cast<int32_t>(v0);
	out_indices[1] = static_cast<int32_t>(v2);
	out_indices[2] = static_cast<int32_t>(v1);
}

void CSteamAudioSim::build_listener_basis(
	const Fvector& P,
	const Fvector& D,
	const Fvector& N,
	float out_right[3],
	float out_up[3],
	float out_ahead[3],
	float out_origin[3])
{
	convert_point(P, out_origin);

	out_ahead[0] = steamaudio_abi::is_finite_f32(D.x) ? D.x : 0.0f;
	out_ahead[1] = steamaudio_abi::is_finite_f32(D.y) ? D.y : 0.0f;
	out_ahead[2] = steamaudio_abi::is_finite_f32(D.z) ? -D.z : -1.0f;
	if (!steamaudio_abi::vec3_normalize(out_ahead))
	{
		out_ahead[0] = 0.0f;
		out_ahead[1] = 0.0f;
		out_ahead[2] = -1.0f;
	}

	float up_candidate[3] = {
		steamaudio_abi::is_finite_f32(N.x) ? N.x : 0.0f,
		steamaudio_abi::is_finite_f32(N.y) ? N.y : 1.0f,
		steamaudio_abi::is_finite_f32(N.z) ? -N.z : 0.0f
	};
	if (!steamaudio_abi::vec3_normalize(up_candidate))
	{
		up_candidate[0] = 0.0f;
		up_candidate[1] = 1.0f;
		up_candidate[2] = 0.0f;
	}

	// Steam Audio right-handed basis: ahead = -Z_local, up = +Y_local, right = +X_local = cross(ahead, up)
	steamaudio_abi::vec3_cross(out_ahead, up_candidate, out_right);
	if (!steamaudio_abi::vec3_normalize(out_right))
	{
		// Fallback when ahead is nearly collinear with up (e.g. looking straight up/down)
		float fallback_up[3] = { 0.0f, 0.0f, 1.0f };
		if (std::fabs(out_ahead[2]) > 0.9f)
		{
			fallback_up[0] = 1.0f;
			fallback_up[1] = 0.0f;
			fallback_up[2] = 0.0f;
		}
		steamaudio_abi::vec3_cross(out_ahead, fallback_up, out_right);
		steamaudio_abi::vec3_normalize(out_right);
	}

	// Re-orthogonalize up = cross(right, ahead) so [right, up, -ahead] is strictly right-handed orthonormal.
	steamaudio_abi::vec3_cross(out_right, out_ahead, out_up);
	steamaudio_abi::vec3_normalize(out_up);
}

bool CSteamAudioSim::map_parametric_reverb(
	const float reverb_times[3],
	const float eq[3],
	int32_t delay_samples,
	CSoundRender_Environment& out_env)
{
	const float rt_lf = (reverb_times && steamaudio_abi::is_finite_f32(reverb_times[0]))
		? clampr(reverb_times[0], 0.0f, 10.0f)
		: 0.0f;
	const float rt_mid = (reverb_times && steamaudio_abi::is_finite_f32(reverb_times[1]))
		? clampr(reverb_times[1], 0.0f, 10.0f)
		: 0.0f;
	const float rt_hf = (reverb_times && steamaudio_abi::is_finite_f32(reverb_times[2]))
		? clampr(reverb_times[2], 0.0f, 10.0f)
		: 0.0f;

	const float rt_avg = (rt_lf + rt_mid + rt_hf) / 3.0f;
	// Official Steam Audio v4.6.0 ReverbEstimator::estimate() clamps reverbTimes[i] >= 0.1f
	// even in an empty outdoor void; treat <= 0.11s as genuinely dry outdoor space.
	if (rt_mid <= 0.11f && rt_avg <= 0.11f)
	{
		out_env.set_identity();
		return false;
	}

	const float base_rt = _max(rt_mid, rt_avg);
	const float decay_time = clampr(base_rt, 0.35f, 4.5f);
	const float decay_hf_ratio = (base_rt > EPS_S) ? clampr(rt_hf / base_rt, 0.1f, 2.0f) : 0.70f;
	const float decay_lf_ratio = (base_rt > EPS_S) ? clampr(rt_lf / base_rt, 0.1f, 2.0f) : 0.90f;

	float eq_mid = 1.0f;
	float eq_hf_ratio = 1.0f;
	float eq_lf_ratio = 1.0f;
	if (eq)
	{
		const float e0 = steamaudio_abi::is_finite_f32(eq[0]) ? clampr(eq[0], 0.0f, 2.0f) : 0.0f;
		const float e1 = steamaudio_abi::is_finite_f32(eq[1]) ? clampr(eq[1], 0.0f, 2.0f) : 0.0f;
		const float e2 = steamaudio_abi::is_finite_f32(eq[2]) ? clampr(eq[2], 0.0f, 2.0f) : 0.0f;
		const float e_ref = _max(e1, (e0 + e1 + e2) / 3.0f);
		if (e_ref > EPS_S)
		{
			eq_mid = clampr(e_ref, 0.25f, 1.0f);
			eq_hf_ratio = clampr(e2 / e_ref, 0.40f, 1.25f);
			eq_lf_ratio = clampr(e0 / e_ref, 0.40f, 1.25f);
		}
	}

	const float wetness = clampr((base_rt - 0.11f) / 2.2f, 0.0f, 1.0f) * eq_mid;
	if (wetness <= 0.01f)
	{
		out_env.set_identity();
		return false;
	}
	const float size_t = clampr((decay_time - 0.35f) / 3.0f, 0.0f, 1.0f);

	out_env.set_identity();
	out_env.version = sndenv_ver_extended;
	out_env.Room = clampr(wetness * (0.28f + 0.27f * size_t), 0.0f, 0.55f);
	out_env.RoomHF = clampr((0.80f - 0.28f * size_t) * eq_hf_ratio, 0.30f, 0.90f);
	out_env.RoomLF = clampr(0.88f * eq_lf_ratio, 0.40f, 1.0f);
	out_env.Density = clampr(0.65f + 0.35f * size_t, 0.50f, 1.0f);
	out_env.EnvironmentDiffusion = clampr(0.70f + 0.25f * wetness, 0.50f, 1.0f);
	out_env.DecayTime = decay_time;
	out_env.DecayHFRatio = decay_hf_ratio;
	out_env.DecayLFRatio = decay_lf_ratio;
	out_env.Reflections = clampr(wetness * (0.45f + 0.35f * (1.0f - size_t)), 0.0f, 0.90f);
	const float delay_sec = (delay_samples > 0)
		? (static_cast<float>(delay_samples) / static_cast<float>(steamaudio_abi::kSimSamplingRate))
		: (0.008f + 0.032f * size_t);
	out_env.ReflectionsDelay = clampr(delay_sec, 0.005f, 0.06f);
	out_env.Reverb = clampr(wetness * (0.45f + 0.70f * size_t), 0.0f, 1.15f);
	out_env.ReverbDelay = clampr(0.012f + 0.048f * size_t, 0.01f, 0.08f);
	out_env.AirAbsorptionHF = 0.994f;
	out_env.RoomRolloffFactor = 0.0f;
	out_env.clamp();
	return true;
}

bool CSteamAudioSim::initialize()
{
	if (m_ready)
		return true;

	HMODULE dll = nullptr;

	// Search <exe_dir>\phonon.dll first so players can drop phonon.dll right next to AnomalyDX11.exe
	char exe_path[MAX_PATH]{};
	const DWORD exe_len = GetModuleFileNameA(nullptr, exe_path, MAX_PATH);
	if (exe_len > 0 && exe_len < MAX_PATH)
	{
		char* slash = strrchr(exe_path, '\\');
		if (!slash)
			slash = strrchr(exe_path, '/');
		if (slash)
		{
			const size_t dir_len = static_cast<size_t>((slash - exe_path) + 1);
			constexpr const char kDllName[] = "phonon.dll";
			if (dir_len + sizeof(kDllName) <= MAX_PATH)
			{
				memcpy(slash + 1, kDllName, sizeof(kDllName));
				dll = LoadLibraryA(exe_path);
			}
		}
	}

	if (!dll)
		dll = LoadLibraryA("phonon.dll");

	if (!dll)
	{
		if (!m_logged_missing)
		{
			Msg("SOUND: SteamAudio: phonon.dll not found, using xrCDB acoustics");
			m_logged_missing = true;
		}
		return false;
	}

	if (!initialize_with_resolver(&steamaudio_abi::win32_proc_resolver, dll))
	{
		FreeLibrary(dll);
		if (!m_logged_missing)
		{
			Msg("! SOUND: SteamAudio: phonon.dll incompatible or missing Steam Audio 4.6 symbols, using xrCDB acoustics");
			m_logged_missing = true;
		}
		return false;
	}

	m_impl->dll = dll;
	Msg("SOUND: SteamAudio: phonon.dll loaded (SIMD=%s, simulation-only: direct occlusion + parametric EFX reverb)",
		simd_level_name(m_simd_level));
	return true;
}

bool CSteamAudioSim::initialize_with_resolver(ProcResolverFn resolver, void* user_ctx)
{
	if (m_ready)
		return true;

	if (!resolver)
		return false;

	SImpl* impl = xr_new<SImpl>();
	if (!impl)
		return false;

	if (!steamaudio_abi::resolve_api_table(impl->api, resolver, user_ctx))
	{
		xr_delete(impl);
		return false;
	}

	using namespace steamaudio_abi;

	const int32_t selected_simd = select_simd_level(CPU::ID.feature);

	IPLContextSettings ctx_settings{};
	ctx_settings.version = IPL_VERSION;
	ctx_settings.logCallback = nullptr;
	ctx_settings.allocateCallback = nullptr;
	ctx_settings.freeCallback = nullptr;
	ctx_settings.simdLevel = static_cast<IPLSIMDLevel>(selected_simd);
	ctx_settings.flags = IPL_CONTEXTFLAGS_NONE;

	if (impl->api.iplContextCreate(&ctx_settings, &impl->context) != IPL_STATUS_SUCCESS || !impl->context)
	{
		xr_delete(impl);
		return false;
	}

	IPLSceneSettings scene_settings{};
	scene_settings.type = IPL_SCENETYPE_DEFAULT;
	if (impl->api.iplSceneCreate(impl->context, &scene_settings, &impl->scene) != IPL_STATUS_SUCCESS || !impl->scene)
	{
		impl->api.iplContextRelease(&impl->context);
		xr_delete(impl);
		return false;
	}

	IPLSimulationSettings sim_settings{};
	sim_settings.flags = static_cast<IPLSimulationFlags>(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS);
	sim_settings.sceneType = IPL_SCENETYPE_DEFAULT;
	sim_settings.reflectionType = IPL_REFLECTIONEFFECTTYPE_PARAMETRIC;
	sim_settings.maxNumOcclusionSamples = kMaxOcclusionSamples;
	sim_settings.maxNumRays = kMaxSimRays;
	sim_settings.numDiffuseSamples = 32;
	sim_settings.maxDuration = kReflectionMaxDuration;
	sim_settings.maxOrder = 0;
	sim_settings.maxNumSources = 4;
	sim_settings.numThreads = 2;
	sim_settings.rayBatchSize = 1;
	sim_settings.numVisSamples = 0;
	sim_settings.samplingRate = kSimSamplingRate;
	sim_settings.frameSize = kSimFrameSize;

	if (impl->api.iplSimulatorCreate(impl->context, &sim_settings, &impl->simulator) != IPL_STATUS_SUCCESS || !impl->simulator)
	{
		impl->api.iplSceneRelease(&impl->scene);
		impl->api.iplContextRelease(&impl->context);
		xr_delete(impl);
		return false;
	}

	IPLSourceSettings reverb_src_settings{};
	reverb_src_settings.flags = IPL_SIMULATIONFLAGS_REFLECTIONS;
	if (impl->api.iplSourceCreate(impl->simulator, &reverb_src_settings, &impl->reverb_source) != IPL_STATUS_SUCCESS || !impl->reverb_source)
	{
		impl->api.iplSimulatorRelease(&impl->simulator);
		impl->api.iplSceneRelease(&impl->scene);
		impl->api.iplContextRelease(&impl->context);
		xr_delete(impl);
		return false;
	}

	impl->api.iplSourceAdd(impl->reverb_source, impl->simulator);
	impl->api.iplSimulatorSetScene(impl->simulator, impl->scene);
	impl->api.iplSimulatorCommit(impl->simulator);

	m_impl = impl;
	m_ready = true;
	m_has_geometry = false;
	m_direct_source_count = 0;
	m_last_active_direct_count = 0;
	m_simd_level = selected_simd;
	return true;
}

void CSteamAudioSim::release_direct_sources(bool commit_simulator)
{
	if (!m_impl)
		return;

	bool removed_any = false;
	for (u32 i = 0; i < kMaxSteamSources; ++i)
	{
		if (m_impl->direct_sources[i])
		{
			if (m_impl->simulator && m_impl->api.iplSourceRemove)
				m_impl->api.iplSourceRemove(m_impl->direct_sources[i], m_impl->simulator);
			if (m_impl->api.iplSourceRelease)
				m_impl->api.iplSourceRelease(&m_impl->direct_sources[i]);
			m_impl->direct_sources[i] = nullptr;
			removed_any = true;
		}
	}

	m_direct_source_count = 0;
	m_last_active_direct_count = 0;

	if (commit_simulator && removed_any && m_impl->simulator && m_impl->api.iplSimulatorCommit)
		m_impl->api.iplSimulatorCommit(m_impl->simulator);
}

void CSteamAudioSim::release_static_mesh(bool commit_scene)
{
	if (!m_impl)
		return;

	if (m_impl->static_mesh)
	{
		if (m_impl->scene && m_impl->api.iplStaticMeshRemove)
			m_impl->api.iplStaticMeshRemove(m_impl->static_mesh, m_impl->scene);
		if (m_impl->api.iplStaticMeshRelease)
			m_impl->api.iplStaticMeshRelease(&m_impl->static_mesh);
		m_impl->static_mesh = nullptr;
	}

	m_has_geometry = false;

	if (commit_scene && m_impl->scene && m_impl->api.iplSceneCommit)
	{
		m_impl->api.iplSceneCommit(m_impl->scene);
		if (m_impl->simulator && m_impl->api.iplSimulatorSetScene && m_impl->api.iplSimulatorCommit)
		{
			m_impl->api.iplSimulatorSetScene(m_impl->simulator, m_impl->scene);
			m_impl->api.iplSimulatorCommit(m_impl->simulator);
		}
	}
}

void CSteamAudioSim::destroy_runtime_objects()
{
	if (!m_impl)
		return;

	release_direct_sources(false);

	if (m_impl->reverb_source)
	{
		if (m_impl->simulator && m_impl->api.iplSourceRemove)
			m_impl->api.iplSourceRemove(m_impl->reverb_source, m_impl->simulator);
		if (m_impl->api.iplSourceRelease)
			m_impl->api.iplSourceRelease(&m_impl->reverb_source);
		m_impl->reverb_source = nullptr;
	}

	release_static_mesh(false);

	if (m_impl->simulator && m_impl->api.iplSimulatorRelease)
		m_impl->api.iplSimulatorRelease(&m_impl->simulator);
	if (m_impl->scene && m_impl->api.iplSceneRelease)
		m_impl->api.iplSceneRelease(&m_impl->scene);
	if (m_impl->context && m_impl->api.iplContextRelease)
		m_impl->api.iplContextRelease(&m_impl->context);

	if (m_impl->dll)
	{
		FreeLibrary(m_impl->dll);
		m_impl->dll = nullptr;
	}

	xr_delete(m_impl);
	m_impl = nullptr;
}

void CSteamAudioSim::shutdown()
{
	m_ready = false;
	m_has_geometry = false;
	destroy_runtime_objects();
}

bool CSteamAudioSim::set_geometry(CDB::MODEL* M)
{
	if (!m_ready || !m_impl)
		return false;

	if (!M)
	{
		release_direct_sources(false);
		release_static_mesh(true);
		return true;
	}

	// Ensure async CFORM build has finished publishing vertices and triangles before reading.
	M->syncronize();

	const int vert_count = M->get_verts_count();
	const int tri_count = M->get_tris_count();
	const Fvector* verts = M->get_verts();
	const CDB::TRI* tris = M->get_tris();

	if (!verts || !tris || vert_count <= 0 || tri_count <= 0)
	{
		release_direct_sources(false);
		release_static_mesh(true);
		return false;
	}

	u32* packed_indices = static_cast<u32*>(xr_malloc(static_cast<size_t>(tri_count) * 3u * sizeof(u32)));
	if (!packed_indices)
		return false;

	for (int i = 0; i < tri_count; ++i)
	{
		packed_indices[i * 3 + 0] = tris[i].verts[0];
		packed_indices[i * 3 + 1] = tris[i].verts[1];
		packed_indices[i * 3 + 2] = tris[i].verts[2];
	}

	const bool ok = set_geometry_raw(verts, vert_count, packed_indices, tri_count);
	xr_free(packed_indices);
	return ok;
}

bool CSteamAudioSim::set_geometry_raw(const Fvector* verts, int vert_count, const u32* tri_indices, int tri_count)
{
	if (!m_ready || !m_impl)
		return false;

	// Always tear down previous static mesh & direct source handles cleanly on level transition.
	release_direct_sources(false);
	release_static_mesh(false);

	if (!verts || !tri_indices || vert_count <= 0 || tri_count <= 0)
	{
		m_impl->api.iplSceneCommit(m_impl->scene);
		m_impl->api.iplSimulatorSetScene(m_impl->simulator, m_impl->scene);
		m_impl->api.iplSimulatorCommit(m_impl->simulator);
		return (verts == nullptr && tri_indices == nullptr);
	}

	using namespace steamaudio_abi;

	IPLVector3* ipl_verts = static_cast<IPLVector3*>(xr_malloc(static_cast<size_t>(vert_count) * sizeof(IPLVector3)));
	IPLTriangle* ipl_tris = static_cast<IPLTriangle*>(xr_malloc(static_cast<size_t>(tri_count) * sizeof(IPLTriangle)));
	IPLint32* mat_indices = static_cast<IPLint32*>(xr_malloc(static_cast<size_t>(tri_count) * sizeof(IPLint32)));

	if (!ipl_verts || !ipl_tris || !mat_indices)
	{
		xr_free(ipl_verts);
		xr_free(ipl_tris);
		xr_free(mat_indices);
		m_impl->api.iplSceneCommit(m_impl->scene);
		m_impl->api.iplSimulatorSetScene(m_impl->simulator, m_impl->scene);
		m_impl->api.iplSimulatorCommit(m_impl->simulator);
		return false;
	}

	for (int i = 0; i < vert_count; ++i)
	{
		float rh[3];
		convert_point(verts[i], rh);
		ipl_verts[i].x = rh[0];
		ipl_verts[i].y = rh[1];
		ipl_verts[i].z = rh[2];
	}

	int valid_tris = 0;
	const u32 u_vert_count = static_cast<u32>(vert_count);
	for (int i = 0; i < tri_count; ++i)
	{
		const u32 v0 = tri_indices[i * 3 + 0];
		const u32 v1 = tri_indices[i * 3 + 1];
		const u32 v2 = tri_indices[i * 3 + 2];
		if (v0 >= u_vert_count || v1 >= u_vert_count || v2 >= u_vert_count)
			continue;
		if (v0 == v1 || v1 == v2 || v2 == v0)
			continue;

		convert_triangle_winding(v0, v1, v2, ipl_tris[valid_tris].indices);
		mat_indices[valid_tris] = 0;
		++valid_tris;
	}

	if (valid_tris <= 0)
	{
		xr_free(ipl_verts);
		xr_free(ipl_tris);
		xr_free(mat_indices);
		m_impl->api.iplSceneCommit(m_impl->scene);
		m_impl->api.iplSimulatorSetScene(m_impl->simulator, m_impl->scene);
		m_impl->api.iplSimulatorCommit(m_impl->simulator);
		return false;
	}

	// Default acoustic material table (concrete/masonry baseline; zero GMLib/xrGame coupling)
	IPLMaterial default_materials[1] = {
		{ { 0.10f, 0.20f, 0.30f }, 0.50f, { 0.15f, 0.08f, 0.04f } }
	};

	IPLStaticMeshSettings mesh_settings{};
	mesh_settings.numVertices = vert_count;
	mesh_settings.numTriangles = valid_tris;
	mesh_settings.numMaterials = 1;
	mesh_settings.vertices = ipl_verts;
	mesh_settings.triangles = ipl_tris;
	mesh_settings.materialIndices = mat_indices;
	mesh_settings.materials = default_materials;

	const IPLerror err = m_impl->api.iplStaticMeshCreate(m_impl->scene, &mesh_settings, &m_impl->static_mesh);

	xr_free(ipl_verts);
	xr_free(ipl_tris);
	xr_free(mat_indices);

	if (err != IPL_STATUS_SUCCESS || !m_impl->static_mesh)
	{
		m_impl->static_mesh = nullptr;
		m_impl->api.iplSceneCommit(m_impl->scene);
		m_impl->api.iplSimulatorSetScene(m_impl->simulator, m_impl->scene);
		m_impl->api.iplSimulatorCommit(m_impl->simulator);
		return false;
	}

	m_impl->api.iplStaticMeshAdd(m_impl->static_mesh, m_impl->scene);
	m_impl->api.iplSceneCommit(m_impl->scene);
	m_impl->api.iplSimulatorSetScene(m_impl->simulator, m_impl->scene);
	m_impl->api.iplSimulatorCommit(m_impl->simulator);

	m_has_geometry = true;
	Msg("SOUND: SteamAudio: uploaded level geometry (%d verts, %d tris)", vert_count, valid_tris);
	return true;
}

void CSteamAudioSim::set_listener(const Fvector& P, const Fvector& D, const Fvector& N)
{
	if (!m_ready || !m_impl)
		return;

	float right[3], up[3], ahead[3], origin[3];
	build_listener_basis(P, D, N, right, up, ahead, origin);

	m_impl->listener_space.right = { right[0], right[1], right[2] };
	m_impl->listener_space.up = { up[0], up[1], up[2] };
	m_impl->listener_space.ahead = { ahead[0], ahead[1], ahead[2] };
	m_impl->listener_space.origin = { origin[0], origin[1], origin[2] };
}

bool CSteamAudioSim::ensure_direct_source_pool(u32 needed_count)
{
	if (!m_ready || !m_impl || !m_impl->simulator)
		return false;

	const u32 target = _min(needed_count, kMaxSteamSources);
	if (m_direct_source_count >= target)
		return true;

	using namespace steamaudio_abi;
	IPLSourceSettings src_settings{};
	src_settings.flags = IPL_SIMULATIONFLAGS_DIRECT;

	bool added_any = false;
	while (m_direct_source_count < target)
	{
		IPLSource src = nullptr;
		if (m_impl->api.iplSourceCreate(m_impl->simulator, &src_settings, &src) != IPL_STATUS_SUCCESS || !src)
			break;

		m_impl->api.iplSourceAdd(src, m_impl->simulator);
		m_impl->direct_sources[m_direct_source_count] = src;
		++m_direct_source_count;
		added_any = true;
	}

	if (added_any)
		m_impl->api.iplSimulatorCommit(m_impl->simulator);

	return m_direct_source_count > 0;
}

bool CSteamAudioSim::update_direct(const SDirectQuery* queries, u32 count, SDirectResult* out_results)
{
	if (!m_ready || !m_has_geometry || !m_impl || !queries || !out_results || count == 0)
		return false;

	const u32 batch_count = _min(count, kMaxSteamSources);
	if (!ensure_direct_source_pool(batch_count))
		return false;

	const u32 active_count = _min(batch_count, m_direct_source_count);
	if (active_count == 0)
		return false;
	for (u32 i = active_count; i < count; ++i)
	{
		out_results[i].occlusion = 1.f;
		out_results[i].hf_factor = 1.f;
	}

	using namespace steamaudio_abi;

	IPLSimulationInputs inputs{};
	inputs.flags = IPL_SIMULATIONFLAGS_DIRECT;
	inputs.distanceAttenuationModel.type = IPL_DISTANCEATTENUATIONTYPE_DEFAULT;
	inputs.airAbsorptionModel.type = IPL_AIRABSORPTIONTYPE_DEFAULT;

	bool has_transmission[kMaxSteamSources]{};

	for (u32 i = 0; i < active_count; ++i)
	{
		float origin_rh[3];
		convert_point(queries[i].position, origin_rh);
		inputs.source = make_identity_space_at(origin_rh);

		const bool use_volumetric = (queries[i].occlusion_type == kOccVolumetric);
		const IPLint32 occ_samples = use_volumetric
			? clampr<IPLint32>(static_cast<IPLint32>(queries[i].num_samples), 1, kMaxOcclusionSamples)
			: 1;
		const IPLint32 trans_rays = clampr<IPLint32>(
			static_cast<IPLint32>(queries[i].transmission_rays), 0, kNumTransmissionRays);
		has_transmission[i] = (trans_rays > 0);

		inputs.directFlags = has_transmission[i]
			? static_cast<IPLDirectSimulationFlags>(IPL_DIRECTSIMULATIONFLAGS_OCCLUSION | IPL_DIRECTSIMULATIONFLAGS_TRANSMISSION)
			: IPL_DIRECTSIMULATIONFLAGS_OCCLUSION;
		inputs.occlusionType = use_volumetric ? IPL_OCCLUSIONTYPE_VOLUMETRIC : IPL_OCCLUSIONTYPE_RAYCAST;
		inputs.occlusionRadius = (queries[i].radius > 0.01f) ? queries[i].radius : kDefaultOcclusionRadius;
		inputs.numOcclusionSamples = occ_samples;
		inputs.numTransmissionRays = trans_rays;
		m_impl->api.iplSourceSetInputs(m_impl->direct_sources[i], IPL_SIMULATIONFLAGS_DIRECT, &inputs);
	}

	// Disable previously active trailing slots so idle pooled sources do zero ray tracing.
	if (m_last_active_direct_count > active_count)
	{
		IPLSimulationInputs idle_inputs{};
		idle_inputs.flags = IPL_SIMULATIONFLAGS_NONE;
		idle_inputs.directFlags = IPL_DIRECTSIMULATIONFLAGS_NONE;
		const u32 clear_end = _min(m_last_active_direct_count, m_direct_source_count);
		for (u32 i = active_count; i < clear_end; ++i)
			m_impl->api.iplSourceSetInputs(m_impl->direct_sources[i], IPL_SIMULATIONFLAGS_DIRECT, &idle_inputs);
	}
	m_last_active_direct_count = active_count;

	IPLSimulationSharedInputs shared{};
	shared.listener = m_impl->listener_space;
	m_impl->api.iplSimulatorSetSharedInputs(m_impl->simulator, IPL_SIMULATIONFLAGS_DIRECT, &shared);
	m_impl->api.iplSimulatorRunDirect(m_impl->simulator);

	const float occ_floor = clampr(psSoundOcclusionScale, 0.0f, 1.0f);

	for (u32 i = 0; i < active_count; ++i)
	{
		IPLSimulationOutputs outputs{};
		outputs.direct.occlusion = 1.0f;
		outputs.direct.transmission[0] = 0.0f;
		outputs.direct.transmission[1] = 0.0f;
		outputs.direct.transmission[2] = 0.0f;

		m_impl->api.iplSourceGetOutputs(m_impl->direct_sources[i], IPL_SIMULATIONFLAGS_DIRECT, &outputs);

		const float raw_occ = is_finite_f32(outputs.direct.occlusion)
			? clampr(outputs.direct.occlusion, 0.0f, 1.0f)
			: 1.0f;
		float trans_mid = 0.0f;
		float trans_hf = 0.0f;
		if (has_transmission[i])
		{
			trans_mid = is_finite_f32(outputs.direct.transmission[1])
				? clampr(outputs.direct.transmission[1], 0.0f, 1.0f)
				: 0.0f;
			trans_hf = is_finite_f32(outputs.direct.transmission[2])
				? clampr(outputs.direct.transmission[2], 0.0f, 1.0f)
				: 0.0f;
		}

		// Physical direct + transmitted path energy (Steam Audio DirectEffect formulation)
		const float combined_mid = clampr(raw_occ + (1.0f - raw_occ) * trans_mid, 0.0f, 1.0f);
		const float combined_hf = clampr(raw_occ + (1.0f - raw_occ) * trans_hf, 0.0f, 1.0f);

		out_results[i].occlusion = clampr(occ_floor + (1.0f - occ_floor) * combined_mid, occ_floor, 1.0f);
		out_results[i].hf_factor = clampr(0.12f + 0.88f * combined_hf, 0.12f, 1.0f);
	}

	return true;
}

bool CSteamAudioSim::query_direct_occlusion(const Fvector& pos, float occ_radius, float& out_occ, float& out_hf)
{
	SDirectQuery query{};
	query.position = pos;
	query.radius = (occ_radius > 0.01f) ? occ_radius : steamaudio_abi::kDefaultOcclusionRadius;
	query.occlusion_type = kOccVolumetric;
	query.num_samples = static_cast<u8>(steamaudio_abi::kMaxOcclusionSamples);
	query.transmission_rays = static_cast<u8>(steamaudio_abi::kNumTransmissionRays);

	SDirectResult result{ 1.0f, 1.0f };
	if (!update_direct(&query, 1u, &result))
		return false;

	out_occ = result.occlusion;
	out_hf = result.hf_factor;
	return true;
}

bool CSteamAudioSim::update_reflections(CSoundRender_Environment& out_env, bool* out_simulated)
{
	if (out_simulated)
		*out_simulated = false;

	if (!m_ready || !m_has_geometry || !m_impl || !m_impl->simulator || !m_impl->reverb_source)
		return false;

	using namespace steamaudio_abi;

	IPLSimulationInputs inputs{};
	inputs.flags = IPL_SIMULATIONFLAGS_REFLECTIONS;
	inputs.source = m_impl->listener_space;
	inputs.distanceAttenuationModel.type = IPL_DISTANCEATTENUATIONTYPE_DEFAULT;
	inputs.airAbsorptionModel.type = IPL_AIRABSORPTIONTYPE_DEFAULT;
	inputs.reverbScale[0] = 1.0f;
	inputs.reverbScale[1] = 1.0f;
	inputs.reverbScale[2] = 1.0f;
	inputs.baked = IPL_FALSE;

	m_impl->api.iplSourceSetInputs(m_impl->reverb_source, IPL_SIMULATIONFLAGS_REFLECTIONS, &inputs);

	IPLSimulationSharedInputs shared{};
	shared.listener = m_impl->listener_space;
	shared.numRays = clampr(psSoundSteamAudioRays, 64, kMaxSimRays);
	shared.numBounces = kReflectionBounces;
	shared.duration = kReflectionMaxDuration;
	shared.order = 0;
	shared.irradianceMinDistance = 0.5f;

	m_impl->api.iplSimulatorSetSharedInputs(m_impl->simulator, IPL_SIMULATIONFLAGS_REFLECTIONS, &shared);
	m_impl->api.iplSimulatorRunReflections(m_impl->simulator);

	IPLSimulationOutputs outputs{};
	m_impl->api.iplSourceGetOutputs(m_impl->reverb_source, IPL_SIMULATIONFLAGS_REFLECTIONS, &outputs);

	if (out_simulated)
		*out_simulated = true;

	return map_parametric_reverb(
		outputs.reflections.reverbTimes,
		outputs.reflections.eq,
		outputs.reflections.delay,
		out_env);
}
