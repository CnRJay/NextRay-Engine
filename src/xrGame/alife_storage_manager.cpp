////////////////////////////////////////////////////////////////////////////
//	Module 		: alife_storage_manager.cpp
//	Created 	: 25.12.2002
//  Modified 	: 12.05.2004
//	Author		: Dmitriy Iassenev
//	Description : ALife Simulator storage manager
////////////////////////////////////////////////////////////////////////////

#include "stdafx.h"
#include "alife_storage_manager.h"
#include "alife_simulator_header.h"
#include "alife_time_manager.h"
#include "alife_spawn_registry.h"
#include "alife_object_registry.h"
#include "alife_graph_registry.h"
#include "alife_group_registry.h"
#include "alife_registry_container.h"
#include "alife_world_engine.h"
#include "xrserver.h"
#include "level.h"
#include "../xrEngine/x_ray.h"
#include "saved_game_wrapper.h"
#include "string_table.h"
#include "../xrEngine/igame_persistent.h"
#include "autosave_manager.h"
//Alundaio
#ifdef ENGINE_LUA_ALIFE_STORAGE_MANAGER_CALLBACKS
#include "pch_script.h"
#include "../../xrServerEntities/script_engine.h"
#endif
//-Alundaio

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern XRCORE_API string_path g_bug_report_file;

using namespace ALife;
#ifdef ENGINE_LUA_ALIFE_STORAGE_MANAGER_CALLBACKS
 //Alundaio
#endif

extern string_path g_last_saved_game;
BOOL g_async_quicksave = TRUE;

namespace
{
	std::atomic<bool> s_in_crash_save{false};

	std::wstring AnsiToWide(LPCSTR src)
	{
		if (!src || !src[0])
			return {};
		const int len = MultiByteToWideChar(CP_ACP, 0, src, -1, nullptr, 0);
		if (len <= 1)
			return {};
		std::wstring out(static_cast<size_t>(len - 1), L'\0');
		MultiByteToWideChar(CP_ACP, 0, src, -1, out.data(), len);
		return out;
	}

	void EnsureParentDirsWide(const std::wstring& filePath)
	{
		const size_t lastSlash = filePath.find_last_of(L"\\/");
		if (lastSlash == std::wstring::npos || lastSlash == 0)
			return;
		std::wstring dir = filePath.substr(0, lastSlash);
		for (size_t pos = 0; pos < dir.size(); ++pos)
		{
			if (dir[pos] == L'\\' || dir[pos] == L'/')
			{
				if (pos > 0 && dir[pos - 1] != L':')
				{
					const std::wstring sub = dir.substr(0, pos);
					CreateDirectoryW(sub.c_str(), nullptr);
				}
			}
		}
		CreateDirectoryW(dir.c_str(), nullptr);
	}

	bool WriteFileAtomicWin32(LPCSTR fullPathAnsi, const void* data, size_t sizeBytes, DWORD* outErr = nullptr)
	{
		const std::wstring dstPath = AnsiToWide(fullPathAnsi);
		if (dstPath.empty())
		{
			if (outErr) *outErr = ERROR_INVALID_PARAMETER;
			return false;
		}
		const std::wstring tmpPath = dstPath + L".tmp";

		HANDLE h = CreateFileW(tmpPath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PATH_NOT_FOUND)
		{
			EnsureParentDirsWide(dstPath);
			h = CreateFileW(tmpPath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		}
		if (h == INVALID_HANDLE_VALUE)
		{
			if (outErr) *outErr = GetLastError();
			return false;
		}

		bool ok = true;
		const BYTE* ptr = static_cast<const BYTE*>(data);
		size_t remaining = sizeBytes;
		while (remaining > 0)
		{
			const DWORD chunk = static_cast<DWORD>((remaining > 0x10000000u) ? 0x10000000u : remaining);
			DWORD written = 0;
			if (!WriteFile(h, ptr, chunk, &written, nullptr) || written == 0)
			{
				if (outErr) *outErr = GetLastError();
				ok = false;
				break;
			}
			ptr += written;
			remaining -= written;
		}

		if (ok && !FlushFileBuffers(h))
		{
			if (outErr) *outErr = GetLastError();
			ok = false;
		}

		CloseHandle(h);

		if (!ok)
		{
			DeleteFileW(tmpPath.c_str());
			return false;
		}

		bool moved = false;
		DWORD lastErr = 0;
		for (int attempt = 0; attempt < 5; ++attempt)
		{
			if (MoveFileExW(tmpPath.c_str(), dstPath.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
			{
				moved = true;
				break;
			}
			lastErr = GetLastError();
			if (lastErr != ERROR_SHARING_VIOLATION && lastErr != ERROR_ACCESS_DENIED)
				break;
			Sleep(5);
		}

		if (!moved)
		{
			DeleteFileW(tmpPath.c_str());
			if (outErr) *outErr = lastErr;
			return false;
		}

		return true;
	}

	void DeleteFileWin32(LPCSTR fullPathAnsi)
	{
		const std::wstring wpath = AnsiToWide(fullPathAnsi);
		if (!wpath.empty())
			DeleteFileW(wpath.c_str());
	}

	struct SAsyncSaveJob
	{
		std::string saveNameNoExt;
		std::string saveNameWithExt;
		std::string fullScopPath;
		std::vector<u8> rawStreamBytes;
		std::string sidecarPath;
		std::vector<u8> sidecarBytes;
		bool hasSidecar = false;
		bool deleteSidecar = false;
		bool updateLastSavedGame = true;
	};

	class CAsyncSaveWorker
	{
	public:
		static CAsyncSaveWorker& Instance()
		{
			static CAsyncSaveWorker s_instance;
			return s_instance;
		}

		~CAsyncSaveWorker()
		{
			std::thread toJoin;
			{
				std::lock_guard<std::mutex> lock(m_mutex);
				m_stop = true;
				m_workCv.notify_all();
				if (m_thread.joinable())
					toJoin = std::move(m_thread);
			}
			if (toJoin.joinable())
				toJoin.join();
		}

		void WaitOrCoalesceSameName(LPCSTR saveNameWithExt)
		{
			if (!saveNameWithExt || !saveNameWithExt[0])
				return;

			std::unique_lock<std::mutex> lock(m_mutex);
			// Coalesce any unstarted queued duplicate for the exact same save name (never drop differently named saves)
			for (auto it = m_queue.begin(); it != m_queue.end(); )
			{
				if (_stricmp(it->saveNameWithExt.c_str(), saveNameWithExt) == 0)
				{
					it = m_queue.erase(it);
					m_pendingCount.fetch_sub(1, std::memory_order_acq_rel);
				}
				else
				{
					++it;
				}
			}

			// Wait only if the worker is currently committing this exact same filename
			m_doneCv.wait(lock, [&]() {
				return !m_active || _stricmp(m_activeSaveName.c_str(), saveNameWithExt) != 0;
			});
		}

		void Enqueue(SAsyncSaveJob&& job)
		{
			std::lock_guard<std::mutex> lock(m_mutex);
			if (!m_thread.joinable())
			{
				m_stop = false;
				m_thread = std::thread(&CAsyncSaveWorker::WorkerLoop, this);
			}
			m_queue.push_back(std::move(job));
			m_pendingCount.fetch_add(1, std::memory_order_acq_rel);
			m_workCv.notify_one();
		}

		void Flush()
		{
			{
				std::unique_lock<std::mutex> lock(m_mutex);
				m_doneCv.wait(lock, [&]() {
					return m_queue.empty() && !m_active;
				});
			}
			PollCompleted();
		}

		void Shutdown()
		{
			Flush();
			std::thread toJoin;
			{
				std::lock_guard<std::mutex> lock(m_mutex);
				m_stop = true;
				m_workCv.notify_all();
				if (m_thread.joinable())
					toJoin = std::move(m_thread);
			}
			if (toJoin.joinable())
				toJoin.join();
			{
				std::lock_guard<std::mutex> lock(m_mutex);
				m_stop = false;
			}
			PollCompleted();
		}

		void PollCompleted()
		{
			if (!m_hasCompletedWork.load(std::memory_order_acquire) &&
				!m_fsNeedsRescan.load(std::memory_order_acquire))
			{
				return;
			}
			DrainCompletedOnMainThread();
		}

		bool HasPending() const
		{
			return m_pendingCount.load(std::memory_order_acquire) != 0;
		}

		u64 GetCompletedEpoch() const
		{
			return m_completedEpoch.load(std::memory_order_acquire);
		}

	private:
		void SyncSavesFolderToVfs()
		{
			if (m_fsNeedsRescan.exchange(false, std::memory_order_acq_rel))
			{
				if (xr_FS)
				{
					if (FS_Path* P = FS.get_path("$game_saves$"))
						FS.rescan_path(P->m_Path, P->m_Flags.is(FS_Path::flRecurse));
				}
			}
		}

		void DrainCompletedOnMainThread()
		{
			std::string pendingLastSaved;
			bool hasPendingLastSaved = false;
			std::deque<std::string> completedCallbacks;
			{
				std::lock_guard<std::mutex> lock(m_mutex);
				if (m_hasPendingLastSavedGame)
				{
					pendingLastSaved = std::move(m_pendingLastSavedGame);
					m_pendingLastSavedGame.clear();
					m_hasPendingLastSavedGame = false;
					hasPendingLastSaved = true;
				}
				if (!m_completedSaveCallbacks.empty())
					completedCallbacks.swap(m_completedSaveCallbacks);
				m_hasCompletedWork.store(false, std::memory_order_release);
			}

			if (hasPendingLastSaved && !pendingLastSaved.empty())
				xr_strcpy(g_last_saved_game, pendingLastSaved.c_str());

			// Rescan VFS before running Lua CALifeStorageManager_save so newly written .scop is visible
			SyncSavesFolderToVfs();

#ifdef ENGINE_LUA_ALIFE_STORAGE_MANAGER_CALLBACKS
			if (!completedCallbacks.empty() && g_pGameLevel && ai().get_script_engine())
			{
				::luabind::functor<void> funct2;
				if (ai().script_engine().functor("alife_storage_manager.CALifeStorageManager_save", funct2))
				{
					for (const std::string& saveNameWithExt : completedCallbacks)
						funct2(saveNameWithExt.c_str());
				}
			}
#endif
		}

		void WorkerLoop()
		{
			for (;;)
			{
				SAsyncSaveJob job;
				{
					std::unique_lock<std::mutex> lock(m_mutex);
					m_workCv.wait(lock, [&]() {
						return m_stop || !m_queue.empty();
					});
					if (m_queue.empty())
					{
						if (m_stop)
							break;
						continue;
					}
					job = std::move(m_queue.front());
					m_queue.pop_front();
					m_active = true;
					m_activeSaveName = job.saveNameWithExt;
				}

				const u32 source_count = static_cast<u32>(job.rawStreamBytes.size());
				u32 dest_count = 0;
				std::vector<u8> fileBuf;
				if (source_count > 0)
				{
					const u32 max_dest = rtc_csize(source_count);
					fileBuf.resize(3 * sizeof(u32) + max_dest);
					dest_count = rtc_compress(
						fileBuf.data() + 3 * sizeof(u32),
						max_dest,
						job.rawStreamBytes.data(),
						source_count);
					fileBuf.resize(3 * sizeof(u32) + dest_count);
				}
				else
				{
					fileBuf.resize(3 * sizeof(u32));
				}

				const u32 headerWords[3] = { u32(-1), static_cast<u32>(ALIFE_VERSION), source_count };
				std::memcpy(fileBuf.data(), headerWords, sizeof(headerWords));

				DWORD ioErr = 0;
				const bool scopOk = WriteFileAtomicWin32(job.fullScopPath.c_str(), fileBuf.data(), fileBuf.size(), &ioErr);
				if (scopOk)
				{
					if (job.hasSidecar)
					{
						if (job.deleteSidecar)
						{
							DeleteFileWin32(job.sidecarPath.c_str());
						}
						else
						{
							DWORD sideErr = 0;
							if (!WriteFileAtomicWin32(job.sidecarPath.c_str(), job.sidecarBytes.data(), job.sidecarBytes.size(), &sideErr))
								Msg("! [AsyncSave] Failed to write sidecar '%s' (err=%lu)", job.sidecarPath.c_str(), sideErr);
						}
					}

#ifdef DEBUG
					Msg("* Game %s is successfully saved to file '%s' (%u bytes compressed to %u)",
						job.saveNameWithExt.c_str(), job.fullScopPath.c_str(), source_count, dest_count + 4u);
#else
					Msg("* Game %s is successfully saved to file '%s'",
						job.saveNameWithExt.c_str(), job.fullScopPath.c_str());
#endif
				}
				else
				{
					Msg("! [AsyncSave] Failed to write save '%s' (err=%lu)", job.fullScopPath.c_str(), ioErr);
				}

				{
					std::lock_guard<std::mutex> lock(m_mutex);
					if (scopOk)
					{
						if (job.updateLastSavedGame && !job.saveNameNoExt.empty())
						{
							m_pendingLastSavedGame = job.saveNameNoExt;
							m_hasPendingLastSavedGame = true;
						}
						if (!job.saveNameWithExt.empty())
							m_completedSaveCallbacks.push_back(job.saveNameWithExt);
						m_hasCompletedWork.store(true, std::memory_order_release);
						m_fsNeedsRescan.store(true, std::memory_order_release);
						m_completedEpoch.fetch_add(1, std::memory_order_release);
					}
					m_active = false;
					m_activeSaveName.clear();
					m_pendingCount.fetch_sub(1, std::memory_order_acq_rel);
					m_doneCv.notify_all();
				}
			}
		}

		std::mutex m_mutex;
		std::condition_variable m_workCv;
		std::condition_variable m_doneCv;
		std::deque<SAsyncSaveJob> m_queue;
		std::thread m_thread;
		bool m_stop = false;
		bool m_active = false;
		std::string m_activeSaveName;
		std::string m_pendingLastSavedGame;
		bool m_hasPendingLastSavedGame = false;
		std::deque<std::string> m_completedSaveCallbacks;
		std::atomic<u32> m_pendingCount{0};
		std::atomic<bool> m_hasCompletedWork{false};
		std::atomic<bool> m_fsNeedsRescan{false};
		std::atomic<u64> m_completedEpoch{0};
	};
}

void CALifeStorageManager::FlushPendingSave()
{
	CAsyncSaveWorker::Instance().Flush();
}

void CALifeStorageManager::ShutdownAsyncSaver()
{
	CAsyncSaveWorker::Instance().Shutdown();
}

void CALifeStorageManager::PollCompletedSaves()
{
	CAsyncSaveWorker::Instance().PollCompleted();
}

bool CALifeStorageManager::HasPendingSave()
{
	return CAsyncSaveWorker::Instance().HasPending();
}

u64 CALifeStorageManager::GetCompletedSaveEpoch()
{
	return CAsyncSaveWorker::Instance().GetCompletedEpoch();
}

void CALifeStorageManager::SetInCrashSave(bool in_crash_save)
{
	s_in_crash_save.store(in_crash_save, std::memory_order_release);
}

bool CALifeStorageManager::IsInCrashSave()
{
	return s_in_crash_save.load(std::memory_order_acquire);
}

CALifeStorageManager::~CALifeStorageManager()
{
	ShutdownAsyncSaver();
	*g_last_saved_game = 0;
}

void CALifeStorageManager::save(LPCSTR save_name_no_check, bool update_name)
{
	PROF_EVENT(PROF_CAT(IO));
	LPCSTR game_saves_path = FS.get_path("$game_saves$")->m_Path;

	string_path save_name;
	save_name[0] = 0;
	if (save_name_no_check && save_name_no_check[0])
	{
		strncpy_s(save_name, sizeof(save_name), save_name_no_check,
		          sizeof(save_name) - 5 - xr_strlen(SAVE_EXTENSION) - xr_strlen(game_saves_path));
	}

	string_path save;
	xr_strcpy(save, m_save_name);
	if (save_name[0])
	{
		strconcat(sizeof(m_save_name), m_save_name, save_name, SAVE_EXTENSION);
	}
	else
	{
		if (!xr_strlen(m_save_name))
		{
			Log("There is no file name specified!");
			return;
		}
		xr_strcpy(save_name, m_save_name);
		if (LPSTR ext = strext(save_name))
			*ext = 0;
	}

	const bool useAsync = (g_async_quicksave != 0) && !IsInCrashSave();

	if (!useAsync)
	{
		FlushPendingSave();
		xr_strcpy(g_last_saved_game, save_name);

		//Alundaio: To get the savegame fname to make our own custom save states
#ifdef ENGINE_LUA_ALIFE_STORAGE_MANAGER_CALLBACKS
		::luabind::functor<void> funct1;
		if (ai().script_engine().functor("alife_storage_manager.CALifeStorageManager_before_save", funct1))
			funct1((LPCSTR)m_save_name);
#endif
		//-Alundaio

		u32 source_count;
		u32 dest_count;
		void* dest_data;
		{
			CMemoryWriter stream;
			header().save(stream);
			time_manager().save(stream);
			spawns().save(stream);
			objects().save(stream);
			registry().save(stream);

			source_count = stream.tell();
			void* source_data = stream.pointer();
			dest_count = rtc_csize(source_count);
			dest_data = xr_malloc(dest_count);
			dest_count = rtc_compress(dest_data, dest_count, source_data, source_count);
		}

		string_path temp;
		FS.update_path(temp, "$game_saves$", m_save_name);
		IWriter* writer = FS.w_open(temp);
		writer->w_u32(u32(-1));
		writer->w_u32(ALIFE_VERSION);

		writer->w_u32(source_count);
		writer->w(dest_data, dest_count);
		xr_free(dest_data);
		FS.w_close(writer);
#ifdef DEBUG
		Msg("* Game %s is successfully saved to file '%s' (%d bytes compressed to %d)", m_save_name, temp, source_count, dest_count + 4);
#else // DEBUG
		Msg("* Game %s is successfully saved to file '%s'", m_save_name, temp);
#endif // DEBUG

		//Alundaio: To get the savegame fname to make our own custom save states
#ifdef ENGINE_LUA_ALIFE_STORAGE_MANAGER_CALLBACKS
		::luabind::functor<void> funct2;
		if (ai().script_engine().functor("alife_storage_manager.CALifeStorageManager_save", funct2))
			funct2((LPCSTR)m_save_name);
#endif
		//-Alundaio

		if (CALifeWorldEngine* we = get_world_engine())
			we->save_sidecar(m_save_name);

		if (!update_name)
			xr_strcpy(m_save_name, save);
		return;
	}

	// Async path: serialize + sidecar snapshot + before_save on Main Thread; compress + atomic disk I/O on Worker Thread;
	// g_last_saved_game + VFS rescan + Lua CALifeStorageManager_save run on Main Thread ONLY after .scop commits.
	CAsyncSaveWorker::Instance().WaitOrCoalesceSameName(m_save_name);
	CAsyncSaveWorker::Instance().PollCompleted();

	//Alundaio: To get the savegame fname to make our own custom save states
#ifdef ENGINE_LUA_ALIFE_STORAGE_MANAGER_CALLBACKS
	::luabind::functor<void> funct1;
	if (ai().script_engine().functor("alife_storage_manager.CALifeStorageManager_before_save", funct1))
		funct1((LPCSTR)m_save_name);
#endif
	//-Alundaio

	SAsyncSaveJob job;
	job.saveNameNoExt = save_name;
	job.saveNameWithExt = m_save_name;
	job.updateLastSavedGame = true;

	string_path full_scop_path;
	FS.update_path(full_scop_path, "$game_saves$", m_save_name);
	job.fullScopPath = full_scop_path;

	{
		CMemoryWriter stream;
		header().save(stream);
		time_manager().save(stream);
		spawns().save(stream);
		objects().save(stream);
		registry().save(stream);

		const u32 source_count = stream.tell();
		job.rawStreamBytes.resize(source_count);
		if (source_count > 0)
			std::memcpy(job.rawStreamBytes.data(), stream.pointer(), source_count);
	}

	if (CALifeWorldEngine* we = get_world_engine())
	{
		ALifeWorld::SSidecarSnapshot sidecar;
		we->snapshot_sidecar(m_save_name, sidecar);
		if (sidecar.valid)
		{
			job.hasSidecar = true;
			job.deleteSidecar = sidecar.delete_existing;
			job.sidecarPath = sidecar.full_path;
			if (!sidecar.delete_existing && !sidecar.bytes.empty())
				job.sidecarBytes.assign(sidecar.bytes.begin(), sidecar.bytes.end());
		}
	}

	// Hand off to worker (g_last_saved_game & CALifeStorageManager_save run on Main Thread only after .scop commits)
	CAsyncSaveWorker::Instance().Enqueue(std::move(job));

	if (!update_name)
		xr_strcpy(m_save_name, save);
}

void CALifeStorageManager::load(void* buffer, const u32& buffer_size, LPCSTR file_name)
{
	//Alundaio: So we can get the fname to make our own custom save states
#ifdef ENGINE_LUA_ALIFE_STORAGE_MANAGER_CALLBACKS
	::luabind::functor<void> funct;
	if (ai().script_engine().functor("alife_storage_manager.CALifeStorageManager_load", funct))
		funct(file_name);
#endif
	//-Alundaio

	IReader source(buffer, buffer_size);
	header().load(source);
	const bool legacy_u16_save = (header().version() <= ALIFE_VERSION_LEGACY_U16);
	const bool legacy_u64_bones_save = (header().version() <= ALIFE_VERSION_LEGACY_U64_BONES);
	if (legacy_u16_save)
		Msg("* Loading legacy 16-bit ID / 64-bit bone mask save (version 0x%04x); next save will upgrade to 0x%04x",
		    header().version(), ALIFE_VERSION);
	else if (legacy_u64_bones_save)
		Msg("* Loading legacy 64-bit bone mask save (version 0x%04x); next save will upgrade to 256-bit bone masks (0x%04x)",
		    header().version(), ALIFE_VERSION);
	time_manager().load(source);
	spawns().load(source, file_name);
	graph().on_load();
	{
		SLegacyObjectIDReadScope legacy_scope(legacy_u16_save);
		SLegacyBoneMaskReadScope legacy_bones_scope(legacy_u64_bones_save);
		objects().load(source);
	}
	spawns().remap_legacy(objects().objects());
	objects().rebuild_fast_lookup();

	VERIFY(can_register_objects());
	can_register_objects(false);
	CALifeObjectRegistry::OBJECT_REGISTRY::iterator B = objects().objects().begin();
	CALifeObjectRegistry::OBJECT_REGISTRY::iterator E = objects().objects().end();
	CALifeObjectRegistry::OBJECT_REGISTRY::iterator I;
	for (I = B; I != E; ++I)
	{
		ALife::_OBJECT_ID id = (*I).second->ID;
		(*I).second->ID = server().PerformIDgen(id);
		VERIFY(id == (*I).second->ID);
		register_object((*I).second, false);
	}

	{
		SLegacyObjectIDReadScope legacy_scope(legacy_u16_save);
		SLegacyBoneMaskReadScope legacy_bones_scope(legacy_u64_bones_save);
		registry().load(source);
	}

	can_register_objects(true);

	for (I = B; I != E; ++I)
		(*I).second->on_register();

	if (!g_pGameLevel)
		return;

	Level().autosave_manager().on_game_loaded();
}

bool CALifeStorageManager::load(LPCSTR save_name_no_check)
{
	PROF_EVENT("CALifeStorageManager::load", PROF_CAT(IO));
	FlushPendingSave();
	LPCSTR game_saves_path = FS.get_path("$game_saves$")->m_Path;

	string_path save_name;
	strncpy_s(save_name, sizeof(save_name), save_name_no_check,
	          sizeof(save_name) - 5 - xr_strlen(SAVE_EXTENSION) - xr_strlen(game_saves_path));

	CTimer timer;
	timer.Start();

	string_path save;
	xr_strcpy(save, m_save_name);
	if (!save_name)
	{
		if (!xr_strlen(m_save_name))
			R_ASSERT2(false, "There is no file name specified!");
	}
	else
	{
		strconcat(sizeof(m_save_name), m_save_name, save_name, SAVE_EXTENSION);
	}
	string_path file_name;
	FS.update_path(file_name, "$game_saves$", m_save_name);

	xr_strcpy(g_last_saved_game, save_name);
	xr_strcpy(g_bug_report_file, file_name);

	IReader* stream;
	stream = FS.r_open(file_name);
	if (!stream)
	{
		Msg("* Cannot find saved game %s", file_name);
		xr_strcpy(m_save_name, save);
		return (false);
	}

	CHECK_OR_EXIT(CSavedGameWrapper::valid_saved_game(*stream),
	              make_string("%s\nSaved game version mismatch or saved game is corrupted",file_name));
	/*
		string512					temp;
		strconcat					(sizeof(temp),temp,CStringTable().translate("st_loading_saved_game").c_str()," \"",save_name,SAVE_EXTENSION,"\"");
		g_pGamePersistent->LoadTitle(temp);
	*/
	g_pGamePersistent->LoadTitle();

	unload();
	reload(m_section);

	u32 source_count = stream->r_u32();
	void* source_data = xr_malloc(source_count);
	rtc_decompress(source_data, source_count, stream->pointer(), stream->length() - 3 * sizeof(u32));
	FS.r_close(stream);
	load(source_data, source_count, file_name);
	xr_free(source_data);

	groups().on_after_game_load();

	if (CALifeWorldEngine* we = get_world_engine())
		we->load_sidecar(m_save_name);

	VERIFY(graph().actor());

	Msg("* Game %s is successfully loaded from file '%s' (%.3fs)", save_name, file_name, timer.GetElapsed_sec());

	return (true);
}

void CALifeStorageManager::save(NET_Packet& net_packet)
{
	PROF_EVENT(PROF_CAT(IO));
	prepare_objects_for_save();

	shared_str game_name;
	net_packet.r_stringZ(game_name);
	save(*game_name, !!net_packet.r_u8());
}

void CALifeStorageManager::prepare_objects_for_save()
{
	PROF_EVENT(PROF_CAT(IO));
	Level().ClientSend();
	Level().ClientSave();
}
