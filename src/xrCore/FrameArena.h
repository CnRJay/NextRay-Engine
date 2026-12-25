#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace FrameArena
{
	struct Mark
	{
		void*  chunk  = nullptr;
		size_t offset = 0;
	};

	// Explicitly reset the calling thread's frame arena (retaining base chunk).
	// Must be called by the owning thread at its own frame boundary; NEVER coupled to Core.dwFrame.
	XRCORE_API void   Reset() noexcept;
	XRCORE_API Mark   Save() noexcept;
	XRCORE_API void   Restore(const Mark& mark) noexcept;
	XRCORE_API void*  Alloc(size_t bytes, size_t alignment = 16) noexcept;
	XRCORE_API size_t BytesUsed() noexcept;
	XRCORE_API size_t BytesCapacity() noexcept;

	template <typename T>
	inline T* AllocArray(size_t count, size_t alignment = alignof(T)) noexcept
	{
		if (count == 0)
			return nullptr;
		if (count > (SIZE_MAX / sizeof(T)))
			return nullptr;
		return static_cast<T*>(Alloc(count * sizeof(T), alignment));
	}

	// Non-copyable RAII scope that restores the calling thread's arena mark on exit.
	// Safe for nested calls and TBB worker threads.
	struct Scope
	{
		Mark m;

		Scope() noexcept : m(Save()) {}
		~Scope() noexcept { Restore(m); }

		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;
		Scope(Scope&&) = delete;
		Scope& operator=(Scope&&) = delete;
	};

	// C++17/20 compliant STL allocator backed by the calling thread's FrameArena.
	// Containers using this allocator MUST NOT outlive the active FrameArena::Scope or FrameArena::Reset(),
	// and MUST NOT be mutated or reallocated from another thread.
	template <typename T>
	class FrameArenaAllocator
	{
	public:
		using value_type                             = T;
		using pointer                                = T*;
		using const_pointer                          = const T*;
		using reference                              = T&;
		using const_reference                        = const T&;
		using size_type                              = size_t;
		using difference_type                        = ptrdiff_t;
		using propagate_on_container_copy_assignment = std::true_type;
		using propagate_on_container_move_assignment = std::true_type;
		using propagate_on_container_swap            = std::true_type;
		using is_always_equal                        = std::true_type;

		template <typename U>
		struct rebind
		{
			using other = FrameArenaAllocator<U>;
		};

		constexpr FrameArenaAllocator() noexcept = default;

		template <typename U>
		constexpr FrameArenaAllocator(const FrameArenaAllocator<U>&) noexcept {}

		[[nodiscard]] T* allocate(size_t n) const noexcept
		{
			if (n == 0)
				return nullptr;
			if (n > (SIZE_MAX / sizeof(T)))
				return nullptr;
			constexpr size_t kAlign = alignof(T) > 16 ? alignof(T) : 16;
			return static_cast<T*>(Alloc(n * sizeof(T), kAlign));
		}

		void deallocate(T*, size_t) const noexcept {}

		template <typename U>
		bool operator==(const FrameArenaAllocator<U>&) const noexcept
		{
			return true;
		}

		template <typename U>
		bool operator!=(const FrameArenaAllocator<U>&) const noexcept
		{
			return false;
		}
	};
} // namespace FrameArena
