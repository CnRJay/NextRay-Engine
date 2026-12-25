#include "stdafx.h"
#pragma hdrstop

#include "FrameArena.h"

#include <cstdlib>
#include <malloc.h>

#if defined(_WIN64) && !defined(__SANITIZE_ADDRESS__)
#include <mimalloc.h>
#endif

namespace FrameArena
{
namespace
{
	static inline size_t SanitizeAlignment(size_t alignment) noexcept
	{
		if (alignment <= 1)
			return 1;
		if ((alignment & (alignment - 1)) == 0)
			return alignment;
		size_t p = 1;
		constexpr size_t kMaxPow2 = size_t(1) << (sizeof(size_t) * 8 - 1);
		while (p < alignment && p < kMaxPow2)
			p <<= 1;
		return p;
	}

#if defined(__SANITIZE_ADDRESS__)

	// Under AddressSanitizer, bypass bump allocation and forward every Alloc to an individual
	// _aligned_malloc/_aligned_free tracked per-thread so ASan catches exact byte overruns and UAFs.
	struct AsanEntry
	{
		void*  ptr;
		size_t bytes;
	};

	struct ThreadArena
	{
		AsanEntry* entries  = nullptr;
		size_t     count    = 0;
		size_t     capacity = 0;
		size_t     used     = 0;

		~ThreadArena() noexcept
		{
			Reset();
			std::free(entries);
			entries  = nullptr;
			capacity = 0;
		}

		void* Alloc(size_t bytes, size_t alignment) noexcept
		{
			if (bytes == 0)
				return nullptr;
			alignment = SanitizeAlignment(alignment);

			if (count == capacity)
			{
				const size_t newCap = capacity ? (capacity * 2) : 256;
				if (newCap < capacity || newCap > (SIZE_MAX / sizeof(AsanEntry)))
					return nullptr;
				AsanEntry* newEntries = static_cast<AsanEntry*>(std::realloc(entries, newCap * sizeof(AsanEntry)));
				if (!newEntries)
					return nullptr;
				entries  = newEntries;
				capacity = newCap;
			}

			void* ptr = _aligned_malloc(bytes, alignment);
			if (!ptr)
				return nullptr;

			entries[count++] = AsanEntry{ ptr, bytes };
			used += bytes;
			return ptr;
		}

		Mark Save() const noexcept
		{
			return Mark{ nullptr, count };
		}

		void Restore(const Mark& mark) noexcept
		{
			const size_t target = (mark.offset <= count) ? mark.offset : count;
			while (count > target)
			{
				--count;
				_aligned_free(entries[count].ptr);
				used -= entries[count].bytes;
			}
		}

		void Reset() noexcept
		{
			Restore(Mark{ nullptr, 0 });
		}

		size_t BytesUsed() const noexcept { return used; }
		size_t BytesCapacity() const noexcept { return used; }
	};

#else // !__SANITIZE_ADDRESS__

	static constexpr size_t kDefaultChunkSize    = 1024u * 1024u; // 1 MiB
	static constexpr size_t kChunkHeaderSize     = 64u;
	static constexpr u32    kOverflowGraceFrames = 8u;

	struct Chunk
	{
		Chunk* prev;
		Chunk* next;
		size_t capacity;
		size_t offset;
		u32    unused_resets;
		bool   used_since_reset;

		u8* Data() noexcept
		{
			return reinterpret_cast<u8*>(this) + kChunkHeaderSize;
		}
	};
	static_assert(sizeof(Chunk) <= kChunkHeaderSize, "Chunk header must fit in 64 bytes");

	static inline void* RawAlloc(size_t bytes) noexcept
	{
#if defined(_WIN64)
		return mi_malloc(bytes);
#else
		return _aligned_malloc(bytes, 16);
#endif
	}

	static inline void RawFree(void* p) noexcept
	{
		if (!p)
			return;
#if defined(_WIN64)
		mi_free(p);
#else
		_aligned_free(p);
#endif
	}

	static Chunk* CreateChunk(size_t payloadCapacity) noexcept
	{
		if (payloadCapacity > (SIZE_MAX - kChunkHeaderSize))
			return nullptr;
		void* mem = RawAlloc(kChunkHeaderSize + payloadCapacity);
		if (!mem)
			return nullptr;
		Chunk* c            = static_cast<Chunk*>(mem);
		c->prev             = nullptr;
		c->next             = nullptr;
		c->capacity         = payloadCapacity;
		c->offset           = 0;
		c->unused_resets    = 0;
		c->used_since_reset = false;
		return c;
	}

	static inline void* TryAllocInChunk(Chunk* c, size_t bytes, size_t alignment) noexcept
	{
		const uintptr_t base = reinterpret_cast<uintptr_t>(c->Data());
		const uintptr_t cur  = base + c->offset;
		const uintptr_t mask = alignment - 1;
		if (cur > (UINTPTR_MAX - mask))
			return nullptr;
		const uintptr_t aligned = (cur + mask) & ~mask;
		const size_t    delta   = static_cast<size_t>(aligned - base);
		if (delta > c->capacity || bytes > (c->capacity - delta))
			return nullptr;
		c->offset           = delta + bytes;
		c->used_since_reset = true;
		c->unused_resets    = 0;
		return reinterpret_cast<void*>(aligned);
	}

	struct ThreadArena
	{
		Chunk* head    = nullptr;
		Chunk* current = nullptr;

		~ThreadArena() noexcept
		{
			Chunk* c = head;
			while (c)
			{
				Chunk* next = c->next;
				RawFree(c);
				c = next;
			}
			head    = nullptr;
			current = nullptr;
		}

		void* Alloc(size_t bytes, size_t alignment) noexcept
		{
			if (bytes == 0)
				return nullptr;
			alignment = SanitizeAlignment(alignment);

			if (current)
			{
				if (void* p = TryAllocInChunk(current, bytes, alignment))
					return p;
			}

			// Search already-retained chunks after current (all have offset == 0)
			Chunk* probe = current ? current->next : head;
			while (probe)
			{
				if (void* p = TryAllocInChunk(probe, bytes, alignment))
				{
					current = probe;
					return p;
				}
				probe = probe->next;
			}

			// Allocate a new chunk (at least kDefaultChunkSize, or large enough for oversized request + alignment slack)
			const size_t extraAlign = (alignment > 16) ? alignment : 0;
			if (bytes > (SIZE_MAX - extraAlign))
				return nullptr;
			const size_t needed = bytes + extraAlign;
			const size_t cap    = (needed > kDefaultChunkSize) ? needed : kDefaultChunkSize;

			Chunk* fresh = CreateChunk(cap);
			if (!fresh)
				return nullptr;

			if (!head)
			{
				head    = fresh;
				current = fresh;
			}
			else if (!current)
			{
				// Defensive: insert at head if current was somehow null while head existed
				fresh->next = head;
				head->prev  = fresh;
				head        = fresh;
				current     = fresh;
			}
			else
			{
				// Splice immediately after current so Save/Restore backward walk stays strictly LIFO
				fresh->prev = current;
				fresh->next = current->next;
				if (current->next)
					current->next->prev = fresh;
				current->next = fresh;
				current       = fresh;
			}

			return TryAllocInChunk(fresh, bytes, alignment);
		}

		Mark Save() const noexcept
		{
			return Mark{ current, current ? current->offset : 0 };
		}

		void Restore(const Mark& mark) noexcept
		{
			if (current == mark.chunk)
			{
				if (current)
					current->offset = mark.offset;
				return;
			}

			while (current && current != mark.chunk)
			{
				Chunk* c    = current;
				Chunk* prev = c->prev;
				c->offset   = 0;

				// Immediately release oversized non-head chunks on scope exit so TBB workers
				// or transient spikes do not pin multi-megabyte buffers indefinitely.
				if (c->capacity > kDefaultChunkSize && c != head)
				{
					if (prev)
						prev->next = c->next;
					if (c->next)
						c->next->prev = prev;
					RawFree(c);
				}
				current = prev;
			}

			if (current)
			{
				current->offset = mark.offset;
			}
			else
			{
				// mark.chunk was nullptr (saved before the first chunk was allocated on this thread)
				current = head;
				if (current)
					current->offset = 0;
			}
		}

		void Reset() noexcept
		{
			if (!head)
				return;

			head->offset = 0;
			if (head->capacity > kDefaultChunkSize)
			{
				if (head->used_since_reset)
				{
					head->used_since_reset = false;
					head->unused_resets    = 0;
				}
				else if (++head->unused_resets >= kOverflowGraceFrames)
				{
					Chunk* oldHead = head;
					head           = oldHead->next;
					if (head)
					{
						head->prev   = nullptr;
						head->offset = 0;
					}
					RawFree(oldHead);
				}
			}
			else
			{
				head->used_since_reset = false;
				head->unused_resets    = 0;
			}

			current = head;
			if (!head)
				return;

			Chunk* c = head->next;
			while (c)
			{
				Chunk* next = c->next;
				c->offset   = 0;
				if (c->used_since_reset)
				{
					c->used_since_reset = false;
					c->unused_resets    = 0;
				}
				else
				{
					++c->unused_resets;
					const u32 grace = (c->capacity > kDefaultChunkSize) ? 2u : kOverflowGraceFrames;
					if (c->unused_resets >= grace)
					{
						if (c->prev)
							c->prev->next = next;
						if (next)
							next->prev = c->prev;
						RawFree(c);
					}
				}
				c = next;
			}
		}

		size_t BytesUsed() const noexcept
		{
			if (!current)
				return 0;
			size_t total = 0;
			for (const Chunk* c = head; c != nullptr; c = c->next)
			{
				total += c->offset;
				if (c == current)
					break;
			}
			return total;
		}

		size_t BytesCapacity() const noexcept
		{
			size_t total = 0;
			for (const Chunk* c = head; c != nullptr; c = c->next)
				total += c->capacity;
			return total;
		}
	};

#endif // __SANITIZE_ADDRESS__

	thread_local ThreadArena g_threadArena;
} // anonymous namespace

void Reset() noexcept
{
	g_threadArena.Reset();
}

Mark Save() noexcept
{
	return g_threadArena.Save();
}

void Restore(const Mark& mark) noexcept
{
	g_threadArena.Restore(mark);
}

void* Alloc(size_t bytes, size_t alignment) noexcept
{
	return g_threadArena.Alloc(bytes, alignment);
}

size_t BytesUsed() noexcept
{
	return g_threadArena.BytesUsed();
}

size_t BytesCapacity() noexcept
{
	return g_threadArena.BytesCapacity();
}

} // namespace FrameArena
