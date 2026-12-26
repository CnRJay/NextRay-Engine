#ifndef __FLAGS_H__
#define __FLAGS_H__

#include <bitset>
#include <map>
#include <string_view>
#include "../3rd party/magic_enum/magic_enum.hpp"

template <class T>
struct _flags
{
public:
	typedef T TYPE;
	typedef _flags<T> Self;
	typedef Self& SelfRef;
	typedef const Self& SelfCRef;
public:
	T flags;

	IC TYPE get() const { return flags; }
	IC SelfRef zero()
	{
		flags = T(0);
		return *this;
	}

	IC SelfRef one()
	{
		flags = T(-1);
		return *this;
	}

	IC SelfRef invert()
	{
		flags = ~flags;
		return *this;
	}

	IC SelfRef invert(const Self& f)
	{
		flags = ~f.flags;
		return *this;
	}

	IC SelfRef invert(const T mask)
	{
		flags ^= mask;
		return *this;
	}

	IC SelfRef assign(const Self& f)
	{
		flags = f.flags;
		return *this;
	}

	IC SelfRef assign(const T mask)
	{
		flags = mask;
		return *this;
	}

	IC SelfRef set(const T mask, BOOL value)
	{
		if (value) flags |= mask;
		else flags &= ~mask;
		return *this;
	}

	IC BOOL is(const T mask) const { return mask == (flags & mask); }
	IC BOOL is_any(const T mask) const { return BOOL(!!(flags & mask)); }
	IC BOOL test(const T mask) const { return BOOL(!!(flags & mask)); }
	IC SelfRef or(const T mask)
	{
		flags |= mask;
		return *this;
	}

	IC SelfRef or(const Self& f, const T mask)
	{
		flags = f.flags | mask;
		return *this;
	}

	IC SelfRef and(const T mask)
	{
		flags &= mask;
		return *this;
	}

	IC SelfRef and(const Self& f, const T mask)
	{
		flags = f.flags & mask;
		return *this;
	}

	IC BOOL equal(const Self& f) const { return flags == f.flags; }
	IC BOOL equal(const Self& f, const T mask) const { return (flags & mask) == (f.flags & mask); }
};

typedef _flags<u8> Flags8;
typedef _flags<u8> flags8;
typedef _flags<u16> Flags16;
typedef _flags<u16> flags16;
typedef _flags<u32> Flags32;
typedef _flags<u32> flags32;
typedef _flags<u64> Flags64;
typedef _flags<u64> flags64;

// 256-bit bone visibility / participation mask (supports up to 256 bones per skeleton)
struct CBoneMask
{
	static constexpr u16 kMaxBones = 256;
	u64 w[4] = {};

	static constexpr u16 popcount64(u64 x) noexcept
	{
		x = x - ((x >> 1) & 0x5555555555555555ULL);
		x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
		x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
		return static_cast<u16>((x * 0x0101010101010101ULL) >> 56);
	}

	IC CBoneMask& zero() noexcept
	{
		w[0] = 0;
		w[1] = 0;
		w[2] = 0;
		w[3] = 0;
		return *this;
	}

	IC CBoneMask& one() noexcept
	{
		w[0] = u64(-1);
		w[1] = u64(-1);
		w[2] = u64(-1);
		w[3] = u64(-1);
		return *this;
	}

	static IC constexpr CBoneMask all() noexcept
	{
		return { { u64(-1), u64(-1), u64(-1), u64(-1) } };
	}

	IC CBoneMask& set(u16 id, BOOL v) noexcept
	{
		if (id < kMaxBones)
		{
			const u64 bit = u64(1) << (id & 63u);
			if (v)
				w[id >> 6] |= bit;
			else
				w[id >> 6] &= ~bit;
		}
		return *this;
	}

	IC BOOL test(u16 id) const noexcept
	{
		if (id >= kMaxBones)
			return FALSE;
		return BOOL((w[id >> 6] & (u64(1) << (id & 63u))) != 0);
	}

	IC BOOL is(u16 id) const noexcept
	{
		return test(id);
	}

	IC bool any() const noexcept
	{
		return (w[0] | w[1] | w[2] | w[3]) != 0;
	}

	IC bool none() const noexcept
	{
		return !any();
	}

	IC u16 count() const noexcept
	{
		return static_cast<u16>(popcount64(w[0]) + popcount64(w[1]) + popcount64(w[2]) + popcount64(w[3]));
	}

	IC u16 count_first(u16 bone_count) const noexcept
	{
		if (bone_count >= kMaxBones)
			return count();
		u16 total = 0;
		const u16 full_words = bone_count >> 6;
		for (u16 i = 0; i < full_words; ++i)
			total = static_cast<u16>(total + popcount64(w[i]));
		const u16 rem_bits = bone_count & 63u;
		if (rem_bits)
		{
			const u64 rem_mask = (u64(1) << rem_bits) - 1u;
			total = static_cast<u16>(total + popcount64(w[full_words] & rem_mask));
		}
		return total;
	}

	IC CBoneMask& assign_u64(u64 lo, bool upperVisible = false) noexcept
	{
		w[0] = lo;
		const u64 hi = upperVisible ? u64(-1) : u64(0);
		w[1] = hi;
		w[2] = hi;
		w[3] = hi;
		return *this;
	}

	IC u64 to_u64() const noexcept
	{
		return w[0];
	}

	IC CBoneMask& invert() noexcept
	{
		w[0] = ~w[0];
		w[1] = ~w[1];
		w[2] = ~w[2];
		w[3] = ~w[3];
		return *this;
	}

	IC bool operator==(const CBoneMask& o) const noexcept
	{
		return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
	}

	IC bool operator!=(const CBoneMask& o) const noexcept
	{
		return !(*this == o);
	}

	IC CBoneMask operator&(const CBoneMask& o) const noexcept
	{
		return { { w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2], w[3] & o.w[3] } };
	}

	IC CBoneMask operator|(const CBoneMask& o) const noexcept
	{
		return { { w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3] } };
	}

	IC CBoneMask operator^(const CBoneMask& o) const noexcept
	{
		return { { w[0] ^ o.w[0], w[1] ^ o.w[1], w[2] ^ o.w[2], w[3] ^ o.w[3] } };
	}

	IC CBoneMask operator~() const noexcept
	{
		return { { ~w[0], ~w[1], ~w[2], ~w[3] } };
	}

	IC CBoneMask& operator&=(const CBoneMask& o) noexcept
	{
		w[0] &= o.w[0];
		w[1] &= o.w[1];
		w[2] &= o.w[2];
		w[3] &= o.w[3];
		return *this;
	}

	IC CBoneMask& operator|=(const CBoneMask& o) noexcept
	{
		w[0] |= o.w[0];
		w[1] |= o.w[1];
		w[2] |= o.w[2];
		w[3] |= o.w[3];
		return *this;
	}

	IC CBoneMask& operator^=(const CBoneMask& o) noexcept
	{
		w[0] ^= o.w[0];
		w[1] ^= o.w[1];
		w[2] ^= o.w[2];
		w[3] ^= o.w[3];
		return *this;
	}
};

static_assert(sizeof(CBoneMask) == 32, "CBoneMask must be 32 bytes");
static_assert(std::is_trivially_copyable_v<CBoneMask>, "CBoneMask must be trivially copyable");

// demonized: bitset flags for flag enums with more than 64 possible values
/* https://m-peko.github.io/craft-cpp/posts/different-ways-to-define-binary-flags/ */
template <typename EnumT>
class xr_bitsetflags {
	static_assert(std::is_enum_v<EnumT>, "xr_bitsetflags can only be specialized for enum types");

	using UnderlyingT = typename std::make_unsigned_t<typename std::underlying_type_t<EnumT>>;

public:
	IC xr_bitsetflags& set(EnumT e, bool value = true) noexcept {
		bits_.set(underlying(e), value);
		return *this;
	}

	IC xr_bitsetflags& reset(EnumT e) noexcept {
		set(e, false);
		return *this;
	}

	IC xr_bitsetflags& reset() noexcept {
		bits_.reset();
		return *this;
	}

	[[nodiscard]] IC bool all() const noexcept {
		return bits_.all();
	}

	[[nodiscard]] IC bool any() const noexcept {
		return bits_.any();
	}

	[[nodiscard]] IC bool none() const noexcept {
		return bits_.none();
	}

	[[nodiscard]] IC constexpr std::size_t size() const noexcept {
		return enum_size;
	}

	[[nodiscard]] IC std::size_t count() const noexcept {
		return bits_.count();
	}

	IC constexpr bool operator[](EnumT e) const {
		return bits_[underlying(e)];
	}

	IC constexpr BOOL test(EnumT e) const {
		return !!bits_[underlying(e)];
	}

	IC constexpr BOOL test(const std::size_t pos) const {
		return bits_.test(pos);
	}

	IC xr_bitsetflags& zero() noexcept
	{
		return reset();
	}

	IC xr_bitsetflags& set() noexcept
	{
		bits_.set();
		return *this;
	}

	IC xr_bitsetflags& one() noexcept
	{
		return set();
	}

	IC xr_bitsetflags& flip() noexcept
	{
		bits_.flip();
		return *this;
	}

	IC xr_bitsetflags& invert() noexcept
	{
		return flip();
	}

	IC std::map<std::string, bool> getBitsetAsMap() const {
		std::map<std::string, bool> result;
		for (std::size_t pos = 0; pos < enum_size; pos++)
		{
			EnumT value = magic_enum::enum_value<EnumT>(pos);
			std::string_view name = magic_enum::enum_name(value);
			BOOL r = test(pos);
			result.emplace(name, r);
		}
		return result;
	}

private:
	static constexpr UnderlyingT underlying(EnumT e) {
		return static_cast<UnderlyingT>(e);
	}

private:
	// Use magic_enum to get the enum size at compile time
	static constexpr std::size_t enum_size = magic_enum::enum_count<EnumT>();
	std::bitset<enum_size> bits_;
};

#endif //__FLAGS_H__
