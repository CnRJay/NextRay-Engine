////////////////////////////////////////////////////////////////////////////
//	Module 		: id_generator.h
//	Created 	: 28.08.2003
//  Modified 	: 28.08.2003
//	Author		: Dmitriy Iassenev and Oles' Shyshkovtsov
//	Description : ID generation class template
////////////////////////////////////////////////////////////////////////////

#pragma once

template <
	typename TIME_ID,
	typename TYPE_ID,
	typename VALUE_ID,
	typename BLOCK_ID,
	typename CHUNK_ID,
	VALUE_ID tMinValue,
	VALUE_ID tMaxValue,
	CHUNK_ID tBlockSize,
	VALUE_ID tInvalidValueID = tMaxValue,
	TIME_ID tStartTime = 0>
class CID_Generator
{
private:
	struct SID_Block
	{
		CHUNK_ID m_tCount;
		TIME_ID m_tTimeID;
		TYPE_ID m_tpIDs[tBlockSize];

		IC SID_Block() : m_tCount(0)
		{
		}

		IC bool operator<(const SID_Block& b) const
		{
			return (m_tCount && ((m_tTimeID < b.m_tTimeID) || !b.m_tCount));
		}
	};

private:
	enum
	{
		m_tBlockCount = u32(tMaxValue - tMinValue) / tBlockSize + 1,
		m_tLegacyBlockCount = (u32(tMaxValue) > 0xFFFFu && u32(tMinValue) <= 0xFFFFu)
			? ((0xFFFFu - u32(tMinValue)) / tBlockSize + 1)
			: m_tBlockCount,
	};

private:
	u32 m_available_count;
	u32 m_allocated_count;
	u32 m_high_water_id;
	u32 m_high_allocated_count;
	xr_vector<SID_Block> m_tppBlocks;

private:
	IC BLOCK_ID tfGetBlockByValue(VALUE_ID tValueID) const
	{
		BLOCK_ID l_tBlockID = BLOCK_ID((tValueID - tMinValue) / tBlockSize);
		R_ASSERT2(l_tBlockID < m_tBlockCount, "Requesting ID is invalid!");
		return (l_tBlockID);
	}

	IC VALUE_ID tfGetFromBlock(SID_Block& l_tID_Block, VALUE_ID tValueID)
	{
		VERIFY(l_tID_Block.m_tCount);
		BLOCK_ID l_tBlockID = BLOCK_ID(&l_tID_Block - m_tppBlocks.data());

		if (l_tID_Block.m_tCount == 1)
		{
			--m_available_count;
			VERIFY(m_available_count >= 0);
		}

		VALUE_ID result;
		if (tInvalidValueID == tValueID)
		{
			result = VALUE_ID(l_tID_Block.m_tpIDs[--l_tID_Block.m_tCount]) + VALUE_ID(l_tBlockID) * tBlockSize + tMinValue;
		}
		else
		{
			TYPE_ID* l_tpBlockID = std::find(l_tID_Block.m_tpIDs, l_tID_Block.m_tpIDs + l_tID_Block.m_tCount,
			                                 TYPE_ID((tValueID - tMinValue) % tBlockSize));
			R_ASSERT2(l_tID_Block.m_tpIDs + l_tID_Block.m_tCount != l_tpBlockID, "Requesting ID has already been used!");
			*l_tpBlockID = *(l_tID_Block.m_tpIDs + --l_tID_Block.m_tCount);
			result = tValueID;
		}

		++m_allocated_count;
		if (result > m_high_water_id)
			m_high_water_id = result;
		if (result > 0xFFFFu)
			++m_high_allocated_count;
		return result;
	}

public:
	IC CID_Generator()
	{
		reset();
	}

	IC void reset()
	{
		m_tppBlocks.assign(m_tBlockCount, SID_Block());
		m_available_count = 0;
		m_allocated_count = 0;
		m_high_water_id = 0;
		m_high_allocated_count = 0;

		for (VALUE_ID i = tMinValue; ; ++i)
		{
			if (i != tInvalidValueID)
				vfFreeID_Internal(i, tStartTime);
			if (i >= tMaxValue)
				break;
		}
		VERIFY(m_available_count == m_tBlockCount);
		for (u32 j = 0; j < m_tBlockCount; ++j)
			std::reverse(m_tppBlocks[j].m_tpIDs, m_tppBlocks[j].m_tpIDs + m_tppBlocks[j].m_tCount);
	}

	IC u32 free_count() const
	{
		u32 result = 0;
		for (u32 j = 0; j < m_tBlockCount; ++j)
			result += m_tppBlocks[j].m_tCount;
		return (result);
	}

	IC VALUE_ID tfGetID(VALUE_ID tValueID = tInvalidValueID, TIME_ID tCurrentTime = tStartTime, TIME_ID tReuseCooldown = 0)
	{
		if (tValueID == VALUE_ID(-1))
			tValueID = tInvalidValueID;

		if (tInvalidValueID != tValueID)
			return (tfGetFromBlock(m_tppBlocks[tfGetBlockByValue(tValueID)], tValueID));

		R_ASSERT2(m_available_count, "Not enough IDs");
		SID_Block* begin = m_tppBlocks.data();
		SID_Block* legacy_end = begin + m_tLegacyBlockCount;
		SID_Block* end = begin + m_tBlockCount;

		// Scan legacy 16 bit blocks for smallest m_tTimeID where tReuseCooldown == 0 or block.m_timeID == tStartTime or (tCurrentTime -block.m_tTimeId) => tReuseCooldown
		SID_Block* best_ready = nullptr;
		SID_Block* best_fallback = nullptr;
		for (SID_Block* block = begin; block != legacy_end; ++block) {
			if (block->m_tCount == 0) continue;
			if (tReuseCooldown == 0 || block->m_tTimeID == tStartTime || TIME_ID(tCurrentTime - block->m_tTimeID) >= tReuseCooldown) {
				if (!best_ready || block->m_tTimeID < best_ready->m_tTimeID) {
					best_ready = block;
				}
			}
			if (!best_fallback || block->m_tTimeID < best_fallback->m_tTimeID) {
				best_fallback = block;
			}
		}

		if (best_ready) { return tfGetFromBlock(*best_ready, tValueID); }
		SID_Block* I = std::min_element(legacy_end, end);
		if (I != end && I->m_tCount > 0) {
			return tfGetFromBlock(*I, tValueID);
		}
		VERIFY(best_fallback != nullptr && best_fallback->m_tCount > 0);
		return (tfGetFromBlock(*best_fallback, tValueID));
	}

private:
	IC void vfFreeID_Internal(VALUE_ID tValueID, TIME_ID tTimeID, bool update_time = true)
	{
		BLOCK_ID l_tBlockID = tfGetBlockByValue(tValueID);
		SID_Block& l_tID_Block = m_tppBlocks[l_tBlockID];

		VERIFY(l_tID_Block.m_tCount < tBlockSize);

		if (!l_tID_Block.m_tCount)
		{
			++m_available_count;
			VERIFY(m_available_count <= m_tBlockCount);
		}

#ifdef DEBUG
		TYPE_ID* l_tpBlockID = std::find(l_tID_Block.m_tpIDs, l_tID_Block.m_tpIDs + l_tID_Block.m_tCount,
		                                 TYPE_ID((tValueID - tMinValue) % tBlockSize));
		VERIFY(l_tpBlockID == l_tID_Block.m_tpIDs + l_tID_Block.m_tCount);
#endif
		l_tID_Block.m_tpIDs[l_tID_Block.m_tCount++] = TYPE_ID((tValueID - tMinValue) % tBlockSize);
		if (update_time)
			l_tID_Block.m_tTimeID = tTimeID;
	}

public:
	IC void vfFreeID(VALUE_ID tValueID, TIME_ID tTimeID, bool update_time = true)
	{
		if (tValueID == tInvalidValueID || tValueID == VALUE_ID(-1))
			return;
		vfFreeID_Internal(tValueID, tTimeID, update_time);
		if (m_allocated_count > 0)
			--m_allocated_count;
		if (tValueID > 0xFFFFu && m_high_allocated_count > 0)
			--m_high_allocated_count;
	}

	IC void vfFreeID_PreserveTime(VALUE_ID tValueID)
	{
		vfFreeID(tValueID, tStartTime, false);
	}

	IC u32 allocated_count() const { return m_allocated_count; }
	IC u32 high_water_id() const { return m_high_water_id; }
	IC u32 high_allocated_count() const { return m_high_allocated_count; }
	IC u32 max_capacity() const
	{
		u32 total = u32(tMaxValue - tMinValue) + 1u;
		if (tInvalidValueID >= tMinValue && tInvalidValueID <= tMaxValue)
			--total;
		return total;
	}
};
