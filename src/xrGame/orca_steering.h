#pragma once

#ifdef ORCA_STANDALONE_TEST
#include <cmath>
#include <cstdint>
#include <algorithm>
using u32 = uint32_t;
using BOOL = int;
#ifndef TRUE
#define TRUE 1
#endif
#ifndef FALSE
#define FALSE 0
#endif
struct Fvector2
{
	float x, y;
	Fvector2& set(float _x, float _y) { x = _x; y = _y; return *this; }
	float dotproduct(const Fvector2& v) const { return x * v.x + y * v.y; }
	float square_magnitude() const { return x * x + y * y; }
	float magnitude() const { return std::sqrt(x * x + y * y); }
};
template <typename T> inline T _min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T _max(T a, T b) { return a > b ? a : b; }
inline float _abs(float x) { return std::fabs(x); }
inline float _sqrt(float x) { return std::sqrt(x); }
#endif

extern BOOL g_ai_orca_steering;

#ifndef ORCA_STANDALONE_TEST
class CLevelGraph;
class CRestrictedObject;
#endif

namespace orca
{
	constexpr int MAX_WALL_LINES = 24;
	constexpr int MAX_NEIGHBORS = 16;
	constexpr int MAX_ORCA_LINES = 64;

	constexpr float DEFAULT_AGENT_HORIZON = 1.6f;
	constexpr float DEFAULT_WALL_HORIZON = 0.7f;
	constexpr float VERTICAL_FILTER_MAX_DY = 1.6f;

	// Feasible half-plane iff (v - point) . normal >= 0.
	// Tangent direction dir = (normal.y, -normal.x) satisfies det(dir, v - point) == (v - point) . normal.
	struct SOrcaLine
	{
		Fvector2 point;
		Fvector2 normal;
	};

	struct SOrcaNeighbor
	{
		Fvector2 pos;
		Fvector2 vel;
		float radius;
		float weight;
		u32 id;
	};

	bool linear_program1(const SOrcaLine* lines, int line_no, float radius,
	                     const Fvector2& opt_vel, bool direction_opt, Fvector2& result);
	int linear_program2(const SOrcaLine* lines, int num_lines, float radius,
	                    const Fvector2& opt_vel, bool direction_opt, Fvector2& result);
	void linear_program3(const SOrcaLine* lines, int num_lines, int num_obst_lines,
	                     int begin_line, float radius, Fvector2& result);

	void AddWallHalfPlane(SOrcaLine* lines, int& num_lines, int max_lines,
	                      const Fvector2& normal, float min_vn);

	bool AddAgentOrcaLine(const Fvector2& pos_i, const Fvector2& vel_i, float r_i, u32 self_id,
	                      const SOrcaNeighbor& nb, float time_horizon, float time_delta,
	                      SOrcaLine& out_line);

	Fvector2 ComputeOrcaVelocity(const Fvector2& self_pos, const Fvector2& self_vel,
	                             float self_radius, u32 self_id,
	                             const Fvector2& pref_vel, float max_speed,
	                             const SOrcaLine* wall_lines, int num_wall_lines,
	                             const SOrcaNeighbor* neighbors, int num_neighbors,
	                             float time_delta,
	                             float time_horizon = DEFAULT_AGENT_HORIZON);

	inline bool PassesVerticalFilter(float self_y, float other_y)
	{
		return _abs(other_y - self_y) <= VERTICAL_FILTER_MAX_DY;
	}

#ifndef ORCA_STANDALONE_TEST
	int CollectWallHalfPlanes(const CLevelGraph& graph,
	                          const CRestrictedObject& restrictions,
	                          u32 cur_vid, const Fvector& start_pos,
	                          float r_self, float max_speed,
	                          SOrcaLine* out_lines, int max_lines = MAX_WALL_LINES,
	                          float time_horizon_walls = DEFAULT_WALL_HORIZON);
#endif
}
