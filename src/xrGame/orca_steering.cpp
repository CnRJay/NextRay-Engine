#include "stdafx.h"
#ifndef ORCA_STANDALONE_TEST
#include "level_graph.h"
#include "restricted_object.h"
#endif

#include "orca_steering.h"
#include <cmath>

BOOL g_ai_orca_steering = TRUE;

namespace orca
{
	static constexpr float kOrcaEps = 1e-5f;

	static inline Fvector2 tangent_dir(const Fvector2& normal)
	{
		Fvector2 d;
		d.set(normal.y, -normal.x);
		return d;
	}

	static inline float det2(const Fvector2& a, const Fvector2& b)
	{
		return a.x * b.y - a.y * b.x;
	}

	static inline float dot2(const Fvector2& a, const Fvector2& b)
	{
		return a.x * b.x + a.y * b.y;
	}

	static inline Fvector2 sub2(const Fvector2& a, const Fvector2& b)
	{
		Fvector2 r;
		r.set(a.x - b.x, a.y - b.y);
		return r;
	}

	static inline Fvector2 add2(const Fvector2& a, const Fvector2& b)
	{
		Fvector2 r;
		r.set(a.x + b.x, a.y + b.y);
		return r;
	}

	static inline Fvector2 mul2(const Fvector2& a, float s)
	{
		Fvector2 r;
		r.set(a.x * s, a.y * s);
		return r;
	}

	bool linear_program1(const SOrcaLine* lines, int line_no, float radius,
	                     const Fvector2& opt_vel, bool direction_opt, Fvector2& result)
	{
		const Fvector2& p = lines[line_no].point;
		const Fvector2& n = lines[line_no].normal;
		const Fvector2 d = tangent_dir(n);

		const float dot_pd = dot2(p, d);
		const float discriminant = dot_pd * dot_pd + radius * radius - dot2(p, p);
		if (discriminant < 0.0f)
			return false;

		const float sqrt_disc = _sqrt(discriminant);
		float t_left = -dot_pd - sqrt_disc;
		float t_right = -dot_pd + sqrt_disc;

		for (int i = 0; i < line_no; ++i)
		{
			const Fvector2& pi = lines[i].point;
			const Fvector2& ni = lines[i].normal;
			// Require (p + t * d - pi) . ni >= 0  <=>  (d . ni) * t >= (pi - p) . ni
			const float denom = dot2(d, ni);
			const float numer = dot2(sub2(pi, p), ni);

			if (_abs(denom) <= kOrcaEps)
			{
				if (numer > 0.0f)
					return false;
				continue;
			}

			const float t = numer / denom;
			if (denom > 0.0f)
				t_left = _max(t_left, t);
			else
				t_right = _min(t_right, t);

			if (t_left > t_right)
				return false;
		}

		if (direction_opt)
		{
			if (dot2(d, opt_vel) > 0.0f)
				result = add2(p, mul2(d, t_right));
			else
				result = add2(p, mul2(d, t_left));
		}
		else
		{
			float t = dot2(d, sub2(opt_vel, p));
			if (t < t_left)
				t = t_left;
			else if (t > t_right)
				t = t_right;
			result = add2(p, mul2(d, t));
		}

		return true;
	}

	int linear_program2(const SOrcaLine* lines, int num_lines, float radius,
	                    const Fvector2& opt_vel, bool direction_opt, Fvector2& result)
	{
		if (direction_opt)
		{
			result = mul2(opt_vel, radius);
		}
		else if (opt_vel.square_magnitude() > radius * radius)
		{
			const float mag = opt_vel.magnitude();
			result = (mag > kOrcaEps) ? mul2(opt_vel, radius / mag) : Fvector2{ 0.f, 0.f };
		}
		else
		{
			result = opt_vel;
		}

		for (int i = 0; i < num_lines; ++i)
		{
			const float signed_dist = dot2(sub2(result, lines[i].point), lines[i].normal);
			if (signed_dist < 0.0f)
			{
				const Fvector2 temp_result = result;
				if (!linear_program1(lines, i, radius, opt_vel, direction_opt, result))
				{
					result = temp_result;
					return i;
				}
			}
		}

		return num_lines;
	}

	void linear_program3(const SOrcaLine* lines, int num_lines, int num_obst_lines,
	                     int begin_line, float radius, Fvector2& result)
	{
		const int hard_obst = _min(num_obst_lines, begin_line);
		float distance = 0.0f;

		for (int i = begin_line; i < num_lines; ++i)
		{
			const float viol = dot2(sub2(lines[i].point, result), lines[i].normal);
			if (viol <= distance)
				continue;

			SOrcaLine proj_lines[MAX_ORCA_LINES];
			int proj_count = 0;

			for (int k = 0; k < hard_obst && proj_count < MAX_ORCA_LINES; ++k)
				proj_lines[proj_count++] = lines[k];

			const Fvector2& pi = lines[i].point;
			const Fvector2& ni = lines[i].normal;
			const Fvector2 di = tangent_dir(ni);

			for (int j = hard_obst; j < i && proj_count < MAX_ORCA_LINES; ++j)
			{
				const Fvector2& pj = lines[j].point;
				const Fvector2& nj = lines[j].normal;

				// Bisector condition: pen_j(v) <= pen_i(v)
				// <=> (pj - v) . nj <= (pi - v) . ni
				// <=> v . (nj - ni) >= pj . nj - pi . ni
				const Fvector2 n_diff = sub2(nj, ni);
				const float n_diff_len = n_diff.magnitude();
				if (n_diff_len <= kOrcaEps)
				{
					// Parallel normals in the same direction (nj ~= ni): no relative bisector
					continue;
				}

				SOrcaLine bisector;
				const float denom = dot2(di, nj); // == -det(ni, nj)
				if (_abs(denom) <= kOrcaEps)
				{
					// Anti-parallel normals (nj ~= -ni): midpoint satisfies equal penetration
					bisector.point = mul2(add2(pi, pj), 0.5f);
				}
				else
				{
					// Exact intersection of boundary i and boundary j
					const float t = dot2(sub2(pj, pi), nj) / denom;
					bisector.point = add2(pi, mul2(di, t));
				}

				bisector.normal = mul2(n_diff, 1.0f / n_diff_len);
				proj_lines[proj_count++] = bisector;
			}

			const Fvector2 temp_result = result;
			if (linear_program2(proj_lines, proj_count, radius, ni, true, result) < proj_count)
			{
				// Keep previous feasible point on numerical tie
				result = temp_result;
			}

			distance = dot2(sub2(pi, result), ni);
		}
	}

	void AddWallHalfPlane(SOrcaLine* lines, int& num_lines, int max_lines,
	                      const Fvector2& normal, float min_vn)
	{
		if (!lines || max_lines <= 0)
			return;

		const float n_len = normal.magnitude();
		if (n_len <= kOrcaEps)
			return;

		const Fvector2 unit_n = mul2(normal, 1.0f / n_len);

		// Deduplicate parallel wall planes with the same normal: keep the stricter half-plane
		for (int i = 0; i < num_lines; ++i)
		{
			if (dot2(lines[i].normal, unit_n) > 0.995f)
			{
				const float existing_min_vn = dot2(lines[i].point, lines[i].normal);
				if (min_vn > existing_min_vn)
				{
					lines[i].normal = unit_n;
					lines[i].point = mul2(unit_n, min_vn);
				}
				return;
			}
		}

		if (num_lines >= max_lines)
			return;

		lines[num_lines].normal = unit_n;
		lines[num_lines].point = mul2(unit_n, min_vn);
		++num_lines;
	}

	bool AddAgentOrcaLine(const Fvector2& pos_i, const Fvector2& vel_i, float r_i, u32 self_id,
	                      const SOrcaNeighbor& nb, float time_horizon, float time_delta,
	                      SOrcaLine& out_line)
	{
		const Fvector2 rel_pos = sub2(nb.pos, pos_i);
		const Fvector2 rel_vel = sub2(vel_i, nb.vel);
		const float combined_r = r_i + nb.radius + 0.03f;
		const float combined_r_sq = combined_r * combined_r;
		const float dist_sq = rel_pos.square_magnitude();

		// Critical NaN/Deadlock guard for zero-distance overlap
		if (dist_sq < 1e-10f)
		{
			const float sign = (self_id < nb.id) ? 1.0f : -1.0f;
			const float inv_dt = 1.0f / _max(time_delta, 0.02f);
			const Fvector2 n = { sign, 0.0f };
			const Fvector2 u = mul2(n, combined_r * inv_dt - dot2(rel_vel, n));
			out_line.normal = n;
			out_line.point = add2(vel_i, mul2(u, nb.weight));
			return true;
		}

		Fvector2 u;
		Fvector2 n;

		if (dist_sq > combined_r_sq)
		{
			// Separated agents: use velocity obstacle truncated at time_horizon
			const float inv_t = 1.0f / _max(time_horizon, 0.05f);
			const Fvector2 w = sub2(rel_vel, mul2(rel_pos, inv_t));
			const float w_len_sq = w.square_magnitude();
			const float dot_prod = dot2(w, rel_pos);

			if (dot_prod < 0.0f && dot_prod * dot_prod > combined_r_sq * w_len_sq)
			{
				// Project onto cutoff circle
				const float w_len = _sqrt(w_len_sq);
				Fvector2 unit_w;
				if (w_len < kOrcaEps)
				{
					const float dist = _sqrt(dist_sq);
					unit_w.set(-rel_pos.x / dist, -rel_pos.y / dist);
				}
				else
				{
					unit_w = mul2(w, 1.0f / w_len);
				}
				n = unit_w;
				u = mul2(unit_w, combined_r * inv_t - w_len);
			}
			else
			{
				// Project onto left or right tangent leg
				const float leg = _sqrt(_max(0.0f, dist_sq - combined_r_sq));
				const float cross = det2(rel_pos, w);
				Fvector2 dir;

				if (cross > 0.0f)
				{
					// Left leg (CCW from rel_pos), outward normal is (-dir.y, dir.x)
					dir.set((rel_pos.x * leg - rel_pos.y * combined_r) / dist_sq,
					        (rel_pos.x * combined_r + rel_pos.y * leg) / dist_sq);
					n.set(-dir.y, dir.x);
				}
				else
				{
					// Right leg (CW from rel_pos), outward normal is (dir.y, -dir.x)
					dir.set((rel_pos.x * leg + rel_pos.y * combined_r) / dist_sq,
					        (-rel_pos.x * combined_r + rel_pos.y * leg) / dist_sq);
					n.set(dir.y, -dir.x);
				}

				const float proj = dot2(rel_vel, dir);
				u = sub2(mul2(dir, proj), rel_vel);
			}
		}
		else
		{
			// Touching or overlapping agents: resolve overlap within dt
			const float inv_dt = 1.0f / _max(time_delta, 0.02f);
			const Fvector2 w = sub2(rel_vel, mul2(rel_pos, inv_dt));
			const float w_len = w.magnitude();
			Fvector2 unit_w;
			if (w_len < kOrcaEps)
			{
				const float dist = _sqrt(dist_sq);
				unit_w.set(-rel_pos.x / dist, -rel_pos.y / dist);
			}
			else
			{
				unit_w = mul2(w, 1.0f / w_len);
			}
			n = unit_w;
			u = mul2(unit_w, combined_r * inv_dt - w_len);
		}

		out_line.normal = n;
		out_line.point = add2(vel_i, mul2(u, nb.weight));
		return true;
	}

	Fvector2 ComputeOrcaVelocity(const Fvector2& self_pos, const Fvector2& self_vel,
	                             float self_radius, u32 self_id,
	                             const Fvector2& pref_vel, float max_speed,
	                             const SOrcaLine* wall_lines, int num_wall_lines,
	                             const SOrcaNeighbor* neighbors, int num_neighbors,
	                             float time_delta,
	                             float time_horizon)
	{
		if (max_speed <= kOrcaEps)
			return Fvector2{ 0.f, 0.f };

		SOrcaLine lines[MAX_ORCA_LINES];
		int line_count = 0;

		const int clamped_walls = _min(_max(num_wall_lines, 0), MAX_WALL_LINES);
		for (int i = 0; i < clamped_walls && line_count < MAX_ORCA_LINES; ++i)
			lines[line_count++] = wall_lines[i];
		const int num_obst_lines = line_count;

		// Anti-head-on symmetry bias: add tiny consistent lateral nudge along (-rel_pos.y, rel_pos.x)
		Fvector2 biased_pref = pref_vel;
		const float pref_mag = pref_vel.magnitude();
		const int clamped_nbs = _min(_max(num_neighbors, 0), MAX_NEIGHBORS);

		if (pref_mag > 0.1f && clamped_nbs > 0 && neighbors)
		{
			float best_dist_sq = 16.0f;
			Fvector2 best_dir = { 0.f, 0.f };
			bool found_head_on = false;

			for (int i = 0; i < clamped_nbs; ++i)
			{
				const Fvector2 rel_pos = sub2(neighbors[i].pos, self_pos);
				const float d2 = rel_pos.square_magnitude();
				if (d2 < 1e-8f || d2 >= best_dist_sq)
					continue;

				const float d = _sqrt(d2);
				const Fvector2 dir = mul2(rel_pos, 1.0f / d);
				const float pref_align = dot2(pref_vel, dir) / pref_mag;
				if (pref_align <= 0.85f)
					continue;

				const Fvector2 rel_vel = sub2(self_vel, neighbors[i].vel);
				const Fvector2 closing = (rel_vel.square_magnitude() > 0.01f)
					? rel_vel
					: sub2(pref_vel, neighbors[i].vel);
				const float c_mag = closing.magnitude();
				if (c_mag > 0.1f && (dot2(closing, dir) / c_mag) > 0.90f)
				{
					best_dist_sq = d2;
					best_dir = dir;
					found_head_on = true;
				}
			}

			if (found_head_on)
			{
				const float nudge = 0.08f * max_speed;
				biased_pref.x += (-best_dir.y) * nudge;
				biased_pref.y += best_dir.x * nudge;
			}

			// Symmetric multi-agent convergence breaker: when 2+ closing neighbors ahead stall
			// forward progress on symmetric cutoff circles, bias consistently laterally so
			// converging crowds resolve cleanly instead of locking in a symmetric ring.
			if (clamped_nbs >= 2)
			{
				const Fvector2 pref_dir = mul2(pref_vel, 1.0f / pref_mag);
				const float fwd_speed = dot2(self_vel, pref_dir);
				if (fwd_speed < 0.55f * pref_mag)
				{
					int blocking_ahead = 0;
					for (int i = 0; i < clamped_nbs; ++i)
					{
						const Fvector2 rel_pos = sub2(neighbors[i].pos, self_pos);
						const float d2 = rel_pos.square_magnitude();
						if (d2 < 1e-8f || d2 >= 16.0f)
							continue;
						if (dot2(rel_pos, pref_dir) > 0.0f &&
							dot2(sub2(pref_vel, neighbors[i].vel), rel_pos) > 0.1f)
						{
							++blocking_ahead;
						}
					}
					if (blocking_ahead >= 2)
					{
						const float swirl = 0.55f * pref_mag;
						biased_pref.x += (-pref_dir.y) * swirl;
						biased_pref.y += pref_dir.x * swirl;
					}
				}
			}

			const float b_sq = biased_pref.square_magnitude();
			if (b_sq > max_speed * max_speed)
			{
				const float inv_b = max_speed / _sqrt(b_sq);
				biased_pref.x *= inv_b;
				biased_pref.y *= inv_b;
			}
		}

		// Pairwise agent ORCA half-planes
		if (neighbors)
		{
			for (int i = 0; i < clamped_nbs && line_count < MAX_ORCA_LINES; ++i)
			{
				SOrcaLine agent_line;
				if (AddAgentOrcaLine(self_pos, self_vel, self_radius, self_id,
				                     neighbors[i], time_horizon, time_delta, agent_line))
				{
					lines[line_count++] = agent_line;
				}
			}
		}

		Fvector2 result = { 0.f, 0.f };
		const int fail_line = linear_program2(lines, line_count, max_speed, biased_pref, false, result);
		if (fail_line < line_count)
			linear_program3(lines, line_count, num_obst_lines, fail_line, max_speed, result);

		if (!std::isfinite(result.x) || !std::isfinite(result.y))
			return Fvector2{ 0.f, 0.f };

		const float res_sq = result.square_magnitude();
		if (res_sq > max_speed * max_speed && res_sq > kOrcaEps * kOrcaEps)
		{
			const float inv_r = max_speed / _sqrt(res_sq);
			result.x *= inv_r;
			result.y *= inv_r;
		}

		return result;
	}

#ifndef ORCA_STANDALONE_TEST
	int CollectWallHalfPlanes(const CLevelGraph& graph,
	                          const CRestrictedObject& restrictions,
	                          u32 cur_vid, const Fvector& start_pos,
	                          float r_self, float max_speed,
	                          SOrcaLine* out_lines, int max_lines,
	                          float time_horizon_walls)
	{
		if (!graph.valid_vertex_id(cur_vid) || !out_lines || max_lines <= 0 || max_speed <= kOrcaEps)
			return 0;

		const float cell_size = graph.header().cell_size();
		const float half = cell_size * 0.5f;
		// Clamp r_wall <= 0.40 * cell_size (<= 0.28m on 0.7m cells) so single-cell doorways remain feasible
		const float r_wall = _min(r_self * 0.85f, cell_size * 0.40f);
		const float inv_tau = 1.0f / _max(time_horizon_walls, 0.1f);
		const float max_push = max_speed * 0.7f;
		const Fvector2 p0 = { start_pos.x, start_pos.z };

		// Inspect cur_vid + up to 4 valid linked neighbors (max 5 cells, stack-only)
		u32 cells[5];
		int back_dir[5];
		int num_cells = 0;
		cells[num_cells] = cur_vid;
		back_dir[num_cells] = -1;
		++num_cells;

		const CLevelGraph::CVertex* cur_v = graph.vertex(cur_vid);
		for (int d = 0; d < 4; ++d)
		{
			const u32 nb_id = cur_v->link(d);
			if (graph.valid_vertex_id(nb_id) && restrictions.accessible(nb_id))
			{
				bool dup = false;
				for (int k = 0; k < num_cells; ++k)
				{
					if (cells[k] == nb_id)
					{
						dup = true;
						break;
					}
				}
				if (!dup)
				{
					cells[num_cells] = nb_id;
					// Opposite link direction: 0(-X)<->2(+X), 1(+Z)<->3(-Z)
					back_dir[num_cells] = (d + 2) & 3;
					++num_cells;
				}
			}
		}

		// Verified X-Ray CLevelGraph::CVertex::link(0..3) geometry:
		// link(0) = -X (x = cx - half, inward n = (+1,  0))
		// link(1) = +Z (z = cz + half, inward n = ( 0, -1))
		// link(2) = +X (x = cx + half, inward n = (-1,  0))
		// link(3) = -Z (z = cz - half, inward n = ( 0, +1))
		static const float kEdgeOffX[4] = { -1.f,  0.f, +1.f,  0.f };
		static const float kEdgeOffZ[4] = {  0.f, +1.f,  0.f, -1.f };
		static const float kNormX[4]    = { +1.f,  0.f, -1.f,  0.f };
		static const float kNormZ[4]    = {  0.f, -1.f,  0.f, +1.f };

		int num_lines = 0;
		const float wall_cull_dist = r_wall + max_speed * time_horizon_walls + 0.1f;

		for (int c = 0; c < num_cells; ++c)
		{
			const u32 vid = cells[c];
			const CLevelGraph::CVertex* v = graph.vertex(vid);
			float cx = 0.f, cz = 0.f;
			graph.unpack_xz(*v, cx, cz);

			for (int d = 0; d < 4; ++d)
			{
				// Skip the back-edge toward cur_vid on neighbor cells so one-way drops/stairs
				// never emit an inverted wall plane pushing away from cur_vid.
				if (c > 0 && d == back_dir[c])
					continue;

				const float ex = cx + kEdgeOffX[d] * half;
				const float ez = cz + kEdgeOffZ[d] * half;

				const u32 nb_id = v->link(d);
				bool blocked = !graph.valid_vertex_id(nb_id) || !restrictions.accessible(nb_id);
				if (!blocked)
				{
					const float y0 = graph.vertex_plane_y(vid, ex, ez);
					const float y1 = graph.vertex_plane_y(nb_id, ex, ez);
					if (_abs(y1 - y0) > 0.75f)
						blocked = true;
				}
				if (!blocked)
					continue;

				const Fvector2 n = { kNormX[d], kNormZ[d] };
				const bool is_x_edge = (d == 0 || d == 2);
				const float coord_along = is_x_edge ? p0.y : p0.x;
				const float seg_min = (is_x_edge ? cz : cx) - half;
				const float seg_max = (is_x_edge ? cz : cx) + half;

				if (c == 0 || (coord_along >= seg_min - 1e-4f && coord_along <= seg_max + 1e-4f))
				{
					const float dist = (p0.x - ex) * n.x + (p0.y - ez) * n.y;
					if (dist < -0.15f || dist > wall_cull_dist)
						continue;

					float min_vn = (r_wall - dist) * inv_tau;
					if (min_vn > max_push)
						min_vn = max_push;
					AddWallHalfPlane(out_lines, num_lines, max_lines, n, min_vn);
				}
				else
				{
					// Corner endpoint on a neighbor cell (e.g., doorway jamb / L-corner):
					// avoid emitting an infinite axis-aligned wall across an open corridor.
					const float clamped_along = _min(_max(coord_along, seg_min), seg_max);
					const float qx = is_x_edge ? ex : clamped_along;
					const float qz = is_x_edge ? clamped_along : ez;
					const float dx = p0.x - qx;
					const float dz = p0.y - qz;
					const float d_sq = dx * dx + dz * dz;
					const float corner_reach = r_wall + 0.12f;
					if (d_sq > 1e-6f && d_sq < corner_reach * corner_reach)
					{
						const float dist = _sqrt(d_sq);
						const Fvector2 cn = { dx / dist, dz / dist };
						float min_vn = (r_wall - dist) * inv_tau;
						if (min_vn > max_push)
							min_vn = max_push;
						AddWallHalfPlane(out_lines, num_lines, max_lines, cn, min_vn);
					}
				}
			}
		}

		return num_lines;
	}
#endif
}
