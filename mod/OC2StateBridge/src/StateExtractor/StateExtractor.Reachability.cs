using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Per-chef live PhysX floor flood-fill reachability, portal routing, throw stand-point search, global travelator-aware Dijkstra pathfinder fallback, and monotonic ever_reach_core tracking.
    /// </summary>
    public static partial class StateExtractor
    {
        // ===================================================================================
        // v4.5 per-chef PHYSICAL REACHABILITY (live PhysX floor flood-fill every snapshot)
        // ===================================================================================
        // Tier-1 kitchens split dynamically (rapids rafts drift apart, balloon baskets undock,
        // mine floors crack). Unity's IHandlePickup/IHandlePlacement say an object is legal
        // regardless of distance, so v4.3/v4.4 offered INTERACT/WORK on targets across the gap:
        // the executor stalled, the stall-cooldown masked them, and 60-92% of Tier-1 steps ran
        // under cooldown masks. Now INTERACT/WORK require a reachable stand cell next to the
        // target and THROW_AT requires a reachable stand cell 1.2-4.4m away.
        // v4.6 physical reachability bounds (aligned with Overcooked! 2 native physics):
        //   - REACH_INTERACT_R = 1.95f: GetFacingGridOccupant allows 1.64m docked-shuttle interaction (s_balloon_2_2) + 0.6m cell quantization (hypot(0.6,1.8)=1.90m, still < 2.4m across any 1.2m counter/chasm)
        //   - REACH_THROW_MAX  = 7.60f: real throw parabola (v=18m/s, 12 deg) lands at ~6.8m counter / ~7.4m floor (s_rapids_2_1)
        private const float REACH_CELL = 0.6f;
        private const int REACH_MAX_CELLS = 3000;
        private const float REACH_INTERACT_R = 1.95f;
        private const float REACH_THROW_MIN = 1.2f;
        private const float REACH_THROW_MAX = 7.6f;
        private static bool _reachValid = false;
        private static readonly System.Collections.Generic.Dictionary<long, float>[] _reachCells =
            new System.Collections.Generic.Dictionary<long, float>[2]
            {
                new System.Collections.Generic.Dictionary<long, float>(1024),
                new System.Collections.Generic.Dictionary<long, float>(1024),
            };
        // First portal station index in `_v4Stations` required to reach each cell (-1 = directly walkable without portals).
        private static readonly System.Collections.Generic.Dictionary<long, int>[] _reachFirstPortal =
            new System.Collections.Generic.Dictionary<long, int>[2]
            {
                new System.Collections.Generic.Dictionary<long, int>(1024),
                new System.Collections.Generic.Dictionary<long, int>(1024),
            };
        // Live travelator velocity on reachable cells (only populated on travelator tiles; empty on normal kitchens).
        private static readonly System.Collections.Generic.Dictionary<long, Vector2>[] _reachTrav =
            new System.Collections.Generic.Dictionary<long, Vector2>[2]
            {
                new System.Collections.Generic.Dictionary<long, Vector2>(64),
                new System.Collections.Generic.Dictionary<long, Vector2>(64),
            };
        private static readonly int[] _reachAlias = new int[2] { 0, 1 };
        private static readonly System.Collections.Generic.Queue<long> _reachQ = new System.Collections.Generic.Queue<long>(1024);
        private static readonly System.Collections.Generic.Dictionary<long, float> _probeCache = new System.Collections.Generic.Dictionary<long, float>(4096);
        private static readonly System.Collections.Generic.Dictionary<long, Vector2> _probeTravCache = new System.Collections.Generic.Dictionary<long, Vector2>(256);
        private static readonly System.Collections.Generic.Dictionary<long, long> _reachParent = new System.Collections.Generic.Dictionary<long, long>(1024);
        private static readonly System.Collections.Generic.Dictionary<long, float> _reachCost = new System.Collections.Generic.Dictionary<long, float>(1024);
        private static readonly System.Collections.Generic.List<long> _reachOpen = new System.Collections.Generic.List<long>(256);
        private static readonly System.Collections.Generic.List<Vector3> _reachPathTmp = new System.Collections.Generic.List<Vector3>(128);
        public static int LastReachCells0;
        public static int LastReachCells1;
        public static float LastReachMs;

        private static long ReachKey(int gx, int gz)
        {
            return (((long)(gx + 1000000)) << 32) | (uint)(gz + 1000000);
        }


        private static bool IsRampStepPassable(int gx1, int gz1, float y1, int gx2, int gz2, float y2, int lm)
        {
            float dy = Mathf.Abs(y2 - y1);
            if (dy <= 0.65f) return true;
            if (dy > 0.92f) return false;
            // Steep staircase/arch (e.g. s_wizard_3_1 / s_wizard_3_2): allow up to 0.92m ONLY if the midpoint
            // has continuous floor cleanly bridging y1 and y2 (rejects vertical 1.0m retaining walls!).
            Vector3 mid = new Vector3((gx1 + gx2) * 0.5f * REACH_CELL, (y1 + y2) * 0.5f, (gz1 + gz2) * 0.5f * REACH_CELL);
            float midY;
            return HasExactFloorPoint(mid, (y1 + y2) * 0.5f, lm, out midY) &&
                   Mathf.Abs(midY - y1) <= 0.62f && Mathf.Abs(y2 - midY) <= 0.62f;
        }

        private static bool ProbeReachCell(int gx, int gz, float refY, int lm, int om, out float floorY, out Vector2 travVel)
        {
            int yb = Mathf.RoundToInt(refY * 2f);
            long ck = ReachKey(gx, gz) ^ ((long)(yb & 0xFF) << 56);
            float cached;
            if (_probeCache.TryGetValue(ck, out cached))
            {
                floorY = cached;
                if (!_probeTravCache.TryGetValue(ck, out travVel)) travVel = Vector2.zero;
                return !float.IsNaN(cached);
            }
            Vector3 worldPt = new Vector3(gx * REACH_CELL, refY, gz * REACH_CELL);
            byte fl = ProbeCellFast(worldPt, refY, lm, om, out floorY, out travVel);
            // Require exact floor (or narrow bridged seam) right under the cell center so SphereCast(0.24m)
            // never marks cliff-edge air cells (e.g. s_mine_4_3 bridge rim) as walkable waypoints!
            bool ok = ((fl & 1) != 0) && !IsPointOpenChasm(new Vector3(worldPt.x, floorY, worldPt.z), floorY, lm, om);
            _probeCache[ck] = ok ? floorY : float.NaN;
            if (ok && (fl & 16) != 0) _probeTravCache[ck] = travVel;
            return ok;
        }

        private static void ReachFlood(System.Collections.Generic.Dictionary<long, float> cells,
            System.Collections.Generic.Dictionary<long, int> firstPortals,
            System.Collections.Generic.Dictionary<long, Vector2> travMap,
            Vector3 seed, int firstPortalIdx, int lm, int om)
        {
            float snappedY;
            float seedY = TrySnapToFloor(seed, lm, out snappedY) ? snappedY : seed.y;
            int sx = Mathf.RoundToInt(seed.x / REACH_CELL);
            int sz = Mathf.RoundToInt(seed.z / REACH_CELL);
            long sk = ReachKey(sx, sz);
            if (cells.ContainsKey(sk)) return;
            cells[sk] = seedY;  // seed cell is always "reachable" (chef or portal exit stands above it)
            firstPortals[sk] = firstPortalIdx;
            float sFy; Vector2 sTv;
            if (ProbeReachCell(sx, sz, seedY, lm, om, out sFy, out sTv) && (sTv.x * sTv.x + sTv.y * sTv.y > 0.01f))
                travMap[sk] = sTv;
            _reachQ.Clear();
            _reachQ.Enqueue(sk);
            while (_reachQ.Count > 0 && cells.Count < REACH_MAX_CELLS)
            {
                long k = _reachQ.Dequeue();
                int gx = (int)((k >> 32) - 1000000);
                int gz = (int)((k & 0xFFFFFFFFL) - 1000000);
                float cy = cells[k];
                for (int d = 0; d < 4; d++)
                {
                    int nx = gx + (d == 0 ? 1 : (d == 1 ? -1 : 0));
                    int nz = gz + (d == 2 ? 1 : (d == 3 ? -1 : 0));
                    long nk = ReachKey(nx, nz);
                    if (cells.ContainsKey(nk)) continue;
                    float fy; Vector2 tv;
                    if (!ProbeReachCell(nx, nz, cy, lm, om, out fy, out tv)) continue;
                    if (!IsRampStepPassable(gx, gz, cy, nx, nz, fy, lm)) continue;
                    cells[nk] = fy;
                    firstPortals[nk] = firstPortalIdx;
                    if (tv.x * tv.x + tv.y * tv.y > 0.01f) travMap[nk] = tv;
                    _reachQ.Enqueue(nk);
                }
            }
        }

        private static bool CellsNearSigned(System.Collections.Generic.Dictionary<long, float> cells,
            System.Collections.Generic.Dictionary<long, int> firstPortals, bool directOnly,
            Vector3 p, float rMin, float rMax, float minDy, float maxDy, out long bestKey, bool checkChasm = false)
        {
            bestKey = -1L;
            int r = Mathf.CeilToInt(rMax / REACH_CELL);
            float rMin2 = rMin * rMin, rMax2 = rMax * rMax;
            int boxArea = (2 * r + 1) * (2 * r + 1);
            float bestD2 = 1e9f;
            int lm = 0, om = 0;
            if (checkChasm) GetPhysicsMasks(out lm, out om);
            if (boxArea > cells.Count)
            {
                foreach (var kv in cells)
                {
                    float dy = p.y - kv.Value;
                    if (dy < minDy || dy > maxDy) continue;
                    if (directOnly)
                    {
                        int fp;
                        if (firstPortals != null && firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                    }
                    int cgx = (int)((kv.Key >> 32) - 1000000);
                    int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                    float cx = cgx * REACH_CELL;
                    float cz = cgz * REACH_CELL;
                    float ex = cx - p.x;
                    float ez = cz - p.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 >= rMin2 && d2 <= rMax2 && d2 < bestD2)
                    {
                        if (checkChasm && d2 > 0.9025f && IsGoalAcrossOpenChasm(new Vector3(cx, kv.Value, cz), p, lm, om))
                            continue;
                        bestD2 = d2;
                        bestKey = kv.Key;
                    }
                }
                return bestKey != -1L;
            }
            int gx = Mathf.RoundToInt(p.x / REACH_CELL);
            int gz = Mathf.RoundToInt(p.z / REACH_CELL);
            for (int dx = -r; dx <= r; dx++)
            {
                for (int dz = -r; dz <= r; dz++)
                {
                    long k = ReachKey(gx + dx, gz + dz);
                    float fy;
                    if (!cells.TryGetValue(k, out fy)) continue;
                    float dy = p.y - fy;
                    if (dy < minDy || dy > maxDy) continue;
                    if (directOnly)
                    {
                        int fp;
                        if (firstPortals != null && firstPortals.TryGetValue(k, out fp) && fp != -1) continue;
                    }
                    float cx = (gx + dx) * REACH_CELL;
                    float cz = (gz + dz) * REACH_CELL;
                    float ex = cx - p.x;
                    float ez = cz - p.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 >= rMin2 && d2 <= rMax2 && d2 < bestD2)
                    {
                        if (checkChasm && d2 > 0.9025f && IsGoalAcrossOpenChasm(new Vector3(cx, fy, cz), p, lm, om))
                            continue;
                        bestD2 = d2;
                        bestKey = k;
                    }
                }
            }
            return bestKey != -1L;
        }

        private static bool HasClearPortalEntryFromCell(long cellKey, float cellY, Vector3 entry, int om)
        {
            int cgx = (int)((cellKey >> 32) - 1000000);
            int cgz = (int)((cellKey & 0xFFFFFFFFL) - 1000000);
            Vector3 cPos = new Vector3(cgx * REACH_CELL, cellY, cgz * REACH_CELL);
            Vector3 d = entry - cPos;
            d.y = 0f;
            float dist = d.magnitude;
            if (dist <= 0.35f) return true;
            // DistanceToSolidBarrier ignores Teleportal colliders (role bit 4) while blocking on real solid walls,
            // preventing wall-mounted exit-only portals (e.g. s_wizard_school_3_4 lower exit) from being marked walk-in!
            float wall = DistanceToSolidBarrier(cPos, d / dist, dist, cellY, om);
            return wall >= dist - 0.30f;
        }

        private static bool FindWalkablePortalEntryCell(System.Collections.Generic.Dictionary<long, float> cells,
            System.Collections.Generic.Dictionary<long, int> firstPortals, bool directOnly,
            Vector3 entry, int om, out long bestKey)
        {
            bestKey = -1L;
            const float rMax = 1.35f;
            const float rMax2 = rMax * rMax;
            const float minDy = -0.45f;
            const float maxDy = 1.45f;
            int r = Mathf.CeilToInt(rMax / REACH_CELL);
            int gx = Mathf.RoundToInt(entry.x / REACH_CELL);
            int gz = Mathf.RoundToInt(entry.z / REACH_CELL);
            float bestD2 = 1e9f;
            for (int dx = -r; dx <= r; dx++)
            {
                for (int dz = -r; dz <= r; dz++)
                {
                    long k = ReachKey(gx + dx, gz + dz);
                    float fy;
                    if (!cells.TryGetValue(k, out fy)) continue;
                    float dy = entry.y - fy;
                    if (dy < minDy || dy > maxDy) continue;
                    if (directOnly)
                    {
                        int fp;
                        if (firstPortals != null && firstPortals.TryGetValue(k, out fp) && fp != -1) continue;
                    }
                    float ex = (gx + dx) * REACH_CELL - entry.x;
                    float ez = (gz + dz) * REACH_CELL - entry.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 <= rMax2 && d2 < bestD2 && HasClearPortalEntryFromCell(k, fy, entry, om))
                    {
                        bestD2 = d2;
                        bestKey = k;
                    }
                }
            }
            return bestKey != -1L;
        }

        /// <summary>Flood-fill the walkable floor reachable by each chef (shared probe cache, floor-snapped player portals tracked).</summary>
        private static void ComputeReachability()
        {
            _reachValid = false;
            if (_players == null || _players.Length < 1) return;
            int lm, om;
            GetPhysicsMasks(out lm, out om);
            _probeCache.Clear();
            _probeTravCache.Clear();
            for (int ci = 0; ci < 2; ci++)
            {
                _reachCells[ci].Clear();
                _reachFirstPortal[ci].Clear();
                _reachTrav[ci].Clear();
                _reachAlias[ci] = ci;
                if (ci >= _players.Length || _players[ci] == null) continue;
                Vector3 pp = _players[ci].transform.position;
                long pKey = ReachKey(Mathf.RoundToInt(pp.x / REACH_CELL), Mathf.RoundToInt(pp.z / REACH_CELL));
                int fp0;
                if (ci == 1 && _reachCells[0].Count > 0 &&
                    _reachFirstPortal[0].TryGetValue(pKey, out fp0) && fp0 == -1)
                {
                    float fy0 = _reachCells[0][pKey];
                    if (Mathf.Abs(pp.y - fy0) <= 1.2f)
                    {
                        _reachAlias[1] = 0;  // same directly-walkable floor region: share flood fill & portal table
                        continue;
                    }
                }
                System.Collections.Generic.Dictionary<long, float> cells = _reachCells[ci];
                System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[ci];
                System.Collections.Generic.Dictionary<long, Vector2> travMap = _reachTrav[ci];
                ReachFlood(cells, firstPortals, travMap, pp, -1, lm, om);
                // Follow player teleportals (TeleportalPlayerSender) up to 4 hops, snapping exitPos to real floor!
                for (int hop = 0; hop < 4; hop++)
                {
                    bool grew = false;
                    for (int i = 0; i < _v4Stations.Count; i++)
                    {
                        CachedStationInfo st = _v4Stations[i];
                        if (st.Portal == null || !st.AcceptsPlayer || st.Portal.m_exitPortal == null || st.Go == null || !st.Go.activeInHierarchy) continue;
                        Vector3 entry = st.Portal.m_teleportPoint != null ? st.Portal.m_teleportPoint.position : st.Go.transform.position;
                        long nearKey;
                        if (!FindWalkablePortalEntryCell(cells, firstPortals, false, entry, om, out nearKey)) continue;
                        int nearFp = -1;
                        firstPortals.TryGetValue(nearKey, out nearFp);
                        int hopFirstPortal = (nearFp == -1) ? i : nearFp;
                        Teleportal exitTp = st.Portal.m_exitPortal.GetComponent<Teleportal>();
                        Vector3 exitPos = (exitTp != null && exitTp.m_teleportPoint != null) ? exitTp.m_teleportPoint.position : st.Portal.m_exitPortal.transform.position;
                        float snappedExitY;
                        if (TrySnapToFloor(exitPos, lm, out snappedExitY)) exitPos.y = snappedExitY;
                        long ek = ReachKey(Mathf.RoundToInt(exitPos.x / REACH_CELL), Mathf.RoundToInt(exitPos.z / REACH_CELL));
                        if (cells.ContainsKey(ek)) continue;
                        ReachFlood(cells, firstPortals, travMap, exitPos, hopFirstPortal, lm, om);
                        grew = true;
                    }
                    if (!grew) break;
                }
            }
            LastReachCells0 = _reachCells[_reachAlias[0]].Count;
            LastReachCells1 = _reachCells[_reachAlias[1]].Count;
            _reachValid = true;
        }

        public static bool HasTravelatorsFor(int ci)
        {
            if (ci < 0 || ci > 1) return false;
            return _reachTrav[_reachAlias[ci]].Count > 0;
        }

        /// <summary>Chef `ci` can walk cleanly into player portal `entry` (1.35m unobstructed doorway, single source of truth with ReachFlood & StepChef).</summary>
        public static bool IsPlayerPortalReachableFor(int ci, Vector3 entry, bool directOnly = false)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            if (cells.Count == 0) return true;
            int lm, om;
            GetPhysicsMasks(out lm, out om);
            long dummy;
            return FindWalkablePortalEntryCell(cells, _reachFirstPortal[al], directOnly, entry, om, out dummy);
        }

        /// <summary>Chef `ci` can stand next to `p` (INTERACT / WORK range, portal hops allowed when directOnly=false; rejects open chasms for ActionMasks/Executor parity).</summary>
        public static bool IsReachableFor(int ci, Vector3 p, bool directOnly = false, float minDy = -0.55f, float maxDy = 0.82f)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            if (cells.Count == 0) return true;
            long dummy;
            return CellsNearSigned(cells, _reachFirstPortal[al], directOnly, p, 0f, REACH_INTERACT_R, minDy, maxDy, out dummy, true);
        }

        /// <summary>If `goalPos` is reachable for chef `ci` ONLY via a player portal, returns the first portal's entry GameObject and teleport point.</summary>
        public static bool TryGetPortalToGoal(int ci, Vector3 goalPos, bool isPortalGoal, out GameObject portalGo, out Vector3 portalEntryPos)
        {
            portalGo = null;
            portalEntryPos = goalPos;
            if (ci < 0 || ci > 1) return false;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[al];
            if (cells.Count == 0) return false;
            float minDy = isPortalGoal ? -0.45f : -0.55f;
            float maxDy = isPortalGoal ? 1.45f : 0.82f;
            long directKey;
            if (CellsNearSigned(cells, firstPortals, true, goalPos, 0f, REACH_INTERACT_R, minDy, maxDy, out directKey))
                return false;  // Directly reachable on current floor without any portal!
            long portalKey;
            if (!CellsNearSigned(cells, firstPortals, false, goalPos, 0f, REACH_INTERACT_R, minDy, maxDy, out portalKey))
                return false;
            int pIdx;
            if (!firstPortals.TryGetValue(portalKey, out pIdx) || pIdx < 0 || pIdx >= _v4Stations.Count)
                return false;
            CachedStationInfo pst = _v4Stations[pIdx];
            if (pst.Go == null || pst.Portal == null || !pst.Go.activeInHierarchy) return false;
            portalGo = pst.Go;
            portalEntryPos = (pst.Portal.m_teleportPoint != null) ? pst.Portal.m_teleportPoint.position : pst.Go.transform.position;
            return true;
        }

        /// <summary>Chef `ci` can reach a directly-walkable stand cell 1.2-7.6m from `p` (THROW_AT range).</summary>
        public static bool IsThrowReachableFor(int ci, Vector3 p, float minDy = -0.55f, float maxDy = 1.35f)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            if (cells.Count == 0) return true;
            long dummy;
            return CellsNearSigned(cells, _reachFirstPortal[al], true, p, REACH_THROW_MIN, REACH_THROW_MAX, minDy, maxDy, out dummy);
        }

        /// <summary>
        /// Best throw stand point for chef `ci` among its directly-walkable reachable cells (last snapshot): 1.3-7.6m from the target,
        /// clear throw line of sight, strongly preferring bank cells within reliable parabola landing range (<=5.8m).
        /// Used by SkillExecutor THROW_AT navigation.
        /// </summary>
        public static bool TryFindThrowStand(int ci, Vector3 chefPos, Vector3 tgt, out Vector3 stand)
        {
            stand = tgt;
            if (ci < 0 || ci > 1) return false;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[al];
            if (cells.Count == 0) return false;
            int tom = GetThrowObstacleMask();
            System.Collections.Generic.List<KeyValuePairF> cands = new System.Collections.Generic.List<KeyValuePairF>(64);
            foreach (var kv in cells)
            {
                int fp;
                if (firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                float fy = kv.Value;
                float dy = tgt.y - fy;
                if (dy < -0.55f || dy > 1.35f) continue;
                int cgx = (int)((kv.Key >> 32) - 1000000);
                int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                Vector3 c = new Vector3(cgx * REACH_CELL, fy, cgz * REACH_CELL);
                float dT = new Vector2(c.x - tgt.x, c.z - tgt.z).magnitude;
                if (dT < 1.3f || dT > REACH_THROW_MAX) continue;
                float dChef = new Vector2(c.x - chefPos.x, c.z - chefPos.z).magnitude;
                // Prefer reliable landing distance (<=5.8m) so cross-river chefs walk to the bank before throwing!
                float rangePen = (dT > 5.8f) ? (1.0f + 1.8f * (dT - 5.8f)) : (0.25f * Mathf.Abs(dT - 3.0f));
                float cost = 0.55f * dChef + rangePen;
                cands.Add(new KeyValuePairF(cost, c));
            }
            if (cands.Count == 0) return false;
            cands.Sort(delegate (KeyValuePairF a, KeyValuePairF b) { return a.Cost.CompareTo(b.Cost); });
            int nCheck = Mathf.Min(cands.Count, 12);
            for (int i = 0; i < nCheck; i++)
            {
                Vector3 c = cands[i].Pos;
                Vector3 a = new Vector3(c.x, c.y + 1.45f, c.z);
                Vector3 b = new Vector3(tgt.x, tgt.y + 1.45f, tgt.z);
                Vector3 dvec = b - a;
                float dist = dvec.magnitude;
                if (dist < 0.9f || !Physics.Raycast(a, dvec / dist, Mathf.Max(dist - 0.85f, 0.01f), tom, QueryTriggerInteraction.Ignore))
                {
                    stand = c;
                    return true;
                }
            }
            stand = cands[0].Pos;
            return true;
        }

        /// <summary>
        /// Zero-PhysX global pathfinder over the last snapshot's directly-walkable `_reachCells` graph
        /// (handles long detours, multi-story staircases, and upstream-penalized fast travelator loops!).
        /// </summary>
        public static bool TryPlanReachPath(int ci, Vector3 startPos, Vector3 goalPos, bool walkOntoGoal, Vector3[] outWaypoints, out int outCount)
        {
            outCount = 0;
            if (ci < 0 || ci > 1 || outWaypoints == null || outWaypoints.Length == 0) return false;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            System.Collections.Generic.Dictionary<long, int> firstPortals = _reachFirstPortal[al];
            System.Collections.Generic.Dictionary<long, Vector2> travMap = _reachTrav[al];
            if (cells.Count == 0) return false;

            long startKey = ReachKey(Mathf.RoundToInt(startPos.x / REACH_CELL), Mathf.RoundToInt(startPos.z / REACH_CELL));
            int sfp;
            if (!cells.ContainsKey(startKey) || (firstPortals.TryGetValue(startKey, out sfp) && sfp != -1))
            {
                float bestS = 1e9f;
                bool foundS = false;
                foreach (var kv in cells)
                {
                    int fp;
                    if (firstPortals.TryGetValue(kv.Key, out fp) && fp != -1) continue;
                    if (Mathf.Abs(kv.Value - startPos.y) > 1.35f) continue;
                    int cgx = (int)((kv.Key >> 32) - 1000000);
                    int cgz = (int)((kv.Key & 0xFFFFFFFFL) - 1000000);
                    float d2 = (cgx * REACH_CELL - startPos.x) * (cgx * REACH_CELL - startPos.x)
                             + (cgz * REACH_CELL - startPos.z) * (cgz * REACH_CELL - startPos.z);
                    if (d2 < bestS) { bestS = d2; startKey = kv.Key; foundS = true; }
                }
                if (!foundS || bestS > 2.25f) return false;
            }

            float minDy = walkOntoGoal ? -0.45f : -0.55f;
            float maxDy = walkOntoGoal ? 1.45f : 0.82f;
            float tightR = walkOntoGoal ? 0.70f : 1.35f;
            float maxR = walkOntoGoal ? 1.35f : REACH_INTERACT_R;
            long bestGoal = -1L;
            float bestGoalCost = 1e9f;
            float bestGoalDist = 1e9f;
            bool foundTight = false;

            int lmR, omR;
            GetPhysicsMasks(out lmR, out omR);

            bool hasTrav = (travMap.Count > 0);
            _reachParent.Clear();
            _reachParent[startKey] = -1L;

            // Unified zero-PhysX Dijkstra over directly-walkable `_reachCells` with pure-geometry boundary clearance
            // margin (stays centered on narrow bridges/corridors instead of hugging cliff rims -> eliminates CliffGuard
            // corner bounce on e.g. s_space_6_2!) plus physical travelator direction costs on belt maps.
            _reachCost.Clear();
            _reachOpen.Clear();
            _reachCost[startKey] = 0f;
            _reachOpen.Add(startKey);
            while (_reachOpen.Count > 0)
            {
                int bestIdx = 0;
                float curCost = _reachCost[_reachOpen[0]];
                for (int oi = 1; oi < _reachOpen.Count; oi++)
                {
                    float oc = _reachCost[_reachOpen[oi]];
                    if (oc < curCost) { curCost = oc; bestIdx = oi; }
                }
                long k = _reachOpen[bestIdx];
                _reachOpen[bestIdx] = _reachOpen[_reachOpen.Count - 1];
                _reachOpen.RemoveAt(_reachOpen.Count - 1);
                if (foundTight && curCost >= bestGoalCost) break;

                int gx = (int)((k >> 32) - 1000000);
                int gz = (int)((k & 0xFFFFFFFFL) - 1000000);
                float cy = cells[k];
                float wx = gx * REACH_CELL;
                float wz = gz * REACH_CELL;
                float dyG = goalPos.y - cy;
                float dG = Mathf.Sqrt((wx - goalPos.x) * (wx - goalPos.x) + (wz - goalPos.z) * (wz - goalPos.z));
                if (dyG >= minDy && dyG <= maxDy && dG <= maxR)
                {
                    bool acrossChasm = (!walkOntoGoal && IsGoalAcrossOpenChasm(new Vector3(wx, cy, wz), goalPos, lmR, omR));
                    if (!acrossChasm)
                    {
                        if (dG <= tightR && curCost < bestGoalCost)
                        {
                            bestGoal = k;
                            bestGoalCost = curCost;
                            foundTight = true;
                            continue;
                        }
                        if (!foundTight && (curCost + dG) < bestGoalDist)
                        {
                            bestGoalDist = curCost + dG;
                            bestGoal = k;
                        }
                    }
                }

                Vector2 tv = Vector2.zero;
                bool cellHasTrav = hasTrav && travMap.TryGetValue(k, out tv);
                for (int d = 0; d < 4; d++)
                {
                    int ddx = (d == 0 ? 1 : (d == 1 ? -1 : 0));
                    int ddz = (d == 2 ? 1 : (d == 3 ? -1 : 0));
                    int nx = gx + ddx;
                    int nz = gz + ddz;
                    long nk = ReachKey(nx, nz);
                    float nfy;
                    if (!cells.TryGetValue(nk, out nfy)) continue;
                    int nfp;
                    if (firstPortals.TryGetValue(nk, out nfp) && nfp != -1) continue;
                    if (Mathf.Abs(nfy - cy) > 0.92f) continue;
                    float stepCost = 1.0f;
                    if (cellHasTrav)
                    {
                        float vAlong = ddx * tv.x + ddz * tv.y;
                        if (vAlong < -2.0f) stepCost = 6.0f;
                        else if (vAlong > 2.0f) stepCost = 0.6f;
                    }
                    // Pure-geometry interior clearance margin (zero PhysX): penalize cells bordering missing floor/wall cells.
                    int miss4 = 0;
                    if (!cells.ContainsKey(ReachKey(nx + 1, nz))) miss4++;
                    if (!cells.ContainsKey(ReachKey(nx - 1, nz))) miss4++;
                    if (!cells.ContainsKey(ReachKey(nx, nz + 1))) miss4++;
                    if (!cells.ContainsKey(ReachKey(nx, nz - 1))) miss4++;
                    if (miss4 > 0) stepCost += 0.85f * miss4;
                    int missDiag = 0;
                    if (!cells.ContainsKey(ReachKey(nx + 1, nz + 1))) missDiag++;
                    if (!cells.ContainsKey(ReachKey(nx + 1, nz - 1))) missDiag++;
                    if (!cells.ContainsKey(ReachKey(nx - 1, nz + 1))) missDiag++;
                    if (!cells.ContainsKey(ReachKey(nx - 1, nz - 1))) missDiag++;
                    if (missDiag > 0) stepCost += 0.20f * missDiag;

                    float nextCost = curCost + stepCost;
                    float prevCost;
                    if (!_reachCost.TryGetValue(nk, out prevCost) || nextCost < prevCost)
                    {
                        _reachCost[nk] = nextCost;
                        _reachParent[nk] = k;
                        _reachOpen.Add(nk);
                    }
                }
            }

            if (bestGoal == -1L || bestGoal == startKey) return false;

            _reachPathTmp.Clear();
            long trace = bestGoal;
            int guard = 0;
            while (trace != -1L && trace != startKey && guard++ < 512)
            {
                int tx = (int)((trace >> 32) - 1000000);
                int tz = (int)((trace & 0xFFFFFFFFL) - 1000000);
                float ty = cells[trace];
                _reachPathTmp.Add(new Vector3(tx * REACH_CELL, ty, tz * REACH_CELL));
                long par;
                if (!_reachParent.TryGetValue(trace, out par)) break;
                trace = par;
            }
            if (_reachPathTmp.Count == 0) return false;
            _reachPathTmp.Reverse();

            // Corner-preserving path compression: always retain every direction-change corner so narrow
            // 1-tile bridges (e.g. s_mine_4_3) are never cut diagonally across adjacent chasm corners!
            int nOut = 0;
            int count = _reachPathTmp.Count;
            if (count <= outWaypoints.Length)
            {
                for (int i = 0; i < count; i++) outWaypoints[nOut++] = _reachPathTmp[i];
            }
            else
            {
                int lastKept = -1;
                for (int i = 0; i < count && nOut < outWaypoints.Length - 1; i++)
                {
                    bool isCorner = (i == 0 || i == count - 1);
                    if (!isCorner)
                    {
                        Vector3 dPrev = _reachPathTmp[i] - _reachPathTmp[i - 1];
                        Vector3 dNext = _reachPathTmp[i + 1] - _reachPathTmp[i];
                        if (Mathf.Abs(dPrev.x - dNext.x) > 0.05f || Mathf.Abs(dPrev.z - dNext.z) > 0.05f || Mathf.Abs(dPrev.y - dNext.y) > 0.15f)
                            isCorner = true;
                    }
                    if (isCorner || (i - lastKept) >= 3)
                    {
                        outWaypoints[nOut++] = _reachPathTmp[i];
                        lastKept = i;
                    }
                }
                Vector3 lastPt = _reachPathTmp[count - 1];
                if (nOut == 0 || (outWaypoints[nOut - 1] - lastPt).sqrMagnitude > 0.01f)
                    outWaypoints[nOut++] = lastPt;
            }
            outCount = nOut;
            return nOut > 0;
        }

        private struct KeyValuePairF
        {
            public float Cost;
            public Vector3 Pos;
            public KeyValuePairF(float cost, Vector3 pos) { Cost = cost; Pos = pos; }
        }


        private static void UpdateEverReachCore()
        {
            if (!_reachValid) return;
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null || !st.Go.activeInHierarchy || st.IsLift) continue;
                if (st.Kind == "counter" || st.Kind == "conveyor") continue;
                bool isPt = (st.Portal != null);
                Vector3 tp = (st.Portal != null && st.Portal.m_teleportPoint != null)
                    ? st.Portal.m_teleportPoint.position
                    : st.Go.transform.position;
                float maxDy = isPt ? 1.45f : 0.82f;
                bool r0 = (isPt && st.AcceptsPlayer) ? IsPlayerPortalReachableFor(0, tp, true) : IsReachableFor(0, tp, isPt, -0.55f, maxDy);
                bool r1 = (isPt && st.AcceptsPlayer) ? IsPlayerPortalReachableFor(1, tp, true) : IsReachableFor(1, tp, isPt, -0.55f, maxDy);
                if (r0)
                {
                    _everReachCore0.Add(st.Id);
                    _everReachCoreUnion.Add(st.Id);
                }
                if (r1)
                {
                    _everReachCore1.Add(st.Id);
                    _everReachCoreUnion.Add(st.Id);
                }
            }
            int both = 0;
            foreach (int sid in _everReachCore0)
            {
                if (_everReachCore1.Contains(sid)) both++;
            }
            if (both > _everReachBothCount) _everReachBothCount = both;
        }

        /// <summary>
        /// True while a chef is falling into a chasm / void or waiting far below the floor for the native
        /// PlayerRespawnBehaviour to teleport it back. Such a chef cannot act: the SkillExecutor must treat it
        /// as a passive WAIT (never early-stopping the shared 2-chef macro step) and Python masks it to WAIT.
        /// </summary>
    }
}
