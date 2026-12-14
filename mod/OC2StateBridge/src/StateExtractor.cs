using System;
using System.Collections;
using System.Reflection;
using System.Text;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace OC2StateBridge
{
    /// <summary>
    /// Builds the JSON state snapshot from live game objects.
    /// MUST be called from the Unity main thread only.
    ///
    /// Sources (verified against decompiled Assembly-CSharp):
    ///   players  : GameObject tag "Player" -> PlayerControls + IPlayerCarrier
    ///   grid     : GridManager.GetActive(0).GetGridLocationFromPos
    ///   cookers  : ServerCookingHandler.GetCookingHandlers()
    ///   orders   : ServerKitchenFlowControllerBase -> ServerTeamMonitor.OrdersController
    ///              (private m_activeOrders via reflection)
    ///   score    : ServerTeamMonitor.Score (TotalBaseScore + TotalTipsScore)
    ///   timer    : ServerKitchenFlowControllerBase.RoundTimer (TimeElapsed,
    ///              private m_timeLimit via reflection)
    /// </summary>
    public static class StateExtractor
    {
        private static GameObject[] _players = new GameObject[0];
        private static float _nextPlayerScan;
        private static GridManager _grid;
        private static float _nextGridScan;
        private static ServerCookingHandler[] _cookers = new ServerCookingHandler[0];
        private static float _nextCookerScan;
        private static ServerMixingHandler[] _mixers = new ServerMixingHandler[0];
        private static float _nextMixerScan;
        private static ServerWashingStation[] _sinks = new ServerWashingStation[0];
        private static float _nextSinkScan;
        private static PhysicalAttachment[] _items = new PhysicalAttachment[0];
        private static float _nextItemScan;
        private static int _seq;
        private static string _stationsJson = "{}";
        private static float _nextStationScan;
        private static string _levelInfoJson = "{}";
        private static float _nextLevelInfoScan;
        private static System.Collections.Generic.HashSet<int> _heldIds = new System.Collections.Generic.HashSet<int>();
        private static string _cachedScene = "";
        private static readonly System.Collections.Generic.Dictionary<Type, System.Collections.Generic.Dictionary<string, FieldInfo>> _fieldCache =
            new System.Collections.Generic.Dictionary<Type, System.Collections.Generic.Dictionary<string, FieldInfo>>();
        private static readonly System.Collections.Generic.Dictionary<Type, System.Collections.Generic.Dictionary<string, PropertyInfo>> _propCache =
            new System.Collections.Generic.Dictionary<Type, System.Collections.Generic.Dictionary<string, PropertyInfo>>();
        private static readonly StringBuilder _stateSb = new StringBuilder(32768);
        private static readonly StringBuilder _statusSb = new StringBuilder(512);

        // v4 zero-GC dynamic scene registries & PhysX NonAlloc scratch buffers
        private struct CachedStationInfo
        {
            public GameObject Go;
            public int Id;
            public ClientAttachStation AttachStation;
            public Teleportal Portal;
            public ServerConveyorStation Conveyor;
            public Terminal TerminalComp;
            public CookingStation CookerComp;
            public bool IsMixingStation;
            public bool IsSwitch;
            public bool IsCannon;
            public string Kind;
            public string Spawns;
            public bool Choppable;
            public bool Throwable;
            public bool IsPrep;
            public bool IsCookablePrep;
            public string CookerType;
            public bool IsDrying;
            public bool IsFlammable;
            public bool AcceptsPlayer;
            public bool AcceptsItem;
            public bool IsDyn;
            public bool IsLift;
            public Collider LiftCol;
        }
        private struct CachedPlatformInfo
        {
            public GameObject Go;
            public int Id;
            public string Name;
            public bool IsRotation;
            public Vector3 InitPos;
            public float InitRotY;
        }
        private static readonly System.Collections.Generic.List<CachedStationInfo> _v4Stations = new System.Collections.Generic.List<CachedStationInfo>(128);
        private static readonly System.Collections.Generic.Dictionary<int, Vector3> _v4StationInitPos = new System.Collections.Generic.Dictionary<int, Vector3>(128);
        private static readonly System.Collections.Generic.Dictionary<int, Vector3> _v4StationPrevPos = new System.Collections.Generic.Dictionary<int, Vector3>(128);
        private static readonly System.Collections.Generic.Dictionary<int, Vector2> _v4StationVel = new System.Collections.Generic.Dictionary<int, Vector2>(64);
        private static readonly System.Collections.Generic.HashSet<int> _v4StationDynNow = new System.Collections.Generic.HashSet<int>();
        private static float _v4MotionPrevTime = -1f;
        // Pure-physics automatic vertical elevator registry (station-less ground-layer slabs connecting 2+ station floors)
        private static readonly System.Collections.Generic.List<Collider> _v4LiftCandCols = new System.Collections.Generic.List<Collider>(64);
        private static readonly System.Collections.Generic.Dictionary<int, float> _v4LiftMinY = new System.Collections.Generic.Dictionary<int, float>(64);
        private static readonly System.Collections.Generic.Dictionary<int, float> _v4LiftMaxY = new System.Collections.Generic.Dictionary<int, float>(64);
        private static readonly System.Collections.Generic.Dictionary<int, Collider> _v4LiftColById = new System.Collections.Generic.Dictionary<int, Collider>(8);
        private static readonly System.Collections.Generic.HashSet<int> _v4LiftIds = new System.Collections.Generic.HashSet<int>();
        private static readonly System.Collections.Generic.List<CachedPlatformInfo> _v4Platforms = new System.Collections.Generic.List<CachedPlatformInfo>(16);
        private static readonly System.Collections.Generic.Dictionary<int, int> _itemHostIdx = new System.Collections.Generic.Dictionary<int, int>(64);
        private static readonly System.Collections.Generic.Dictionary<int, GameObject> _objById = new System.Collections.Generic.Dictionary<int, GameObject>(256);
        private static readonly System.Collections.Generic.HashSet<int> _onFireIds = new System.Collections.Generic.HashSet<int>();
        private static readonly System.Collections.Generic.List<ServerFlammable> _liveFires = new System.Collections.Generic.List<ServerFlammable>(32);
        private static readonly ServerPlayerAttachmentCarrier[] _chefCarriers = new ServerPlayerAttachmentCarrier[2];
        private static readonly GameObject[] _chefHeldObjs = new GameObject[2];
        private static readonly bool[] _chefCanThrow = new bool[2];
        private static float _nextV4StationScan = 0f;
        private static string _v4StationScene = "";
        private static readonly RaycastHit[] _rayHits = new RaycastHit[16];
        private static readonly Collider[] _overlapCols = new Collider[16];
        private static int _cachedLandscapeMask = ~0;
        private static int _cachedObstacleMask = ~0;
        private static int _cachedThrowObstacleMask = ~0;
        private static int _cachedHazardMask = 0;
        private static readonly System.Collections.Generic.List<Collider> _hazardCols =
            new System.Collections.Generic.List<Collider>(16);
        private static readonly System.Collections.Generic.List<Bounds> _hazardBounds =
            new System.Collections.Generic.List<Bounds>(16);
        private static int _hazardBoundsFrame = -1;
        private static string _cachedMaskScene = "";

        private struct CachedItemComps
        {
            public string CleanName;
            public string Kind;
            public string OrderNodeName;
            public bool IsPrep;
            public bool IsCookPrep;
            public bool HasContents;
            public ServerThrowableItem ThrowableItem;
            public Plate Plate;
            public ServerPlate ServerPlate;
            public CleanPlateStack CleanStack;
            public DirtyPlateStack DirtyStack;
            public ServerStack ServerStack;
            public ServerCookingHandler CookHandler;
            public ServerMixingHandler MixHandler;
            public ServerFlammable Flammable;
            public ClientPlateStackBase PlateStackBase;
            public ClientWorkableItem ClientWorkable;
            public ServerWorkableItem ServerWorkable;
            public WorkableItem WorkableItem;
            public IHandleCatch Catcher;
        }
        private static readonly System.Collections.Generic.Dictionary<int, CachedItemComps> _itemCompCache =
            new System.Collections.Generic.Dictionary<int, CachedItemComps>(128);
        // Lowest walkable reference height of the current scene (min station y), refreshed with the station cache.
        // Used to detect chefs that fell into a chasm / are waiting for respawn far below the kitchen floor.
        private static float _sceneMinFloorY = float.NaN;
        // Per-scene Collider InstanceID role cache: avoids repeated GetComponentInParent calls in ProbeCellFast!
        // bit0=isRespawn, bit1=ignoreAsFloor, bit2=ignoreAsObstacle, bit3=hasTravelator
        private static readonly System.Collections.Generic.Dictionary<int, byte> _colRoleCache =
            new System.Collections.Generic.Dictionary<int, byte>(512);
        private static readonly System.Collections.Generic.Dictionary<int, Travelator> _colTravCache =
            new System.Collections.Generic.Dictionary<int, Travelator>(32);

        public static float LastCollectMs;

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

        /// <summary>Snap an elevated point (e.g. a portal m_teleportPoint floating +1m above the floor, or a mid-teleport chef) down to the nearest real floor beneath it.</summary>
        public static bool TrySnapToFloor(Vector3 pos, int landscapeMask, out float floorY)
        {
            floorY = pos.y;
            Vector3 origin = new Vector3(pos.x, pos.y + 0.55f, pos.z);
            int nHits = Physics.RaycastNonAlloc(origin, Vector3.down, _rayHits, 2.35f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool found = false;
            float bestY = -1e9f;
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (h.collider == null) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue;
                if (h.point.y > pos.y + 0.45f) continue;
                Travelator trv;
                if ((GetColliderRole(h.collider, out trv) & 2) != 0) continue;
                if (h.point.y > bestY)
                {
                    bestY = h.point.y;
                    floorY = h.point.y;
                    found = true;
                }
            }
            return found;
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
            Vector3 p, float rMin, float rMax, float minDy, float maxDy, out long bestKey)
        {
            bestKey = -1L;
            int r = Mathf.CeilToInt(rMax / REACH_CELL);
            float rMin2 = rMin * rMin, rMax2 = rMax * rMax;
            int boxArea = (2 * r + 1) * (2 * r + 1);
            float bestD2 = 1e9f;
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
                    float ex = cgx * REACH_CELL - p.x;
                    float ez = cgz * REACH_CELL - p.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 >= rMin2 && d2 <= rMax2 && d2 < bestD2)
                    {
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
                    float ex = (gx + dx) * REACH_CELL - p.x;
                    float ez = (gz + dz) * REACH_CELL - p.z;
                    float d2 = ex * ex + ez * ez;
                    if (d2 >= rMin2 && d2 <= rMax2 && d2 < bestD2)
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
                        if (!CellsNearSigned(cells, firstPortals, false, entry, 0f, 1.35f, -0.45f, 1.45f, out nearKey)) continue;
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

        /// <summary>Chef `ci` can stand next to `p` (INTERACT / WORK range, portal hops allowed when directOnly=false).</summary>
        public static bool IsReachableFor(int ci, Vector3 p, bool directOnly = false, float minDy = -0.55f, float maxDy = 0.82f)
        {
            if (!_reachValid || ci < 0 || ci > 1) return true;
            int al = _reachAlias[ci];
            System.Collections.Generic.Dictionary<long, float> cells = _reachCells[al];
            if (cells.Count == 0) return true;
            long dummy;
            return CellsNearSigned(cells, _reachFirstPortal[al], directOnly, p, 0f, REACH_INTERACT_R, minDy, maxDy, out dummy);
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

            if (!hasTrav)
            {
                _reachQ.Clear();
                _reachQ.Enqueue(startKey);
                while (_reachQ.Count > 0)
                {
                    long k = _reachQ.Dequeue();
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
                            if (dG <= tightR)
                            {
                                bestGoal = k;
                                foundTight = true;
                                break;
                            }
                            if (!foundTight && dG < bestGoalDist)
                            {
                                bestGoalDist = dG;
                                bestGoal = k;
                            }
                        }
                    }
                    for (int d = 0; d < 4; d++)
                    {
                        int nx = gx + (d == 0 ? 1 : (d == 1 ? -1 : 0));
                        int nz = gz + (d == 2 ? 1 : (d == 3 ? -1 : 0));
                        long nk = ReachKey(nx, nz);
                        float nfy;
                        if (_reachParent.ContainsKey(nk) || !cells.TryGetValue(nk, out nfy)) continue;
                        int nfp;
                        if (firstPortals.TryGetValue(nk, out nfp) && nfp != -1) continue;
                        if (Mathf.Abs(nfy - cy) > 0.92f) continue;
                        _reachParent[nk] = k;
                        _reachQ.Enqueue(nk);
                    }
                }
            }
            else
            {
                // Dijkstra over directly-walkable cells with physical travelator direction costs (prefers downstream loop over fighting 5 m/s belts!).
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

                    Vector2 tv;
                    bool cellHasTrav = travMap.TryGetValue(k, out tv);
                    for (int d = 0; d < 4; d++)
                    {
                        int ddx = (d == 0 ? 1 : (d == 1 ? -1 : 0));
                        int ddz = (d == 2 ? 1 : (d == 3 ? -1 : 0));
                        long nk = ReachKey(gx + ddx, gz + ddz);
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

        /// <summary>8-direction RAW_MOVE safety bitmask (bit i = world dir i+1: N, NE, E, SE, S, SW, W, NW). 0xFF while piloting.</summary>
        private static int ComputeRawMoveOk(GameObject pgo, bool isPiloting)
        {
            if (pgo == null || isPiloting) return 0xFF;
            int bits = 0;
            Vector3 pos = pgo.transform.position;
            for (int i = 0; i < 8; i++)
            {
                float ang = i * 45f * Mathf.Deg2Rad;
                Vector3 dir = new Vector3(Mathf.Sin(ang), 0f, Mathf.Cos(ang));
                bool ok = true;
                try { ok = SkillExecutor.IsSafeStepDirection(pos, dir, true); } catch { ok = true; }
                if (ok) bits |= (1 << i);
            }
            return bits;
        }

        public static void InvalidateSceneCache()
        {
            _cachedScene = "";
            _v4StationScene = "";
            _cachedMaskScene = "";
            _nextV4StationScan = 0f;
            _nextPlayerScan = 0f;
            _nextCookerScan = 0f;
            _nextMixerScan = 0f;
            _nextSinkScan = 0f;
            _nextItemScan = 0f;
            _v4Stations.Clear();
            _v4StationInitPos.Clear();
            _v4Platforms.Clear();
            _itemHostIdx.Clear();
            _objById.Clear();
            _onFireIds.Clear();
            _liveFires.Clear();
            _colRoleCache.Clear();
            _colTravCache.Clear();
            _itemCompCache.Clear();
            _hazardCols.Clear();
            _hazardBounds.Clear();
            _hazardBoundsFrame = -1;
            _cachedHazardMask = 0;
            _sceneMinFloorY = float.NaN;
        }

        /// <summary>
        /// True while a chef is falling into a chasm / void or waiting far below the floor for the native
        /// PlayerRespawnBehaviour to teleport it back. Such a chef cannot act: the SkillExecutor must treat it
        /// as a passive WAIT (never early-stopping the shared 2-chef macro step) and Python masks it to WAIT.
        /// </summary>
        public static bool IsChefTeleporting(GameObject pgo)
        {
            if (pgo == null) return false;
            try
            {
                ServerTeleportablePlayer stp = pgo.GetComponent<ServerTeleportablePlayer>();
                if (stp != null && stp.IsTeleporting()) return true;
                ClientTeleportablePlayer ctp = pgo.GetComponent<ClientTeleportablePlayer>();
                if (ctp != null && ctp.IsTeleporting()) return true;
            }
            catch { }
            return false;
        }

        public static bool IsChefIncapacitated(GameObject pgo)
        {
            if (pgo == null) return false;
            if (IsChefTeleporting(pgo)) return false;
            Vector3 p = pgo.transform.position;
            if (!float.IsNaN(_sceneMinFloorY) && p.y < _sceneMinFloorY - 2.5f) return true;
            Rigidbody rb = pgo.GetComponent<Rigidbody>();
            if (rb != null && rb.velocity.y < -3.5f)
            {
                GroundCast gc = pgo.GetComponent<GroundCast>();
                bool grounded = false;
                try { grounded = (gc != null && gc.HasGroundContact()); } catch { }
                if (!grounded)
                {
                    int lm, om;
                    GetPhysicsMasks(out lm, out om);
                    float fy;
                    // Running down steep arched stairs (e.g. s_wizard_3_1) can briefly exceed -3.5 m/s with floor <1.2m below!
                    if (TrySnapToFloor(p, lm, out fy) && (p.y - fy) <= 1.25f) return false;
                    return true;
                }
            }
            return false;
        }

        public static GameObject TryGetObjectById(int id)
        {
            GameObject go;
            if (_objById.TryGetValue(id, out go) && go != null) return go;
            return null;
        }

        public static GameObject[] GetPlayersCached(bool forceRescan)
        {
            if (forceRescan || _players == null || _players.Length < 2 || Time.realtimeSinceStartup >= _nextPlayerScan)
            {
                _nextPlayerScan = Time.realtimeSinceStartup + 1.0f;
                try { _players = GameObject.FindGameObjectsWithTag("Player"); }
                catch { _players = new GameObject[0]; }
                Array.Sort(_players, delegate (GameObject a, GameObject b)
                {
                    return string.CompareOrdinal(a.name, b.name);
                });
            }
            return _players;
        }

        /// <summary>
        /// Ultra-lightweight status check: ZERO PhysX raycasts, ZERO FindObjectsOfType!
        /// Safe to poll during scene unload/reload without risking SIGSEGV.
        /// </summary>
        public static string CollectStatus()
        {
            _statusSb.Length = 0;
            JsonWriter w = new JsonWriter(_statusSb);
            w.BeginObject();
            string curScene = SceneManager.GetActiveScene().name;
            w.Key("scene"); w.Value(curScene);
            ServerKitchenFlowControllerBase flow;
            bool roundActive = EnvControl.IsRoundActive(out flow);
            bool flowExists = (flow != null);
            bool flowInRound = (flow != null && flow.InRound);
            bool mainPaused = false;
            try { mainPaused = TimeManager.IsPaused(TimeManager.PauseLayer.Main); } catch { }
            w.Key("in_round"); w.Value(roundActive);
            w.Key("round_active"); w.Value(roundActive);
            w.Key("flow_exists"); w.Value(flowExists);
            w.Key("flow_in_round"); w.Value(flowInRound);
            w.Key("main_paused"); w.Value(mainPaused);
            w.Key("user_count"); w.Value(EnvControl.GetUserCount());
            int nPlayers = 0;
            try
            {
                GameObject[] pls = GameObject.FindGameObjectsWithTag("Player");
                nPlayers = pls != null ? pls.Length : 0;
            }
            catch { }
            w.Key("players"); w.Value(nPlayers);
            float elapsed = -1f;
            int totalScore = 0;
            if (flow != null)
            {
                try
                {
                    object timer = flow.RoundTimer;
                    if (timer != null)
                    {
                        object e = GetProp(timer, "TimeElapsed");
                        if (e is float) elapsed = (float)e;
                    }
                    ServerTeamMonitor mon = flow.GetMonitorForTeam(TeamID.One);
                    if (mon != null && mon.Score != null) totalScore = mon.Score.GetTotalScore();
                }
                catch { }
            }
            w.Key("time_elapsed"); w.Value(elapsed);
            w.Key("score"); w.Value(totalScore);
            w.EndObject();
            return _statusSb.ToString();
        }

        /// <summary>Safe levelinfo-only scan (ZERO PhysX walkability scan).</summary>
        public static string CollectLevelInfoSafe()
        {
            ServerKitchenFlowControllerBase flow = FindFlow();
            try
            {
                _levelInfoJson = CollectLevelInfo(flow);
            }
            catch { }
            return _levelInfoJson;
        }

        /// <summary>Latest station census JSON (refreshed in Collect).</summary>
        public static string StationsJson { get { return _stationsJson; } }

        /// <summary>Latest level config / recipe graph JSON.</summary>
        public static string LevelInfoJson { get { return _levelInfoJson; } }

        public static string Collect()
        {
            return Collect(false, false);
        }

        public static string Collect(bool forceScan)
        {
            return Collect(forceScan, true);
        }

        public static string CollectStep()
        {
            float t0 = Time.realtimeSinceStartup;
            string curScene = SceneManager.GetActiveScene().name;
            bool sceneChanged = (curScene != _cachedScene) || (_players == null || _players.Length == 0);
            if (sceneChanged) _cachedScene = curScene;

            _seq++;
            _stateSb.Length = 0;
            JsonWriter w = new JsonWriter(_stateSb);
            w.BeginObject();
            w.Key("seq"); w.Value(_seq);
            w.Key("t"); w.Value(Time.time);
            w.Key("scene"); w.Value(curScene);

            ServerKitchenFlowControllerBase flow;
            bool roundActive = EnvControl.IsRoundActive(out flow);
            w.Key("in_round"); w.Value(roundActive);
            w.Key("round_active"); w.Value(roundActive);
            w.Key("user_count"); w.Value(EnvControl.GetUserCount());

            WriteRound(w, flow);
            WritePlayers(w, sceneChanged);
            WriteCookers(w, sceneChanged);
            WriteMixers(w, sceneChanged);
            WriteSinks(w, sceneChanged);
            WriteItems(w, true);
            WriteOrders(w, flow);
            WriteFires(w, sceneChanged);

            w.EndObject();
            string res = _stateSb.ToString();
            LastCollectMs = (Time.realtimeSinceStartup - t0) * 1000f;
            return res;
        }

        /// <summary>
        /// v4 Full Dynamic Snapshot:
        ///   - True round_active & 2P user_count
        ///   - Live dynamic stations (real-time transform.position + activeInHierarchy + has_item)
        ///   - Full continuous chop progress (including m_subProgress) + is_workable
        ///   - Per-chef is_interacting / is_piloting + 9x9 Ego Live Physical Terrain Grid (zero static GridManager!)
        ///   - Optional skill_meta from SkillExecutor
        /// </summary>
        public static string CollectStepV4(string skillMetaJson)
        {
            float t0 = Time.realtimeSinceStartup;
            string curScene = SceneManager.GetActiveScene().name;
            bool sceneChanged = (curScene != _cachedScene) || (_players == null || _players.Length < 2);
            if (sceneChanged)
            {
                _cachedScene = curScene;
                _itemCompCache.Clear();
            }

            _seq++;
            _stateSb.Length = 0;
            JsonWriter w = new JsonWriter(_stateSb);
            w.BeginObject();
            w.Key("seq"); w.Value(_seq);
            w.Key("t"); w.Value(Time.time);
            w.Key("scene"); w.Value(curScene);

            ServerKitchenFlowControllerBase flow;
            bool roundActive = EnvControl.IsRoundActive(out flow);
            w.Key("in_round"); w.Value(roundActive);
            w.Key("round_active"); w.Value(roundActive);
            w.Key("user_count"); w.Value(EnvControl.GetUserCount());

            WriteRound(w, flow);
            WritePlayers(w, sceneChanged);
            EnsureV4StationsCache(curScene, sceneChanged);
            RefreshStationMotion(sceneChanged);
            RefreshItemHostMap();
            RefreshChefStatesAndFires();
            if (roundActive)
            {
                float tR0 = Time.realtimeSinceStartup;
                ComputeReachability();
                LastReachMs = (Time.realtimeSinceStartup - tR0) * 1000f;
            }
            // v4.6 teammate throw legality: chef `ci` holding a throwable item can THROW_AT teammate `1-ci`
            // when teammate is throw-reachable (1.2-7.6m), not incapacitated, and either empty-handed (catch)
            // or on a separate island (_reachAlias[1] != 0, lands at teammate's feet across the gap).
            int mateThr0 = 0, mateThr1 = 0;
            if (roundActive && _players != null && _players.Length >= 2)
            {
                bool separateIslands = (_reachAlias[1] != 0);
                for (int ci = 0; ci < 2; ci++)
                {
                    int mate = 1 - ci;
                    GameObject mgo = _players[mate];
                    if (mgo != null && _chefHeldObjs[ci] != null && _chefCanThrow[ci]
                        && !IsChefIncapacitated(mgo)
                        && (_chefHeldObjs[mate] == null || separateIslands)
                        && IsThrowReachableFor(ci, mgo.transform.position))
                    {
                        if (ci == 0) mateThr0 = 1;
                        else mateThr1 = 1;
                    }
                }
            }
            w.Key("mate_thr"); w.BeginArray(); w.Value(mateThr0); w.Value(mateThr1); w.EndArray();
            w.Key("reach_dbg"); w.BeginArray(); w.Value(LastReachCells0); w.Value(LastReachCells1); w.Value(_reachAlias[1]); w.Value(Mathf.Round(LastReachMs * 100f) / 100f); w.EndArray();
            WriteCookers(w, sceneChanged);
            WriteMixers(w, sceneChanged);
            WriteSinks(w, sceneChanged);
            WriteItems(w, true);
            WriteOrders(w, flow);
            WriteFires(w, sceneChanged);
            WriteLiveStationsV4(w, false);
            _reachValid = false;
            WritePlatformsV4(w);
            if (roundActive)
            {
                WriteEgoGridsV4(w);
            }
            else
            {
                w.Key("ego_grids"); w.BeginArray(); w.EndArray();
            }
            if (!string.IsNullOrEmpty(skillMetaJson))
            {
                _stateSb.Append(",\"skill_meta\":").Append(skillMetaJson);
            }

            w.EndObject();
            string res = _stateSb.ToString();
            LastCollectMs = (Time.realtimeSinceStartup - t0) * 1000f;
            return res;
        }

        private static void ScanHazardColliders()
        {
            _cachedHazardMask = 0;
            _hazardCols.Clear();
            _hazardBounds.Clear();
            _hazardBoundsFrame = -1;
            try
            {
                RespawnCollider[] rcs = UnityEngine.Object.FindObjectsOfType<RespawnCollider>();
                for (int i = 0; i < rcs.Length; i++)
                {
                    if (rcs[i] == null) continue;
                    _cachedHazardMask |= (1 << rcs[i].gameObject.layer);
                    Collider[] cols = rcs[i].GetComponentsInChildren<Collider>(true);
                    if (cols != null)
                    {
                        for (int j = 0; j < cols.Length; j++)
                        {
                            if (cols[j] != null)
                            {
                                _hazardCols.Add(cols[j]);
                                _cachedHazardMask |= (1 << cols[j].gameObject.layer);
                            }
                        }
                    }
                }
            }
            catch { }
        }

        private static void RefreshHazardBoundsIfNeeded()
        {
            int fc = Time.frameCount;
            if (_hazardBoundsFrame == fc) return;
            _hazardBoundsFrame = fc;
            _hazardBounds.Clear();
            for (int i = 0; i < _hazardCols.Count; i++)
            {
                Collider c = _hazardCols[i];
                if (c != null && c.enabled && c.gameObject.activeInHierarchy)
                {
                    _hazardBounds.Add(c.bounds);
                }
            }
        }

        private static bool HasHazardTriggerAt(Vector3 center, float radius)
        {
            if (_cachedHazardMask == 0) return false;
            if (_hazardCols.Count > 0)
            {
                RefreshHazardBoundsIfNeeded();
                bool anyAabb = false;
                for (int i = 0; i < _hazardBounds.Count; i++)
                {
                    Bounds b = _hazardBounds[i];
                    Vector3 bmin = b.min;
                    Vector3 bmax = b.max;
                    if (center.x >= bmin.x - radius && center.x <= bmax.x + radius
                        && center.y >= bmin.y - radius && center.y <= bmax.y + radius
                        && center.z >= bmin.z - radius && center.z <= bmax.z + radius)
                    {
                        anyAabb = true;
                        break;
                    }
                }
                if (!anyAabb) return false;
            }
            int nTrig = Physics.OverlapSphereNonAlloc(center, radius, _overlapCols, _cachedHazardMask, QueryTriggerInteraction.Collide);
            for (int i = 0; i < nTrig; i++)
            {
                Collider hc = _overlapCols[i];
                if (hc == null) continue;
                Travelator dummy;
                if ((GetColliderRole(hc, out dummy) & 1) != 0) return true;
            }
            return false;
        }

        private static CachedItemComps GetCachedItemComps(GameObject go)
        {
            int iid = go.GetInstanceID();
            CachedItemComps ci;
            if (_itemCompCache.TryGetValue(iid, out ci)) return ci;
            ci = new CachedItemComps();
            ci.CleanName = CleanName(go.name);
            ci.Plate = go.GetComponent<Plate>();
            ci.ServerPlate = go.GetComponent<ServerPlate>();
            ci.CleanStack = go.GetComponent<CleanPlateStack>();
            ci.DirtyStack = go.GetComponent<DirtyPlateStack>();
            ci.ServerStack = go.GetComponent<ServerStack>();
            ci.IsPrep = go.GetComponent<PreparationContainer>() != null;
            ci.IsCookPrep = go.GetComponent<CookablePreparationContainer>() != null;
            bool hasCookCont = go.GetComponent<CookableContainer>() != null;
            bool hasMixCont = go.GetComponent<MixableContainer>() != null;
            ci.HasContents = (ci.Plate != null || hasCookCont || hasMixCont || ci.IsPrep);
            if (ci.DirtyStack != null) ci.Kind = "dirty_plate_stack";
            else if (ci.CleanStack != null) ci.Kind = "clean_plate_stack";
            else if (ci.Plate != null) ci.Kind = "plate";
            else if (hasCookCont || hasMixCont) ci.Kind = "utensil";
            else if (go.GetComponent<CarryableItem>() != null) ci.Kind = "carryable";
            else ci.Kind = "object";
            ci.OrderNodeName = GetOrderNodeName(go);
            ci.ThrowableItem = go.GetComponent<ServerThrowableItem>();
            ci.CookHandler = go.GetComponent<ServerCookingHandler>();
            ci.MixHandler = go.GetComponent<ServerMixingHandler>();
            ci.Flammable = go.GetComponent<ServerFlammable>();
            ci.PlateStackBase = go.GetComponent<ClientPlateStackBase>();
            ci.ClientWorkable = go.GetComponent<ClientWorkableItem>();
            ci.ServerWorkable = go.GetComponent<ServerWorkableItem>();
            ci.WorkableItem = go.GetComponent<WorkableItem>();
            try { ci.Catcher = go.RequestInterface<IHandleCatch>(); } catch { ci.Catcher = null; }
            _itemCompCache[iid] = ci;
            return ci;
        }

        private static void EnsurePhysicsMasks(string curScene)
        {
            if (curScene == _cachedMaskScene) return;
            _cachedMaskScene = curScene;
            _colRoleCache.Clear();
            _colTravCache.Clear();
            _cachedLandscapeMask = ~0;
            _cachedObstacleMask = ~0;
            _cachedThrowObstacleMask = ~0;
            ScanHazardColliders();
            int playerLayer = -1;
            if (_players != null && _players.Length > 0 && _players[0] != null)
            {
                GroundCast gc = _players[0].GetComponent<GroundCast>();
                if (gc != null)
                {
                    object lm = GetField(gc, "m_landscapeMask");
                    if (lm is LayerMask) _cachedLandscapeMask = ((LayerMask)lm).value;
                }
                playerLayer = _players[0].layer;
                int mask = 0;
                for (int l = 0; l < 32; l++)
                {
                    if (l == playerLayer) continue;
                    if (!Physics.GetIgnoreLayerCollision(playerLayer, l)) mask |= (1 << l);
                }
                if (mask != 0) _cachedObstacleMask = mask;
            }
            // v4.6 Throw LOS obstacle mask from Unity's own collision matrix for Layer "Attachments" (Layer 14):
            // ignores player-only invisible raft/chasm/table containment walls (TableBlock, Water, PlateStationBlock, etc.)
            // that thrown items fly right over, while blocking on real solid walls (Walls, Default, Ground).
            int attachLayer = LayerMask.NameToLayer("Attachments");
            int heldLayer = LayerMask.NameToLayer("HeldAttachments");
            int tmask = 0;
            if (attachLayer >= 0)
            {
                for (int l = 0; l < 32; l++)
                {
                    if (l == attachLayer || l == heldLayer || l == playerLayer) continue;
                    if (!Physics.GetIgnoreLayerCollision(attachLayer, l)) tmask |= (1 << l);
                }
            }
            _cachedThrowObstacleMask = (tmask != 0) ? tmask : _cachedObstacleMask;
        }

        private static byte GetColliderRole(Collider col, out Travelator trav)
        {
            trav = null;
            int id = col.GetInstanceID();
            byte role;
            if (_colRoleCache.TryGetValue(id, out role))
            {
                if ((role & 8) != 0) _colTravCache.TryGetValue(id, out trav);
                return role;
            }
            Transform tr = col.transform;
            role = 0;
            bool isResp = tr.GetComponentInParent<RespawnCollider>() != null;
            if (isResp) role |= 1;
            if (isResp
                || tr.GetComponentInParent<ClientAttachStation>() != null
                || tr.GetComponentInParent<RubbishBin>() != null
                || tr.GetComponentInParent<PickupItemSpawner>() != null
                || tr.GetComponentInParent<PlayerControls>() != null
                || tr.GetComponentInParent<PhysicalAttachment>() != null)
            {
                role |= 2;
            }
            if (isResp
                || tr.GetComponentInParent<PlayerControls>() != null
                || tr.GetComponentInParent<PhysicalAttachment>() != null
                || tr.GetComponentInParent<Teleportal>() != null)
            {
                role |= 4;
            }
            Travelator t = tr.GetComponentInParent<Travelator>();
            if (t != null)
            {
                role |= 8;
                _colTravCache[id] = t;
                trav = t;
            }
            _colRoleCache[id] = role;
            return role;
        }

        public static void GetPhysicsMasks(out int landscapeMask, out int obstacleMask)
        {
            EnsurePhysicsMasks(SceneManager.GetActiveScene().name);
            landscapeMask = _cachedLandscapeMask;
            obstacleMask = _cachedObstacleMask;
        }

        public static int GetThrowObstacleMask()
        {
            EnsurePhysicsMasks(SceneManager.GetActiveScene().name);
            return _cachedThrowObstacleMask;
        }

        /// <summary>Zero-GC, cached-role single-cell physical probe used by both Ego Grid & SkillExecutor local A*.</summary>
        public static byte ProbeCellFast(Vector3 cellXZ, float refY, int landscapeMask, int obstacleMask,
            out float floorY, out Vector2 travVel)
        {
            // Bitmask: bit0=walkable, bit1=solid_high, bit2=counter_low, bit3=hazard, bit4=travelator
            floorY = refY;
            travVel = Vector2.zero;
            Vector3 origin = new Vector3(cellXZ.x, refY + 1.35f, cellXZ.z);
            int nHits = Physics.SphereCastNonAlloc(origin, 0.24f, Vector3.down, _rayHits, 2.7f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool foundFloor = false;
            float bestY = -1e9f;
            Collider floorCol = null;
            Travelator floorTrav = null;
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (h.collider == null) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue;
                float dy = Mathf.Abs(h.point.y - refY);
                if (dy > 0.90f) continue;
                Travelator trv;
                byte role = GetColliderRole(h.collider, out trv);
                if ((role & 2) != 0) continue;
                // Always pick the HIGHEST walkable surface within +-0.90m of refY so stairs/ramps/raised platforms
                // built over a continuous base Y=0 sub-floor (s_wizard_3_1, s_wizard_3_2) return the top walkable
                // stair surface instead of the buried sub-floor underneath!
                if (!foundFloor || h.point.y > bestY)
                {
                    bestY = h.point.y;
                    floorY = h.point.y;
                    floorCol = h.collider;
                    floorTrav = trv;
                    foundFloor = true;
                }
            }

            byte flags = 0;
            float probeBaseY = foundFloor ? floorY : refY;

            // Check hazard / RespawnCollider trigger (AABB-prefiltered -> zero PhysX cost on 99% of floor cells!)
            bool isHazard = HasHazardTriggerAt(new Vector3(cellXZ.x, probeBaseY + 0.30f, cellXZ.z), 0.22f);
            if (isHazard) flags |= 8;

            // Check torso obstacle (high wall vs low counter); center at +0.65m r=0.24m (bottom +0.41m)
            // still catches every 0.50m+ counter & wall while clearing adjacent risers on steep staircases!
            bool solidHigh = false;
            bool counterLow = false;
            int nObs = Physics.OverlapSphereNonAlloc(new Vector3(cellXZ.x, probeBaseY + 0.65f, cellXZ.z), 0.24f, _overlapCols, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nObs; i++)
            {
                Collider col = _overlapCols[i];
                if (col == null || col == floorCol) continue;
                if (col.isTrigger) continue;
                if (col.bounds.max.y <= probeBaseY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                if (col.bounds.max.y > probeBaseY + 1.25f)
                {
                    solidHigh = true;
                }
                else
                {
                    counterLow = true;
                }
            }
            if (solidHigh) flags |= 2;
            else if (counterLow) flags |= 4;

            if (foundFloor && !isHazard) flags |= 32; // hasSafeFloor (independent of wall/counter blocking!)
            if (foundFloor && !isHazard && !solidHigh && !counterLow)
            {
                flags |= 1; // walkable
                if (floorTrav != null)
                {
                    try
                    {
                        Vector3 tv = floorTrav.CalculateVelocityAtPoint(new Vector3(cellXZ.x, floorY, cellXZ.z), null);
                        if (tv.x * tv.x + tv.z * tv.z > 0.01f)
                        {
                            flags |= 16;
                            travVel = new Vector2(tv.x, tv.z);
                        }
                    }
                    catch { }
                }
            }
            return flags;
        }

        public static bool TryGetFloorY(Vector3 pt, float refY, int landscapeMask, out float fy)
        {
            return HasExactFloorPoint(pt, refY, landscapeMask, out fy);
        }

        private static bool HasExactFloorPoint(Vector3 pt, float refY, int landscapeMask, out float fy)
        {
            Vector3 origin = new Vector3(pt.x, refY + 1.05f, pt.z);
            int nHits = Physics.RaycastNonAlloc(origin, Vector3.down, _rayHits, 2.25f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool hasFloor = false;
            fy = refY;
            float bestY = -1e9f;
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                if (h.collider == null) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue;
                float dy = Mathf.Abs(h.point.y - refY);
                if (dy > 0.90f) continue;
                Travelator trv;
                if ((GetColliderRole(h.collider, out trv) & 2) != 0) continue;
                if (!hasFloor || h.point.y > bestY)
                {
                    bestY = h.point.y;
                    fy = h.point.y;
                    hasFloor = true;
                }
            }
            return hasFloor;
        }

        private static bool IsBridgedNarrowSeam(Vector3 pt, float refY, int landscapeMask)
        {
            // Scan both X and Z axes with 4 asymmetric steps {0.18, 0.36, 0.54, 0.72}m on each side.
            // Max bridged gap <= 0.90m (< 1.20m minimum 1-tile chasm); requires coplanar solid floor on BOTH sides.
            for (int axis = 0; axis < 2; axis++)
            {
                float dNeg = -1f, fyNeg = 0f;
                for (int s = 1; s <= 4; s++)
                {
                    float d = s * 0.18f;
                    Vector3 q = (axis == 0) ? new Vector3(pt.x - d, pt.y, pt.z) : new Vector3(pt.x, pt.y, pt.z - d);
                    float fy;
                    if (HasExactFloorPoint(q, refY, landscapeMask, out fy))
                    {
                        dNeg = d;
                        fyNeg = fy;
                        break;
                    }
                }
                if (dNeg < 0f) continue;

                float maxPos = 0.90f - dNeg + 0.01f;
                for (int s = 1; s <= 4; s++)
                {
                    float d = s * 0.18f;
                    if (d > maxPos) break;
                    Vector3 q = (axis == 0) ? new Vector3(pt.x + d, pt.y, pt.z) : new Vector3(pt.x, pt.y, pt.z + d);
                    float fy;
                    if (HasExactFloorPoint(q, refY, landscapeMask, out fy) && Mathf.Abs(fyNeg - fy) <= 0.65f)
                    {
                        return true;
                    }
                }
            }
            return false;
        }

        /// <summary>
        /// Zero-GC exact cliff/chasm check with narrow-seam tolerance (v4.6).
        /// Preserves 0.00m sharp cliff detection on true ledges (no SphereCast overhang), while recognizing
        /// narrow coplanar collider seams (<=0.35m each side, < chef 0.80m capsule diameter) between docked
        /// platforms (e.g. s_balloon_1_5 at x~15.8) so they never become invisible walls!
        /// </summary>
        private static bool HasSolidObstacleAt(Vector3 pt, float refY, int obstacleMask)
        {
            int nObs = Physics.OverlapSphereNonAlloc(new Vector3(pt.x, refY + 0.58f, pt.z), 0.10f, _overlapCols, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nObs; i++)
            {
                Collider col = _overlapCols[i];
                if (col == null || col.isTrigger) continue;
                if (col.bounds.max.y <= refY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Zero-GC distance along unit `dirXZ` from `origin` to the nearest solid blocking barrier (wall/counter/railing,
        /// excluding triggers, floor-level ledges <= refY+0.22, and players/items/portals/respawns).
        /// Returns `maxDist + 1f` if no solid barrier blocks the ray within `maxDist`.
        /// </summary>
        public static float DistanceToSolidBarrier(Vector3 origin, Vector3 dirXZ, float maxDist, float refY, int obstacleMask)
        {
            Vector3 ro = new Vector3(origin.x, refY + 0.58f, origin.z);
            int nHits = Physics.RaycastNonAlloc(ro, dirXZ, _rayHits, maxDist, obstacleMask, QueryTriggerInteraction.Ignore);
            float best = maxDist + 1f;
            for (int i = 0; i < nHits; i++)
            {
                RaycastHit h = _rayHits[i];
                Collider col = h.collider;
                if (col == null || col.isTrigger) continue;
                if (col.bounds.max.y <= refY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                if (h.distance < best) best = h.distance;
            }
            return best;
        }

        /// <summary>
        /// Pure-geometry check whether an uncrossable open chasm (>= 0.90m contiguous floor-and-counter-free void
        /// or a RespawnCollider hazard) separates standing cell `standPos` from station/item `goalPos`.
        /// Distinguishes true >= 1.20m mine trenches / rivers from narrow <= 0.65m docking seams (e.g. s_balloon_2_2
        /// docked shuttle counters) that Unity's native pickup/placement range legitimately reaches across.
        /// </summary>
        public static bool IsGoalAcrossOpenChasm(Vector3 standPos, Vector3 goalPos, int landscapeMask, int obstacleMask)
        {
            float dx = goalPos.x - standPos.x;
            float dz = goalPos.z - standPos.z;
            float dist = Mathf.Sqrt(dx * dx + dz * dz);
            if (dist < 0.95f) return false;
            float invD = 1f / dist;
            float ux = dx * invD;
            float uz = dz * invD;
            float refY = standPos.y;
            const float ds = 0.16f;
            float voidRun = 0f;
            for (float s = 0.20f; s <= dist - 0.20f; s += ds)
            {
                Vector3 q = new Vector3(standPos.x + ux * s, refY, standPos.z + uz * s);
                float fy;
                bool hasFloor = HasExactFloorPoint(q, refY, landscapeMask, out fy);
                float baseY = hasFloor ? fy : refY;
                if (HasHazardTriggerAt(new Vector3(q.x, baseY + 0.30f, q.z), 0.22f))
                    return true;
                if (hasFloor)
                {
                    if (Mathf.Abs(fy - refY) <= 0.65f) refY = fy;
                    voidRun = 0f;
                }
                else if (HasSolidObstacleAt(q, refY, obstacleMask))
                {
                    voidRun = 0f;
                }
                else
                {
                    voidRun += ds;
                    if (voidRun >= 0.90f) return true;
                }
            }
            return false;
        }

        public static bool IsPointOpenChasm(Vector3 pt, float refY, int landscapeMask, int obstacleMask)
        {
            float fy;
            bool hasExactFloor = HasExactFloorPoint(pt, refY, landscapeMask, out fy);

            float baseY = hasExactFloor ? fy : refY;
            if (HasHazardTriggerAt(new Vector3(pt.x, baseY + 0.30f, pt.z), 0.25f))
                return true;

            if (hasExactFloor) return false;

            // v4.6 Asymmetric bracketed narrow-seam check: handles both off-center probe points inside a seam
            // AND gently swaying docked platforms (e.g. s_balloon_1_5 at x~15.6). Finds nearest exact solid floor
            // on BOTH opposite sides (axis X or Z) within {0.18, 0.36, 0.54, 0.72}m; bridged ONLY if BOTH sides
            // have coplanar floor (|fyA - fyB| <= 0.65f) with total span dN + dP <= 0.90f (< 1.20m minimum 1-tile
            // chasm in Overcooked! 2). Real cliff edges lack floor on the chasm side (>= 1.20m), so 0% false positives.
            if (IsBridgedNarrowSeam(pt, refY, landscapeMask))
                return false;

            // No floor underneath: safe ONLY if a solid barrier (wall/counter) tightly occupies `pt` itself (<=0.08m)!
            int nObs = Physics.OverlapSphereNonAlloc(new Vector3(pt.x, refY + 0.58f, pt.z), 0.08f, _overlapCols, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < nObs; i++)
            {
                Collider col = _overlapCols[i];
                if (col == null || col.isTrigger) continue;
                if (col.bounds.max.y <= refY + 0.22f) continue;
                Travelator dummy;
                if ((GetColliderRole(col, out dummy) & 4) != 0) continue;
                return false;
            }
            return true;
        }

        private static readonly int[] _egoDyBuf = new int[81];
        private static readonly float[] _egoTvXBuf = new float[81];
        private static readonly float[] _egoTvZBuf = new float[81];

        private static void WriteEgoGridsV4(JsonWriter w)
        {
            EnsurePhysicsMasks(SceneManager.GetActiveScene().name);
            w.Key("ego_grids");
            w.BeginArray();
            if (_players != null)
            {
                int nP = Mathf.Min(2, _players.Length);
                for (int pi = 0; pi < nP; pi++)
                {
                    GameObject pgo = _players[pi];
                    if (pgo == null)
                    {
                        w.Null();
                        continue;
                    }
                    Vector3 center = pgo.transform.position;
                    w.BeginObject();
                    w.Key("flags");
                    w.BeginArray();
                    for (int r = 0; r < 9; r++)
                    {
                        float dz = (4 - r) * 1.2f; // row 0 = North (+Z), row 8 = South (-Z)
                        for (int c = 0; c < 9; c++)
                        {
                            float dx = (c - 4) * 1.2f; // col 0 = West (-X), col 8 = East (+X)
                            float fy;
                            Vector2 tv;
                            byte fl = ProbeCellFast(
                                new Vector3(center.x + dx, center.y, center.z + dz),
                                center.y,
                                _cachedLandscapeMask,
                                _cachedObstacleMask,
                                out fy,
                                out tv);
                            int cellIdx = r * 9 + c;
                            _egoDyBuf[cellIdx] = Mathf.RoundToInt(Mathf.Clamp(fy - center.y, -2.0f, 2.0f) * 10f);
                            _egoTvXBuf[cellIdx] = tv.x;
                            _egoTvZBuf[cellIdx] = tv.y;
                            w.Value((int)fl);
                        }
                    }
                    w.EndArray();
                    w.Key("dy");
                    w.BeginArray();
                    for (int idx = 0; idx < 81; idx++) w.Value(_egoDyBuf[idx]);
                    w.EndArray();
                    w.Key("trav");
                    w.BeginArray();
                    for (int idx = 0; idx < 81; idx++)
                    {
                        if (_egoTvXBuf[idx] != 0f || _egoTvZBuf[idx] != 0f)
                        {
                            w.BeginArray();
                            w.Value(idx);
                            w.Value(Mathf.Round(_egoTvXBuf[idx] * 100f) / 100f);
                            w.Value(Mathf.Round(_egoTvZBuf[idx] * 100f) / 100f);
                            w.EndArray();
                        }
                    }
                    w.EndArray();
                    w.EndObject();
                }
            }
            w.EndArray();
        }

        private static void EnsureV4StationsCache(string curScene, bool forceScan)
        {
            if (forceScan || curScene != _v4StationScene || Time.realtimeSinceStartup >= _nextV4StationScan)
            {
                RebuildV4StationsCache(curScene);
            }
        }

        public static bool IsLiftId(int id)
        {
            return _v4LiftIds.Contains(id);
        }

        public static Vector3 GetLiftSurfacePosById(int id, GameObject fallbackGo)
        {
            Collider c;
            if (_v4LiftColById.TryGetValue(id, out c) && c != null)
            {
                Bounds b = c.bounds;
                return new Vector3(b.center.x, b.max.y, b.center.z);
            }
            return fallbackGo != null ? fallbackGo.transform.position : Vector3.zero;
        }

        private static bool HasStationsAtBothElevations(float minY, float maxY)
        {
            bool hasLow = false, hasHigh = false;
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.IsLift || st.Go == null || !st.Go.activeInHierarchy) continue;
                float sy = st.Go.transform.position.y;
                if (Mathf.Abs(sy - minY) <= 0.85f) hasLow = true;
                if (Mathf.Abs(sy - maxY) <= 0.85f) hasHigh = true;
                if (hasLow && hasHigh) return true;
            }
            return false;
        }

        private static void UpdateAutomaticLiftTracking()
        {
            for (int i = 0; i < _v4LiftCandCols.Count; i++)
            {
                Collider col = _v4LiftCandCols[i];
                if (col == null || !col.enabled || col.gameObject == null || !col.gameObject.activeInHierarchy) continue;
                int id = col.GetInstanceID();
                Bounds b = col.bounds;
                float topY = b.max.y;
                float minY, maxY;
                if (!_v4LiftMinY.TryGetValue(id, out minY)) { minY = topY; _v4LiftMinY[id] = topY; }
                if (!_v4LiftMaxY.TryGetValue(id, out maxY)) { maxY = topY; _v4LiftMaxY[id] = topY; }
                if (topY < minY) { minY = topY; _v4LiftMinY[id] = minY; }
                if (topY > maxY) { maxY = topY; _v4LiftMaxY[id] = maxY; }

                if (_v4LiftIds.Contains(id)) continue;
                float spanY = maxY - minY;
                if (spanY < 0.80f || spanY > 6.5f) continue;
                if (!HasStationsAtBothElevations(minY, maxY)) continue;

                // Deduplicate multi-collider lifts sharing the same shaft (within 2.6m XZ)
                bool dup = false;
                for (int k = 0; k < _v4Stations.Count; k++)
                {
                    if (_v4Stations[k].IsLift && _v4Stations[k].LiftCol != null)
                    {
                        Bounds ob = _v4Stations[k].LiftCol.bounds;
                        float dx = b.center.x - ob.center.x;
                        float dz = b.center.z - ob.center.z;
                        if (dx * dx + dz * dz < 2.6f * 2.6f) { dup = true; break; }
                    }
                }
                if (dup) continue;

                _v4LiftIds.Add(id);
                _v4LiftColById[id] = col;
                CachedStationInfo li = new CachedStationInfo();
                li.Go = col.gameObject;
                li.Id = id;
                li.Kind = "switch_portal";
                li.Spawns = "";
                li.CookerType = "";
                li.AcceptsPlayer = true;
                li.AcceptsItem = false;
                li.IsDyn = true;
                li.IsLift = true;
                li.LiftCol = col;
                _v4Stations.Add(li);
                Vector3 lp = new Vector3(b.center.x, topY, b.center.z);
                if (!_v4StationInitPos.ContainsKey(id)) _v4StationInitPos[id] = lp;
            }
        }

        private static void RefreshStationMotion(bool sceneChanged)
        {
            UpdateAutomaticLiftTracking();
            float nowT = Time.time;
            float dt = (!sceneChanged && _v4MotionPrevTime >= 0f) ? (nowT - _v4MotionPrevTime) : 0f;
            if (sceneChanged)
            {
                _v4StationPrevPos.Clear();
                _v4StationVel.Clear();
                _v4MotionPrevTime = nowT;
            }
            bool updateVel = (!sceneChanged && dt > 1e-3f && dt < 5.0f);
            if (updateVel)
            {
                _v4MotionPrevTime = nowT;
                _v4StationVel.Clear();
            }
            else if (dt >= 5.0f || _v4MotionPrevTime < 0f)
            {
                _v4MotionPrevTime = nowT;
                _v4StationVel.Clear();
            }
            _v4StationDynNow.Clear();
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null || !st.Go.activeInHierarchy) continue;
                Vector3 pos = (st.IsLift && st.LiftCol != null)
                    ? new Vector3(st.LiftCol.bounds.center.x, st.LiftCol.bounds.max.y, st.LiftCol.bounds.center.z)
                    : ((st.Portal != null && st.Portal.m_teleportPoint != null)
                        ? st.Portal.m_teleportPoint.position
                        : st.Go.transform.position);
                bool dynNow = st.IsDyn;
                Vector3 ipos;
                if (!dynNow && _v4StationInitPos.TryGetValue(st.Id, out ipos) && (pos - ipos).sqrMagnitude > 0.04f)
                {
                    dynNow = true;
                }
                Vector3 ppos;
                if (updateVel && _v4StationPrevPos.TryGetValue(st.Id, out ppos))
                {
                    float vx = Mathf.Clamp((pos.x - ppos.x) / dt, -10f, 10f);
                    float vz = Mathf.Clamp((pos.z - ppos.z) / dt, -10f, 10f);
                    if (vx * vx + vz * vz > 0.0025f)
                    {
                        dynNow = true;
                    }
                    if (dynNow)
                    {
                        _v4StationVel[st.Id] = new Vector2(vx, vz);
                    }
                }
                else if (!updateVel && _v4StationVel.ContainsKey(st.Id))
                {
                    dynNow = true;
                }
                if (dynNow)
                {
                    _v4StationDynNow.Add(st.Id);
                }
                if (sceneChanged || updateVel || !_v4StationPrevPos.ContainsKey(st.Id))
                {
                    _v4StationPrevPos[st.Id] = pos;
                }
            }
        }

        private static void RefreshItemHostMap()
        {
            _itemHostIdx.Clear();
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                ClientAttachStation cas = _v4Stations[i].AttachStation;
                if (cas == null) continue;
                try
                {
                    GameObject it = cas.InspectItem();
                    if (it != null)
                    {
                        _itemHostIdx[it.GetInstanceID()] = i;
                    }
                }
                catch { }
            }
        }

        private static bool CanObjectBeThrown(GameObject go)
        {
            if (go == null) return false;
            ServerThrowableItem sti = go.GetComponent<ServerThrowableItem>();
            if (sti != null)
            {
                try { return sti.CanHandleThrow(null, Vector2.up); }
                catch { return false; }
            }
            return go.GetComponent<ThrowableItem>() != null;
        }

        private static bool IsGhostOrStackedItem(GameObject go)
        {
            if (go == null || !go.activeInHierarchy) return true;
            ServerPlate sp = go.GetComponent<ServerPlate>();
            if (sp != null && sp.IsReserved()) return true;
            Transform par = go.transform.parent;
            if (par != null && par.GetComponentInParent<PlateStackBase>() != null) return true;
            ServerHandlePickupReferral refP = go.GetComponent<ServerHandlePickupReferral>();
            if (refP != null && refP.enabled)
            {
                IHandlePickup rf = refP.GetHandlePickupReferree();
                if (rf is ServerRubbishBin || rf is ServerTeleportalAttachmentSender || rf is ServerTeleportalAttachmentReceiver)
                    return true;
            }
            return false;
        }

        private static void RefreshChefStatesAndFires()
        {
            for (int pi = 0; pi < 2; pi++)
            {
                _chefCarriers[pi] = null;
                _chefHeldObjs[pi] = null;
                _chefCanThrow[pi] = false;
                if (_players != null && pi < _players.Length && _players[pi] != null)
                {
                    ServerPlayerAttachmentCarrier sac = _players[pi].GetComponent<ServerPlayerAttachmentCarrier>();
                    _chefCarriers[pi] = sac;
                    if (sac != null)
                    {
                        try
                        {
                            GameObject h = sac.InspectCarriedItem();
                            _chefHeldObjs[pi] = h;
                            _chefCanThrow[pi] = CanObjectBeThrown(h);
                        }
                        catch { }
                    }
                }
            }

            _onFireIds.Clear();
            _liveFires.Clear();
            try
            {
                foreach (ServerFlammable f in ServerFlammable.GetAllOnFire())
                {
                    if (f != null && f.gameObject != null && f.OnFire())
                    {
                        _liveFires.Add(f);
                        _onFireIds.Add(f.gameObject.GetInstanceID());
                    }
                }
            }
            catch { }
        }

        private static int GetContainerContentsCount(GameObject go)
        {
            if (go == null) return 0;
            try
            {
                IIngredientContents ic = go.RequestInterface<IIngredientContents>();
                return ic != null ? ic.GetContentsCount() : 0;
            }
            catch { return 0; }
        }

        private static void ComputeStationMasks(CachedStationInfo st, bool onFire, out int pInt, out int pWrk, out int pThr)
        {
            pInt = 0;
            pWrk = 0;
            pThr = 0;
            if (onFire || st.Go == null) return;
            PlacementContext pctx = new PlacementContext(PlacementContext.Source.Player);

            // Pre-compute station physical position ONCE for both chefs and gate with ReachFlood FIRST
            // so unreachable stations skip 100% of expensive Unity reflection / interface lookups!
            bool isPt = (st.Portal != null || st.IsLift);
            Vector3 tp = (st.IsLift && st.LiftCol != null)
                ? new Vector3(st.LiftCol.bounds.center.x, st.LiftCol.bounds.max.y, st.LiftCol.bounds.center.z)
                : ((st.Portal != null && st.Portal.m_teleportPoint != null) ? st.Portal.m_teleportPoint.position : st.Go.transform.position);
            Vector3 tpt = (st.Portal != null && st.Portal.m_teleportPoint != null) ? st.Portal.m_teleportPoint.position : st.Go.transform.position;
            float maxDyInt = (st.Portal != null) ? 1.45f : 0.82f;
            float maxDyThr = (st.Portal != null) ? 1.45f : 0.95f;

            for (int pi = 0; pi < 2; pi++)
            {
                if (_players == null || pi >= _players.Length || _players[pi] == null) continue;
                GameObject pgo = _players[pi];
                ServerPlayerAttachmentCarrier carrier = _chefCarriers[pi];
                if (carrier == null) continue;
                GameObject held = _chefHeldObjs[pi];
                int bit = (1 << pi);

                // Plain empty counter while empty-handed can never be interacted/worked/thrown.
                if (held == null && st.Kind == "counter" && st.AttachStation != null && !st.AttachStation.HasItem())
                    continue;

                bool reachInt = IsReachableFor(pi, tp, isPt, -0.55f, maxDyInt);
                bool reachThr = (held != null && _chefCanThrow[pi]) && IsThrowReachableFor(pi, tpt, -0.55f, maxDyThr);
                if (!reachInt && !reachThr) continue;

                bool canInt = false;
                bool canWrk = false;
                bool canThr = false;

                try
                {
                    if (st.Portal != null)
                    {
                        bool hasExit = (st.Portal.m_exitPortal != null);
                        if (reachInt) canInt = hasExit && (st.AcceptsPlayer || (held != null && st.AcceptsItem));
                        if (reachThr && hasExit && st.AcceptsItem) canThr = true;
                    }
                    else if (st.IsLift && st.LiftCol != null)
                    {
                        // Pure physical automatic vertical elevator: chef can board (empty-handed OR carrying anything)
                        // whenever the elevator slab is currently docked on their reachable floor!
                        if (reachInt) canInt = true;
                    }
                    else if (st.Kind == "switch_portal")
                    {
                        if (reachInt && held == null)
                        {
                            ClientInteractable ci = st.Go.GetComponent<ClientInteractable>();
                            canInt = (ci != null) ? ci.CanInteract(pgo) : true;
                        }
                    }
                    else if (st.Kind == "serving")
                    {
                        if (reachInt && held != null && held.GetComponent<ServerPlate>() != null && GetContainerContentsCount(held) > 0)
                        {
                            if (st.AttachStation == null || !st.AttachStation.HasItem())
                            {
                                IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(st.Go);
                                canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            }
                        }
                    }
                    else if (st.Kind == "bin")
                    {
                        if (reachInt && held != null && held.RequestInterface<IDisposalBehaviour>() != null)
                        {
                            bool isEmptyContainer = (held.GetComponent<ServerContentsDisposalBehaviour>() != null && GetContainerContentsCount(held) <= 0);
                            if (!isEmptyContainer)
                            {
                                IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(st.Go);
                                canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            }
                        }
                    }
                    else if (st.Kind == "washing")
                    {
                        if (reachInt)
                        {
                            if (held != null)
                            {
                                WashingStation ws = st.Go.GetComponent<WashingStation>();
                                canInt = (ws != null && held.GetComponent<DirtyPlateStack>() != null);
                            }
                            else
                            {
                                ClientInteractable ci = st.Go.GetComponent<ClientInteractable>();
                                canWrk = (ci != null && ci.CanInteract(pgo));
                            }
                        }
                    }
                    else if (st.Kind == "plate_slot")
                    {
                        if (reachInt && held == null && st.AttachStation != null && st.AttachStation.HasItem())
                        {
                            IHandlePickup hp = PlayerControlsHelper.GetControllingPickupHandler_Server(st.Go);
                            canInt = (hp != null && hp.CanHandlePickup(carrier));
                        }
                    }
                    else if (st.Kind == "crate")
                    {
                        if (reachInt)
                        {
                            if (held == null)
                            {
                                IHandlePickup hp = PlayerControlsHelper.GetControllingPickupHandler_Server(st.Go);
                                canInt = (hp != null && hp.CanHandlePickup(carrier));
                            }
                            else if (st.AttachStation != null)
                            {
                                IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(st.Go);
                                canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            }
                        }
                    }
                    else
                    {
                        // counter, conveyor, chopping_board, cooker_station
                        if (held == null)
                        {
                            if (reachInt)
                            {
                                IHandlePickup hp = PlayerControlsHelper.GetControllingPickupHandler_Server(st.Go);
                                canInt = (hp != null && hp.CanHandlePickup(carrier));
                                if (st.Kind == "chopping_board")
                                {
                                    ClientInteractable ci = st.Go.GetComponent<ClientInteractable>();
                                    canWrk = (ci != null && ci.CanInteract(pgo));
                                }
                            }
                        }
                        else
                        {
                            if (reachInt)
                            {
                                IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(st.Go);
                                canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            }
                            if (reachThr)
                            {
                                ServerAttachStation sas = st.Go.GetComponent<ServerAttachStation>();
                                AttachStation ast = st.Go.GetComponent<AttachStation>();
                                if (sas != null && !sas.HasItem() && (ast == null || ast.m_canCatch))
                                {
                                    canThr = sas.CanAttachToSelf(held, pctx);
                                }
                            }
                        }
                    }
                }
                catch { }

                if (canInt) pInt |= bit;
                if (canWrk) pWrk |= bit;
                if (canThr) pThr |= bit;
            }
        }

        private static void ComputeItemMasks(GameObject go, CachedItemComps ic, Vector3 itemPos, bool heldNow, bool isFlying, string hostKind, GameObject hostGo, bool hostIsDyn, bool onFire,
            out int pInt, out int pWrk, out int pThr)
        {
            pInt = 0;
            pWrk = 0;
            pThr = 0;
            if (heldNow || isFlying || onFire || go == null) return;
            PlacementContext pctx = new PlacementContext(PlacementContext.Source.Player);

            for (int pi = 0; pi < 2; pi++)
            {
                if (_players == null || pi >= _players.Length || _players[pi] == null) continue;
                GameObject pgo = _players[pi];
                ServerPlayerAttachmentCarrier carrier = _chefCarriers[pi];
                if (carrier == null) continue;
                GameObject held = _chefHeldObjs[pi];
                if (held == go) continue;
                int bit = (1 << pi);

                bool reachInt = IsReachableFor(pi, itemPos);
                bool reachThr = (held != null && _chefCanThrow[pi]) && IsThrowReachableFor(pi, itemPos);
                if (!reachInt && !reachThr) continue;

                bool canInt = false;
                bool canWrk = false;
                bool canThr = false;

                try
                {
                    GameObject effGo = (hostGo != null) ? hostGo : go;
                    if (held == null)
                    {
                        if (reachInt)
                        {
                            IHandlePickup hp = PlayerControlsHelper.GetControllingPickupHandler_Server(effGo);
                            if (hp == null && effGo != go) hp = PlayerControlsHelper.GetControllingPickupHandler_Server(go);
                            canInt = (hp != null && hp.CanHandlePickup(carrier));
                            if (hostKind == "chopping_board" && hostGo != null && ic.WorkableItem != null)
                            {
                                ClientInteractable ci = hostGo.GetComponent<ClientInteractable>();
                                canWrk = (ci != null && ci.CanInteract(pgo));
                            }
                        }
                    }
                    else
                    {
                        if (reachInt)
                        {
                            IHandlePlacement pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(effGo);
                            if (pl == null && effGo != go) pl = PlayerControlsHelper.GetControllingPlacementHandler_Server(go);
                            canInt = (pl != null && pl.CanHandlePlacement(carrier, Vector2.up, pctx));
                            if (canInt && held.GetComponent<ServerPlate>() != null && GetContainerContentsCount(held) > 0)
                            {
                                // Pure physical no-op filter (symmetric with empty_container -> bin in ComputeStationMasks):
                                // Pouring a non-empty plate onto an EMPTY clean plate on a stationary surface just swaps
                                // which identical plate holds the dish (causing infinite plate-to-plate ping-pong).
                                // Strictly preserve: (a) non-empty -> non-empty merging (cnt > 0 -> cnt > 0), and
                                // (b) pouring onto an empty plate riding a moving shuttle (`hostIsDyn`) or `conveyor`.
                                bool targetIsEmptyCleanPlate = false;
                                if (ic.ServerPlate != null)
                                {
                                    targetIsEmptyCleanPlate = (GetContainerContentsCount(go) <= 0);
                                }
                                else if (ic.CleanStack != null)
                                {
                                    GameObject topPl = ic.ServerStack != null ? ic.ServerStack.InspectTopOfStack() : null;
                                    targetIsEmptyCleanPlate = (topPl == null || GetContainerContentsCount(topPl) <= 0);
                                }
                                bool targetOnMover = hostIsDyn || (hostKind == "conveyor");
                                if (targetIsEmptyCleanPlate && !targetOnMover)
                                {
                                    canInt = false;
                                }
                            }
                        }
                        if (reachThr)
                        {
                            ICatchable catchable = held.RequestInterface<ICatchable>();
                            if (catchable != null)
                            {
                                IHandleCatch catcher = ic.Catcher;
                                if (catcher == null && ic.CleanStack != null)
                                {
                                    GameObject top = ic.ServerStack != null ? ic.ServerStack.InspectTopOfStack() : null;
                                    if (top != null) catcher = top.RequestInterface<IHandleCatch>();
                                }
                                if (catcher != null)
                                {
                                    canThr = catcher.CanHandleCatch(catchable, Vector2.up);
                                }
                            }
                        }
                    }
                }
                catch { }

                if (canInt) pInt |= bit;
                if (canWrk) pWrk |= bit;
                if (canThr) pThr |= bit;
            }
        }

        private static void RebuildV4StationsCache(string curScene)
        {
            bool newScene = (curScene != _v4StationScene);
            _v4StationScene = curScene;
            _nextV4StationScan = Time.realtimeSinceStartup + 5.0f;
            ScanHazardColliders();
            _v4Stations.Clear();
            if (newScene)
            {
                _v4StationInitPos.Clear();
                _v4StationPrevPos.Clear();
                _v4StationVel.Clear();
                _v4StationDynNow.Clear();
                _v4MotionPrevTime = -1f;
                _v4Platforms.Clear();
                _v4LiftCandCols.Clear();
                _v4LiftMinY.Clear();
                _v4LiftMaxY.Clear();
                _v4LiftColById.Clear();
                _v4LiftIds.Clear();
            }

            System.Collections.Generic.HashSet<int> dryingIds = new System.Collections.Generic.HashSet<int>();
            try
            {
                WashingStation[] allWs = UnityEngine.Object.FindObjectsOfType<WashingStation>();
                for (int i = 0; i < allWs.Length; i++)
                {
                    if (allWs[i] != null && allWs[i].m_dryingStation != null)
                        dryingIds.Add(allWs[i].m_dryingStation.gameObject.GetInstanceID());
                }
            }
            catch { }

            System.Collections.Generic.HashSet<int> addedIds = new System.Collections.Generic.HashSet<int>();
            ClientAttachStation[] stations = null;
            try { stations = UnityEngine.Object.FindObjectsOfType<ClientAttachStation>(); } catch { }
            if (stations != null)
            {
                for (int i = 0; i < stations.Length; i++)
                {
                    ClientAttachStation st = stations[i];
                    if (st == null) continue;
                    GameObject go = st.gameObject;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;

                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.AttachStation = st;
                    info.Kind = "counter";
                    info.Spawns = "";
                    info.CookerType = "";

                    PickupItemSpawner spawner = go.GetComponent<PickupItemSpawner>();
                    if (spawner == null) spawner = go.GetComponentInChildren<PickupItemSpawner>();
                    if (spawner == null) spawner = go.GetComponentInParent<PickupItemSpawner>();
                    if (spawner != null && spawner.m_itemPrefab != null)
                    {
                        info.Kind = "crate";
                        string on = GetOrderNodeName(spawner.m_itemPrefab);
                        info.Spawns = !string.IsNullOrEmpty(on) ? on : CleanName(spawner.m_itemPrefab.name);
                        info.Choppable = spawner.m_itemPrefab.GetComponent<WorkableItem>() != null;
                        info.Throwable = spawner.m_itemPrefab.GetComponent<ThrowableItem>() != null;
                        info.IsPrep = spawner.m_itemPrefab.GetComponent<PreparationContainer>() != null;
                        info.IsCookablePrep = spawner.m_itemPrefab.GetComponent<CookablePreparationContainer>() != null;
                    }
                    else if (go.GetComponent<ClientPlateStation>() != null) info.Kind = "serving";
                    else if (go.GetComponent<ClientWashingStation>() != null) info.Kind = "washing";
                    else if (dryingIds.Contains(gid)) { info.Kind = "plate_slot"; info.IsDrying = true; }
                    else if (go.GetComponent<ClientPlateReturnStation>() != null || go.CompareTag("PlateReturn")) info.Kind = "plate_slot";
                    else if (go.GetComponent<Workstation>() != null) info.Kind = "chopping_board";
                    else if (go.GetComponent<MixingStation>() != null) { info.Kind = "cooker_station"; info.CookerType = "Mixer"; info.IsMixingStation = true; }
                    else if (go.GetComponent<CookingStation>() != null)
                    {
                        info.Kind = "cooker_station";
                        info.CookerComp = go.GetComponent<CookingStation>();
                        info.CookerType = info.CookerComp.m_stationType.ToString();
                    }
                    else if (go.GetComponent<RubbishBin>() != null) info.Kind = "bin";
                    else if (go.GetComponent<ConveyorStation>() != null)
                    {
                        info.Kind = "conveyor";
                        info.Conveyor = go.GetComponent<ServerConveyorStation>();
                    }
                    else if (go.GetComponent<SwitchStation>() != null)
                    {
                        info.Kind = "switch_portal";
                        info.IsSwitch = true;
                    }
                    else if (go.GetComponent<Terminal>() != null)
                    {
                        info.Kind = "switch_portal";
                        info.TerminalComp = go.GetComponent<Terminal>();
                    }
                    else if (go.GetComponent<CannonSessionInteractable>() != null)
                    {
                        info.Kind = "switch_portal";
                        info.IsCannon = true;
                    }
                    else
                    {
                        MonoBehaviour[] mbs = go.GetComponents<MonoBehaviour>();
                        for (int mi = 0; mi < mbs.Length; mi++)
                        {
                            if (mbs[mi] == null) continue;
                            string tn = mbs[mi].GetType().Name;
                            if (tn.IndexOf("Switch", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                tn.IndexOf("Button", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                tn.IndexOf("Pilot", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                tn.IndexOf("Cannon", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                tn.IndexOf("Lever", StringComparison.OrdinalIgnoreCase) >= 0)
                            {
                                info.Kind = "switch_portal";
                                info.IsSwitch = true;
                                break;
                            }
                        }
                    }
                    info.IsFlammable = go.GetComponent<Flammable>() != null;
                    _v4Stations.Add(info);
                }
            }

            try
            {
                PickupItemSpawner[] allSp = UnityEngine.Object.FindObjectsOfType<PickupItemSpawner>();
                for (int i = 0; i < allSp.Length; i++)
                {
                    PickupItemSpawner sp = allSp[i];
                    if (sp == null || sp.m_itemPrefab == null) continue;
                    GameObject go = sp.gameObject;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    bool dup = false;
                    Vector3 p = go.transform.position;
                    for (int k = 0; k < _v4Stations.Count; k++)
                    {
                        if (_v4Stations[k].Go != null && _v4Stations[k].Kind == "crate" &&
                            (_v4Stations[k].Go.transform.position - p).sqrMagnitude < 0.16f)
                        { dup = true; break; }
                    }
                    if (dup) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.Kind = "crate";
                    string on = GetOrderNodeName(sp.m_itemPrefab);
                    info.Spawns = !string.IsNullOrEmpty(on) ? on : CleanName(sp.m_itemPrefab.name);
                    info.Choppable = sp.m_itemPrefab.GetComponent<WorkableItem>() != null;
                    info.Throwable = sp.m_itemPrefab.GetComponent<ThrowableItem>() != null;
                    info.IsPrep = sp.m_itemPrefab.GetComponent<PreparationContainer>() != null;
                    info.IsCookablePrep = sp.m_itemPrefab.GetComponent<CookablePreparationContainer>() != null;
                    info.CookerType = "";
                    info.IsFlammable = true;
                    _v4Stations.Add(info);
                }
            }
            catch { }

            try
            {
                RubbishBin[] bins = UnityEngine.Object.FindObjectsOfType<RubbishBin>();
                for (int i = 0; i < bins.Length; i++)
                {
                    if (bins[i] == null) continue;
                    GameObject go = bins[i].gameObject;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go; info.Id = gid; info.Kind = "bin"; info.Spawns = ""; info.CookerType = "";
                    _v4Stations.Add(info);
                }
            }
            catch { }

            try
            {
                Teleportal[] tps = UnityEngine.Object.FindObjectsOfType<Teleportal>();
                for (int i = 0; i < tps.Length; i++)
                {
                    Teleportal tp = tps[i];
                    if (tp == null) continue;
                    GameObject go = tp.gameObject;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.Portal = tp;
                    info.Kind = "switch_portal";
                    info.Spawns = "";
                    info.CookerType = "";
                    info.AcceptsPlayer = tp.GetComponent<TeleportalPlayerSender>() != null;
                    info.AcceptsItem = tp.GetComponent<TeleportalAttachmentSender>() != null;
                    _v4Stations.Add(info);
                }
            }
            catch { }

            try
            {
                ClientInteractable[] cis = UnityEngine.Object.FindObjectsOfType<ClientInteractable>();
                for (int i = 0; i < cis.Length; i++)
                {
                    ClientInteractable ci = cis[i];
                    if (ci == null) continue;
                    GameObject go = ci.gameObject;
                    if (go.GetComponent<Workstation>() != null || go.GetComponent<ClientWashingStation>() != null) continue;
                    int gid = go.GetInstanceID();
                    if (!addedIds.Add(gid)) continue;
                    bool isSpecial = go.GetComponent<ClientSessionInteractable>() != null ||
                                     go.GetComponent<SwitchStation>() != null ||
                                     go.GetComponent<PilotMovement>() != null ||
                                     go.GetComponent<PilotRotation>() != null;
                    if (!isSpecial) continue;
                    CachedStationInfo info = new CachedStationInfo();
                    info.Go = go;
                    info.Id = gid;
                    info.Kind = "switch_portal";
                    info.Spawns = "";
                    info.CookerType = "";
                    info.AcceptsPlayer = true;
                    info.TerminalComp = go.GetComponent<Terminal>();
                    info.IsSwitch = go.GetComponent<SwitchStation>() != null;
                    info.IsCannon = go.GetComponent<CannonSessionInteractable>() != null;
                    _v4Stations.Add(info);
                }
            }
            catch { }

            // Lowest station height = lowest kitchen floor reference (multi-floor levels like s_wizard_school_3_4 span ~2m).
            // Also tag stations mounted on secondary/moving GridManagers or Animators/PilotMovement (`IsDyn`) and cache InitPos.
            bool multiGrid = (GridManager.GetActiveCount() > 1);
            float minY = float.PositiveInfinity;
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null) continue;
                Vector3 sp = st.Go.transform.position;
                if (sp.y < minY) minY = sp.y;
                if (!_v4StationInitPos.ContainsKey(st.Id)) _v4StationInitPos[st.Id] = sp;
                bool isDyn = false;
                try
                {
                    if (multiGrid)
                    {
                        GridManager gm = st.Go.GetComponentInParent<GridManager>();
                        if (gm != null && !string.Equals(gm.gameObject.name, "GridManager", StringComparison.Ordinal))
                            isDyn = true;
                    }
                    if (!isDyn && st.Go.GetComponentInParent<PilotMovement>() != null) isDyn = true;
                }
                catch { }
                st.IsDyn = isDyn;
                _v4Stations[i] = st;
            }
            if (!float.IsInfinity(minY))
            {
                _sceneMinFloorY = float.IsNaN(_sceneMinFloorY) || newScene ? minY : Mathf.Min(_sceneMinFloorY, minY);
            }

            // Scan PilotMovement / PilotRotation moving floor platforms once per scene (preserving InitPos/InitRotY!)
            if (_v4Platforms.Count == 0)
            {
                try
                {
                    PilotMovement[] pms = UnityEngine.Object.FindObjectsOfType<PilotMovement>();
                    for (int i = 0; i < pms.Length; i++)
                    {
                        PilotMovement pm = pms[i];
                        if (pm == null || pm.gameObject == null) continue;
                        CachedPlatformInfo pi = new CachedPlatformInfo();
                        pi.Go = pm.gameObject;
                        pi.Id = pm.gameObject.GetInstanceID();
                        pi.Name = CleanName(pm.gameObject.name);
                        pi.IsRotation = (pm is PilotRotation);
                        pi.InitPos = pm.transform.position;
                        pi.InitRotY = pm.transform.eulerAngles.y;
                        _v4Platforms.Add(pi);
                    }
                }
                catch { }
            }

            // Scan ground-layer slab colliders to detect station-less vertical elevators (e.g. s_city_h3)
            if (_v4LiftCandCols.Count == 0 || _v4LiftIds.Count == 0)
            {
                try
                {
                    int glm, gom;
                    GetPhysicsMasks(out glm, out gom);
                    Collider[] allCols = UnityEngine.Object.FindObjectsOfType<Collider>();
                    for (int i = 0; i < allCols.Length; i++)
                    {
                        Collider col = allCols[i];
                        if (col == null || col.isTrigger || !col.enabled || col.gameObject == null || !col.gameObject.activeInHierarchy) continue;
                        if (((1 << col.gameObject.layer) & glm) == 0) continue;
                        if (col.GetComponentInParent<PilotMovement>() != null) continue;
                        if (col.GetComponent<AttachStation>() != null) continue;
                        Bounds b = col.bounds;
                        if (b.size.x < 0.4f || b.size.x > 16.0f || b.size.z < 0.4f || b.size.z > 16.0f) continue;
                        int cid = col.GetInstanceID();
                        if (_v4LiftMinY.ContainsKey(cid)) continue;
                        _v4LiftCandCols.Add(col);
                        _v4LiftMinY[cid] = b.max.y;
                        _v4LiftMaxY[cid] = b.max.y;
                    }
                }
                catch { }
            }
            // Re-attach any already-confirmed vertical elevators into `_v4Stations` across 2s cache rebuilds
            foreach (var kv in _v4LiftColById)
            {
                Collider lcol = kv.Value;
                if (lcol == null || lcol.gameObject == null || !lcol.gameObject.activeInHierarchy) continue;
                if (!addedIds.Add(kv.Key)) continue;
                CachedStationInfo li = new CachedStationInfo();
                li.Go = lcol.gameObject;
                li.Id = kv.Key;
                li.Kind = "switch_portal";
                li.Spawns = "";
                li.CookerType = "";
                li.AcceptsPlayer = true;
                li.AcceptsItem = false;
                li.IsDyn = true;
                li.IsLift = true;
                li.LiftCol = lcol;
                _v4Stations.Add(li);
            }
        }

        private static void WritePlatformsV4(JsonWriter w)
        {
            w.Key("platforms");
            w.BeginArray();
            for (int i = 0; i < _v4Platforms.Count; i++)
            {
                CachedPlatformInfo pi = _v4Platforms[i];
                if (pi.Go == null || !pi.Go.activeInHierarchy) continue;
                w.BeginObject();
                w.Key("id"); w.Value(pi.Id);
                w.Key("name"); w.Value(pi.Name);
                w.Key("is_rot"); w.Value(pi.IsRotation);
                w.Key("pos"); WriteVec3(w, pi.Go.transform.position);
                w.Key("rot_y"); w.Value(Mathf.Round(pi.Go.transform.eulerAngles.y * 100f) / 100f);
                w.Key("init_pos"); WriteVec3(w, pi.InitPos);
                w.Key("init_rot_y"); w.Value(Mathf.Round(pi.InitRotY * 100f) / 100f);
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteLiveStationsV4(JsonWriter w, bool forceScan)
        {
            string curScene = SceneManager.GetActiveScene().name;
            if (forceScan || curScene != _v4StationScene || Time.realtimeSinceStartup >= _nextV4StationScan)
            {
                RebuildV4StationsCache(curScene);
            }

            _objById.Clear();
            if (_players != null)
            {
                for (int i = 0; i < _players.Length; i++)
                {
                    if (_players[i] != null)
                        _objById[_players[i].GetInstanceID()] = _players[i];
                }
            }
            if (_items != null)
            {
                for (int i = 0; i < _items.Length; i++)
                {
                    if (_items[i] != null && _items[i].gameObject != null)
                        _objById[_items[i].gameObject.GetInstanceID()] = _items[i].gameObject;
                }
            }
            for (int i = 0; i < _liveFires.Count; i++)
            {
                if (_liveFires[i] != null && _liveFires[i].gameObject != null)
                    _objById[_liveFires[i].gameObject.GetInstanceID()] = _liveFires[i].gameObject;
            }

            w.Key("stations");
            w.BeginArray();
            for (int i = 0; i < _v4Stations.Count; i++)
            {
                CachedStationInfo st = _v4Stations[i];
                if (st.Go == null || !st.Go.activeInHierarchy) continue;
                _objById[st.Id] = st.Go;

                Vector3 pos = (st.IsLift && st.LiftCol != null)
                    ? new Vector3(st.LiftCol.bounds.center.x, st.LiftCol.bounds.max.y, st.LiftCol.bounds.center.z)
                    : (st.Portal != null && st.Portal.m_teleportPoint != null
                        ? st.Portal.m_teleportPoint.position
                        : st.Go.transform.position);

                bool hasItem = (st.AttachStation != null && st.AttachStation.HasItem());
                bool stOnFire = _onFireIds.Contains(st.Id);
                int pInt, pWrk, pThr;
                ComputeStationMasks(st, stOnFire, out pInt, out pWrk, out pThr);
                w.BeginObject();
                w.Key("id"); w.Value(st.Id);
                w.Key("kind"); w.Value(st.Kind);
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("has_item"); w.Value(hasItem);
                if (stOnFire) { w.Key("on_fire"); w.Value(true); }
                w.Key("p_int"); w.Value(pInt);
                w.Key("p_wrk"); w.Value(pWrk);
                w.Key("p_thr"); w.Value(pThr);
                bool dynNow = _v4StationDynNow.Contains(st.Id) || st.IsDyn;
                if (!dynNow)
                {
                    Vector3 ipos;
                    if (_v4StationInitPos.TryGetValue(st.Id, out ipos) && (pos - ipos).sqrMagnitude > 0.04f)
                        dynNow = true;
                }
                if (dynNow)
                {
                    w.Key("is_dyn"); w.Value(true);
                    Vector2 sv;
                    if (_v4StationVel.TryGetValue(st.Id, out sv) && (sv.x * sv.x + sv.y * sv.y > 1e-4f))
                    {
                        w.Key("vel");
                        w.BeginArray();
                        w.Value(Mathf.Round(sv.x * 100f) / 100f);
                        w.Value(Mathf.Round(sv.y * 100f) / 100f);
                        w.EndArray();
                    }
                }
                if (st.AttachStation != null) { w.Key("has_attach"); w.Value(true); }
                if (!string.IsNullOrEmpty(st.Spawns)) { w.Key("spawns"); w.Value(st.Spawns); }
                if (st.Choppable) { w.Key("choppable"); w.Value(true); }
                if (st.Throwable) { w.Key("throwable"); w.Value(true); }
                if (st.IsPrep) { w.Key("is_prep"); w.Value(true); }
                if (st.IsCookablePrep) { w.Key("is_cookable_prep"); w.Value(true); }
                if (!string.IsNullOrEmpty(st.CookerType)) { w.Key("cooker_type"); w.Value(st.CookerType); }
                if (st.IsDrying) { w.Key("is_drying"); w.Value(true); }
                if (st.IsFlammable) { w.Key("is_flammable"); w.Value(true); }
                if (st.Portal != null)
                {
                    w.Key("is_portal"); w.Value(true);
                    w.Key("accepts_player"); w.Value(st.AcceptsPlayer);
                    w.Key("accepts_item"); w.Value(st.AcceptsItem);
                    if (st.Portal.m_exitPortal != null)
                    {
                        Teleportal etp = st.Portal.m_exitPortal.GetComponent<Teleportal>();
                        Vector3 epos = (etp != null && etp.m_teleportPoint != null)
                            ? etp.m_teleportPoint.position
                            : st.Portal.m_exitPortal.transform.position;
                        w.Key("exit_pos"); WriteVec3(w, epos);
                    }
                }
                else if (st.IsLift && st.LiftCol != null)
                {
                    w.Key("is_portal"); w.Value(true);
                    w.Key("accepts_player"); w.Value(true);
                    w.Key("accepts_item"); w.Value(false);
                    float lmin, lmax;
                    if (_v4LiftMinY.TryGetValue(st.Id, out lmin) && _v4LiftMaxY.TryGetValue(st.Id, out lmax))
                    {
                        float otherY = (Mathf.Abs(pos.y - lmin) < Mathf.Abs(pos.y - lmax)) ? lmax : lmin;
                        w.Key("exit_pos"); WriteVec3(w, new Vector3(pos.x, otherY, pos.z));
                    }
                }
                else if (st.TerminalComp != null)
                {
                    w.Key("is_terminal"); w.Value(true);
                    if (st.TerminalComp.m_pilotableObject != null)
                    {
                        w.Key("exit_pos"); WriteVec3(w, st.TerminalComp.m_pilotableObject.transform.position);
                        w.Key("pilot_target_id"); w.Value(st.TerminalComp.m_pilotableObject.gameObject.GetInstanceID());
                    }
                }
                else if (st.IsSwitch)
                {
                    w.Key("is_switch"); w.Value(true);
                }
                else if (st.IsCannon)
                {
                    w.Key("is_cannon"); w.Value(true);
                }
                else if (st.Conveyor != null)
                {
                    try
                    {
                        GridManager cgm = GameUtils.GetGridManager(st.Go.transform);
                        if (cgm != null)
                        {
                            GridIndex nxtGi = st.Conveyor.GetNextGridIndex();
                            if (nxtGi.X != int.MaxValue)
                            {
                                Vector3 nxtPos = cgm.GetPosFromGridLocation(nxtGi);
                                w.Key("conv_next"); WriteVec3(w, nxtPos);
                            }
                        }
                    }
                    catch { }
                }
                w.EndObject();
            }
            w.EndArray();
        }

        public static string Collect(bool forceScan, bool includeStatic)
        {
            float t0 = Time.realtimeSinceStartup;
            string curScene = SceneManager.GetActiveScene().name;
            if (forceScan) _cachedScene = curScene;
            _seq++;
            _stateSb.Length = 0;
            JsonWriter w = new JsonWriter(_stateSb);
            w.BeginObject();
            w.Key("seq"); w.Value(_seq);
            w.Key("t"); w.Value(Time.time);
            w.Key("scene"); w.Value(curScene);

            ServerKitchenFlowControllerBase flow;
            bool roundActive = EnvControl.IsRoundActive(out flow);
            w.Key("in_round"); w.Value(roundActive);
            w.Key("round_active"); w.Value(roundActive);
            w.Key("user_count"); w.Value(EnvControl.GetUserCount());

            WriteRound(w, flow);
            WritePlayers(w, forceScan);
            WriteCookers(w, forceScan);
            WriteMixers(w, forceScan);
            WriteSinks(w, forceScan);
            WriteItems(w, forceScan);
            WriteOrders(w, flow);
            WriteFires(w, forceScan);

            w.EndObject();

            if (includeStatic && (forceScan || Time.time >= _nextStationScan))
            {
                _nextStationScan = Time.time + 2f;
                try { _stationsJson = CollectStations(); } catch { }
            }
            if (includeStatic && (forceScan || Time.time >= _nextLevelInfoScan))
            {
                _nextLevelInfoScan = Time.time + 2f;
                try { _levelInfoJson = CollectLevelInfo(flow); } catch { }
            }
            string res = _stateSb.ToString();
            LastCollectMs = (Time.realtimeSinceStartup - t0) * 1000f;
            return res;
        }

        // ---------------------------------------------------------------
        private static ServerKitchenFlowControllerBase FindFlow()
        {
            IFlowController f = null;
            try { f = GameUtils.GetFlowController(); } catch { }
            ServerKitchenFlowControllerBase s = f as ServerKitchenFlowControllerBase;
            if (s == null)
            {
                // fallback: single-player always has an in-process server controller
                s = UnityEngine.Object.FindObjectOfType<ServerKitchenFlowControllerBase>();
            }
            return s;
        }

        private static void WriteRound(JsonWriter w, ServerKitchenFlowControllerBase flow)
        {
            w.Key("round");
            w.BeginObject();
            float elapsed = -1f, limit = -1f;
            int baseScore = 0, tips = 0, deductions = 0, totalScore = 0, mult = 0, combo = 0, deliveries = 0;
            if (flow != null)
            {
                object timer = flow.RoundTimer;
                if (timer != null)
                {
                    object e = GetProp(timer, "TimeElapsed");
                    if (e is float) elapsed = (float)e;
                    object l = GetField(timer, "m_timeLimit");
                    if (l is float) limit = (float)l;
                }
                try
                {
                    ServerTeamMonitor mon = flow.GetMonitorForTeam(TeamID.One);
                    if (mon != null && mon.Score != null)
                    {
                        baseScore = mon.Score.TotalBaseScore;
                        tips = mon.Score.TotalTipsScore;
                        deductions = mon.Score.TotalTimeExpireDeductions;
                        totalScore = mon.Score.GetTotalScore();
                        mult = mon.Score.TotalMultiplier;
                        combo = mon.Score.TotalCombo;
                        deliveries = mon.Score.TotalSuccessfulDeliveries;
                    }
                }
                catch { }
            }
            w.Key("time_elapsed"); w.Value(elapsed);
            w.Key("time_limit"); w.Value(limit);
            w.Key("time_remaining"); w.Value(limit >= 0f ? Mathf.Max(limit - elapsed, 0f) : -1f);
            w.Key("score"); w.Value(totalScore);
            w.Key("base_score"); w.Value(baseScore);
            w.Key("tips"); w.Value(tips);
            w.Key("deductions"); w.Value(deductions);
            w.Key("multiplier"); w.Value(mult);
            w.Key("combo"); w.Value(combo);
            w.Key("deliveries"); w.Value(deliveries);
            w.EndObject();
        }

        private static void WritePlayers(JsonWriter w, bool forceScan)
        {
            _heldIds.Clear();
            if (forceScan || Time.time >= _nextPlayerScan)
            {
                _nextPlayerScan = Time.time + 2f;
                try { _players = GameObject.FindGameObjectsWithTag("Player"); }
                catch { _players = new GameObject[0]; }
                Array.Sort(_players, delegate (GameObject a, GameObject b)
                {
                    return string.CompareOrdinal(a.name, b.name);
                });
            }
            if (forceScan || Time.time >= _nextGridScan)
            {
                _nextGridScan = Time.time + 5f;
                _grid = GridManager.GetActiveCount() > 0 ? GridManager.GetActive(0) : null;
            }

            w.Key("grid");
            w.BeginObject();
            w.Key("active"); w.Value(_grid != null);
            if (_grid != null)
            {
                try
                {
                    Point3 hs = _grid.AccessGridHalfSize;
                    w.Key("half_size"); w.BeginArray();
                    w.Value(hs.X); w.Value(hs.Y); w.Value(hs.Z);
                    w.EndArray();
                }
                catch { w.Key("half_size"); w.Null(); }
            }
            else { w.Key("half_size"); w.Null(); }
            w.EndObject();

            w.Key("players");
            w.BeginArray();
            for (int i = 0; i < _players.Length; i++)
            {
                GameObject go = _players[i];
                if (go == null) continue;
                w.BeginObject();
                w.Key("i"); w.Value(i);
                w.Key("id"); w.Value(go.GetInstanceID());
                w.Key("name"); w.Value(go.name);

                Vector3 pos = go.transform.position;
                Vector3 fwd = go.transform.forward;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("fwd"); WriteVec3(w, fwd);
                Rigidbody rb = go.GetComponent<Rigidbody>();
                w.Key("vel"); WriteVec3(w, rb != null ? rb.velocity : Vector3.zero);
                w.Key("grid"); WriteGridIndex(w, pos);

                PlayerControls pc = go.GetComponent<PlayerControls>();
                int playerId = -1;
                if (pc != null && pc.ControlScheme != null)
                    playerId = (int)pc.ControlScheme.Player;
                w.Key("player_id"); w.Value(playerId);

                // Movement input maps directly to world axes:
                //   world_dir = (signX * inputX, -signY * inputY)
                // (PlayerControlsHelper.GetControlAxis). Expose the per-level
                // inversion signs so clients can convert directions exactly.
                int signX = 1, signY = 1;
                if (pc != null)
                {
                    object mov = GetField(pc, "m_movement");
                    if (mov != null)
                    {
                        object ix = GetField(mov, "XAxisAllignment");
                        object iy = GetField(mov, "YAxisAllignment");
                        if (ix != null && (int)ix != 0) signX = -1;
                        if (iy != null && (int)iy != 0) signY = -1;
                    }
                }
                w.Key("move_sign"); w.BeginArray(); w.Value(signX); w.Value(signY); w.EndArray();

                // Echo current inputs (human in sniff mode, bot in drive mode)
                w.Key("input");
                if (pc != null && pc.ControlScheme != null)
                {
                    PlayerControls.ControlSchemeData cs = pc.ControlScheme;
                    w.BeginObject();
                    w.Key("move"); w.BeginArray();
                    w.Value(cs.m_moveX != null ? cs.m_moveX.GetValue() : 0f);
                    w.Value(cs.m_moveY != null ? cs.m_moveY.GetValue() : 0f);
                    w.EndArray();
                    w.Key("pickup"); w.Value(cs.m_pickupButton != null && cs.m_pickupButton.IsDown());
                    w.Key("use"); w.Value(cs.m_worksurfaceUseButton != null && cs.m_worksurfaceUseButton.IsDown());
                    w.Key("dash"); w.Value(cs.m_dashButton != null && cs.m_dashButton.IsDown());
                    w.EndObject();
                }
                else w.Null();

                w.Key("is_interacting");
                bool isInteracting = false;
                int interactingId = 0;
                bool isTeleporting = IsChefTeleporting(go);
                bool isPiloting = (pc != null && !pc.enabled && !isTeleporting);
                if (pc != null)
                {
                    try
                    {
                        ClientInteractable curCi = pc.GetCurrentlyInteracting();
                        if (curCi != null)
                        {
                            isInteracting = true;
                            interactingId = curCi.gameObject.GetInstanceID();
                        }
                    }
                    catch { }
                }
                w.Value(isInteracting);
                w.Key("interacting_id"); w.Value(interactingId);
                w.Key("is_piloting"); w.Value(isPiloting);
                w.Key("incap"); w.Value(IsChefIncapacitated(go));
                w.Key("raw_ok"); w.Value(ComputeRawMoveOk(go, isPiloting));

                w.Key("held");
                IPlayerCarrier carrier = (IPlayerCarrier)go.GetComponent(typeof(IPlayerCarrier));
                GameObject held = null;
                if (carrier != null)
                {
                    try { held = carrier.InspectCarriedItem(PlayerAttachTarget.Default); } catch { }
                }
                if (held == null) w.Null();
                else
                {
                    _heldIds.Add(held.GetInstanceID());
                    WriteItem(w, held);
                }
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteItems(JsonWriter w, bool forceScan)
        {
            // Loose/carried items: scan PhysicalAttachment objects periodically.
            if (forceScan || Time.time >= _nextItemScan)
            {
                _nextItemScan = Time.time + 0.3f;
                try { _items = UnityEngine.Object.FindObjectsOfType<PhysicalAttachment>(); }
                catch { _items = new PhysicalAttachment[0]; }
            }
            w.Key("items");
            w.BeginArray();
            foreach (PhysicalAttachment pa in _items)
            {
                if (pa == null) continue;
                GameObject go = pa.gameObject;
                if (IsGhostOrStackedItem(go)) continue;
                int iidForHost = go.GetInstanceID();
                CachedItemComps ic = GetCachedItemComps(go);
                bool heldNow = _heldIds.Contains(iidForHost);
                w.BeginObject();
                w.Key("id"); w.Value(iidForHost);
                w.Key("name"); w.Value(ic.CleanName);
                w.Key("is_held"); w.Value(heldNow);
                Vector3 pos = go.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("grid"); WriteGridIndex(w, pos);
                w.Key("kind"); w.Value(ic.Kind);
                if (ic.OrderNodeName != null) { w.Key("order_node"); w.Value(ic.OrderNodeName); }
                if (ic.IsPrep) { w.Key("is_prep_container"); w.Value(true); }
                if (ic.IsCookPrep) { w.Key("is_cookable_prep"); w.Value(true); }
                bool isFlying = (ic.ThrowableItem != null && ic.ThrowableItem.IsFlying());
                w.Key("is_throwable"); w.Value(CanObjectBeThrown(go));
                if (isFlying) { w.Key("is_flying"); w.Value(true); }
                if (ic.HasContents)
                {
                    w.Key("contents"); WriteContents(w, go);
                }
                else if (ic.CleanStack != null)
                {
                    GameObject topPl = ic.ServerStack != null ? ic.ServerStack.InspectTopOfStack() : null;
                    if (topPl != null && GetContainerContentsCount(topPl) > 0)
                    {
                        w.Key("contents"); WriteContents(w, topPl);
                    }
                }
                ServerCookingHandler sch = ic.CookHandler;
                if (sch != null)
                {
                    float cp = 0f, ct = 0f;
                    try { cp = sch.GetCookingProgress(); } catch { }
                    try { ct = sch.AccessCookingTime; } catch { }
                    w.Key("cook_progress"); w.Value(cp);
                    w.Key("cook_time"); w.Value(ct);
                    w.Key("cook_station_type"); w.Value(sch.GetRequiredStationType().ToString());
                    try { w.Key("cook_step"); w.Value(sch.AccessCookingType != null ? sch.AccessCookingType.name : null); } catch { }
                    w.Key("is_cooked"); w.Value(sch.IsCooked());
                    w.Key("is_burning"); w.Value(sch.IsBurning());
                }
                ServerMixingHandler smh = ic.MixHandler;
                if (smh != null)
                {
                    float mp = 0f, mt = 0f;
                    try { mp = smh.GetMixingProgress(); } catch { }
                    try { mt = smh.AccessMixingTime; } catch { }
                    w.Key("mix_progress"); w.Value(mp);
                    w.Key("mix_time"); w.Value(mt);
                    w.Key("is_mixed"); w.Value(smh.IsMixed());
                    w.Key("is_overmixed"); w.Value(smh.IsOverMixed());
                }
                // v4.3 exact physical host station, host_on_fire & on_cooker truth (zero distance guessing!)
                string hostKind = heldNow ? "held" : "floor";
                int hostId = 0;
                GameObject hostGo = null;
                bool onCooker = false;
                bool hostOnFire = false;
                bool hostIsDyn = false;
                Vector2 hostVel = Vector2.zero;
                if (!heldNow)
                {
                    int hIdx;
                    if (_itemHostIdx.TryGetValue(iidForHost, out hIdx) && hIdx >= 0 && hIdx < _v4Stations.Count)
                    {
                        CachedStationInfo hst = _v4Stations[hIdx];
                        hostId = hst.Id;
                        hostGo = hst.Go;
                        hostKind = hst.IsMixingStation ? "mixing_station" : hst.Kind;
                        hostOnFire = _onFireIds.Contains(hostId);
                        hostIsDyn = _v4StationDynNow.Contains(hostId) || hst.IsDyn;
                        if (hostIsDyn)
                        {
                            _v4StationVel.TryGetValue(hostId, out hostVel);
                        }
                        if (sch != null && hst.CookerComp != null)
                        {
                            try { onCooker = (hst.CookerComp.m_stationType == sch.GetRequiredStationType()); }
                            catch { onCooker = true; }
                        }
                        if (smh != null && hst.IsMixingStation)
                        {
                            onCooker = true;
                        }
                    }
                }
                w.Key("host_id"); w.Value(hostId);
                w.Key("host_kind"); w.Value(hostKind);
                w.Key("on_cooker"); w.Value(onCooker);
                if (hostOnFire) { w.Key("host_on_fire"); w.Value(true); }
                if (hostIsDyn)
                {
                    w.Key("host_is_dyn"); w.Value(true);
                    if (hostVel.x * hostVel.x + hostVel.y * hostVel.y > 1e-4f)
                    {
                        w.Key("host_vel");
                        w.BeginArray();
                        w.Value(Mathf.Round(hostVel.x * 100f) / 100f);
                        w.Value(Mathf.Round(hostVel.y * 100f) / 100f);
                        w.EndArray();
                    }
                }
                bool selfOnFire = false;
                ServerFlammable iflm = ic.Flammable;
                if (iflm != null)
                {
                    try { selfOnFire = iflm.OnFire(); } catch { }
                    w.Key("on_fire"); w.Value(selfOnFire);
                    if (selfOnFire)
                    {
                        float fs = ToFloat(GetField(iflm, "m_fireStrength"));
                        w.Key("fire_strength"); w.Value(fs >= 0f ? fs : 1.0f);
                    }
                }
                int ipInt, ipWrk, ipThr;
                ComputeItemMasks(go, ic, pos, heldNow, isFlying, hostKind, hostGo, hostIsDyn, selfOnFire || hostOnFire, out ipInt, out ipWrk, out ipThr);
                w.Key("p_int"); w.Value(ipInt);
                w.Key("p_wrk"); w.Value(ipWrk);
                w.Key("p_thr"); w.Value(ipThr);
                if (ic.PlateStackBase != null)
                {
                    try { w.Key("plate_count"); w.Value(ic.PlateStackBase.GetCount()); } catch { }
                    w.Key("is_dirty_stack"); w.Value(ic.DirtyStack != null);
                }
                if (ic.ClientWorkable != null || ic.ServerWorkable != null)
                {
                    w.Key("is_workable"); w.Value(true);
                    int stages = (ic.WorkableItem != null && ic.WorkableItem.m_stages > 1) ? ic.WorkableItem.m_stages : 8;
                    int cps = 1;
                    int prog = 0;
                    int subProg = 0;
                    object srcObj = (ic.ServerWorkable != null) ? (object)ic.ServerWorkable : (object)ic.ClientWorkable;
                    object oCps = GetField(srcObj, "m_chopsPerSlice");
                    if (oCps is int && (int)oCps > 0) cps = (int)oCps;
                    object oProg = GetField(srcObj, "m_progress");
                    if (oProg is int) prog = (int)oProg;
                    object oSub = GetField(srcObj, "m_subProgress");
                    if (oSub is int) subProg = (int)oSub;
                    float denom = Mathf.Max((float)(cps * (stages - 1)), 1f);
                    float fullProgress = Mathf.Clamp01((float)(prog * cps + subProg) / denom);
                    w.Key("work_progress"); w.Value(fullProgress);
                    w.Key("work_stages"); w.Value(stages);
                    w.Key("chops_per_slice"); w.Value(cps);
                }
                w.EndObject();
            }
            w.EndArray();
        }

        private static string ClassifyItem(GameObject go)
        {
            if (go.GetComponent<DirtyPlateStack>() != null) return "dirty_plate_stack";
            if (go.GetComponent<CleanPlateStack>() != null) return "clean_plate_stack";
            if (go.GetComponent<Plate>() != null) return "plate";
            if (go.GetComponent<CookableContainer>() != null || go.GetComponent<MixableContainer>() != null) return "utensil";
            if (go.GetComponent<CarryableItem>() != null) return "carryable";
            return "object";
        }

        private static string GetOrderNodeName(GameObject go)
        {
            if (go == null) return null;
            try
            {
                GameObject cur = go;
                for (int guard = 0; guard < 5 && cur != null; guard++)
                {
                    PreparationContainer pc = cur.GetComponent<PreparationContainer>();
                    if (pc != null && pc.m_ingredientOrderNode != null)
                        return pc.m_ingredientOrderNode.name;
                    IngredientPropertiesComponent ipc = cur.GetComponent<IngredientPropertiesComponent>();
                    if (ipc != null)
                    {
                        UnityEngine.Object on = GetField(ipc, "m_ingredientOrderNode") as UnityEngine.Object;
                        if (on != null) return on.name;
                    }
                    WorkableItem wi = cur.GetComponent<WorkableItem>();
                    if (wi == null || wi.GetNextPrefab() == null) break;
                    cur = wi.GetNextPrefab();
                }
            }
            catch { }
            return null;
        }

        private static void WritePrefabMeta(JsonWriter w, GameObject prefab)
        {
            if (prefab == null) return;
            WorkableItem wi = prefab.GetComponent<WorkableItem>();
            GameObject finalPrefab = prefab;
            int guard = 0;
            while (finalPrefab != null && guard < 4)
            {
                WorkableItem cwi = finalPrefab.GetComponent<WorkableItem>();
                if (cwi == null || cwi.GetNextPrefab() == null) break;
                finalPrefab = cwi.GetNextPrefab();
                guard++;
            }
            string ordNode = GetOrderNodeName(prefab);
            if (ordNode == null && finalPrefab != null) ordNode = GetOrderNodeName(finalPrefab);
            if (ordNode != null) { w.Key("spawns_order_node"); w.Value(ordNode); }
            w.Key("spawns_choppable"); w.Value(wi != null);
            if (wi != null)
            {
                w.Key("spawns_chop_stages"); w.Value(wi.m_stages);
                GameObject nxt = wi.GetNextPrefab();
                w.Key("spawns_chopped_throwable"); w.Value(nxt != null && nxt.GetComponent<ThrowableItem>() != null);
            }
            w.Key("spawns_throwable"); w.Value(prefab.GetComponent<ThrowableItem>() != null);
            GameObject checkPrep = finalPrefab != null ? finalPrefab : prefab;
            bool isPrep = prefab.GetComponent<PreparationContainer>() != null || checkPrep.GetComponent<PreparationContainer>() != null;
            bool isCookPrep = prefab.GetComponent<CookablePreparationContainer>() != null || checkPrep.GetComponent<CookablePreparationContainer>() != null;
            if (isPrep) { w.Key("spawns_is_prep"); w.Value(true); }
            if (isCookPrep) { w.Key("spawns_is_cookable_prep"); w.Value(true); }
            CookingHandler ch = prefab.GetComponent<CookingHandler>();
            if (ch == null && checkPrep != null) ch = checkPrep.GetComponent<CookingHandler>();
            if (ch != null)
            {
                w.Key("spawns_cook_station"); w.Value(ch.m_stationType.ToString());
                if (ch.m_cookingType != null) { w.Key("spawns_cook_step"); w.Value(ch.m_cookingType.name); }
                w.Key("spawns_cook_time"); w.Value(ch.m_cookingtime);
            }
        }

        /// <summary>One-shot census of attach stations (STATIONS command).</summary>
        public static string CollectStations()
        {
            StringBuilder sb = new StringBuilder(8192);
            JsonWriter w = new JsonWriter(sb);
            w.BeginObject();
            w.Key("scene"); w.Value(SceneManager.GetActiveScene().name);
            GridManager grid = GridManager.GetActiveCount() > 0 ? GridManager.GetActive(0) : null;
            if (grid != null)
            {
                try
                {
                    Vector3 g0 = grid.GetPosFromGridLocation(new GridIndex(0, 0, 0));
                    Vector3 g1 = grid.GetPosFromGridLocation(new GridIndex(1, 0, 1));
                    w.Key("grid_origin"); WriteVec3(w, g0);
                    w.Key("cell_size"); WriteVec3(w, g1 - g0);
                }
                catch { }
            }
            // Track drying stations linked from WashingStations so we tag is_drying accurately!
            System.Collections.Generic.HashSet<int> dryingIds = new System.Collections.Generic.HashSet<int>();
            try
            {
                WashingStation[] allWs = UnityEngine.Object.FindObjectsOfType<WashingStation>();
                foreach (WashingStation ws in allWs)
                {
                    if (ws != null && ws.m_dryingStation != null)
                        dryingIds.Add(ws.m_dryingStation.gameObject.GetInstanceID());
                }
            }
            catch { }

            w.Key("stations");
            w.BeginArray();
            ClientAttachStation[] stations = UnityEngine.Object.FindObjectsOfType<ClientAttachStation>();
            foreach (ClientAttachStation st in stations)
            {
                if (st == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(st.gameObject.GetInstanceID());
                w.Key("name"); w.Value(CleanName(st.gameObject.name));
                Vector3 pos = st.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                if (grid != null)
                {
                    GridIndex gi = grid.GetGridLocationFromPos(pos);
                    w.Key("grid"); w.BeginArray(); w.Value(gi.X); w.Value(gi.Y); w.Value(gi.Z); w.EndArray();
                }
                else { w.Key("grid"); w.Null(); }
                // Export crate ingredient prefab & exact ground-truth prefab properties (zero hardcoding!)
                PickupItemSpawner spawner = st.gameObject.GetComponent<PickupItemSpawner>();
                if (spawner == null) spawner = st.gameObject.GetComponentInChildren<PickupItemSpawner>();
                if (spawner == null) spawner = st.gameObject.GetComponentInParent<PickupItemSpawner>();
                if (spawner != null && spawner.m_itemPrefab != null)
                {
                    w.Key("spawns"); w.Value(CleanName(spawner.m_itemPrefab.name));
                    WritePrefabMeta(w, spawner.m_itemPrefab);
                }
                else
                {
                    w.Key("spawns"); w.Null();
                }
                w.Key("is_serving"); w.Value(st.gameObject.GetComponent<ClientPlateStation>() != null);
                bool isDry = dryingIds.Contains(st.gameObject.GetInstanceID());
                w.Key("is_drying"); w.Value(isDry);
                w.Key("is_plate_return"); w.Value(!isDry && (st.gameObject.GetComponent<ClientPlateReturnStation>() != null || st.gameObject.CompareTag("PlateReturn")));
                w.Key("is_washing"); w.Value(st.gameObject.GetComponent<ClientWashingStation>() != null);
                w.Key("is_chopping_board"); w.Value(st.gameObject.GetComponent<Workstation>() != null);
                CookingStation cs = st.gameObject.GetComponent<CookingStation>();
                MixingStation ms = st.gameObject.GetComponent<MixingStation>();
                w.Key("is_mixer"); w.Value(ms != null);
                w.Key("is_cooker"); w.Value(cs != null || ms != null);
                if (cs != null) { w.Key("cooker_type"); w.Value(cs.m_stationType.ToString()); }
                else if (ms != null) { w.Key("cooker_type"); w.Value("Mixer"); }
                w.Key("is_bin"); w.Value(st.gameObject.GetComponent<RubbishBin>() != null);
                ServerConveyorStation scs = st.gameObject.GetComponent<ServerConveyorStation>();
                ConveyorStation conv = st.gameObject.GetComponent<ConveyorStation>();
                w.Key("is_conveyor"); w.Value(conv != null);
                if (scs != null && conv != null)
                {
                    try
                    {
                        w.Key("conveyor_speed"); w.Value(scs.GetConveySpeed());
                        GridManager cgm = GameUtils.GetGridManager(st.transform);
                        if (cgm != null)
                        {
                            GridIndex nxtGi = scs.GetNextGridIndex();
                            if (nxtGi.X != int.MaxValue)
                            {
                                Vector3 nxtPos = cgm.GetPosFromGridLocation(nxtGi);
                                w.Key("conveyor_next_pos"); WriteVec3(w, nxtPos);
                            }
                        }
                    }
                    catch { }
                }
                w.Key("is_flammable"); w.Value(st.gameObject.GetComponent<Flammable>() != null);
                bool isSwitch = false;
                try
                {
                    MonoBehaviour[] mbs = st.gameObject.GetComponents<MonoBehaviour>();
                    for (int mi = 0; mi < mbs.Length; mi++)
                    {
                        if (mbs[mi] == null) continue;
                        string tn = mbs[mi].GetType().Name;
                        if (tn.IndexOf("Switch", StringComparison.OrdinalIgnoreCase) >= 0 ||
                            tn.IndexOf("Button", StringComparison.OrdinalIgnoreCase) >= 0 ||
                            tn.IndexOf("Pilot", StringComparison.OrdinalIgnoreCase) >= 0 ||
                            tn.IndexOf("Lever", StringComparison.OrdinalIgnoreCase) >= 0)
                        {
                            isSwitch = true;
                            break;
                        }
                    }
                }
                catch { }
                w.Key("is_switch"); w.Value(isSwitch);
                w.EndObject();
            }
            // Also scan PickupItemSpawners that may NOT sit on a ClientAttachStation
            w.EndArray();
            w.Key("crates");
            w.BeginArray();
            PickupItemSpawner[] allSpawners = UnityEngine.Object.FindObjectsOfType<PickupItemSpawner>();
            foreach (PickupItemSpawner sp in allSpawners)
            {
                if (sp == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(sp.gameObject.GetInstanceID());
                w.Key("name"); w.Value(CleanName(sp.gameObject.name));
                w.Key("spawns"); w.Value(sp.m_itemPrefab != null ? CleanName(sp.m_itemPrefab.name) : null);
                WritePrefabMeta(w, sp.m_itemPrefab);
                Vector3 pos = sp.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                if (grid != null)
                {
                    GridIndex gi = grid.GetGridLocationFromPos(pos);
                    w.Key("grid"); w.BeginArray(); w.Value(gi.X); w.Value(gi.Y); w.Value(gi.Z); w.EndArray();
                }
                else { w.Key("grid"); w.Null(); }
                w.EndObject();
            }
            w.EndArray();
            // Export conveyor/auto-spawners (TriggerAttachedSpawn) for conveyor-fed levels (4-1, 5-1, Kevin 8)
            w.Key("auto_spawners");
            w.BeginArray();
            try
            {
                TriggerAttachedSpawn[] autoSp = UnityEngine.Object.FindObjectsOfType<TriggerAttachedSpawn>();
                foreach (TriggerAttachedSpawn tas in autoSp)
                {
                    if (tas == null || tas.m_attachmentPrefabs == null) continue;
                    w.BeginObject();
                    w.Key("name"); w.Value(CleanName(tas.gameObject.name));
                    Vector3 spos = tas.m_gridPointSelector != null ? tas.m_gridPointSelector.position : tas.transform.position;
                    w.Key("pos"); WriteVec3(w, spos);
                    w.Key("spawn_in_order"); w.Value(tas.m_spawnInOrder);
                    w.Key("prefabs");
                    w.BeginArray();
                    foreach (TriggerAttachedSpawn.WeightedPrefab wp in tas.m_attachmentPrefabs)
                    {
                        if (wp == null || wp.AttachmentPrefab == null) continue;
                        w.BeginObject();
                        w.Key("spawns"); w.Value(CleanName(wp.AttachmentPrefab.name));
                        w.Key("weight"); w.Value(wp.Weight);
                        WritePrefabMeta(w, wp.AttachmentPrefab);
                        w.EndObject();
                    }
                    w.EndArray();
                    w.EndObject();
                }
            }
            catch { }
            w.EndArray();

            // Export ALL occupied cells from ALL GridManagers at ANY (gx, gy, gz) by reading m_gridOccupancy directly!
            w.Key("grid_occupied");
            w.BeginArray();
            System.Collections.Generic.List<GridManager> allGms = new System.Collections.Generic.List<GridManager>();
            try
            {
                int gmCount = GridManager.GetActiveCount();
                for (int i = 0; i < gmCount; i++)
                {
                    GridManager gm = GridManager.GetActive(i);
                    if (gm != null && !allGms.Contains(gm)) allGms.Add(gm);
                }
            }
            catch { }
            try
            {
                GridManager[] foundGms = UnityEngine.Object.FindObjectsOfType<GridManager>();
                for (int i = 0; i < foundGms.Length; i++)
                {
                    if (foundGms[i] != null && !allGms.Contains(foundGms[i])) allGms.Add(foundGms[i]);
                }
            }
            catch { }
            for (int gmIdx = 0; gmIdx < allGms.Count; gmIdx++)
            {
                GridManager gm = allGms[gmIdx];
                System.Collections.Generic.Dictionary<GridIndex, GameObject> dict =
                    GetField(gm, "m_gridOccupancy") as System.Collections.Generic.Dictionary<GridIndex, GameObject>;
                if (dict != null)
                {
                    foreach (System.Collections.Generic.KeyValuePair<GridIndex, GameObject> kv in dict)
                    {
                        GameObject occ = kv.Value;
                        if (occ == null) continue;
                        GridIndex gi = kv.Key;
                        w.BeginObject();
                        Vector3 opos = occ.transform.position;
                        w.Key("pos"); WriteVec3(w, opos);
                        w.Key("grid"); w.BeginArray(); w.Value(gi.X); w.Value(gi.Y); w.Value(gi.Z); w.EndArray();
                        w.Key("gm_index"); w.Value(gmIdx);
                        w.Key("name"); w.Value(CleanName(occ.name));
                        w.Key("is_bin"); w.Value(occ.GetComponent<RubbishBin>() != null);
                        w.Key("is_flammable"); w.Value(occ.GetComponent<Flammable>() != null);
                        Travelator trav = occ.GetComponent<Travelator>();
                        w.Key("is_travelator"); w.Value(trav != null);
                        if (trav != null)
                        {
                            Vector3 tv = Vector3.zero;
                            try { tv = trav.CalculateVelocityAtPoint(opos, null); } catch { }
                            w.Key("travelator_vel"); WriteVec3(w, tv);
                        }
                        w.EndObject();
                    }
                }
            }
            w.EndArray();
            // Export exact Teleportal pairs (m_teleportPoint -> m_exitPortal)
            w.Key("portals");
            w.BeginArray();
            System.Collections.Generic.List<Vector3> portalSeedPositions = new System.Collections.Generic.List<Vector3>();
            try
            {
                Teleportal[] tps = UnityEngine.Object.FindObjectsOfType<Teleportal>();
                for (int i = 0; i < tps.Length; i++)
                {
                    Teleportal tp = tps[i];
                    if (tp == null) continue;
                    w.BeginObject();
                    w.Key("id"); w.Value(tp.gameObject.GetInstanceID());
                    w.Key("name"); w.Value(CleanName(tp.gameObject.name));
                    Vector3 ppos = tp.m_teleportPoint != null ? tp.m_teleportPoint.position : tp.transform.position;
                    w.Key("pos"); WriteVec3(w, ppos);
                    portalSeedPositions.Add(ppos);
                    if (tp.m_exitPortal != null)
                    {
                        Teleportal exitTp = tp.m_exitPortal.GetComponent<Teleportal>();
                        Vector3 epos = (exitTp != null && exitTp.m_teleportPoint != null) ? exitTp.m_teleportPoint.position : tp.m_exitPortal.transform.position;
                        w.Key("exit_id"); w.Value(tp.m_exitPortal.GetInstanceID());
                        w.Key("exit_pos"); WriteVec3(w, epos);
                        portalSeedPositions.Add(epos);
                    }
                    else
                    {
                        w.Key("exit_pos"); w.Null();
                    }
                    w.Key("accepts_player"); w.Value(tp.GetComponent<TeleportalPlayerSender>() != null);
                    w.Key("accepts_item"); w.Value(tp.GetComponent<TeleportalAttachmentSender>() != null);
                    w.Key("cooldown"); w.Value(tp.m_cooldownTime);
                    w.EndObject();
                }
            }
            catch { }
            w.EndArray();

            // Export dynamic mechanisms (moving platforms, rotating platforms, cannons, multi-GridManagers)
            w.Key("grid_managers");
            w.BeginArray();
            for (int gmIdx = 0; gmIdx < allGms.Count; gmIdx++)
            {
                GridManager gm = allGms[gmIdx];
                if (gm == null) continue;
                try
                {
                    Vector3 gm0 = gm.GetPosFromGridLocation(new GridIndex(0, 0, 0));
                    Vector3 gm1 = gm.GetPosFromGridLocation(new GridIndex(1, 0, 1));
                    w.BeginObject();
                    w.Key("index"); w.Value(gmIdx);
                    w.Key("name"); w.Value(CleanName(gm.gameObject.name));
                    w.Key("origin"); WriteVec3(w, gm0);
                    w.Key("cell_size"); WriteVec3(w, gm1 - gm0);
                    w.EndObject();
                }
                catch { }
            }
            w.EndArray();

            w.Key("dynamic_gimmicks");
            w.BeginArray();
            try
            {
                PilotMovement[] pms = UnityEngine.Object.FindObjectsOfType<PilotMovement>();
                foreach (PilotMovement pm in pms)
                {
                    if (pm == null) continue;
                    w.BeginObject();
                    w.Key("kind"); w.Value("pilot_movement");
                    w.Key("name"); w.Value(CleanName(pm.gameObject.name));
                    w.Key("pos"); WriteVec3(w, pm.transform.position);
                    w.Key("speed"); w.Value(pm.MoveSpeed);
                    w.EndObject();
                }
                PilotRotation[] prs = UnityEngine.Object.FindObjectsOfType<PilotRotation>();
                foreach (PilotRotation pr in prs)
                {
                    if (pr == null) continue;
                    w.BeginObject();
                    w.Key("kind"); w.Value("pilot_rotation");
                    w.Key("name"); w.Value(CleanName(pr.gameObject.name));
                    w.Key("pos"); WriteVec3(w, pr.transform.position);
                    w.EndObject();
                }
                ServerCannon[] cans = UnityEngine.Object.FindObjectsOfType<ServerCannon>();
                foreach (ServerCannon sc in cans)
                {
                    if (sc == null) continue;
                    w.BeginObject();
                    w.Key("kind"); w.Value("cannon");
                    w.Key("name"); w.Value(CleanName(sc.gameObject.name));
                    w.Key("pos"); WriteVec3(w, sc.transform.position);
                    w.EndObject();
                }
            }
            catch { }
            w.EndArray();

            // Exact Unity Physics walkability + thin-wall blocked-edge scan (GroundCast + OverlapSphere + SphereCast)
            WritePhysicsWalkability(w, grid, stations, portalSeedPositions);

            w.EndObject();
            return sb.ToString();
        }

        private static bool IsIgnorableObstacle(Collider col, float floorY)
        {
            if (col == null) return true;
            if (col.isTrigger) return true;
            if (col.bounds.max.y <= floorY + 0.22f) return true;
            Transform tr = col.transform;
            if (tr.GetComponentInParent<PlayerControls>() != null) return true;
            if (tr.GetComponentInParent<PhysicalAttachment>() != null) return true;
            if (tr.GetComponentInParent<Travelator>() != null) return true;
            if (tr.GetComponentInParent<Teleportal>() != null) return true;
            if (tr.GetComponentInParent<RespawnCollider>() != null) return true;
            return false;
        }

        private static bool TryProbeWalkableCell(Vector3 cellXZ, float refY, int landscapeMask, int obstacleMask, out float floorY)
        {
            floorY = refY;
            Vector3 origin = new Vector3(cellXZ.x, refY + 1.35f, cellXZ.z);
            RaycastHit[] hits = Physics.SphereCastAll(origin, 0.16f, Vector3.down, 2.7f, landscapeMask, QueryTriggerInteraction.Ignore);
            bool foundFloor = false;
            float bestDiff = 999f;
            Collider floorCol = null;
            for (int i = 0; i < hits.Length; i++)
            {
                RaycastHit h = hits[i];
                if (h.collider == null) continue;
                if (Vector3.Dot(h.normal, Vector3.up) < 0.53f) continue; // GroundCast c_maxGroundAngle = 58 deg
                float dy = Mathf.Abs(h.point.y - refY);
                if (dy > 0.85f) continue;
                Transform tr = h.collider.transform;
                if (tr.GetComponentInParent<RespawnCollider>() != null) continue;
                if (tr.GetComponentInParent<ClientAttachStation>() != null) continue;
                if (tr.GetComponentInParent<RubbishBin>() != null) continue;
                if (tr.GetComponentInParent<PickupItemSpawner>() != null) continue;
                if (tr.GetComponentInParent<PlayerControls>() != null) continue;
                if (tr.GetComponentInParent<PhysicalAttachment>() != null) continue;
                if (dy < bestDiff)
                {
                    bestDiff = dy;
                    floorY = h.point.y;
                    floorCol = h.collider;
                    foundFloor = true;
                }
            }
            if (!foundFloor) return false;

            // Reject cells inside a RespawnCollider hazard volume (pit/water/lava)
            Collider[] trigCols = Physics.OverlapSphere(new Vector3(cellXZ.x, floorY + 0.30f, cellXZ.z), 0.20f, ~0, QueryTriggerInteraction.Collide);
            for (int i = 0; i < trigCols.Length; i++)
            {
                if (trigCols[i] != null && trigCols[i].transform.GetComponentInParent<RespawnCollider>() != null)
                    return false;
            }

            // Body clearance at chef torso height (radius 0.28m, y = floorY + 0.58m)
            Collider[] obs = Physics.OverlapSphere(new Vector3(cellXZ.x, floorY + 0.58f, cellXZ.z), 0.28f, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < obs.Length; i++)
            {
                if (obs[i] == floorCol) continue;
                if (IsIgnorableObstacle(obs[i], floorY)) continue;
                return false;
            }
            return true;
        }

        private static bool IsEdgePassable(Vector3 p1, float y1, Vector3 p2, float y2, int landscapeMask, int obstacleMask)
        {
            if (Mathf.Abs(y2 - y1) > 0.72f) return false; // PlayerControls.MovementData.StepHeightMax = 0.65f
            float midY;
            Vector3 mid = (p1 + p2) * 0.5f;
            if (!TryProbeWalkableCell(mid, (y1 + y2) * 0.5f, landscapeMask, obstacleMask, out midY))
                return false;
            float baseH = Mathf.Max(y1, y2);
            Vector3 a = new Vector3(p1.x, baseH + 0.58f, p1.z);
            Vector3 b = new Vector3(p2.x, baseH + 0.58f, p2.z);
            Vector3 delta = b - a;
            float dist = delta.magnitude;
            if (dist < 1e-4f) return true;
            RaycastHit[] hits = Physics.SphereCastAll(a, 0.20f, delta / dist, dist, obstacleMask, QueryTriggerInteraction.Ignore);
            for (int i = 0; i < hits.Length; i++)
            {
                if (hits[i].collider == null) continue;
                if (IsIgnorableObstacle(hits[i].collider, baseH)) continue;
                return false;
            }
            return true;
        }

        private static void WritePhysicsWalkability(
            JsonWriter w,
            GridManager grid,
            ClientAttachStation[] stations,
            System.Collections.Generic.List<Vector3> portalSeedPositions)
        {
            w.Key("walkable_cells");
            w.BeginArray();
            System.Collections.Generic.List<int[]> blockedEdges = new System.Collections.Generic.List<int[]>();
            try
            {
                if (grid != null)
                {
                    Vector3 g0 = grid.GetPosFromGridLocation(new GridIndex(0, 0, 0));
                    Vector3 g1 = grid.GetPosFromGridLocation(new GridIndex(1, 0, 1));
                    float csx = Mathf.Abs(g1.x - g0.x); if (csx < 0.1f) csx = 1.2f;
                    float csz = Mathf.Abs(g1.z - g0.z); if (csz < 0.1f) csz = 1.2f;

                    int landscapeMask = ~0;
                    int obstacleMask = ~0;
                    GameObject[] pls = new GameObject[0];
                    try { pls = GameObject.FindGameObjectsWithTag("Player"); } catch { }
                    if (pls != null && pls.Length > 0 && pls[0] != null)
                    {
                        GroundCast gc = pls[0].GetComponent<GroundCast>();
                        if (gc != null)
                        {
                            object lm = GetField(gc, "m_landscapeMask");
                            if (lm is LayerMask) landscapeMask = ((LayerMask)lm).value;
                        }
                        int playerLayer = pls[0].layer;
                        int mask = 0;
                        for (int l = 0; l < 32; l++)
                        {
                            if (l == playerLayer) continue;
                            if (!Physics.GetIgnoreLayerCollision(playerLayer, l))
                                mask |= (1 << l);
                        }
                        if (mask != 0) obstacleMask = mask;
                    }

                    // Determine bounding box around all stations, players, and portals
                    int stMinGx = int.MaxValue, stMaxGx = int.MinValue, stMinGz = int.MaxValue, stMaxGz = int.MinValue;
                    System.Collections.Generic.List<Vector3> primarySeeds = new System.Collections.Generic.List<Vector3>();
                    System.Collections.Generic.List<Vector3> secondarySeeds = new System.Collections.Generic.List<Vector3>();
                    if (pls != null)
                    {
                        for (int i = 0; i < pls.Length; i++)
                        {
                            if (pls[i] == null) continue;
                            Vector3 p = pls[i].transform.position;
                            primarySeeds.Add(p);
                            int gx = Mathf.RoundToInt((p.x - g0.x) / csx);
                            int gz = Mathf.RoundToInt((p.z - g0.z) / csz);
                            if (gx < stMinGx) stMinGx = gx; if (gx > stMaxGx) stMaxGx = gx;
                            if (gz < stMinGz) stMinGz = gz; if (gz > stMaxGz) stMaxGz = gz;
                        }
                    }
                    for (int i = 0; i < portalSeedPositions.Count; i++)
                    {
                        Vector3 p = portalSeedPositions[i];
                        primarySeeds.Add(p);
                        int gx = Mathf.RoundToInt((p.x - g0.x) / csx);
                        int gz = Mathf.RoundToInt((p.z - g0.z) / csz);
                        if (gx < stMinGx) stMinGx = gx; if (gx > stMaxGx) stMaxGx = gx;
                        if (gz < stMinGz) stMinGz = gz; if (gz > stMaxGz) stMaxGz = gz;
                    }
                    try
                    {
                        PilotMovement[] pms = UnityEngine.Object.FindObjectsOfType<PilotMovement>();
                        foreach (PilotMovement pm in pms)
                        {
                            if (pm != null) primarySeeds.Add(pm.transform.position);
                        }
                    }
                    catch { }
                    int[] dxs = new int[] { 1, -1, 0, 0 };
                    int[] dzs = new int[] { 0, 0, 1, -1 };
                    for (int i = 0; i < stations.Length; i++)
                    {
                        if (stations[i] == null) continue;
                        Vector3 sp = stations[i].transform.position;
                        int gx = Mathf.RoundToInt((sp.x - g0.x) / csx);
                        int gz = Mathf.RoundToInt((sp.z - g0.z) / csz);
                        if (gx < stMinGx) stMinGx = gx; if (gx > stMaxGx) stMaxGx = gx;
                        if (gz < stMinGz) stMinGz = gz; if (gz > stMaxGz) stMaxGz = gz;
                    }
                    // Secondary interior seeds: only cardinal neighbors of stations strictly INSIDE station bbox
                    for (int i = 0; i < stations.Length; i++)
                    {
                        if (stations[i] == null) continue;
                        Vector3 sp = stations[i].transform.position;
                        int gx = Mathf.RoundToInt((sp.x - g0.x) / csx);
                        int gz = Mathf.RoundToInt((sp.z - g0.z) / csz);
                        for (int d = 0; d < 4; d++)
                        {
                            int ngx = gx + dxs[d], ngz = gz + dzs[d];
                            if (ngx > stMinGx && ngx < stMaxGx && ngz > stMinGz && ngz < stMaxGz)
                                secondarySeeds.Add(new Vector3(g0.x + ngx * csx, sp.y, g0.z + ngz * csz));
                        }
                    }

                    if (stMinGx <= stMaxGx)
                    {
                        int minGx = stMinGx - 3, maxGx = stMaxGx + 3;
                        int minGz = stMinGz - 3, maxGz = stMaxGz + 3;
                        var visited = new System.Collections.Generic.Dictionary<long, float>();
                        var compOf = new System.Collections.Generic.Dictionary<long, int>();
                        var isPrimaryComp = new System.Collections.Generic.HashSet<int>();
                        var q = new System.Collections.Generic.Queue<long>();
                        var blockedSet = new System.Collections.Generic.HashSet<string>();
                        int nextComp = 0;

                        System.Action<System.Collections.Generic.List<Vector3>, bool> runSeeds = (seedList, primary) =>
                        {
                            int bMinGx = primary ? minGx : stMinGx;
                            int bMaxGx = primary ? maxGx : stMaxGx;
                            int bMinGz = primary ? minGz : stMinGz;
                            int bMaxGz = primary ? maxGz : stMaxGz;
                            for (int si = 0; si < seedList.Count; si++)
                            {
                                Vector3 sp = seedList[si];
                                int sgx = Mathf.RoundToInt((sp.x - g0.x) / csx);
                                int sgz = Mathf.RoundToInt((sp.z - g0.z) / csz);
                                if (sgx < bMinGx || sgx > bMaxGx || sgz < bMinGz || sgz > bMaxGz) continue;
                                long skey = (((long)(sgx + 10000)) << 20) | (long)(sgz + 10000);
                                if (visited.ContainsKey(skey)) continue;
                                Vector3 scenter = new Vector3(g0.x + sgx * csx, sp.y, g0.z + sgz * csz);
                                float fy;
                                if (!TryProbeWalkableCell(scenter, sp.y, landscapeMask, obstacleMask, out fy)) continue;
                                int cid = nextComp++;
                                if (primary) isPrimaryComp.Add(cid);
                                visited[skey] = fy;
                                compOf[skey] = cid;
                                q.Enqueue(skey);
                                int compAdded = 1;
                                while (q.Count > 0 && visited.Count < 1600 && (primary || compAdded < 250))
                                {
                                    long curKey = q.Dequeue();
                                    int cgx = (int)((curKey >> 20) - 10000);
                                    int cgz = (int)((curKey & 0xFFFFF) - 10000);
                                    float cy = visited[curKey];
                                    Vector3 cp = new Vector3(g0.x + cgx * csx, cy, g0.z + cgz * csz);
                                    for (int d = 0; d < 4; d++)
                                    {
                                        int ngx = cgx + dxs[d];
                                        int ngz = cgz + dzs[d];
                                        if (ngx < bMinGx || ngx > bMaxGx || ngz < bMinGz || ngz > bMaxGz) continue;
                                        long nkey = (((long)(ngx + 10000)) << 20) | (long)(ngz + 10000);
                                        Vector3 np = new Vector3(g0.x + ngx * csx, cy, g0.z + ngz * csz);
                                        float ny;
                                        if (visited.ContainsKey(nkey))
                                        {
                                            ny = visited[nkey];
                                            if (!IsEdgePassable(cp, cy, np, ny, landscapeMask, obstacleMask))
                                            {
                                                string ek = cgx < ngx || (cgx == ngx && cgz < ngz)
                                                    ? (cgx + "," + cgz + "|" + ngx + "," + ngz)
                                                    : (ngx + "," + ngz + "|" + cgx + "," + cgz);
                                                if (blockedSet.Add(ek))
                                                    blockedEdges.Add(new int[] { cgx, cgz, ngx, ngz });
                                            }
                                            continue;
                                        }
                                        if (!TryProbeWalkableCell(np, cy, landscapeMask, obstacleMask, out ny)) continue;
                                        if (!IsEdgePassable(cp, cy, np, ny, landscapeMask, obstacleMask))
                                        {
                                            string ek = cgx < ngx || (cgx == ngx && cgz < ngz)
                                                ? (cgx + "," + cgz + "|" + ngx + "," + ngz)
                                                : (ngx + "," + ngz + "|" + cgx + "," + cgz);
                                            if (blockedSet.Add(ek))
                                                blockedEdges.Add(new int[] { cgx, cgz, ngx, ngz });
                                            continue;
                                        }
                                        visited[nkey] = ny;
                                        compOf[nkey] = cid;
                                        compAdded++;
                                        q.Enqueue(nkey);
                                    }
                                }
                            }
                        };

                        runSeeds(primarySeeds, true);
                        runSeeds(secondarySeeds, false);

                        foreach (var kv in visited)
                        {
                            int gx = (int)((kv.Key >> 20) - 10000);
                            int gz = (int)((kv.Key & 0xFFFFF) - 10000);
                            int cid = compOf[kv.Key];
                            w.BeginArray();
                            w.Value(gx);
                            w.Value(gz);
                            w.Value(kv.Value);
                            w.Value(cid);
                            w.Value(isPrimaryComp.Contains(cid) ? 1 : 0);
                            w.EndArray();
                        }
                    }
                }
            }
            catch { }
            w.EndArray();

            w.Key("blocked_edges");
            w.BeginArray();
            for (int i = 0; i < blockedEdges.Count; i++)
            {
                int[] e = blockedEdges[i];
                w.BeginArray();
                w.Value(e[0]); w.Value(e[1]); w.Value(e[2]); w.Value(e[3]);
                w.EndArray();
            }
            w.EndArray();
        }

        /// <summary>Export complete level rules, recipes, physics & scoring config (LEVELINFO command).</summary>
        public static string CollectLevelInfo(ServerKitchenFlowControllerBase flow)
        {
            StringBuilder sb = new StringBuilder(8192);
            JsonWriter w = new JsonWriter(sb);
            w.BeginObject();
            w.Key("scene"); w.Value(SceneManager.GetActiveScene().name);
            KitchenLevelConfigBase cfg = null;
            try { cfg = GameUtils.GetLevelConfig() as KitchenLevelConfigBase; } catch { }
            if (cfg != null)
            {
                w.Key("time_limit"); w.Value(cfg.GetTimeLimit());
                w.Key("order_lifetime"); w.Value(cfg.m_orderLifetime);
                w.Key("time_between_orders"); w.Value(cfg.m_timeBetweenOrders);
                w.Key("plate_return_time"); w.Value(cfg.m_plateReturnTime);
                w.Key("recipes_before_timer_starts"); w.Value(cfg.m_recipesBeforeTimerStarts);
                if (cfg.m_hazardInfo != null && cfg.m_hazardInfo.FireConfigData != null)
                {
                    FireConfigData fc = cfg.m_hazardInfo.FireConfigData;
                    w.Key("fire_config");
                    w.BeginObject();
                    w.Key("flammability_time"); w.Value(fc.FlammabilityTime);
                    w.Key("fire_recovery_time"); w.Value(fc.FireRecoveryTime);
                    w.Key("cooldown_time"); w.Value(fc.CooldownTime);
                    w.Key("encouragement_supressed_time"); w.Value(fc.EncouragementSupressedTime);
                    w.Key("cooldown_supressed_time"); w.Value(fc.CooldownSupressedTime);
                    w.EndObject();
                }
                RoundData rd = null;
                try { rd = cfg.GetRoundData(); } catch { }
                w.Key("recipes");
                w.BeginArray();
                if (rd != null && rd.m_recipes != null && rd.m_recipes.m_recipes != null)
                {
                    foreach (RecipeList.Entry entry in rd.m_recipes.m_recipes)
                    {
                        if (entry == null || entry.m_order == null) continue;
                        w.BeginObject();
                        w.Key("name"); w.Value(entry.m_order.name);
                        w.Key("score"); w.Value(entry.m_scoreForMeal);
                        w.Key("weight"); w.Value(entry.m_weight);
                        w.Key("tree"); WriteOrderDefNode(w, entry.m_order);
                        w.EndObject();
                    }
                }
                w.EndArray();
            }
            GameConfig gc = null;
            try { gc = GameUtils.GetGameConfig(); } catch { }
            if (gc != null)
            {
                w.Key("timeout_penalty"); w.Value(gc.RecipeTimeOutPointLoss);
                w.Key("singleplayer_chop_multiplier"); w.Value(gc.SingleplayerChopTimeMultiplier);
                w.Key("tip_boundaries");
                w.BeginArray();
                if (gc.TipBoundaries != null)
                {
                    foreach (RecipeTipBoundary tb in gc.TipBoundaries)
                    {
                        w.BeginObject();
                        w.Key("pct"); w.Value(tb.PercentageTimeRemaining);
                        w.Key("score"); w.Value(tb.ScoreValue);
                        w.EndObject();
                    }
                }
                w.EndArray();
            }
            KitchenFlowControllerBase kfc = UnityEngine.Object.FindObjectOfType<KitchenFlowControllerBase>();
            if (kfc != null)
            {
                w.Key("max_orders"); w.Value(kfc.m_maxOrdersAllowed);
            }
            try
            {
                FireExtinguishSpray fes = UnityEngine.Object.FindObjectOfType<FireExtinguishSpray>();
                if (fes != null)
                {
                    w.Key("extinguisher_config");
                    w.BeginObject();
                    w.Key("extinguish_time"); w.Value(fes.m_exinguishTime);
                    w.Key("spray_angle"); w.Value(fes.m_sprayAngleInDegrees);
                    w.Key("spray_distance"); w.Value(fes.m_sprayDistance);
                    w.EndObject();
                }
                WashingStation wsCfg = UnityEngine.Object.FindObjectOfType<WashingStation>();
                if (wsCfg != null)
                {
                    w.Key("wash_time"); w.Value(wsCfg.m_cleanPlateTime);
                }
            }
            catch { }
            // Player physics params from first PlayerControls
            if (_players != null && _players.Length > 0 && _players[0] != null)
            {
                PlayerControls pc = _players[0].GetComponent<PlayerControls>();
                if (pc != null && pc.Movement != null)
                {
                    w.Key("movement");
                    w.BeginObject();
                    w.Key("run_speed"); w.Value(pc.Movement.RunSpeed);
                    w.Key("turn_speed"); w.Value(pc.Movement.TurnSpeed);
                    w.Key("dash_speed"); w.Value(pc.Movement.DashSpeed);
                    w.Key("dash_time"); w.Value(pc.Movement.DashTime);
                    w.Key("dash_cooldown"); w.Value(pc.Movement.DashCooldown);
                    w.Key("max_speed"); w.Value(pc.Movement.MaxSpeed);
                    w.Key("pickup_delay"); w.Value(pc.m_pickupDelay);
                    w.EndObject();
                }
                AttachmentThrower thr = _players[0].GetComponent<AttachmentThrower>();
                if (thr != null)
                {
                    w.Key("throw");
                    w.BeginObject();
                    w.Key("force"); w.Value(thr.m_throwForce);
                    w.Key("inclination"); w.Value(thr.m_throwInclination);
                    w.EndObject();
                }
                try
                {
                    AnimationEventData aed = _players[0].GetComponentInChildren<AnimationEventData>();
                    if (aed != null)
                    {
                        float clipDur = 0f, trigTime = 0f;
                        aed.GetTriggerData("Chop", "Impact", out clipDur, out trigTime);
                        w.Key("chop_clip_duration"); w.Value(clipDur);
                        w.Key("chop_trigger_time"); w.Value(trigTime);
                    }
                }
                catch { }
            }
            // Export available campaign scenes from SceneDirectoryData for multi-level export
            try
            {
                GameSession sess = GameUtils.GetGameSession();
                SceneDirectoryData dir = sess != null && sess.Progress != null ? sess.Progress.GetSceneDirectory() : null;
                if (dir != null && dir.Scenes != null)
                {
                    w.Key("campaign_scenes");
                    w.BeginArray();
                    for (int i = 0; i < dir.Scenes.Length; i++)
                    {
                        if (dir.Scenes[i] == null || dir.Scenes[i].SceneVarients == null) continue;
                        for (int v = 0; v < dir.Scenes[i].SceneVarients.Length; v++)
                        {
                            if (dir.Scenes[i].SceneVarients[v] != null && !string.IsNullOrEmpty(dir.Scenes[i].SceneVarients[v].SceneName))
                            {
                                w.Value(dir.Scenes[i].SceneVarients[v].SceneName);
                                break;
                            }
                        }
                    }
                    w.EndArray();
                }
            }
            catch { }
            w.EndObject();
            return sb.ToString();
        }

        private static void WriteOrderDefNode(JsonWriter w, OrderDefinitionNode node)
        {
            if (node == null) { w.Null(); return; }
            w.BeginObject();
            w.Key("type"); w.Value(node.GetType().Name);
            w.Key("name"); w.Value(node.name);
            CookedCompositeOrderNode ccon = node as CookedCompositeOrderNode;
            if (ccon != null)
            {
                w.Key("cooking_step"); w.Value(ccon.m_cookingStep != null ? ccon.m_cookingStep.name : null);
                w.Key("progress"); w.Value(ccon.m_progress.ToString());
            }
            MixedCompositeOrderNode mcon = node as MixedCompositeOrderNode;
            if (mcon != null)
            {
                w.Key("cooking_step"); w.Value("Mixer");
                w.Key("progress"); w.Value(mcon.m_progress.ToString());
            }
            CompositeOrderNode comp = node as CompositeOrderNode;
            if (comp != null && comp.m_composition != null)
            {
                w.Key("children");
                w.BeginArray();
                foreach (OrderDefinitionNode child in comp.m_composition)
                    WriteOrderDefNode(w, child);
                w.EndArray();
            }
            w.EndObject();
        }

        private static void WriteCookers(JsonWriter w, bool forceScan)
        {
            // The static registry ServerCookingHandler.GetCookingHandlers()
            // proved unreliable in s_sushi_1_4 (empty despite live pots), so
            // scan the scene directly and cache.
            if (forceScan || Time.time >= _nextCookerScan)
            {
                _nextCookerScan = Time.time + 2f;
                try { _cookers = UnityEngine.Object.FindObjectsOfType<ServerCookingHandler>(); }
                catch { _cookers = new ServerCookingHandler[0]; }
            }
            w.Key("cookers");
            w.BeginArray();
            foreach (ServerCookingHandler h in _cookers)
            {
                if (h == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(h.gameObject.GetInstanceID());
                w.Key("name"); w.Value(CleanName(h.gameObject.name));
                Vector3 pos = h.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("grid"); WriteGridIndex(w, pos);
                w.Key("station_type"); w.Value(h.GetRequiredStationType().ToString());
                try { w.Key("cook_step"); w.Value(h.AccessCookingType != null ? h.AccessCookingType.name : null); } catch { }
                float progress = 0f, cookTime = 0f;
                try { progress = h.GetCookingProgress(); } catch { }
                try { cookTime = h.AccessCookingTime; } catch { }
                w.Key("progress"); w.Value(progress);
                w.Key("cook_time"); w.Value(cookTime);
                w.Key("is_cooked"); w.Value(h.IsCooked());
                w.Key("is_burning"); w.Value(h.IsBurning());
                ServerFlammable flm = h.GetComponent<ServerFlammable>();
                w.Key("on_fire"); w.Value(flm != null && flm.OnFire());
                try { w.Key("state"); w.Value(h.GetCookedOrderState().ToString()); }
                catch { w.Key("state"); w.Null(); }
                w.Key("contents"); WriteContents(w, h.gameObject);
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteMixers(JsonWriter w, bool forceScan)
        {
            if (forceScan || Time.time >= _nextMixerScan)
            {
                _nextMixerScan = Time.time + 2f;
                try { _mixers = UnityEngine.Object.FindObjectsOfType<ServerMixingHandler>(); }
                catch { _mixers = new ServerMixingHandler[0]; }
            }
            w.Key("mixers");
            w.BeginArray();
            foreach (ServerMixingHandler m in _mixers)
            {
                if (m == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(m.gameObject.GetInstanceID());
                w.Key("name"); w.Value(CleanName(m.gameObject.name));
                Vector3 pos = m.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("grid"); WriteGridIndex(w, pos);
                float prog = 0f, mtime = 10f;
                try { prog = m.GetMixingProgress(); } catch { }
                try { mtime = m.AccessMixingTime; } catch { }
                w.Key("progress"); w.Value(prog);
                w.Key("mix_time"); w.Value(mtime);
                w.Key("is_mixed"); w.Value(m.IsMixed());
                w.Key("is_overmixed"); w.Value(m.IsOverMixed());
                try { w.Key("state"); w.Value(m.GetMixedOrderState().ToString()); }
                catch { w.Key("state"); w.Null(); }
                w.Key("contents"); WriteContents(w, m.gameObject);
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteSinks(JsonWriter w, bool forceScan)
        {
            if (forceScan || Time.time >= _nextSinkScan)
            {
                _nextSinkScan = Time.time + 2f;
                try { _sinks = UnityEngine.Object.FindObjectsOfType<ServerWashingStation>(); }
                catch { _sinks = new ServerWashingStation[0]; }
            }
            w.Key("sinks");
            w.BeginArray();
            foreach (ServerWashingStation s in _sinks)
            {
                if (s == null) continue;
                w.BeginObject();
                w.Key("id"); w.Value(s.gameObject.GetInstanceID());
                Vector3 pos = s.transform.position;
                w.Key("pos"); WriteVec3(w, pos);
                w.Key("grid"); WriteGridIndex(w, pos);
                object pc = GetField(s, "m_plateCount");
                w.Key("plate_count"); w.Value(pc is int ? (int)pc : 0);
                float ct = ToFloat(GetField(s, "m_cleaningTimer"));
                w.Key("cleaning_timer"); w.Value(ct >= 0f ? ct : 0f);
                WashingStation ws = s.GetComponent<WashingStation>();
                w.Key("clean_plate_time"); w.Value(ws != null ? ws.m_cleanPlateTime : 2f);
                if (ws != null && ws.m_dryingStation != null)
                {
                    w.Key("drying_pos"); WriteVec3(w, ws.m_dryingStation.transform.position);
                }
                w.EndObject();
            }
            w.EndArray();
        }

        private static void WriteFires(JsonWriter w, bool forceScan)
        {
            w.Key("fires");
            w.BeginArray();
            if (_liveFires.Count > 0)
            {
                for (int i = 0; i < _liveFires.Count; i++)
                {
                    ServerFlammable f = _liveFires[i];
                    if (f == null || f.gameObject == null) continue;
                    bool lit = false;
                    try { lit = f.OnFire(); } catch { }
                    if (!lit) continue;
                    w.BeginObject();
                    w.Key("id"); w.Value(f.gameObject.GetInstanceID());
                    Vector3 pos = f.transform.position;
                    w.Key("pos"); WriteVec3(w, pos);
                    w.Key("grid"); WriteGridIndex(w, pos);
                    float fstr = ToFloat(GetField(f, "m_fireStrength"));
                    w.Key("intensity"); w.Value(fstr >= 0f ? fstr : 1.0f);
                    Flammable flCfg = f.GetComponent<Flammable>();
                    if (flCfg != null) { w.Key("spread_radius"); w.Value(flCfg.m_fireSpreadRadius); }
                    w.EndObject();
                }
            }
            else
            {
                try
                {
                    foreach (ServerFlammable f in ServerFlammable.GetAllOnFire())
                    {
                        if (f == null || f.gameObject == null) continue;
                        bool lit = false;
                        try { lit = f.OnFire(); } catch { }
                        if (!lit) continue;
                        w.BeginObject();
                        w.Key("id"); w.Value(f.gameObject.GetInstanceID());
                        Vector3 pos = f.transform.position;
                        w.Key("pos"); WriteVec3(w, pos);
                        w.Key("grid"); WriteGridIndex(w, pos);
                        float fstr = ToFloat(GetField(f, "m_fireStrength"));
                        w.Key("intensity"); w.Value(fstr >= 0f ? fstr : 1.0f);
                        Flammable flCfg = f.GetComponent<Flammable>();
                        if (flCfg != null) { w.Key("spread_radius"); w.Value(flCfg.m_fireSpreadRadius); }
                        w.EndObject();
                    }
                }
                catch { }
            }
            w.EndArray();
        }

        private static void WriteOrders(JsonWriter w, ServerKitchenFlowControllerBase flow)
        {
            w.Key("orders");
            w.BeginArray();
            if (flow != null)
            {
                object ordersObj = null;
                try
                {
                    ServerTeamMonitor mon = flow.GetMonitorForTeam(TeamID.One);
                    if (mon != null && mon.OrdersController != null)
                        ordersObj = GetField(mon.OrdersController, "m_activeOrders");
                }
                catch { }
                IEnumerable orders = ordersObj as IEnumerable;
                if (orders != null)
                {
                    foreach (object o in orders)
                    {
                        // OrderController.ServerOrderData: public fields
                        // ID (OrderID.m_id), Remaining, Lifetime, RecipeListEntry (RecipeList.Entry)
                        w.BeginObject();
                        object id = GetField(o, "ID");
                        object idVal = id != null ? GetField(id, "m_id") : null;
                        w.Key("id"); if (idVal != null) w.Value(Convert.ToInt64(idVal)); else w.Null();
                        w.Key("remaining"); w.Value(ToFloat(GetField(o, "Remaining")));
                        w.Key("lifetime"); w.Value(ToFloat(GetField(o, "Lifetime")));
                        object entry = GetField(o, "RecipeListEntry");
                        object orderDef = entry != null ? GetField(entry, "m_order") : null;
                        UnityEngine.Object uo = orderDef as UnityEngine.Object;
                        w.Key("recipe"); w.Value(uo != null ? uo.name : null);
                        w.EndObject();
                    }
                }
            }
            w.EndArray();
        }

        // ---------------------------------------------------------------
        private static void WriteItem(JsonWriter w, GameObject item)
        {
            w.BeginObject();
            w.Key("id"); w.Value(item.GetInstanceID());
            w.Key("name"); w.Value(CleanName(item.name));
            w.Key("kind"); w.Value(ClassifyItem(item));
            w.Key("is_plate"); w.Value(item.GetComponent<Plate>() != null);
            w.Key("is_dirty_stack"); w.Value(item.GetComponent<DirtyPlateStack>() != null);
            w.Key("is_clean_stack"); w.Value(item.GetComponent<CleanPlateStack>() != null);
            w.Key("is_utensil"); w.Value(item.GetComponent<CookableContainer>() != null || item.GetComponent<MixableContainer>() != null);
            w.Key("is_extinguisher"); w.Value(item.GetComponent<FireExtinguishSpray>() != null);
            w.Key("is_prep_container"); w.Value(item.GetComponent<PreparationContainer>() != null);
            w.Key("is_cookable_prep"); w.Value(item.GetComponent<CookablePreparationContainer>() != null);
            w.Key("is_throwable"); w.Value(CanObjectBeThrown(item));
            w.Key("is_workable"); w.Value(item.GetComponent<WorkableItem>() != null);
            ServerCookingHandler sch = item.GetComponent<ServerCookingHandler>();
            if (sch != null)
            {
                w.Key("cook_station_type"); w.Value(sch.GetRequiredStationType().ToString());
                w.Key("is_cooked"); w.Value(sch.IsCooked());
                w.Key("is_burning"); w.Value(sch.IsBurning());
            }
            string ordNode = GetOrderNodeName(item);
            if (ordNode != null) { w.Key("order_node"); w.Value(ordNode); }
            w.Key("pos"); WriteVec3(w, item.transform.position);
            w.Key("contents"); WriteContents(w, item);
            w.EndObject();
        }

        private static void WriteContents(JsonWriter w, GameObject container)
        {
            AssembledDefinitionNode[] contents = null;
            try
            {
                IIngredientContents ic = container.RequestInterface<IIngredientContents>();
                if (ic != null) contents = ic.GetContents();
            }
            catch { }
            if (contents == null) { w.Null(); return; }
            w.BeginArray();
            for (int i = 0; i < contents.Length; i++)
                WriteNode(w, contents[i]);
            w.EndArray();
        }

        private static void WriteNode(JsonWriter w, AssembledDefinitionNode node)
        {
            if (node == null || node is NullAssembledNode) { w.Null(); return; }
            IngredientAssembledNode ing = node as IngredientAssembledNode;
            if (ing != null)
            {
                w.BeginObject();
                w.Key("kind"); w.Value("ingredient");
                object orderNode = GetField(ing, "m_ingriedientOrderNode"); // [sic] game's typo
                UnityEngine.Object uo = orderNode as UnityEngine.Object;
                w.Key("name"); w.Value(uo != null ? uo.name : null);
                w.EndObject();
                return;
            }
            ItemAssembledNode item = node as ItemAssembledNode;
            if (item != null)
            {
                w.BeginObject();
                w.Key("kind"); w.Value("item");
                w.Key("name"); w.Value(item.m_itemOrderNode != null ? item.m_itemOrderNode.name : null);
                w.EndObject();
                return;
            }
            // composite and anything else: emit type + cooking/mixing step & progress + children
            w.BeginObject();
            w.Key("kind"); w.Value(node.GetType().Name);
            CookedCompositeAssembledNode ccan = node as CookedCompositeAssembledNode;
            if (ccan != null)
            {
                w.Key("cooking_step"); w.Value(ccan.m_cookingStep != null ? ccan.m_cookingStep.name : null);
                w.Key("progress"); w.Value(ccan.m_progress.ToString());
            }
            MixedCompositeAssembledNode mcan = node as MixedCompositeAssembledNode;
            if (mcan != null)
            {
                w.Key("cooking_step"); w.Value("Mixer");
                w.Key("progress"); w.Value(mcan.m_progress.ToString());
            }
            w.Key("children");
            w.BeginArray();
            foreach (AssembledDefinitionNode child in node)
                WriteNode(w, child);
            w.EndArray();
            w.EndObject();
        }

        // ---------------------------------------------------------------
        private static void WriteVec3(JsonWriter w, Vector3 v)
        {
            w.BeginArray();
            w.Value(v.x); w.Value(v.y); w.Value(v.z);
            w.EndArray();
        }

        private static void WriteGridIndex(JsonWriter w, Vector3 pos)
        {
            if (_grid == null) { w.Null(); return; }
            GridIndex gi;
            try { gi = _grid.GetGridLocationFromPos(pos); }
            catch { w.Null(); return; }
            w.BeginArray();
            w.Value(gi.X); w.Value(gi.Y); w.Value(gi.Z);
            w.EndArray();
        }

        private static string CleanName(string n)
        {
            const string clone = "(Clone)";
            int i = n.IndexOf(clone, StringComparison.Ordinal);
            return i >= 0 ? n.Remove(i).TrimEnd() : n;
        }

        private static float ToFloat(object o)
        {
            if (o is float) return (float)o;
            if (o is double) return (float)(double)o;
            if (o is int) return (float)(int)o;
            return -1f;
        }

        internal static object GetField(object obj, string name)
        {
            if (obj == null) return null;
            Type t = obj.GetType();
            System.Collections.Generic.Dictionary<string, FieldInfo> map;
            if (!_fieldCache.TryGetValue(t, out map))
            {
                map = new System.Collections.Generic.Dictionary<string, FieldInfo>();
                _fieldCache[t] = map;
            }
            FieldInfo f;
            if (!map.TryGetValue(name, out f))
            {
                Type cur = t;
                while (cur != null)
                {
                    f = cur.GetField(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                    if (f != null) break;
                    cur = cur.BaseType;
                }
                map[name] = f;
            }
            return f != null ? f.GetValue(obj) : null;
        }

        private static object GetProp(object obj, string name)
        {
            if (obj == null) return null;
            Type t = obj.GetType();
            System.Collections.Generic.Dictionary<string, PropertyInfo> map;
            if (!_propCache.TryGetValue(t, out map))
            {
                map = new System.Collections.Generic.Dictionary<string, PropertyInfo>();
                _propCache[t] = map;
            }
            PropertyInfo p;
            if (!map.TryGetValue(name, out p))
            {
                Type cur = t;
                while (cur != null)
                {
                    p = cur.GetProperty(name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                    if (p != null) break;
                    cur = cur.BaseType;
                }
                map[name] = p;
            }
            return p != null ? p.GetValue(obj, null) : null;
        }
    }
}
