using System;
using System.Collections.Generic;
using System.Text;
using BepInEx.Logging;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Pure-Geometry In-Engine 25Hz Dynamic Skill Executor (v4, ZERO recipe/strategy heuristics).
    ///
    /// Executes per-chef macro skills directly inside Unity at 25Hz Update + 50Hz PhysX:
    ///   op = 0 : WAIT
    ///   op = 1 : INTERACT(target_id) — live local A* + CurrentInteractionObjects alignment + native PICKUP/USE tap + 2 settle frames
    ///   op = 2 : WORK(target_id)     — walk/align + hold USE (chop/wash/extinguish/pilot) with instant completion early-stop
    ///   op = 3 : THROW_AT(target_id) — walk to clear LOS bank + face target + USE hold/release throw + 2 settle frames
    ///   op = 4 : RAW_MOVE(dx, dz)    — direct directional control (~0.40s) for piloting moving platforms / unsticking / micro-move
    ///
    /// Zero static GridManager dependency: uses zero-GC live PhysX local A* so it works natively on
    /// moving platforms, dynamic earthquake stages, balloon crash transitions, ramps, portals, and thin walls.
    /// </summary>
    public static class SkillExecutor
    {
        public const int OP_WAIT = 0;
        public const int OP_INTERACT = 1;
        public const int OP_WORK = 2;
        public const int OP_THROW_AT = 3;
        public const int OP_RAW_MOVE = 4;

        private class ChefTask
        {
            public int Op;
            public int TargetId;
            public float RawDx;
            public float RawDz;
            public GameObject TargetObj;
            public Vector3 TargetFallbackPos;

            public int Phase;          // 0=nav, 1=fired/settle, 2=throw_aim, 3=done
            public int SettleFrames;
            public float Elapsed;
            public float StallTimer;
            public Vector3 StallRefPos;
            public Vector3 StartPos;
            public Vector3 PrevPos;

            public int InitHeldId;
            public float InitWorkProg;
            public int InitSinkDirty;
            public bool InitFireLit;
            public bool EverWorked;
            public bool EarlyStopTrigger;
            public bool PathReachedGoal;
            public string Status;      // "moving", "working", "done", "stalled", "invalid"

            // Local dynamic A* cached path
            public Vector3[] Waypoints = new Vector3[32];
            public int WaypointCount;
            public int WaypointIdx;
            public float NextPlanTime;
        }

        private static readonly ChefTask[] _tasks = new ChefTask[2] { new ChefTask(), new ChefTask() };
        private static bool _active = false;
        private static float _maxDt = 1.0f;
        private static float _elapsed = 0f;
        private static float _wallStart = 0f;
        private static int _frames = 0;
        private static Action<string> _callback = null;
        private static readonly StringBuilder _metaSb = new StringBuilder(256);

        // Zero-GC local A* scratch arrays (15x15 centered grid @ 0.85m cell size = 12.7m x 12.7m)
        private const int GRID_R = 7;
        private const int GRID_N = 15; // 2*GRID_R + 1
        private const float CELL_SZ = 0.85f;
        private static readonly byte[] _gWalk = new byte[GRID_N * GRID_N];     // 0=unknown, 1=walkable, 2=blocked
        private static readonly float[] _gScore = new float[GRID_N * GRID_N];
        private static readonly float[] _fScore = new float[GRID_N * GRID_N];
        private static readonly int[] _parent = new int[GRID_N * GRID_N];
        private static readonly byte[] _state = new byte[GRID_N * GRID_N];     // 0=unseen, 1=open, 2=closed
        private static readonly int[] _openList = new int[GRID_N * GRID_N];
        private static readonly System.Reflection.FieldInfo _fLastPickupTs =
            typeof(ClientPlayerControlsImpl_Default).GetField(
                "m_lastPickupTimestamp",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);

        private static readonly System.Reflection.FieldInfo _fClientLocalTime =
            typeof(ClientTime).GetField(
                "m_fLocalRunningTime",
                System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);

        private static void SyncClientTimeToGameDt(float dt)
        {
            if (_fClientLocalTime == null || Time.captureFramerate <= 0 || dt <= 0f) return;
            try
            {
                float wallDelta = ClientTime.DeltaTime();
                float deficit = dt - wallDelta;
                if (deficit > 0.0005f)
                {
                    object curObj = _fClientLocalTime.GetValue(null);
                    if (curObj is float)
                    {
                        _fClientLocalTime.SetValue(null, (float)curObj + deficit);
                    }
                }
            }
            catch { }
        }

        private static bool IsPickupOnCooldown(GameObject pgo)
        {
            if (pgo == null || _fLastPickupTs == null) return false;
            try
            {
                ClientPlayerControlsImpl_Default impl = pgo.GetComponent<ClientPlayerControlsImpl_Default>();
                if (impl == null) return false;
                object v = _fLastPickupTs.GetValue(impl);
                if (v is float)
                {
                    return ClientTime.Time() < (float)v;
                }
            }
            catch { }
            return false;
        }

        private static readonly int[] _dx4 = new int[4] { 1, -1, 0, 0 };
        private static readonly int[] _dz4 = new int[4] { 0, 0, 1, -1 };

        public static bool IsActive { get { return _active; } }

        public static void Cancel()
        {
            _active = false;
            _callback = null;
            InputInjector.ZeroAllInputs();
        }

        public static void StartSkillStep(
            int op0, int tid0, float dx0, float dz0,
            int op1, int tid1, float dx1, float dz1,
            float maxDt,
            Action<string> onComplete,
            ManualLogSource log)
        {
            InputInjector.EnsureHooked(log, false);
            GameObject[] players = StateExtractor.GetPlayersCached(false);
            if (players == null || players.Length < 2)
                players = StateExtractor.GetPlayersCached(true);

            _active = true;
            _maxDt = Mathf.Clamp(maxDt, 0.12f, 2.0f);
            _elapsed = 0f;
            _frames = 0;
            _wallStart = Time.realtimeSinceStartup;
            _callback = onComplete;

            InitTask(0, op0, tid0, dx0, dz0, players);
            InitTask(1, op1, tid1, dx1, dz1, players);

            // If both are WAIT, run a short 0.24s tick so game timers/pots progress smoothly
            if (op0 == OP_WAIT && op1 == OP_WAIT) _maxDt = Mathf.Min(_maxDt, 0.24f);
            // If either is RAW_MOVE and the other is WAIT/RAW_MOVE, cap at 0.40s for responsive steering/piloting
            if ((op0 == OP_RAW_MOVE || op0 == OP_WAIT) && (op1 == OP_RAW_MOVE || op1 == OP_WAIT))
                _maxDt = Mathf.Min(_maxDt, 0.40f);

            EnvControl.SetPausedSilent(false);
            if (EnvControl.IsHeadless) Time.captureFramerate = 25;
            EnvControl.ApplyTimeScale();

            // Apply initial frame controls immediately so frame 0 starts moving/acting with zero dead frame
            StepChef(0, players, 0f);
            StepChef(1, players, 0f);
        }

        private static void InitTask(int idx, int op, int tid, float dx, float dz, GameObject[] players)
        {
            ChefTask t = _tasks[idx];
            t.Op = op;
            t.TargetId = tid;
            t.RawDx = dx;
            t.RawDz = dz;
            t.TargetObj = (tid != 0) ? StateExtractor.TryGetObjectById(tid) : null;
            t.TargetFallbackPos = t.TargetObj != null ? t.TargetObj.transform.position : Vector3.zero;
            t.Phase = 0;
            t.SettleFrames = 0;
            t.Elapsed = 0f;
            t.StallTimer = 0f;
            t.EverWorked = false;
            t.EarlyStopTrigger = false;
            t.Status = (op == OP_WAIT) ? "done" : "moving";
            t.WaypointCount = 0;
            t.WaypointIdx = 0;
            t.NextPlanTime = 0f;

            GameObject pgo = (players != null && idx < players.Length) ? players[idx] : null;
            t.StartPos = pgo != null ? pgo.transform.position : Vector3.zero;
            t.PrevPos = t.StartPos;
            t.StallRefPos = t.StartPos;
            t.PathReachedGoal = false;
            t.InitHeldId = GetHeldId(pgo);
            t.InitWorkProg = ReadTargetWorkProgress(t.TargetObj);
            t.InitSinkDirty = ReadTargetSinkDirty(t.TargetObj);
            t.InitFireLit = ReadTargetFireLit(t.TargetObj);

            if ((op == OP_INTERACT || op == OP_WORK || op == OP_THROW_AT) && (t.TargetObj == null || !t.TargetObj.activeInHierarchy))
            {
                t.Status = "invalid";
                t.Phase = 3;
                t.EarlyStopTrigger = true;
            }
            if (op == OP_THROW_AT && pgo != null)
            {
                GameObject held = GetHeldObj(pgo);
                ServerThrowableItem sti = held != null ? held.GetComponent<ServerThrowableItem>() : null;
                bool canThrowNow = (held != null) && (
                    (sti != null && sti.CanHandleThrow(null, Vector2.up)) ||
                    (sti == null && held.GetComponent<ThrowableItem>() != null)
                );
                if (!canThrowNow)
                {
                    t.Status = "invalid";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
            }
            // A falling / respawning chef is a passive WAIT: it must never cut the teammate's macro step short.
            if (StateExtractor.IsChefIncapacitated(pgo))
            {
                t.Status = "falling";
                t.Phase = 3;
                t.EarlyStopTrigger = false;
            }
        }

        public static void Tick(ManualLogSource log)
        {
            if (!_active) return;

            float dt = Time.deltaTime;
            SyncClientTimeToGameDt(dt);
            _frames++;
            _elapsed += dt;

            ServerKitchenFlowControllerBase flow;
            bool roundActive = EnvControl.IsRoundActive(out flow);
            bool wallTimeout = (Time.realtimeSinceStartup - _wallStart) > 6.0f;

            GameObject[] players = StateExtractor.GetPlayersCached(false);
            if (roundActive && !wallTimeout && _elapsed < _maxDt - 0.005f)
            {
                StepChef(0, players, dt);
                StepChef(1, players, dt);
            }

            bool triggerStop = !roundActive || wallTimeout || (_elapsed >= _maxDt - 0.005f)
                               || _tasks[0].EarlyStopTrigger || _tasks[1].EarlyStopTrigger;
            if (!triggerStop) return;

            // Finalize macro step!
            _active = false;
            for (int i = 0; i < 2; i++)
            {
                ChefTask ti = _tasks[i];
                if (ti.Op == OP_WORK && ti.EverWorked && ti.Status == "working" &&
                    (ti.TargetObj == null || !ti.TargetObj.activeInHierarchy))
                {
                    ti.Status = "done";
                    ti.Phase = 3;
                }
            }
            InputInjector.ReleaseEdgeButtons();
            // Keep USE held ONLY if a chef is mid-WORK (still chopping/washing/spraying) so next step continues seamlessly
            for (int i = 0; i < 2; i++)
            {
                if (!(_tasks[i].Op == OP_WORK && _tasks[i].Status == "working"))
                {
                    InputInjector.ApplyWorldMove(i, 0f, 0f, false, false, false);
                }
            }
            EnvControl.SetPausedSilent(true);

            EnvControl.LastStepFrames = _frames;
            EnvControl.LastStepDt = _elapsed;

            // Build skill_meta JSON (including per-chef physical change detection for RL^2!)
            _metaSb.Length = 0;
            JsonWriter mw = new JsonWriter(_metaSb);
            mw.BeginObject();
            mw.Key("ticks"); mw.Value(_frames);
            mw.Key("dt"); mw.Value(Mathf.Round(_elapsed * 1000f) / 1000f);
            mw.Key("chefs");
            mw.BeginArray();
            for (int i = 0; i < 2; i++)
            {
                ChefTask t = _tasks[i];
                GameObject pgo = (players != null && i < players.Length) ? players[i] : null;
                bool changed = ComputeChanged(t, pgo);
                mw.BeginObject();
                mw.Key("status"); mw.Value(t.Status);
                mw.Key("changed"); mw.Value(changed);
                mw.EndObject();
            }
            mw.EndArray();
            mw.EndObject();

            Action<string> cb = _callback;
            _callback = null;
            if (cb != null)
            {
                string json = StateExtractor.CollectStepV4(_metaSb.ToString());
                EnvControl.LastStepMs = (Time.realtimeSinceStartup - _wallStart) * 1000f;
                cb(json);
            }
            if (wallTimeout && log != null)
                log.LogWarning("[OC2Bridge v4] STEP_SKILL_2P hit 6s wall-clock safety timeout");
        }

        private static bool ComputeChanged(ChefTask t, GameObject pgo)
        {
            if (t.Op == OP_WAIT) return true;
            if (t.Status == "invalid" || t.Status == "stalled" || t.Status == "falling") return false;
            if (pgo == null) return false;
            int nowHeld = GetHeldId(pgo);
            if (nowHeld != t.InitHeldId) return true;
            if (t.Op == OP_WORK)
            {
                if (t.Status == "done") return true;
                float nowWp = ReadTargetWorkProgress(t.TargetObj);
                if (nowWp > t.InitWorkProg + 0.01f) return true;
                if (ReadTargetSinkDirty(t.TargetObj) < t.InitSinkDirty) return true;
                if (t.InitFireLit && !ReadTargetFireLit(t.TargetObj)) return true;
                if (t.EverWorked) return true;
            }
            Vector3 d = pgo.transform.position - t.StartPos;
            d.y = 0f;
            if (d.magnitude > 0.20f) return true;
            return t.Status == "done";
        }

        private static void StepChef(int idx, GameObject[] players, float dt)
        {
            ChefTask t = _tasks[idx];
            if (t.Phase == 3)
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                return;
            }
            if (players == null || idx >= players.Length || players[idx] == null)
            {
                t.Status = "invalid"; t.Phase = 3; t.EarlyStopTrigger = true;
                return;
            }

            GameObject pgo = players[idx];
            PlayerControls pc = pgo.GetComponent<PlayerControls>();
            GameObject mate = (players.Length > 1 && players[1 - idx] != null) ? players[1 - idx] : null;
            t.Elapsed += dt;

            // Chef fell off the kitchen (chasm / void / river) and is waiting for the native respawn:
            // release all inputs and become a passive WAIT WITHOUT early-stopping (otherwise every macro step
            // of BOTH chefs collapses to a single 0.08s frame for the whole multi-second fall).
            if (StateExtractor.IsChefIncapacitated(pgo))
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                t.Status = "falling";
                t.Phase = 3;
                return;
            }

            // OP_WAIT
            if (t.Op == OP_WAIT)
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                t.Status = "done";
                return;
            }

            // OP_RAW_MOVE (supports normal walking AND piloting moving platforms!)
            if (t.Op == OP_RAW_MOVE)
            {
                float mag = Mathf.Sqrt(t.RawDx * t.RawDx + t.RawDz * t.RawDz);
                float mx = mag > 1e-4f ? (t.RawDx / mag) : 0f;
                float mz = mag > 1e-4f ? (t.RawDz / mag) : 0f;
                // When walking on foot (NOT piloting a moving platform/cannon), enforce the exact same pure-geometry cliff guard!
                bool isPiloting = (pc != null && !pc.enabled);
                if (!isPiloting && mag > 1e-4f)
                {
                    Vector3 pPosRaw = pgo.transform.position;
                    Vector3 rawDir = new Vector3(mx, 0f, mz);
                    if (!IsSafeStepDirection(pPosRaw, rawDir, true))
                    {
                        StopStalled(idx, t);
                        return;
                    }
                    Rigidbody rawRb = pgo.GetComponent<Rigidbody>();
                    if (rawRb != null)
                    {
                        Vector3 rv = rawRb.velocity; rv.y = 0f;
                        float rSpd = rv.magnitude;
                        if (rSpd > 2.0f)
                        {
                            Vector3 vDir = rv / rSpd;
                            int rlm, rom;
                            StateExtractor.GetPhysicsMasks(out rlm, out rom);
                            if (IsOpenChasmPoint(new Vector3(pPosRaw.x + vDir.x * 0.65f, pPosRaw.y, pPosRaw.z + vDir.z * 0.65f), pPosRaw.y, rlm, rom) ||
                                IsOpenChasmPoint(new Vector3(pPosRaw.x + vDir.x * 1.15f, pPosRaw.y, pPosRaw.z + vDir.z * 1.15f), pPosRaw.y, rlm, rom))
                            {
                                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                                CheckStall(t, pPosRaw, dt);
                                return;
                            }
                        }
                    }
                }
                InputInjector.ApplyWorldMove(idx, mx, mz, false, false, false);
                t.Status = "moving";
                if (t.Elapsed >= 0.39f)
                {
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                return;
            }

            // If currently piloting a moving platform / cannon and given a new INTERACT/WORK/THROW target, exit session first!
            if (pc != null && !pc.enabled)
            {
                if (t.Phase == 0)
                {
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                    t.Phase = 1;
                    t.SettleFrames = (EnvControl.SkillTimeScale >= 1.8f) ? 2 : 3;
                    return;
                }
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                if (--t.SettleFrames <= 0)
                {
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                return;
            }

            // Settle phase after firing PICKUP / THROW (2 micro-frames = 0.08s so Server processes event before snapshot!)
            if (t.Phase == 1)
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                if (--t.SettleFrames <= 0)
                {
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                return;
            }

            // Validate target still exists (note: for WORK on chopping board, item destruction means CHOPPING FINISHED!)
            if (t.TargetObj == null || !t.TargetObj.activeInHierarchy)
            {
                if (t.Op == OP_WORK && t.EverWorked)
                {
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                else
                {
                    t.Status = "invalid";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                }
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                return;
            }

            Vector3 pPos = pgo.transform.position;
            // Detect player teleportation (e.g. walked into TeleportalPlayerSender -> instant done!)
            if (t.Elapsed > 0.01f && (pPos - t.PrevPos).XZ().magnitude > 2.5f)
            {
                t.PrevPos = pPos;
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                t.Status = "done";
                t.Phase = 3;
                t.EarlyStopTrigger = true;
                return;
            }
            t.PrevPos = pPos;

            // Player teleportal target: walk INTO m_teleportPoint rather than stopping at 1.48m to press PICKUP!
            Teleportal tpComp = t.TargetObj.GetComponent<Teleportal>();
            bool isPlayerPortal = (tpComp != null && t.TargetObj.GetComponent<TeleportalPlayerSender>() != null);
            Vector3 tgtPos = (tpComp != null && tpComp.m_teleportPoint != null)
                ? tpComp.m_teleportPoint.position
                : t.TargetObj.transform.position;
            t.TargetFallbackPos = tgtPos;
            Vector3 toTgt = tgtPos - pPos;
            toTgt.y = 0f;
            float distXZ = toTgt.magnitude;
            float dyTgt = Mathf.Abs(tgtPos.y - pPos.y);

            if (t.Op == OP_INTERACT && isPlayerPortal)
            {
                if (distXZ <= 1.25f && dyTgt < 1.0f)
                {
                    Vector3 pDir = distXZ > 1e-3f ? (toTgt / distXZ) : pgo.transform.forward;
                    if (!IsSafeStepDirection(pPos, pDir, false))
                    {
                        StopStalled(idx, t);
                        return;
                    }
                    InputInjector.ApplyWorldMove(idx, pDir.x, pDir.z, false, false, false);
                    CheckStall(t, pPos, dt);
                    return;
                }
                NavigateToward(idx, t, pgo, pc, tgtPos, mate, dt, true, true);
                return;
            }

            // Check completion for WORK
            if (t.Op == OP_WORK && t.EverWorked)
            {
                bool workDone = false;
                // Chopped item finished or replaced on board
                ServerWorkableItem swi = t.TargetObj.GetComponent<ServerWorkableItem>();
                ClientAttachStation cas = t.TargetObj.GetComponent<ClientAttachStation>();
                if (swi != null && swi.HasFinished()) workDone = true;
                else if (cas != null && t.TargetObj.GetComponent<Workstation>() != null)
                {
                    GameObject onBoard = cas.InspectItem();
                    if (onBoard == null || onBoard.GetComponent<WorkableItem>() == null) workDone = true;
                }
                // Sink plate count dropped
                if (t.InitSinkDirty > 0 && ReadTargetSinkDirty(t.TargetObj) < t.InitSinkDirty) workDone = true;
                // Fire extinguished
                if (t.InitFireLit && !ReadTargetFireLit(t.TargetObj)) workDone = true;

                if (workDone)
                {
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                    t.Status = "done";
                    t.Phase = 3;
                    t.EarlyStopTrigger = true;
                    return;
                }
            }

            // ---- OP_THROW_AT ----
            if (t.Op == OP_THROW_AT)
            {
                if (t.Phase == 2)
                {
                    // Frame 2 of throw: release USE -> Update_Throw triggers on justReleased!
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                    t.Phase = 1;
                    t.SettleFrames = (EnvControl.SkillTimeScale >= 1.8f) ? 2 : 3;
                    return;
                }
                // v4.6 real parabola throw range (measured ~6.8m counter / ~7.4m floor):
                // Release immediately when <=6.2m with clear LOS, OR at 6.2-7.6m once already at the bank edge!
                // Checking `!IsSafeStepDirection(pPos, toTgt.normalized, false)` also handles moving rafts (s_rapids_2_1)
                // cleanly when the raft has drifted since the last snapshot's `_reachCells`.
                Vector3 throwStand;
                bool hasReachStand = StateExtractor.TryFindThrowStand(idx, pPos, tgtPos, out throwStand);
                Vector3 dirToTgt = distXZ > 1e-3f ? (toTgt / distXZ) : pgo.transform.forward;
                bool atBankEdge = (distXZ > 2.0f) && !IsSafeStepDirection(pPos, dirToTgt, false);
                bool atBestBank = (!hasReachStand) || ((throwStand - pPos).XZ().magnitude <= 0.85f) || atBankEdge;
                bool clearThrow = (dyTgt < 1.2f && HasClearThrowLOS(pPos, tgtPos)) && (
                    (distXZ >= 1.1f && distXZ <= 6.2f) ||
                    (distXZ > 6.2f && distXZ <= 7.6f && atBestBank)
                );
                if (clearThrow)
                {
                    Vector3 dir = dirToTgt;
                    float cosAng = Vector2.Dot(pgo.transform.forward.XZ().normalized, new Vector2(dir.x, dir.z));
                    if (cosAng > 0.94f)
                    {
                        // Aim frame: hold USE for 1 frame, then release next frame
                        InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                        t.Phase = 2;
                        return;
                    }
                    // Turn in place toward target (use=true suppresses walking via m_aimingThrow; 0.85 > analog deadzone!)
                    InputInjector.ApplyWorldMove(idx, dir.x * 0.85f, dir.z * 0.85f, false, true, false);
                    return;
                }
                if (!hasReachStand) throwStand = FindThrowStandPoint(pPos, tgtPos);
                NavigateToward(idx, t, pgo, pc, throwStand, mate, dt, false, true);
                return;
            }

            // ---- OP_WORK with Fire Extinguisher on Fire (ranged spray <= 2.3m!) ----
            bool isExtinguishSpray = false;
            if (t.Op == OP_WORK && t.InitFireLit)
            {
                GameObject held = GetHeldObj(pgo);
                if (held != null && held.name.IndexOf("extinguisher", StringComparison.OrdinalIgnoreCase) >= 0)
                    isExtinguishSpray = true;
            }

            if (isExtinguishSpray && distXZ <= 2.3f && dyTgt < 1.2f)
            {
                Vector3 dir = distXZ > 1e-3f ? (toTgt / distXZ) : pgo.transform.forward;
                float cosAng = Vector3.Dot(pgo.transform.forward.XZ().normalized, new Vector2(dir.x, dir.z));
                if (cosAng > 0.85f)
                {
                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                    t.EverWorked = true;
                    t.Status = "working";
                    t.StallTimer = 0f;
                    return;
                }
                InputInjector.ApplyWorldMove(idx, dir.x * 0.35f, dir.z * 0.35f, false, true, false);
                t.EverWorked = true;
                t.Status = "working";
                t.StallTimer = 0f;
                return;
            }

                // Close-Range Closed-Loop Servo (OP_INTERACT & OP_WORK)
                // Read Unity's own native proximity scan!
                if (pc != null) pc.UpdateNearbyObjects();
                GameObject heldNow = GetHeldObj(pgo);
                bool highlighted = IsTargetHighlighted(pc, t.TargetObj, t.Op, heldNow);

                if ((highlighted || distXZ <= 1.85f) && dyTgt < 1.0f)
                {
                    Vector3 dir = distXZ > 1e-3f ? (toTgt / distXZ) : pgo.transform.forward;
                    float cosAng = Vector3.Dot(pgo.transform.forward.XZ().normalized, new Vector2(dir.x, dir.z));

                    // Already interacting with this station/item during WORK? Just keep holding USE!
                    if (t.Op == OP_WORK && pc != null && pc.GetCurrentlyInteracting() != null &&
                        IsSameOrRelated(pc.GetCurrentlyInteracting().gameObject, t.TargetObj))
                    {
                        InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                        t.EverWorked = true;
                        t.Status = "working";
                        t.StallTimer = 0f;
                        return;
                    }

                    // Never allow blind fallbackClose when holding an item (must match native m_iHandlePlacement!),
                    // on multi-tile ClientPlateStation (serving), OR when Unity is already highlighting a DIFFERENT pickup object!
                    bool isServing = (t.TargetObj.GetComponent<ClientPlateStation>() != null);
                    bool otherPickupLit = (pc != null && pc.CurrentInteractionObjects != null &&
                        (pc.CurrentInteractionObjects.m_TheOriginalHandlePickup != null ||
                         pc.CurrentInteractionObjects.m_iHandlePickup != null));
                    bool fallbackClose = (!highlighted && !isServing && !otherPickupLit && heldNow == null &&
                        distXZ <= 1.05f && cosAng > 0.96f && t.Elapsed > 0.32f);
                    if (highlighted || fallbackClose)
                    {
                        if (t.Op == OP_INTERACT)
                        {
                            bool useBtn = ShouldUseButtonForInteract(t.TargetObj, heldNow);
                            // Brake 1 frame if still sliding fast (>1.8 m/s) so residual slide never places onto an adjacent counter!
                            Rigidbody rb = pgo.GetComponent<Rigidbody>();
                            if (rb != null)
                            {
                                Vector3 rv = rb.velocity; rv.y = 0f;
                                if (rv.magnitude > 1.8f && t.Elapsed < _maxDt - 0.16f)
                                {
                                    InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                                    t.StallTimer = 0f;
                                    return;
                                }
                            }
                            // Respect Overcooked! 2's native m_pickupDelay (0.5s) when empty-handed & picking up!
                            if (!useBtn && heldNow == null && IsPickupOnCooldown(pgo))
                            {
                                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                                t.StallTimer = 0f;
                                return;
                            }
                            InputInjector.ApplyWorldMove(idx, 0f, 0f, !useBtn, useBtn, false);
                            t.Phase = 1;
                            t.SettleFrames = (EnvControl.SkillTimeScale >= 1.8f) ? 2 : 3;
                            return;
                        }
                        else // OP_WORK
                        {
                            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, true, false);
                            t.EverWorked = true;
                            t.Status = "working";
                            t.StallTimer = 0f;
                            return;
                        }
                    }

                    // Close but not yet highlighted/aligned -> gentle servo step & turn directly toward target (with cliff guard!)
                    // If a true >=0.90m open chasm separates us from the target (e.g. mine trench in s_mine_2_4 / 2_5),
                    // fall through to NavigateToward to route around the gap! Across a narrow docking seam (<0.90m,
                    // e.g. s_balloon_2_2 docked shuttle), turn gently if immediate 0.45m step is solid floor/rail.
                    if (!IsSafeStepDirection(pPos, dir, false))
                    {
                        if (highlighted)
                        {
                            StopStalled(idx, t);
                            return;
                        }
                        int clm, com;
                        StateExtractor.GetPhysicsMasks(out clm, out com);
                        Vector3 nearPt = new Vector3(pPos.x + dir.x * 0.45f, pPos.y, pPos.z + dir.z * 0.45f);
                        if (!StateExtractor.IsGoalAcrossOpenChasm(pPos, tgtPos, clm, com) &&
                            !IsOpenChasmPoint(nearPt, pPos.y, clm, com))
                        {
                            InputInjector.ApplyWorldMove(idx, dir.x * 0.25f, dir.z * 0.25f, false, false, false);
                            CheckStall(t, pPos, dt);
                            return;
                        }
                        // Fall through to NavigateToward (which enforces the exact same cliff guard if no detour exists!)
                    }
                    else
                    {
                        float speedScale = (distXZ < 1.00f) ? 0.30f : 0.70f;
                        InputInjector.ApplyWorldMove(idx, dir.x * speedScale, dir.z * speedScale, false, false, false);
                        CheckStall(t, pPos, dt);
                        return;
                    }
                }

            // ---- Far-Range Live Local A* Navigation ----
            NavigateToward(idx, t, pgo, pc, tgtPos, mate, dt, true, false);
        }

        private static void StopStalled(int idx, ChefTask t)
        {
            t.Status = "stalled";
            t.Phase = 3;
            t.EarlyStopTrigger = true;
            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
        }

        private static bool IsOpenChasmPoint(Vector3 pt, float refY, int lm, int om)
        {
            return StateExtractor.IsPointOpenChasm(pt, refY, lm, om);
        }

        /// <summary>
        /// Multi-point zero-radius pure-geometry cliff guard accounting for 6 m/s momentum & chef body radius!
        /// Checks centerline (0.50m, 0.85m, plus 1.25m & 1.50m for fast nav) + lateral shoulders (+-0.32m at 0.60m & 0.95m).
        /// Truncates each ray at the nearest solid wall/counter/railing so exterior voids BEHIND a solid barrier
        /// (e.g. balloon deck railings / perimeter counters) never trigger false cliff stalls.
        /// </summary>
        internal static bool IsSafeStepDirection(Vector3 pPos, Vector3 dir, bool fastNav)
        {
            if (dir.x * dir.x + dir.z * dir.z < 1e-4f) return true;
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            Vector3 perp = new Vector3(-dir.z, 0f, dir.x);
            float maxC = fastNav ? 1.50f : 0.85f;
            float maxS = fastNav ? 0.95f : 0.60f;
            float wallC = StateExtractor.DistanceToSolidBarrier(pPos, dir, maxC, pPos.y, om);
            Vector3 pL = new Vector3(pPos.x + perp.x * 0.32f, pPos.y, pPos.z + perp.z * 0.32f);
            Vector3 pR = new Vector3(pPos.x - perp.x * 0.32f, pPos.y, pPos.z - perp.z * 0.32f);
            float wallL = StateExtractor.DistanceToSolidBarrier(pL, dir, maxS, pPos.y, om);
            float wallR = StateExtractor.DistanceToSolidBarrier(pR, dir, maxS, pPos.y, om);

            if (0.50f <= wallC && IsOpenChasmPoint(new Vector3(pPos.x + dir.x * 0.50f, pPos.y, pPos.z + dir.z * 0.50f), pPos.y, lm, om))
                return false;
            if (0.60f <= wallL && IsOpenChasmPoint(new Vector3(pL.x + dir.x * 0.60f, pPos.y, pL.z + dir.z * 0.60f), pPos.y, lm, om))
                return false;
            if (0.60f <= wallR && IsOpenChasmPoint(new Vector3(pR.x + dir.x * 0.60f, pPos.y, pR.z + dir.z * 0.60f), pPos.y, lm, om))
                return false;
            if (0.85f <= wallC && IsOpenChasmPoint(new Vector3(pPos.x + dir.x * 0.85f, pPos.y, pPos.z + dir.z * 0.85f), pPos.y, lm, om))
                return false;
            if (fastNav)
            {
                if (0.95f <= wallL && IsOpenChasmPoint(new Vector3(pL.x + dir.x * 0.95f, pPos.y, pL.z + dir.z * 0.95f), pPos.y, lm, om))
                    return false;
                if (0.95f <= wallR && IsOpenChasmPoint(new Vector3(pR.x + dir.x * 0.95f, pPos.y, pR.z + dir.z * 0.95f), pPos.y, lm, om))
                    return false;
                if (1.25f <= wallC && IsOpenChasmPoint(new Vector3(pPos.x + dir.x * 1.25f, pPos.y, pPos.z + dir.z * 1.25f), pPos.y, lm, om))
                    return false;
                if (1.50f <= wallC && IsOpenChasmPoint(new Vector3(pPos.x + dir.x * 1.50f, pPos.y, pPos.z + dir.z * 1.50f), pPos.y, lm, om))
                    return false;
            }
            return true;
        }

        /// <summary>
        /// Full 6.6m x 2.2m dash safety envelope along ACTUAL physical dash direction (`fwd`, NOT `dir`!).
        /// Overcooked! 2 dash = 18 m/s x 0.30s = 5.4m + ~0.8m post-dash slide along `transform.forward`.
        /// Zero open chasms permitted anywhere in the 6.6m x 2.2m envelope; first 3.3m centerline must be walkable.
        /// </summary>
        private static bool IsSafeDashPath(Vector3 pPos, Vector3 fwdDir)
        {
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            Vector3 perp = new Vector3(-fwdDir.z, 0f, fwdDir.x);
            for (int step = 1; step <= 12; step++)
            {
                float d = step * 0.55f; // 0.55m .. 6.60m
                Vector3 pt = new Vector3(pPos.x + fwdDir.x * d, pPos.y, pPos.z + fwdDir.z * d);
                if (IsOpenChasmPoint(pt, pPos.y, lm, om)) return false;
                if (step <= 6)
                {
                    float fy; Vector2 tv;
                    byte fl = StateExtractor.ProbeCellFast(pt, pPos.y, lm, om, out fy, out tv);
                    if ((fl & 1) == 0) return false;
                }
                if (IsOpenChasmPoint(new Vector3(pt.x + perp.x * 0.65f, pPos.y, pt.z + perp.z * 0.65f), pPos.y, lm, om)) return false;
                if (IsOpenChasmPoint(new Vector3(pt.x - perp.x * 0.65f, pPos.y, pt.z - perp.z * 0.65f), pPos.y, lm, om)) return false;
                if ((step & 1) == 0)
                {
                    if (IsOpenChasmPoint(new Vector3(pt.x + perp.x * 1.10f, pPos.y, pt.z + perp.z * 1.10f), pPos.y, lm, om)) return false;
                    if (IsOpenChasmPoint(new Vector3(pt.x - perp.x * 1.10f, pPos.y, pt.z - perp.z * 1.10f), pPos.y, lm, om)) return false;
                }
            }
            return true;
        }

        private static void CheckStall(ChefTask t, Vector3 pPos, float dt)
        {
            t.StallTimer += dt;
            Vector3 moved = pPos - t.StallRefPos;
            moved.y = 0f;
            if (moved.magnitude >= 0.14f)
            {
                t.StallRefPos = pPos;
                t.StallTimer = 0f;
            }
            else if (t.StallTimer >= 0.42f)
            {
                StopStalled(t == _tasks[0] ? 0 : 1, t);
            }
        }

        private static void NavigateToward(int idx, ChefTask t, GameObject pgo, PlayerControls pc,
            Vector3 goalPos, GameObject mate, float dt, bool allowDash, bool walkOntoGoal)
        {
            Vector3 pPos = pgo.transform.position;
            if (t.Elapsed >= t.NextPlanTime || t.WaypointCount == 0 || t.WaypointIdx >= t.WaypointCount)
            {
                Vector3 farMate = new Vector3(999f, 0f, 999f);
                PlanLocalAStar(t, pPos, goalPos, mate != null ? mate.transform.position : farMate, walkOntoGoal);
                // Teammate standing in a 1-cell corridor must not make the target "unreachable": replan through
                // the teammate and let physics + CheckStall arbitrate (the teammate usually moves away).
                if (mate != null && !t.PathReachedGoal && (goalPos - pPos).XZ().magnitude > 1.85f)
                {
                    PlanLocalAStar(t, pPos, goalPos, farMate, walkOntoGoal);
                }
                // v4.6 Global BFS fallback over StateExtractor._reachCells for long counter bars / U-shaped rooms
                // (e.g. s_balloon_1_5's 9.6m central bar) that exceed the local 15x15 A* window.
                if (!t.PathReachedGoal && (goalPos - pPos).XZ().magnitude > (walkOntoGoal ? 1.15f : 1.85f))
                {
                    int reachWpCount;
                    if (StateExtractor.TryPlanReachPath(idx, pPos, goalPos, walkOntoGoal, t.Waypoints, out reachWpCount) && reachWpCount > 0)
                    {
                        t.WaypointCount = reachWpCount;
                        t.WaypointIdx = 0;
                        t.PathReachedGoal = true;
                    }
                }
                t.NextPlanTime = t.Elapsed + 0.40f;
            }

            // NEVER fall back blindly to `wp = goalPos` across a chasm!
            if (t.WaypointCount == 0 || t.WaypointIdx >= t.WaypointCount)
            {
                float dNow = (goalPos - pPos).XZ().magnitude;
                if (!t.PathReachedGoal && dNow > 1.85f)
                {
                    StopStalled(idx, t);
                    return;
                }
            }

            Vector3 wp = goalPos;
            // Pure-pursuit waypoint advancement: capture radius 0.65m (> 0.48m/frame @ 25Hz*2x!) + passed-segment skip!
            while (t.WaypointCount > 0 && t.WaypointIdx < t.WaypointCount)
            {
                wp = t.Waypoints[t.WaypointIdx];
                Vector3 dwp = wp - pPos; dwp.y = 0f;
                bool passed = false;
                if (t.WaypointIdx + 1 < t.WaypointCount)
                {
                    Vector3 seg = t.Waypoints[t.WaypointIdx + 1] - wp; seg.y = 0f;
                    if (Vector3.Dot(seg, pPos - wp) > 0f && dwp.magnitude < 1.15f) passed = true;
                }
                if (dwp.magnitude < 0.65f || passed)
                {
                    t.WaypointIdx++;
                    continue;
                }
                break;
            }
            if (t.WaypointCount > 0 && t.WaypointIdx >= t.WaypointCount)
            {
                if (!t.PathReachedGoal && (goalPos - pPos).XZ().magnitude > 1.85f)
                {
                    StopStalled(idx, t);
                    return;
                }
                wp = goalPos;
            }

            Vector3 dir = wp - pPos;
            dir.y = 0f;
            float dmag = dir.magnitude;
            if (dmag > 1e-4f) dir /= dmag;
            else dir = Vector3.zero;

            // Pure-geometry multi-point cliff guard along commanded dir AND current momentum vector!
            if (!IsSafeStepDirection(pPos, dir, true))
            {
                StopStalled(idx, t);
                return;
            }
            Rigidbody navRb = pgo.GetComponent<Rigidbody>();
            if (navRb != null)
            {
                Vector3 velXZ = navRb.velocity; velXZ.y = 0f;
                float spdXZ = velXZ.magnitude;
                if (spdXZ > 2.0f)
                {
                    Vector3 vDir = velXZ / spdXZ;
                    Vector3 vPerp = new Vector3(-vDir.z, 0f, vDir.x);
                    int vlm, vom;
                    StateExtractor.GetPhysicsMasks(out vlm, out vom);
                    bool velDanger =
                        IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 0.65f, pPos.y, pPos.z + vDir.z * 0.65f), pPos.y, vlm, vom) ||
                        IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 1.15f, pPos.y, pPos.z + vDir.z * 1.15f), pPos.y, vlm, vom) ||
                        IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 0.85f + vPerp.x * 0.28f, pPos.y, pPos.z + vDir.z * 0.85f + vPerp.z * 0.28f), pPos.y, vlm, vom) ||
                        IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 0.85f - vPerp.x * 0.28f, pPos.y, pPos.z + vDir.z * 0.85f - vPerp.z * 0.28f), pPos.y, vlm, vom);
                    if (velDanger)
                    {
                        // 1-frame active brake before continuing along safe `dir` (prevents 0.47m residual slide off cliff!)
                        InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                        CheckStall(t, pPos, dt);
                        return;
                    }
                }
            }

            // Travelator velocity feedforward
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            float fy;
            Vector2 tv;
            byte fl = StateExtractor.ProbeCellFast(pPos, pPos.y, lm, om, out fy, out tv);
            if ((fl & 16) != 0 && pc != null && pc.Movement != null)
            {
                float spd = Mathf.Max(pc.Movement.RunSpeed, 1f);
                float cx = dir.x * spd - tv.x;
                float cz = dir.z * spd - tv.y;
                float cm = Mathf.Sqrt(cx * cx + cz * cz);
                if (cm > 1e-4f) { dir.x = cx / cm; dir.z = cz / cm; }
            }

            // Optional clean straight-run dash ONLY when tightly aligned (<10 deg) AND entire 6.6m x 2.2m envelope along ACTUAL `fwd` is safe!
            bool doDash = false;
            if (allowDash && pc != null && !pc.IsDashing())
            {
                Vector3 toGoal = goalPos - pPos; toGoal.y = 0f;
                if (toGoal.magnitude > 3.5f && t.WaypointCount - t.WaypointIdx >= 3)
                {
                    Vector3 fwd3 = pgo.transform.forward; fwd3.y = 0f;
                    float fm = fwd3.magnitude;
                    if (fm > 1e-4f)
                    {
                        fwd3 /= fm;
                        float cosAlign = fwd3.x * dir.x + fwd3.z * dir.z;
                        if (cosAlign > 0.985f && IsSafeDashPath(pPos, fwd3)) doDash = true;
                    }
                }
            }

            InputInjector.ApplyWorldMove(idx, dir.x, dir.z, false, false, doDash);
            CheckStall(t, pPos, dt);
        }

        private static void PlanLocalAStar(ChefTask t, Vector3 startPos, Vector3 goalPos, Vector3 matePos, bool walkOntoGoal)
        {
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);

            int total = GRID_N * GRID_N;
            for (int i = 0; i < total; i++)
            {
                _gWalk[i] = 0;
                _gScore[i] = 1e9f;
                _fScore[i] = 1e9f;
                _parent[i] = -1;
                _state[i] = 0;
            }

            int sIdx = GRID_R * GRID_N + GRID_R;
            _gWalk[sIdx] = 1;
            _gScore[sIdx] = 0f;

            // Clamp goal into local grid coordinates
            int gx = Mathf.Clamp(GRID_R + Mathf.RoundToInt((goalPos.x - startPos.x) / CELL_SZ), 0, GRID_N - 1);
            int gz = Mathf.Clamp(GRID_R + Mathf.RoundToInt((goalPos.z - startPos.z) / CELL_SZ), 0, GRID_N - 1);
            int gIdx = gz * GRID_N + gx;

            _fScore[sIdx] = Mathf.Abs(gx - GRID_R) + Mathf.Abs(gz - GRID_R);
            _state[sIdx] = 1;
            _openList[0] = sIdx;
            int openCount = 1;

            int bestNode = sIdx;
            float bestDist = 1e9f;
            float startGoalDist = (goalPos - startPos).XZ().magnitude;
            if (walkOntoGoal || startGoalDist > 2.35f || !StateExtractor.IsGoalAcrossOpenChasm(startPos, goalPos, lm, om))
                bestDist = startGoalDist;
            int expanded = 0;

            while (openCount > 0 && expanded < 140)
            {
                int bestOpenPos = 0;
                float bestF = _fScore[_openList[0]];
                for (int i = 1; i < openCount; i++)
                {
                    float f = _fScore[_openList[i]];
                    if (f < bestF) { bestF = f; bestOpenPos = i; }
                }
                int cur = _openList[bestOpenPos];
                _openList[bestOpenPos] = _openList[--openCount];
                _state[cur] = 2;
                expanded++;

                int cx = cur % GRID_N;
                int cz = cur / GRID_N;
                Vector3 curWorld = new Vector3(
                    startPos.x + (cx - GRID_R) * CELL_SZ,
                    startPos.y,
                    startPos.z + (cz - GRID_R) * CELL_SZ);
                float dGoal = (goalPos - curWorld).XZ().magnitude;
                bool acrossChasm = (!walkOntoGoal && dGoal <= 2.35f &&
                    StateExtractor.IsGoalAcrossOpenChasm(curWorld, goalPos, lm, om));
                if (!acrossChasm && dGoal < bestDist)
                {
                    bestDist = dGoal;
                    bestNode = cur;
                }
                if (!acrossChasm && ((walkOntoGoal ? (dGoal <= 0.55f) : (dGoal <= 1.25f)) || cur == gIdx))
                {
                    bestNode = cur;
                    break;
                }

                for (int d = 0; d < 4; d++)
                {
                    int nx = cx + _dx4[d];
                    int nz = cz + _dz4[d];
                    if (nx < 0 || nx >= GRID_N || nz < 0 || nz >= GRID_N) continue;
                    int nIdx = nz * GRID_N + nx;
                    if (_state[nIdx] == 2) continue;

                    if (_gWalk[nIdx] == 0)
                    {
                        Vector3 nWorld = new Vector3(
                            startPos.x + (nx - GRID_R) * CELL_SZ,
                            startPos.y,
                            startPos.z + (nz - GRID_R) * CELL_SZ);
                        float fy;
                        Vector2 tv;
                        byte fl = StateExtractor.ProbeCellFast(nWorld, startPos.y, lm, om, out fy, out tv);
                        bool walk = ((fl & 1) != 0) && !IsOpenChasmPoint(nWorld, startPos.y, lm, om);
                        // Keep A* waypoints >= 0.25m clear of open cliff edges!
                        if (walk)
                        {
                            if (IsOpenChasmPoint(new Vector3(nWorld.x + 0.25f, startPos.y, nWorld.z), startPos.y, lm, om) ||
                                IsOpenChasmPoint(new Vector3(nWorld.x - 0.25f, startPos.y, nWorld.z), startPos.y, lm, om) ||
                                IsOpenChasmPoint(new Vector3(nWorld.x, startPos.y, nWorld.z + 0.25f), startPos.y, lm, om) ||
                                IsOpenChasmPoint(new Vector3(nWorld.x, startPos.y, nWorld.z - 0.25f), startPos.y, lm, om))
                            {
                                walk = false;
                            }
                        }
                        // Soft-avoid partner's immediate cell
                        if (walk && (nWorld - matePos).XZ().sqrMagnitude < 0.36f) walk = false;
                        _gWalk[nIdx] = walk ? (byte)1 : (byte)2;
                    }
                    if (_gWalk[nIdx] != 1) continue;

                    float tentG = _gScore[cur] + 1.0f;
                    if (tentG < _gScore[nIdx])
                    {
                        _parent[nIdx] = cur;
                        _gScore[nIdx] = tentG;
                        _fScore[nIdx] = tentG + Mathf.Abs(nx - gx) + Mathf.Abs(nz - gz);
                        if (_state[nIdx] == 0)
                        {
                            _state[nIdx] = 1;
                            _openList[openCount++] = nIdx;
                        }
                    }
                }
            }

            // Reconstruct path from bestNode back to start
            int len = 0;
            int trace = bestNode;
            while (trace != -1 && trace != sIdx && len < t.Waypoints.Length)
            {
                int tx = trace % GRID_N;
                int tz = trace / GRID_N;
                t.Waypoints[len++] = new Vector3(
                    startPos.x + (tx - GRID_R) * CELL_SZ,
                    startPos.y,
                    startPos.z + (tz - GRID_R) * CELL_SZ);
                trace = _parent[trace];
            }
            // Reverse in-place so Waypoints[0] is first step from chef
            for (int i = 0; i < len / 2; i++)
            {
                Vector3 tmp = t.Waypoints[i];
                t.Waypoints[i] = t.Waypoints[len - 1 - i];
                t.Waypoints[len - 1 - i] = tmp;
            }
            t.WaypointCount = len;
            t.WaypointIdx = 0;
            // Mark whether local A* actually reached goal proximity (or clipped cleanly at local 15x15 window edge for distant goals!)
            // Allow half-cell quantization margin (REACH_INTERACT_R 1.95m + 0.30m) when non-chasm so exterior
            // railing targets (e.g. s_balloon_2_2 docked shuttle at 1.64m) never stall at grid-quantized ~2.0m.
            float totalGoalDist = (goalPos - startPos).XZ().magnitude;
            bool clippedAtWindow = (totalGoalDist > (GRID_R - 1) * CELL_SZ) && (bestDist < totalGoalDist - 1.2f);
            t.PathReachedGoal = (bestDist <= (walkOntoGoal ? 1.15f : 2.25f)) || clippedAtWindow;
        }

        private static bool HasClearThrowLOS(Vector3 fromPos, Vector3 toPos)
        {
            int tom = StateExtractor.GetThrowObstacleMask();
            Vector3 a = new Vector3(fromPos.x, fromPos.y + 1.45f, fromPos.z);
            Vector3 b = new Vector3(toPos.x, toPos.y + 1.45f, toPos.z);
            Vector3 d = b - a;
            float dist = d.magnitude;
            if (dist < 0.9f) return true;
            // Stop 0.85m short of target center so target station/wall collider does not self-occlude LOS!
            return !Physics.Raycast(a, d / dist, dist - 0.85f, tom, QueryTriggerInteraction.Ignore);
        }

        private static Vector3 FindThrowStandPoint(Vector3 pPos, Vector3 tgtPos)
        {
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            Vector3 best = tgtPos;
            float bestCost = 1e9f;
            Vector3[] dirs = new Vector3[4] { Vector3.forward, Vector3.back, Vector3.right, Vector3.left };
            for (int di = 0; di < 4; di++)
            {
                for (int step = 2; step <= 6; step++)
                {
                    Vector3 cand = tgtPos + dirs[di] * (step * 1.15f);
                    float fy; Vector2 tv;
                    byte fl = StateExtractor.ProbeCellFast(cand, pPos.y, lm, om, out fy, out tv);
                    if ((fl & 1) != 0 && HasClearThrowLOS(cand, tgtPos))
                    {
                        float c = (cand - pPos).XZ().magnitude + 0.3f * Mathf.Abs(step - 2.5f);
                        if (c < bestCost) { bestCost = c; best = cand; }
                    }
                }
            }
            return best;
        }

        private static bool IsSameOrRelated(GameObject a, GameObject b)
        {
            if (a == null || b == null) return false;
            if (a == b) return true;
            if (a.transform.IsChildOf(b.transform) || b.transform.IsChildOf(a.transform)) return true;
            ClientAttachStation sa = a.GetComponent<ClientAttachStation>();
            if (sa != null && sa.InspectItem() == b) return true;
            ClientAttachStation sb = b.GetComponent<ClientAttachStation>();
            if (sb != null && sb.InspectItem() == a) return true;
            return false;
        }

        private static bool IsTargetHighlighted(PlayerControls pc, GameObject target, int op, GameObject held)
        {
            if (pc == null || target == null) return false;
            PlayerControls.InteractionObjects objs = pc.CurrentInteractionObjects;
            if (objs == null) return false;
            if (op == OP_WORK)
            {
                return objs.m_interactable != null && IsSameOrRelated(objs.m_interactable.gameObject, target);
            }
            // Exact match to ClientPlayerControlsImpl_Default.cs L246-260!
            if (held != null)
            {
                // When carrying an item, Unity places ONLY onto m_iHandlePlacement (never m_iHandlePickup!)
                MonoBehaviour placeMb = objs.m_iHandlePlacement as MonoBehaviour;
                return placeMb != null && IsSameOrRelated(placeMb.gameObject, target);
            }
            if (ShouldUseButtonForInteract(target, null))
            {
                return objs.m_interactable != null && IsSameOrRelated(objs.m_interactable.gameObject, target);
            }
            if (objs.m_TheOriginalHandlePickup != null && IsSameOrRelated(objs.m_TheOriginalHandlePickup, target))
                return true;
            MonoBehaviour pickMb = objs.m_iHandlePickup as MonoBehaviour;
            if (pickMb != null && IsSameOrRelated(pickMb.gameObject, target))
                return true;
            if (objs.m_interactable != null && objs.m_interactable.UsePlacementButton &&
                IsSameOrRelated(objs.m_interactable.gameObject, target))
                return true;
            return false;
        }

        private static bool ShouldUseButtonForInteract(GameObject target, GameObject held)
        {
            if (target == null || held != null) return false;
            // Check SwitchStation / SessionInteractable (Terminal, Cannon, Pushable) BEFORE ClientAttachStation!
            // (SwitchStation in s_sushi_4_5 / s_sushi_5_1 has BOTH ClientAttachStation and SwitchStation!)
            if (target.GetComponent<SwitchStation>() != null ||
                target.GetComponent<ClientSessionInteractable>() != null)
            {
                ClientInteractable ciSw = target.GetComponent<ClientInteractable>();
                if (ciSw == null || !ciSw.UsePlacementButton) return true;
            }
            // NEVER use USE button on carryable items (plates, ingredients, utensils) or regular attach stations!
            if (target.GetComponent<ClientAttachStation>() != null) return false;
            if (target.GetComponent<Plate>() != null || target.GetComponent<PhysicalAttachment>() != null) return false;
            if (target.GetComponent(typeof(IClientHandlePickup)) != null) return false;
            return false;
        }

        private static GameObject GetHeldObj(GameObject pgo)
        {
            if (pgo == null) return null;
            IPlayerCarrier carrier = (IPlayerCarrier)pgo.GetComponent(typeof(IPlayerCarrier));
            if (carrier == null) return null;
            try { return carrier.InspectCarriedItem(PlayerAttachTarget.Default); }
            catch { return null; }
        }

        private static int GetHeldId(GameObject pgo)
        {
            GameObject h = GetHeldObj(pgo);
            return h != null ? h.GetInstanceID() : 0;
        }

        private static float ReadTargetWorkProgress(GameObject target)
        {
            if (target == null) return 0f;
            GameObject check = target;
            ClientAttachStation cas = target.GetComponent<ClientAttachStation>();
            if (cas != null && cas.InspectItem() != null) check = cas.InspectItem();
            ServerWorkableItem swi = check.GetComponent<ServerWorkableItem>();
            ClientWorkableItem cwi = check.GetComponent<ClientWorkableItem>();
            if (swi == null && cwi == null) return 0f;
            WorkableItem wi = check.GetComponent<WorkableItem>();
            int stages = (wi != null && wi.m_stages > 1) ? wi.m_stages : 8;
            object src = (swi != null) ? (object)swi : (object)cwi;
            int cps = 1, prog = 0, sub = 0;
            object o1 = StateExtractor.GetField(src, "m_chopsPerSlice"); if (o1 is int && (int)o1 > 0) cps = (int)o1;
            object o2 = StateExtractor.GetField(src, "m_progress"); if (o2 is int) prog = (int)o2;
            object o3 = StateExtractor.GetField(src, "m_subProgress"); if (o3 is int) sub = (int)o3;
            return Mathf.Clamp01((float)(prog * cps + sub) / Mathf.Max((float)(cps * (stages - 1)), 1f));
        }

        private static int ReadTargetSinkDirty(GameObject target)
        {
            if (target == null) return 0;
            ServerWashingStation sws = target.GetComponent<ServerWashingStation>();
            if (sws == null) return 0;
            object pc = StateExtractor.GetField(sws, "m_plateCount");
            return pc is int ? (int)pc : 0;
        }

        private static bool ReadTargetFireLit(GameObject target)
        {
            if (target == null) return false;
            ServerFlammable sf = target.GetComponent<ServerFlammable>();
            if (sf == null) sf = target.GetComponentInParent<ServerFlammable>();
            if (sf == null) return false;
            try { return sf.OnFire(); } catch { return false; }
        }
    }
}
