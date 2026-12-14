using System;
using System.Collections.Generic;
using System.Text;
using BepInEx.Logging;
using UnityEngine;

namespace OC2StateBridge
{
    /// <summary>
    /// Unified pure-geometry cliff guard, speed-proportional momentum braking, scaled travelator velocity feedforward, sinking-floor escape, idle/stalled survival reflexes, and 6.6m dash safety.
    /// </summary>
    public static partial class SkillExecutor
    {
        private static readonly float[] _steerDegs = new float[] { 30f, -30f, 60f, -60f, 85f, -85f };

        private static void ApplyIdleSurvivalOrStop(int idx, GameObject pgo, PlayerControls pc)
        {
            if (pgo == null || StateExtractor.IsChefIncapacitated(pgo) || StateExtractor.IsChefTeleporting(pgo)
                || (pc != null && !pc.enabled))
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
                return;
            }
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            Vector3 pPos = pgo.transform.position;
            // 1. Sinking-floor escape reflex (e.g. s_space_6_2 Set 1-4): run toward the NEAREST adjacent solid floor!
            if (StateExtractor.IsPointOnSinkingFloor(pPos, lm))
            {
                Vector3 bestEsc = Vector3.zero;
                float bestDist = 1e9f;
                for (int i = 0; i < 8; i++)
                {
                    float ang = i * 45f * Mathf.Deg2Rad;
                    Vector3 escDir = new Vector3(Mathf.Sin(ang), 0f, Mathf.Cos(ang));
                    float dSolid;
                    if (TryFindSolidEscapeDist(pPos, escDir, lm, om, out dSolid) && dSolid < bestDist)
                    {
                        bestDist = dSolid;
                        bestEsc = escDir;
                    }
                }
                if (bestDist < 1e8f)
                {
                    InputInjector.ApplyWorldMove(idx, bestEsc.x, bestEsc.z, false, false, false);
                    return;
                }
            }
            // 2. Travelator anti-chasm reflex (e.g. s_mine_4_3): hold position against fast belt pushing into chasm!
            float fy; Vector2 tv;
            byte fl = StateExtractor.ProbeCellFast(pPos, pPos.y, lm, om, out fy, out tv);
            if ((fl & 16) != 0 && tv.sqrMagnitude > 1.5f)
            {
                float tmag = tv.magnitude;
                Vector3 tDir = new Vector3(tv.x / tmag, 0f, tv.y / tmag);
                if (!IsSafeStepDirection(pPos, tDir, true))
                {
                    float runSpd = (pc != null && pc.Movement != null) ? Mathf.Max(pc.Movement.RunSpeed, 1f) : 5.0f;
                    float scale = Mathf.Clamp01(tmag / runSpd);
                    InputInjector.ApplyWorldMove(idx, -tDir.x * scale, -tDir.z * scale, false, false, false);
                    return;
                }
            }
            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
        }

        private static bool TryApplyMomentumBrake(int idx, ChefTask t, GameObject pgo, Vector3 pPos, int lm, int om, float dt)
        {
            Rigidbody navRb = pgo.GetComponent<Rigidbody>();
            if (navRb == null) return false;
            Vector3 velXZ = navRb.velocity; velXZ.y = 0f;
            float spdXZ = velXZ.magnitude;
            if (spdXZ <= 2.0f) return false;
            Vector3 vDir = velXZ / spdXZ;
            Vector3 vPerp = new Vector3(-vDir.z, 0f, vDir.x);
            float vBaseY = pPos.y;
            float vFy0;
            if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out vFy0)) vBaseY = vFy0;
            else StateExtractor.TrySnapToFloor(pPos, lm, out vBaseY);
            float maxVDist = (spdXZ > 3.6f) ? 2.00f : 1.15f;
            float wallV = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, vBaseY, pPos.z), vDir, maxVDist, vBaseY, om);
            Vector3 vPt65 = new Vector3(pPos.x + vDir.x * 0.65f, vBaseY, pPos.z + vDir.z * 0.65f);
            bool vDan65 = (0.65f <= wallV) && IsOpenChasmPoint(vPt65, vBaseY, lm, om);
            float vStepY = vBaseY;
            float vFy65;
            if (!vDan65 && StateExtractor.TryGetFloorY(vPt65, vBaseY, lm, out vFy65) && Mathf.Abs(vFy65 - vBaseY) <= 0.80f)
                vStepY = vFy65;
            bool velDanger = vDan65 ||
                ((1.15f <= wallV) && IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 1.15f, vStepY, pPos.z + vDir.z * 1.15f), vStepY, lm, om)) ||
                ((0.85f <= wallV) && IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 0.85f + vPerp.x * 0.26f, vStepY, pPos.z + vDir.z * 0.85f + vPerp.z * 0.26f), vStepY, lm, om)) ||
                ((0.85f <= wallV) && IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 0.85f - vPerp.x * 0.26f, vStepY, pPos.z + vDir.z * 0.85f - vPerp.z * 0.26f), vStepY, lm, om));
            if (!velDanger && spdXZ > 3.6f)
            {
                float vStepY2 = vStepY;
                float vFy115;
                Vector3 vPt115 = new Vector3(pPos.x + vDir.x * 1.15f, vStepY, pPos.z + vDir.z * 1.15f);
                if (StateExtractor.TryGetFloorY(vPt115, vStepY, lm, out vFy115) && Mathf.Abs(vFy115 - vStepY) <= 0.80f)
                    vStepY2 = vFy115;
                velDanger =
                    ((1.60f <= wallV) && IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 1.60f, vStepY2, pPos.z + vDir.z * 1.60f), vStepY2, lm, om)) ||
                    ((2.00f <= wallV) && IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 2.00f, vStepY2, pPos.z + vDir.z * 2.00f), vStepY2, lm, om)) ||
                    ((1.35f <= wallV) && IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 1.35f + vPerp.x * 0.26f, vStepY2, pPos.z + vDir.z * 1.35f + vPerp.z * 0.26f), vStepY2, lm, om)) ||
                    ((1.35f <= wallV) && IsOpenChasmPoint(new Vector3(pPos.x + vDir.x * 1.35f - vPerp.x * 0.26f, vStepY2, pPos.z + vDir.z * 1.35f - vPerp.z * 0.26f), vStepY2, lm, om));
            }
            if (!velDanger) return false;
            Vector3 revDir = new Vector3(-vDir.x, 0f, -vDir.z);
            Vector3 revPt = new Vector3(pPos.x + revDir.x * 0.65f, vBaseY, pPos.z + revDir.z * 0.65f);
            if (!IsOpenChasmPoint(revPt, vBaseY, lm, om))
            {
                InputInjector.ApplyWorldMove(idx, revDir.x, revDir.z, false, false, false);
            }
            else
            {
                Vector3 esc = Vector3.zero;
                for (int si = 0; si < _steerDegs.Length; si++)
                {
                    float rad = _steerDegs[si] * Mathf.Deg2Rad;
                    float cs = Mathf.Cos(rad), sn = Mathf.Sin(rad);
                    Vector3 cand = new Vector3(revDir.x * cs - revDir.z * sn, 0f, revDir.x * sn + revDir.z * cs);
                    if (IsSafeStepDirection(pPos, cand, false)) { esc = cand; break; }
                }
                InputInjector.ApplyWorldMove(idx, esc.x, esc.z, false, false, false);
            }
            CheckStall(t, pPos, dt);
            return true;
        }


        private static void StopStalled(int idx, ChefTask t)
        {
            t.Status = "stalled";
            t.Phase = 3;
            t.EarlyStopTrigger = true;
            GameObject[] pls = StateExtractor.GetPlayersCached(false);
            if (pls != null && idx >= 0 && idx < pls.Length && pls[idx] != null)
            {
                ApplyIdleSurvivalOrStop(idx, pls[idx], pls[idx].GetComponent<PlayerControls>());
            }
            else
            {
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
            }
        }

        private static bool IsOpenChasmPoint(Vector3 pt, float refY, int lm, int om)
        {
            return StateExtractor.IsPointOpenChasm(pt, refY, lm, om);
        }

        /// <summary>
        /// Multi-point zero-radius pure-geometry cliff guard with stepped stair/ramp height tracking!
        /// Checks centerline (0.50m, 0.85m, plus 1.25m & 1.50m for fast nav) + lateral shoulders (+-0.32m at 0.60m & 0.95m),
        /// advancing `curY` along continuous slopes/stairs (|fy - curY| <= 0.65m) so staircases are never misclassified as cliffs,
        /// while truncating each ray at solid barriers (walls/counters/railings) so exterior voids behind rails never cause false stalls.
        /// </summary>
        internal static bool IsSafeStepDirection(Vector3 pPos, Vector3 dir, bool fastNav)
        {
            if (dir.x * dir.x + dir.z * dir.z < 1e-4f) return true;
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            float baseY = pPos.y;
            float floorHere;
            if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out floorHere))
                baseY = floorHere;
            else
                StateExtractor.TrySnapToFloor(pPos, lm, out baseY);

            Vector3 perp = new Vector3(-dir.z, 0f, dir.x);
            float maxC = fastNav ? 1.50f : 0.85f;
            float maxS = fastNav ? 0.95f : 0.60f;
            float wallC = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), dir, maxC, baseY, om);
            Vector3 pL = new Vector3(pPos.x + perp.x * 0.24f, baseY, pPos.z + perp.z * 0.24f);
            Vector3 pR = new Vector3(pPos.x - perp.x * 0.24f, baseY, pPos.z - perp.z * 0.24f);
            float wallL = StateExtractor.DistanceToSolidBarrier(pL, dir, maxS, baseY, om);
            float wallR = StateExtractor.DistanceToSolidBarrier(pR, dir, maxS, baseY, om);

            float curY = baseY;
            float stepFy;
            if (0.35f <= wallC)
            {
                Vector3 pt35 = new Vector3(pPos.x + dir.x * 0.35f, curY, pPos.z + dir.z * 0.35f);
                if (IsOpenChasmPoint(pt35, curY, lm, om)) return false;
            }
            if (0.40f <= wallL && IsOpenChasmPoint(new Vector3(pL.x + dir.x * 0.40f, curY, pL.z + dir.z * 0.40f), curY, lm, om))
                return false;
            if (0.40f <= wallR && IsOpenChasmPoint(new Vector3(pR.x + dir.x * 0.40f, curY, pR.z + dir.z * 0.40f), curY, lm, om))
                return false;
            if (0.50f <= wallC)
            {
                Vector3 pt50 = new Vector3(pPos.x + dir.x * 0.50f, curY, pPos.z + dir.z * 0.50f);
                if (IsOpenChasmPoint(pt50, curY, lm, om)) return false;
                if (StateExtractor.TryGetFloorY(pt50, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                    curY = stepFy;
            }
            if (0.60f <= wallL && IsOpenChasmPoint(new Vector3(pL.x + dir.x * 0.60f, curY, pL.z + dir.z * 0.60f), curY, lm, om))
                return false;
            if (0.60f <= wallR && IsOpenChasmPoint(new Vector3(pR.x + dir.x * 0.60f, curY, pR.z + dir.z * 0.60f), curY, lm, om))
                return false;
            if (0.85f <= wallC)
            {
                Vector3 pt85 = new Vector3(pPos.x + dir.x * 0.85f, curY, pPos.z + dir.z * 0.85f);
                if (IsOpenChasmPoint(pt85, curY, lm, om)) return false;
                if (StateExtractor.TryGetFloorY(pt85, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                    curY = stepFy;
            }
            if (fastNav)
            {
                if (0.95f <= wallL && IsOpenChasmPoint(new Vector3(pL.x + dir.x * 0.95f, curY, pL.z + dir.z * 0.95f), curY, lm, om))
                    return false;
                if (0.95f <= wallR && IsOpenChasmPoint(new Vector3(pR.x + dir.x * 0.95f, curY, pR.z + dir.z * 0.95f), curY, lm, om))
                    return false;
                if (1.25f <= wallC)
                {
                    Vector3 pt125 = new Vector3(pPos.x + dir.x * 1.25f, curY, pPos.z + dir.z * 1.25f);
                    if (IsOpenChasmPoint(pt125, curY, lm, om)) return false;
                    if (StateExtractor.TryGetFloorY(pt125, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                        curY = stepFy;
                }
                if (1.50f <= wallC)
                {
                    Vector3 pt150 = new Vector3(pPos.x + dir.x * 1.50f, curY, pPos.z + dir.z * 1.50f);
                    if (IsOpenChasmPoint(pt150, curY, lm, om)) return false;
                }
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
            // Measure full 3D displacement so vertical stair climbing & portal suction/landing animations
            // are recognized as genuine movement and never aborted mid-teleport!
            Vector3 moved = pPos - t.StallRefPos;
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


        /// <summary>
        /// Single source of truth for travelator velocity feedforward with exact throttle scaling
        /// (shared by both OP_RAW_MOVE and NavigateToward so fast belts never over-throttle to 11 m/s).
        /// </summary>
        private static void ComputeTravelatorCompensatedMove(
            Vector3 pPos, Vector3 desiredDir, Vector2 tv, float runSpd, bool verifySafe,
            out Vector3 outDir, out float outScale)
        {
            outDir = desiredDir;
            outScale = 1.0f;
            float targetSpd = (tv.sqrMagnitude > 6.25f) ? Mathf.Min(runSpd, 4.2f) : runSpd;
            float cx = desiredDir.x * targetSpd - tv.x;
            float cz = desiredDir.z * targetSpd - tv.y;
            float cm = Mathf.Sqrt(cx * cx + cz * cz);
            if (cm > 0.35f)
            {
                Vector3 compDir = new Vector3(cx / cm, 0f, cz / cm);
                float compScale = Mathf.Clamp01(cm / runSpd);
                if (!verifySafe || IsSafeEffectiveMove(pPos, compDir, tv, runSpd, compScale, true))
                {
                    outDir = compDir;
                    outScale = compScale;
                }
            }
            else if (!verifySafe || IsSafeEffectiveMove(pPos, Vector3.zero, tv, runSpd, 0f, true))
            {
                outScale = 0f;
            }
        }

        private static bool IsSafeEffectiveMove(Vector3 pPos, Vector3 cmdDir, Vector2 tv, float runSpd, float cmdScale, bool fastNav)
        {
            if (tv.sqrMagnitude > 0.25f)
            {
                // On a travelator, the chef physically moves along the resultant velocity `cmd * runSpd * scale + tv`
                // (not `cmdDir` in isolation, which may intentionally counter-steer against the belt to make a 90-deg turn!).
                float rx = cmdDir.x * (runSpd * cmdScale) + tv.x;
                float rz = cmdDir.z * (runSpd * cmdScale) + tv.y;
                float rm = Mathf.Sqrt(rx * rx + rz * rz);
                if (rm > 0.5f)
                {
                    Vector3 resDir = new Vector3(rx / rm, 0f, rz / rm);
                    if (!IsSafeStepDirection(pPos, resDir, fastNav || rm > 2.5f)) return false;
                    if (rm > 3.6f)
                    {
                        int lm, om;
                        StateExtractor.GetPhysicsMasks(out lm, out om);
                        float baseY = pPos.y;
                        float f0;
                        if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out f0)) baseY = f0;
                        float wallR = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), resDir, 2.00f, baseY, om);
                        if (1.85f <= wallR && IsOpenChasmPoint(new Vector3(pPos.x + resDir.x * 1.85f, baseY, pPos.z + resDir.z * 1.85f), baseY, lm, om))
                            return false;
                    }
                }
                return true;
            }
            if (cmdScale <= 0.05f) return true;
            return IsSafeStepDirection(pPos, cmdDir, fastNav);
        }

        private static bool TryFindSolidEscapeDist(Vector3 pPos, Vector3 dir, int lm, int om, out float distOut)
        {
            distOut = 1e9f;
            if (dir.x * dir.x + dir.z * dir.z < 1e-4f) return false;
            float fy;
            // Scan up to 3.3m across a sinking bridge to find the nearest solid non-sinking island edge!
            for (int step = 1; step <= 6; step++)
            {
                float d = step * 0.55f;
                Vector3 pt = new Vector3(pPos.x + dir.x * d, pPos.y + 0.45f, pPos.z + dir.z * d);
                if (StateExtractor.TryGetFloorY(pt, pPos.y + 0.45f, lm, out fy) && !IsOpenChasmPoint(new Vector3(pt.x, fy, pt.z), fy, lm, om))
                {
                    distOut = d;
                    return true;
                }
            }
            return false;
        }

        private static bool IsSafeEscapeFromSinking(Vector3 pPos, Vector3 dir, int lm, int om)
        {
            float dummy;
            return TryFindSolidEscapeDist(pPos, dir, lm, om, out dummy);
        }

    }
}
