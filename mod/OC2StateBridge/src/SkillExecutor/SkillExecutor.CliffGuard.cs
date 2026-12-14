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
            // 0. Momentum brake even during WAIT / stalled / Phase-1 settle so cliff-bound velocity never coasts over an edge!
            bool onSinking = StateExtractor.IsPointOnSinkingFloor(pPos, lm);
            if (!onSinking && TryApplyMomentumBrake(idx, null, pgo, pPos, lm, om, 0f))
            {
                return;
            }
            // 1. Sinking-floor escape reflex (e.g. s_space_6_2 Set 1-4): run toward the NEAREST adjacent solid floor!
            if (onSinking)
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
            // 2. Pure-geometry ledge / narrow-seam recovery reflex: if feet are hanging off an edge or balanced over a seam
            //    (!TryGetFloorY directly underfoot), step smoothly back onto the nearest exact solid floor!
            float exactHere;
            if (!StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out exactHere))
            {
                Vector3 bestBack = Vector3.zero;
                float bestBackDist = 1e9f;
                float[] probeDists = new float[] { 0.35f, 0.65f };
                for (int di = 0; di < probeDists.Length && bestBackDist > 1e8f; di++)
                {
                    float pd = probeDists[di];
                    for (int i = 0; i < 8; i++)
                    {
                        float ang = i * 45f * Mathf.Deg2Rad;
                        Vector3 bDir = new Vector3(Mathf.Sin(ang), 0f, Mathf.Cos(ang));
                        Vector3 bPt = new Vector3(pPos.x + bDir.x * pd, pPos.y, pPos.z + bDir.z * pd);
                        float bFy;
                        if (StateExtractor.TryGetFloorY(bPt, pPos.y, lm, out bFy) &&
                            Mathf.Abs(bFy - pPos.y) <= 0.65f &&
                            !StateExtractor.HasSolidObstacleAtPublic(bPt, bFy, om) &&
                            !IsOpenChasmPoint(new Vector3(bPt.x, bFy, bPt.z), bFy, lm, om))
                        {
                            bestBackDist = pd;
                            bestBack = bDir;
                            break;
                        }
                    }
                }
                if (bestBackDist < 1e8f)
                {
                    InputInjector.ApplyWorldMove(idx, bestBack.x * 0.55f, bestBack.z * 0.55f, false, false, false);
                    return;
                }
            }
            // 3. Travelator anti-chasm reflex (e.g. s_mine_4_3): hold position against fast belt pushing into chasm!
            float fy; Vector2 tv;
            byte fl = StateExtractor.ProbeCellFast(pPos, pPos.y, lm, om, out fy, out tv);
            if ((fl & 16) != 0 && tv.sqrMagnitude > 1.5f)
            {
                float tmag = tv.magnitude;
                Vector3 tDir = new Vector3(tv.x / tmag, 0f, tv.y / tmag);
                if (!IsSafeStepDirection(pPos, tDir, true, pgo))
                {
                    float runSpd = (pc != null && pc.Movement != null) ? Mathf.Max(pc.Movement.RunSpeed, 1f) : 5.0f;
                    float scale = Mathf.Clamp01(tmag / runSpd);
                    InputInjector.ApplyWorldMove(idx, -tDir.x * scale, -tDir.z * scale, false, false, false);
                    return;
                }
            }
            InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
        }

        private static bool CheckVelChasmDanger(Vector3 pPos, float vBaseY, Vector3 velXZ, int lm, int om, int selfGid, Vector2 selfFVel)
        {
            float spdXZ = velXZ.magnitude;
            if (spdXZ <= 1.8f) return false;
            Vector3 vDir = velXZ / spdXZ;
            Vector3 vPerp = new Vector3(-vDir.z, 0f, vDir.x);
            float maxVDist = (spdXZ > 3.6f) ? 2.00f : 1.15f;
            float wallV = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, vBaseY, pPos.z), vDir, maxVDist, vBaseY, om);
            Vector3 vPt65 = new Vector3(pPos.x + vDir.x * 0.65f, vBaseY, pPos.z + vDir.z * 0.65f);
            bool vDan65 = (0.65f <= wallV) && IsOpenChasmPointMoving(vPt65, vBaseY, lm, om, selfGid, selfFVel, 0.16f);
            float vStepY = vBaseY;
            float vFy65;
            if (!vDan65 && StateExtractor.TryGetFloorY(vPt65, vBaseY, lm, out vFy65) && Mathf.Abs(vFy65 - vBaseY) <= 0.80f)
                vStepY = vFy65;
            bool velDanger = vDan65 ||
                ((1.15f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 1.15f, vStepY, pPos.z + vDir.z * 1.15f), vStepY, lm, om, selfGid, selfFVel, 0.22f)) ||
                ((0.85f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 0.85f + vPerp.x * 0.26f, vStepY, pPos.z + vDir.z * 0.85f + vPerp.z * 0.26f), vStepY, lm, om, selfGid, selfFVel, 0.18f)) ||
                ((0.85f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 0.85f - vPerp.x * 0.26f, vStepY, pPos.z + vDir.z * 0.85f - vPerp.z * 0.26f), vStepY, lm, om, selfGid, selfFVel, 0.18f));
            if (!velDanger && spdXZ > 3.6f)
            {
                float vStepY2 = vStepY;
                float vFy115;
                Vector3 vPt115 = new Vector3(pPos.x + vDir.x * 1.15f, vStepY, pPos.z + vDir.z * 1.15f);
                if (StateExtractor.TryGetFloorY(vPt115, vStepY, lm, out vFy115) && Mathf.Abs(vFy115 - vStepY) <= 0.80f)
                    vStepY2 = vFy115;
                velDanger =
                    ((1.60f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 1.60f, vStepY2, pPos.z + vDir.z * 1.60f), vStepY2, lm, om, selfGid, selfFVel, 0.25f)) ||
                    ((2.00f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 2.00f, vStepY2, pPos.z + vDir.z * 2.00f), vStepY2, lm, om, selfGid, selfFVel, 0.28f)) ||
                    ((1.35f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 1.35f + vPerp.x * 0.26f, vStepY2, pPos.z + vDir.z * 1.35f + vPerp.z * 0.26f), vStepY2, lm, om, selfGid, selfFVel, 0.22f)) ||
                    ((1.35f <= wallV) && IsOpenChasmPointMoving(new Vector3(pPos.x + vDir.x * 1.35f - vPerp.x * 0.26f, vStepY2, pPos.z + vDir.z * 1.35f - vPerp.z * 0.26f), vStepY2, lm, om, selfGid, selfFVel, 0.22f));
            }
            return velDanger;
        }

        private static bool TryApplyMomentumBrake(int idx, ChefTask t, GameObject pgo, Vector3 pPos, int lm, int om, float dt)
        {
            Rigidbody navRb = pgo.GetComponent<Rigidbody>();
            if (navRb == null) return false;
            Vector3 rbVelXZ = navRb.velocity; rbVelXZ.y = 0f;
            int selfGid; Vector2 selfFVel;
            StateExtractor.GetChefFloorMotion(pgo, out selfGid, out selfFVel);

            float vBaseY = pPos.y;
            float vFy0;
            bool hasExactHere = StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out vFy0);
            if (hasExactHere) vBaseY = vFy0;
            else StateExtractor.TrySnapToFloor(pPos, lm, out vBaseY);

            // Never slam reverse brakes while mid-stride inside a narrow bridged seam (!hasExactHere)
            // if exact solid floor lies directly ahead along our current velocity (reversing mid-seam
            // suspends the capsule over shallow KillPlaneWater instead of completing the 20cm crossing!).
            if (!hasExactHere && rbVelXZ.magnitude > 1.8f)
            {
                Vector3 fwdUnit = rbVelXZ.normalized;
                float aheadFy;
                if (StateExtractor.TryGetFloorY(new Vector3(pPos.x + fwdUnit.x * 0.55f, vBaseY, pPos.z + fwdUnit.z * 0.55f), vBaseY, lm, out aheadFy) &&
                    Mathf.Abs(aheadFy - vBaseY) <= 0.65f)
                {
                    return false;
                }
            }

            Vector3 dangerVel = Vector3.zero;
            if (rbVelXZ.magnitude > 1.8f && CheckVelChasmDanger(pPos, vBaseY, rbVelXZ, lm, om, selfGid, selfFVel))
            {
                dangerVel = rbVelXZ;
            }
            else if (t != null && selfFVel.sqrMagnitude > 0.25f)
            {
                // Galilean relative velocity wrt our own moving platform (so riding a moving platform like
                // MovingPlatform5 at 3 m/s while stationary on it has relVel=0 and NEVER false-brakes!).
                Vector3 relVelXZ = new Vector3(t.WorldVelXZ.x - selfFVel.x, 0f, t.WorldVelXZ.z - selfFVel.y);
                if (relVelXZ.magnitude > 1.8f && CheckVelChasmDanger(pPos, vBaseY, relVelXZ, lm, om, selfGid, selfFVel))
                {
                    dangerVel = relVelXZ;
                }
            }
            if (dangerVel.sqrMagnitude < 1e-4f) return false;

            Vector3 vDir = dangerVel.normalized;
            Vector3 revDir = new Vector3(-vDir.x, 0f, -vDir.z);
            float dangerSpd = dangerVel.magnitude;

            // Pure control-theory damping: in Unity CharacterController/Rigidbody ground movement, joystick input is a
            // velocity setpoint (~6 m/s within 2 frames). Slamming full -1.0 reverse thrust on a narrow 2m bridge or
            // staircase (chasm on both sides, e.g. s_wizard_school_3_4 / s_wizard_5_5) accelerates the chef straight to
            // -6 m/s toward the OPPOSITE chasm -> infinite +-6 m/s 0.48m limit-cycle ping-pong!
            // Instead:
            //   - Check if immediate chasm lies within 0.65m ahead (`immDanger`) or chef is dashing (`dangerSpd > 6.8`).
            //   - Check if `revDir` itself faces an opposite chasm within 1.25m (`revAlsoChasm`).
            //   - On normal ground without immediate edge danger (or when sandwiched between two chasms), output exact
            //     zero-velocity stop (or travelator-cancelling hover) so velocity decays cleanly to 0 in 1-2 frames!
            float wallFwd = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, vBaseY, pPos.z), vDir, 0.70f, vBaseY, om);
            bool immDanger = (0.65f <= wallFwd) && IsOpenChasmPointMoving(
                new Vector3(pPos.x + vDir.x * 0.65f, vBaseY, pPos.z + vDir.z * 0.65f), vBaseY, lm, om, selfGid, selfFVel, 0.16f);
            float wallRev = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, vBaseY, pPos.z), revDir, 1.30f, vBaseY, om);
            bool revNearChasm = (0.65f <= wallRev) && IsOpenChasmPointMoving(
                new Vector3(pPos.x + revDir.x * 0.65f, vBaseY, pPos.z + revDir.z * 0.65f), vBaseY, lm, om, selfGid, selfFVel, 0.16f);
            bool revFarChasm = revNearChasm || ((1.25f <= wallRev) && IsOpenChasmPointMoving(
                new Vector3(pPos.x + revDir.x * 1.25f, vBaseY, pPos.z + revDir.z * 1.25f), vBaseY, lm, om, selfGid, selfFVel, 0.22f));

            float fyB; Vector2 tvB;
            byte flB = StateExtractor.ProbeCellFast(pPos, vBaseY, lm, om, out fyB, out tvB);
            bool hasTravB = ((flB & 16) != 0 && tvB.sqrMagnitude > 0.25f);

            if ((immDanger || dangerSpd > 6.8f) && !revFarChasm)
            {
                // True emergency edge / post-dash brake with safe runoff behind us: moderate reverse thrust avoids overshoot.
                float brakeMag = (dangerSpd > 6.8f) ? 0.85f : 0.60f;
                InputInjector.ApplyWorldMove(idx, revDir.x * brakeMag, revDir.z * brakeMag, false, false, false);
            }
            else if (hasTravB)
            {
                // On a fast travelator, cancel belt velocity exactly to hover in place instead of drifting into the chasm.
                PlayerControls pcB = pgo.GetComponent<PlayerControls>();
                float runSpdB = (pcB != null && pcB.Movement != null) ? Mathf.Max(pcB.Movement.RunSpeed, 1f) : 5.0f;
                float tmag = tvB.magnitude;
                float scale = Mathf.Clamp01(tmag / runSpdB);
                InputInjector.ApplyWorldMove(idx, -(tvB.x / tmag) * scale, -(tvB.y / tmag) * scale, false, false, false);
            }
            else if (!immDanger || revFarChasm)
            {
                // Clean zero-velocity stop: arrests 6 m/s walking velocity in 1-2 frames with ZERO reverse-oscillation!
                InputInjector.ApplyWorldMove(idx, 0f, 0f, false, false, false);
            }
            else
            {
                Vector3 esc = Vector3.zero;
                for (int si = 0; si < _steerDegs.Length; si++)
                {
                    float rad = _steerDegs[si] * Mathf.Deg2Rad;
                    float cs = Mathf.Cos(rad), sn = Mathf.Sin(rad);
                    Vector3 cand = new Vector3(revDir.x * cs - revDir.z * sn, 0f, revDir.x * sn + revDir.z * cs);
                    if (IsSafeStepDirection(pPos, cand, false, pgo)) { esc = cand; break; }
                }
                InputInjector.ApplyWorldMove(idx, esc.x * 0.50f, esc.z * 0.50f, false, false, false);
            }
            if (t != null && dt > 0f) CheckStall(t, pPos, dt);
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

        private static bool IsOpenChasmPointMoving(Vector3 pt, float refY, int lm, int om, int selfGid, Vector2 selfFVel, float lookaheadSec)
        {
            return StateExtractor.IsPointOpenChasmMoving(pt, refY, lm, om, selfGid, selfFVel, lookaheadSec);
        }

        /// <summary>
        /// Multi-point zero-radius pure-geometry cliff guard with stepped stair/ramp height tracking
        /// and Galilean moving-floor lookahead (when animated GridManagers are in motion)!
        /// Checks centerline (0.35m, 0.50m, 0.85m, plus 1.25m & 1.50m for fast nav) + lateral shoulders (+-0.24m),
        /// advancing `curY` along continuous slopes/stairs while truncating each ray at solid barriers.
        /// </summary>
        internal static bool IsSafeStepDirection(Vector3 pPos, Vector3 dir, bool fastNav, GameObject pgo = null)
        {
            if (dir.x * dir.x + dir.z * dir.z < 1e-4f) return true;
            int lm, om;
            StateExtractor.GetPhysicsMasks(out lm, out om);
            int selfGid = 0;
            Vector2 selfFVel = Vector2.zero;
            if (pgo != null && StateExtractor.HasActiveMovingFloors())
                StateExtractor.GetChefFloorMotion(pgo, out selfGid, out selfFVel);

            float baseY = pPos.y;
            float floorHere;
            if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out floorHere))
                baseY = floorHere;
            else
                StateExtractor.TrySnapToFloor(pPos, lm, out baseY);

            Vector3 perp = new Vector3(-dir.z, 0f, dir.x);
            float maxC = fastNav ? 1.50f : 0.85f;
            float maxS = fastNav ? 0.95f : 0.60f;
            Vector3 wallNormalC;
            float wallC = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), dir, maxC, baseY, om, out wallNormalC);
            // Pure 2D wall-slide corner guard: if `dir` hits an oblique wall/counter within `maxC`, a round capsule
            // slides along the wall tangent `slide = dir - dot(dir, n)*n`. Verify the tangent slide trajectory
            // (truncated by any perpendicular wall blocking the slide) does NOT carry the chef past a cliff corner!
            if (wallC <= maxC && wallNormalC.sqrMagnitude > 0.25f)
            {
                float vn = dir.x * wallNormalC.x + dir.z * wallNormalC.z;
                if (vn < -0.15f)
                {
                    Vector3 slide = new Vector3(dir.x - vn * wallNormalC.x, 0f, dir.z - vn * wallNormalC.z);
                    float smag = slide.magnitude;
                    if (smag > 0.28f)
                    {
                        Vector3 sDir = slide / smag;
                        float maxSlide = fastNav ? 1.15f : 0.85f;
                        float slideWall = StateExtractor.DistanceToSolidBarrier(new Vector3(pPos.x, baseY, pPos.z), sDir, maxSlide, baseY, om);
                        if (0.50f <= slideWall && IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 0.50f, baseY, pPos.z + sDir.z * 0.50f), baseY, lm, om, selfGid, selfFVel, 0.16f))
                            return false;
                        if (0.85f <= slideWall && IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 0.85f, baseY, pPos.z + sDir.z * 0.85f), baseY, lm, om, selfGid, selfFVel, 0.20f))
                            return false;
                        if (fastNav && 1.15f <= slideWall && IsOpenChasmPointMoving(new Vector3(pPos.x + sDir.x * 1.15f, baseY, pPos.z + sDir.z * 1.15f), baseY, lm, om, selfGid, selfFVel, 0.22f))
                            return false;
                    }
                }
            }
            Vector3 pL = new Vector3(pPos.x + perp.x * 0.24f, baseY, pPos.z + perp.z * 0.24f);
            Vector3 pR = new Vector3(pPos.x - perp.x * 0.24f, baseY, pPos.z - perp.z * 0.24f);
            float wallL = StateExtractor.DistanceToSolidBarrier(pL, dir, maxS, baseY, om);
            float wallR = StateExtractor.DistanceToSolidBarrier(pR, dir, maxS, baseY, om);

            float curY = baseY;
            float stepFy;
            if (0.35f <= wallC)
            {
                Vector3 pt35 = new Vector3(pPos.x + dir.x * 0.35f, curY, pPos.z + dir.z * 0.35f);
                if (IsOpenChasmPointMoving(pt35, curY, lm, om, selfGid, selfFVel, 0.14f)) return false;
            }
            if (0.40f <= wallL && IsOpenChasmPointMoving(new Vector3(pL.x + dir.x * 0.40f, curY, pL.z + dir.z * 0.40f), curY, lm, om, selfGid, selfFVel, 0.14f))
                return false;
            if (0.40f <= wallR && IsOpenChasmPointMoving(new Vector3(pR.x + dir.x * 0.40f, curY, pR.z + dir.z * 0.40f), curY, lm, om, selfGid, selfFVel, 0.14f))
                return false;
            if (0.50f <= wallC)
            {
                Vector3 pt50 = new Vector3(pPos.x + dir.x * 0.50f, curY, pPos.z + dir.z * 0.50f);
                if (IsOpenChasmPointMoving(pt50, curY, lm, om, selfGid, selfFVel, 0.18f)) return false;
                if (StateExtractor.TryGetFloorY(pt50, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                    curY = stepFy;
            }
            if (0.60f <= wallL && IsOpenChasmPointMoving(new Vector3(pL.x + dir.x * 0.60f, curY, pL.z + dir.z * 0.60f), curY, lm, om, selfGid, selfFVel, 0.18f))
                return false;
            if (0.60f <= wallR && IsOpenChasmPointMoving(new Vector3(pR.x + dir.x * 0.60f, curY, pR.z + dir.z * 0.60f), curY, lm, om, selfGid, selfFVel, 0.18f))
                return false;
            if (0.85f <= wallC)
            {
                Vector3 pt85 = new Vector3(pPos.x + dir.x * 0.85f, curY, pPos.z + dir.z * 0.85f);
                if (IsOpenChasmPointMoving(pt85, curY, lm, om, selfGid, selfFVel, 0.22f)) return false;
                if (StateExtractor.TryGetFloorY(pt85, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                    curY = stepFy;
            }
            if (fastNav)
            {
                if (0.95f <= wallL && IsOpenChasmPointMoving(new Vector3(pL.x + dir.x * 0.95f, curY, pL.z + dir.z * 0.95f), curY, lm, om, selfGid, selfFVel, 0.22f))
                    return false;
                if (0.95f <= wallR && IsOpenChasmPointMoving(new Vector3(pR.x + dir.x * 0.95f, curY, pR.z + dir.z * 0.95f), curY, lm, om, selfGid, selfFVel, 0.22f))
                    return false;
                if (1.25f <= wallC)
                {
                    Vector3 pt125 = new Vector3(pPos.x + dir.x * 1.25f, curY, pPos.z + dir.z * 1.25f);
                    if (IsOpenChasmPointMoving(pt125, curY, lm, om, selfGid, selfFVel, 0.24f)) return false;
                    if (StateExtractor.TryGetFloorY(pt125, curY, lm, out stepFy) && Mathf.Abs(stepFy - curY) <= 0.80f)
                        curY = stepFy;
                }
                if (1.50f <= wallC)
                {
                    Vector3 pt150 = new Vector3(pPos.x + dir.x * 1.50f, curY, pPos.z + dir.z * 1.50f);
                    if (IsOpenChasmPointMoving(pt150, curY, lm, om, selfGid, selfFVel, 0.26f)) return false;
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
            float baseY = pPos.y;
            float f0;
            if (StateExtractor.TryGetFloorY(pPos, pPos.y, lm, out f0)) baseY = f0;
            Vector3 perp = new Vector3(-fwdDir.z, 0f, fwdDir.x);
            float prevY = baseY;
            for (int step = 1; step <= 12; step++)
            {
                float d = step * 0.55f; // 0.55m .. 6.60m
                Vector3 pt = new Vector3(pPos.x + fwdDir.x * d, baseY, pPos.z + fwdDir.z * d);
                if (IsOpenChasmPoint(pt, baseY, lm, om)) return false;
                if (step <= 6)
                {
                    float fy; Vector2 tv;
                    byte fl = StateExtractor.ProbeCellFast(pt, prevY, lm, om, out fy, out tv);
                    if ((fl & 1) == 0) return false;
                    // Pure-geometry slope guard: never dash up/down steep staircases or ramps
                    // (dashing a staircase crest launches the chef airborne -> false falling / overshoot).
                    if (Mathf.Abs(fy - prevY) > 0.22f || Mathf.Abs(fy - baseY) > 0.35f) return false;
                    prevY = fy;
                }
                if (IsOpenChasmPoint(new Vector3(pt.x + perp.x * 0.65f, baseY, pt.z + perp.z * 0.65f), baseY, lm, om)) return false;
                if (IsOpenChasmPoint(new Vector3(pt.x - perp.x * 0.65f, baseY, pt.z - perp.z * 0.65f), baseY, lm, om)) return false;
                if ((step & 1) == 0)
                {
                    if (IsOpenChasmPoint(new Vector3(pt.x + perp.x * 1.10f, baseY, pt.z + perp.z * 1.10f), baseY, lm, om)) return false;
                    if (IsOpenChasmPoint(new Vector3(pt.x - perp.x * 1.10f, baseY, pt.z - perp.z * 1.10f), baseY, lm, om)) return false;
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
            out Vector3 outDir, out float outScale, GameObject pgo = null)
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
                if (!verifySafe || IsSafeEffectiveMove(pPos, compDir, tv, runSpd, compScale, true, pgo))
                {
                    outDir = compDir;
                    outScale = compScale;
                }
            }
            else if (!verifySafe || IsSafeEffectiveMove(pPos, Vector3.zero, tv, runSpd, 0f, true, pgo))
            {
                outScale = 0f;
            }
        }

        private static bool IsSafeEffectiveMove(Vector3 pPos, Vector3 cmdDir, Vector2 tv, float runSpd, float cmdScale, bool fastNav, GameObject pgo = null)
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
                    if (!IsSafeStepDirection(pPos, resDir, fastNav || rm > 2.5f, pgo)) return false;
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
            return IsSafeStepDirection(pPos, cmdDir, fastNav, pgo);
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
