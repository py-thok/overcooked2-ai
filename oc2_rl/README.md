# `oc2_rl` — Generalized Overcooked! 2 Multi-Agent RL Architecture (v2)

Complete clean-slate rewrite built on 《Hands-on Modern RL》 principles:

## Key Architectural Upgrades
1. **Lockstep Real-Game Bridge (`mod/OC2StateBridge` v2 + `oc2_rl/bridge/`)**
   - `STEP_SYNC <dt>` advances exact game-time then freezes at `Time.timeScale = 0` (`0.000s` sustained pause drift), eliminating cross-instance starvation and async Markov violations.
   - `HEADLESS 1` disables rendering for fast local multi-instance Sim-to-Real fine-tuning.
   - Zero hardcoded coordinates/recipes: `STATIONS` + `LEVELINFO` export crates' exact `PickupItemSpawner` prefabs, `OrderDefinitionNode` recipe trees, physics parameters, and `Travelator` velocities.
   - Faithful mechanics (`CONFIG janitor=0`, `CONFIG clean_interact=1`, zero preloading scaffolds, strict `terminated` vs `truncated`).

2. **Source-Calibrated ECS Digital Twin (`oc2_rl/sim/ecs_env.py` + `procgen.py`)**
   - Calibrated directly against decompiled `Assembly-CSharp` (`ClientPlayerControlsImpl_Default`, `ServerCookingHandler`, `ServerWorkableItem`, `ServerOrderControllerBase`, `ServerKitchenFlowControllerBase`, `Travelator`).
   - Exact wall collision (`0.0023m` error vs live game), exact tip boundaries & 4x combo multiplier, dirty-plate washing loop, cross-counter throws, and optional Domain Randomization.
   - `procgen.py` generates infinite guaranteed-solvable random kitchen sizes, layouts, and multi-step recipes.

3. **Layout- & Recipe-Agnostic Policy (`oc2_rl/models/hybrid_transformer.py`)**
   - **Zero `nn.Dropout`** (`ratio == 1.000000` verified in `train()` mode).
   - **9×9 Local Ego-Centric ResNet** (size-invariant) + **3-Layer Relational Entity Transformer** (relative coords, exact BFS walking distances, generic processing attributes, dynamic supply-chain & order-matching relations) + **GRU** + **Dynamic Pointer Network** with strict **Action Masking**.
   - **Independent CTDE Centralized Critic Transformer** + **PopArt** value normalization.

4. **Industrial CTDE MAPPO + Safe Sim-to-Real (`oc2_rl/algo/mappo.py`, `train.py`, `finetune_real.py`)**
   - Aligned Minimalist Reward: exact real game score delta + bounded Markov PBRS (`Dense2Sparse` annealed to `0.0`), verified exploit-free by `pytest`.
   - BC/DAgger warmstart from `GenericScriptedExpert` -> Critic Warmup -> ValueClip + Schulman KL early stopping + KL-to-Ref anchor.
   - Real-game fine-tuning gated by mandatory Zero-Shot Clean Eval, Critic Warmup, KL-to-Sim anchor, and automatic circuit-breaker rollback.

## Common Commands
```powershell
# Run full Gate 3 verification tests
python -m pytest oc2_rl/tests -v

# Run real-game vs FastSim parity gate (requires Overcooked2 running on port 8765)
python -u oc2_rl/eval/parity_check.py --real

# Monitor Coder A100 training & pull best_eval.pt checkpoints
python -u oc2_rl/tools/monitor_a100.py --pull

# Zero-shot Clean Eval on live Overcooked! 2
python -u oc2_rl/finetune_real.py --ckpt checkpoints/a100/<run>_best_eval.pt --eval-only --eval-episodes 5

# Safe Sim-to-Real fine-tuning on live Overcooked! 2 (with Critic Warmup + KL-to-Sim + Rollback)
python -u oc2_rl/finetune_real.py --ckpt checkpoints/a100/<run>_best_eval.pt --headless
```
