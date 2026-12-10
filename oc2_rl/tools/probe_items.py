"""Quick diagnostic probe to inspect live real-game item JSON (chopped names, plates, pots)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from oc2_rl.bridge.real_env import OC2RealEnv
from oc2_rl.skills.scripted_expert import GenericScriptedExpert


def main():
    env = OC2RealEnv("data/levels/s_sushi_1_4", port=8765, dt=0.2, timescale=4.0)
    st = env.reset()
    exp = GenericScriptedExpert(env.level, allow_dash=True)
    for t in range(300):
        acts = exp.act(st)
        st, term, trunc, info = env.step_raw(acts)
        if t in (80, 140, 200, 260, 299) or info["score_delta"] != 0:
            raw = env.client.get_state(fresh=True)
            sc = raw["round"]["score"]
            ords = [(o["recipe"], round(o["remaining"], 1)) for o in raw["orders"]]
            print(f"=== t={t} score={sc} orders={ords} ===")
            for p in raw["players"]:
                print(f"  P{p['i']} grid={p['grid']} held={p['held']}")
            for it in raw["items"]:
                if it["kind"] in ("carryable", "plate", "utensil") and (
                    it.get("contents") or it.get("work_progress") is not None or it["kind"] == "carryable"
                ):
                    print(
                        f"  IT id={it['id']} name={it['name']!r} kind={it['kind']} "
                        f"grid={it['grid']} held={it['is_held']} wp={it.get('work_progress')} "
                        f"ws={it.get('work_stages')} cnt={it.get('contents')}"
                    )
            for ck in raw["cookers"]:
                if ck.get("contents"):
                    print(
                        f"  CK grid={ck['grid']} prog={ck['progress']:.2f}/{ck['cook_time']} "
                        f"cooked={ck['is_cooked']} burn={ck['is_burning']} cnt={ck['contents']}"
                    )
    env.close()


if __name__ == "__main__":
    main()
