"""8-role C/E/F full experiment — validate strategy matrix.

8 roles × 3 conditions × 2 questions × n=1 = 48 API calls
"""

import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.experimenter import ExperimentRunner

runner = ExperimentRunner("config.yaml")
runner.n_samples = 1

ALL_ROLES = ["physicist", "poet", "child", "salesperson",
             "philosopher", "economist", "historian", "engineer"]
ALL_CONDS = ["C", "E", "F"]
QUESTIONS = ["q_factual_1", "q_value_1"]
COND_LABELS = {"C": "Bare You", "E": "1st Person", "F": "You+Engine"}

print("=" * 70)
print(f"  8-ROLE C vs E vs F  ({len(ALL_ROLES)*len(ALL_CONDS)*len(QUESTIONS)} API calls)")
print("=" * 70)

results = runner.run_phase1(
    condition_ids=ALL_CONDS,
    role_ids=ALL_ROLES,
    question_ids=QUESTIONS,
)

# Save
out_path = Path("results/phase1_8roles_CEF.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
ExperimentRunner.save_results(results, str(out_path))

# ── Per-role matrix ───────────────────────────────────────────────────────────
by_key = defaultdict(list)
for r in results:
    by_key[(r["condition"], r["role_id"])].append(r)

print("\n" + "=" * 70)
print("  PER-ROLE: C / E / F")
print("=" * 70)

for role in ALL_ROLES:
    print(f"\n── {role} ──")
    for cond in ALL_CONDS:
        entries = by_key.get((cond, role), [])
        if not entries:
            continue
        vd = np.mean([float(e["vocab_density"]) for e in entries])
        rd = np.mean([float(e["reasoning_density"]) for e in entries])
        hc = np.mean([float(e["hedge_count"]) for e in entries])
        sd = np.mean([float(e["semantic_distance"]) for e in entries])
        act = np.mean([float(e["activation_score"]) for e in entries])
        print(f"  {COND_LABELS[cond]:<14} vocab={vd:.4f}  reason={rd:.2f}  "
              f"hedge={hc:.1f}  sem={sd:.4f}  act={act:.3f}")

# ── Strategy matrix ───────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  STRATEGY MATRIX (activation_score best → strategy)")
print("=" * 70)

STRATEGY = {"E": "S4 Immersion", "F": "S3 Engine", "C": "S1 Default"}
HYBRID_THRESHOLD = 0.01  # if E and F within this, recommend S2 Hybrid

for role in ALL_ROLES:
    acts = {}
    sems = {}
    for cond in ALL_CONDS:
        entries = by_key.get((cond, role), [])
        if entries:
            acts[cond] = np.mean([float(e["activation_score"]) for e in entries])
            sems[cond] = np.mean([float(e["semantic_distance"]) for e in entries])

    c_act = acts.get("C", 0)
    e_act = acts.get("E", 0)
    f_act = acts.get("F", 0)

    # Determine strategy
    best = max(acts, key=acts.get)
    if best == "E":
        # Check if F is close (hybrid)
        if f_act > e_act - HYBRID_THRESHOLD:
            strat = "S2 Hybrid"
            why = f"E={e_act:.3f} ≈ F={f_act:.3f} → 混合"
        else:
            strat = "S4 Immersion"
            why = f"E={e_act:.3f} >> F={f_act:.3f}"
    elif best == "F":
        if e_act > f_act - HYBRID_THRESHOLD:
            strat = "S2 Hybrid"
            why = f"F={f_act:.3f} ≈ E={e_act:.3f} → 混合"
        else:
            strat = "S3 Engine"
            why = f"F={f_act:.3f} >> E={e_act:.3f}"
    else:
        strat = "S1 Default"
        why = "C 最优"

    e_gain = (e_act - c_act) / max(c_act, 0.001) * 100
    f_gain = (f_act - c_act) / max(c_act, 0.001) * 100

    print(f"  {role:<14} {strat:<14} | E:{e_act:.3f}(+{e_gain:+3.0f}%)  "
          f"F:{f_act:.3f}(+{f_gain:+3.0f}%)  C:{c_act:.3f}  | {why}")

# ── Hedge comparison ──────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  HEDGE COUNT (lower=better, zero=perfect immersion)")
print("=" * 70)
for role in ALL_ROLES:
    row = f"  {role:<14}"
    for cond in ALL_CONDS:
        entries = by_key.get((cond, role), [])
        if entries:
            hc = np.mean([float(e["hedge_count"]) for e in entries])
            row += f"  {COND_LABELS[cond]}={hc:.1f}"
    print(row)

print("\nDone. Saved to results/phase1_8roles_CEF.json")
