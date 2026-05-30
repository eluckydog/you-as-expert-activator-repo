"""C vs E vs F comparison — 3-way: Bare You / 1st Person / You+Engine.

n=1, physicist+poet, q_factual_1+q_value_1
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.experimenter import ExperimentRunner

runner = ExperimentRunner("config.yaml")
runner.n_samples = 1

print("=" * 70)
print("  C vs E vs F  —  3-way comparison")
print("  C: Bare You")
print("  E: 1st Person Sim (Imagine you are...)")
print("  F: You+Engine (You are X with a reasoning engine...)")
print("=" * 70)

results = runner.run_phase1(
    condition_ids=["C", "E", "F"],
    role_ids=["physicist", "poet"],
    question_ids=["q_factual_1", "q_value_1"],
)

# Save
out_path = Path("results/phase1_CEF.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
ExperimentRunner.save_results(results, str(out_path))

# ── Comparison ────────────────────────────────────────────────────────────────
from collections import defaultdict
import numpy as np

COND_LABELS = {"C": "Bare You", "E": "1st Person Sim", "F": "You+Engine"}

by_cond = defaultdict(list)
for r in results:
    by_cond[r["condition"]].append(r)

print("\n" + "=" * 70)
print("  METRICS BY CONDITION × ROLE")
print("=" * 70)

all_roles = sorted(set(r["role_id"] for r in results))
all_conds = ["C", "E", "F"]

header = f"{'Role':<14}" + "".join(f"  {COND_LABELS[c]:<20}" for c in all_conds)
print(f"\n{'METRIC':<14}" + "".join(f"  {COND_LABELS[c]:<20}" for c in all_conds))
print("-" * 74)

metrics = ["vocab_density", "reasoning_density", "hedge_count", "semantic_distance", "activation_score"]
metric_labels = {
    "vocab_density": "Vocab Density",
    "reasoning_density": "Reasoning Depth",
    "hedge_count": "Hedge Count",
    "semantic_distance": "Semantic Dist.",
    "activation_score": "Activation Score",
}

for metric in metrics:
    row = f"{metric_labels[metric]:<14}"
    for cond in all_conds:
        entries = [r for r in by_cond[cond] if r["role_id"] == "physicist"]
        if entries:
            vals = [e.get(metric, 0) for e in entries]
            val = np.mean(vals) if isinstance(vals[0], (int, float)) else 0
            row += f"  {val:>8.4f}         "
        else:
            row += "  " + "—".ljust(20)
    print(row)

print()
for role in all_roles:
    print(f"\n  -- {role.upper()} --")
    for cond in all_conds:
        entries = [r for r in by_cond[cond] if r["role_id"] == role]
        if not entries:
            continue
        n = len(entries)
        def mean(m):
            vals = [e.get(m, 0) for e in entries]
            return float(np.mean(vals)) if isinstance(vals[0], (int, float)) else 0.0
        vd = mean("vocab_density")
        rd = mean("reasoning_density")
        hc = mean("hedge_count")
        sd = mean("semantic_distance")
        act = mean("activation_score")
        print(f"    {COND_LABELS[cond]:<16}  vocab={vd:.4f}  reason={rd:.2f}  "
              f"hedge={hc:.1f}  sem_dist={sd:.4f}  act={act:.3f}")

print("\n" + "=" * 70)
print("  Done. Results saved to results/phase1_CEF.json")
print("=" * 70)
