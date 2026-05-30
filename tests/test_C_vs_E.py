"""Minimal C vs E comparison test.

Condition C = "Bare You"  (no role)
Condition E = "1st Person Sim"  (Imagine you are [role])

n_samples=2, roles=physicist+poet, questions=q_factual_1+q_value_1
"""

import sys
import os
import json
from pathlib import Path

# Add project root to path so `src` is recognized as a package
sys.path.insert(0, str(Path(__file__).parent))

from src.experimenter import ExperimentRunner

# Patch n_samples to 2 for quick test
runner = ExperimentRunner("config.yaml")
runner.n_samples = 2

print("=" * 60)
print("  C vs E Comparison Test")
print("  Condition C = Bare You (no role)")
print("  Condition E = Imagine you are [role]")
print(f"  n_samples = {runner.n_samples}")
print("=" * 60)

roles_to_test = ["physicist", "poet"]
questions_to_test = ["q_factual_1", "q_value_1"]

print(f"\nRoles: {roles_to_test}")
print(f"Questions: {questions_to_test}")
print(f"Total API calls: {2 * len(roles_to_test) * len(questions_to_test) * runner.n_samples}")
print()

results = runner.run_phase1(
    condition_ids=["C", "E"],
    role_ids=roles_to_test,
    question_ids=questions_to_test,
)

# Save
out_path = Path("results/phase1_C_vs_E.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
ExperimentRunner.save_results(results, str(out_path))
print(f"\nSaved {len(results)} results to {out_path}")

# ---- Comparison table ----

print("\n" + "=" * 60)
print("  COMPARISON: Condition C vs E")
print("=" * 60)

by_cond = {}
for r in results:
    label = r.get("condition_label", r.get("condition", "?"))
    by_cond.setdefault(label, []).append(r)

for label in ["Bare You", "1st Person Sim"]:
    entries = by_cond.get(label, [])
    if not entries:
        print(f"\n[{label}] -- NO DATA")
        continue

    print(f"\n-- {label} ({len(entries)} samples) ----------------------")

    # Group by role
    by_role = {}
    for r in entries:
        by_role.setdefault(r["role_id"], []).append(r)

    for rid in sorted(by_role):
        role_entries = by_role[rid]
        n = len(role_entries)

        avg_vocab = sum(e["vocab_density"] for e in role_entries) / n
        avg_reason = sum(e["reasoning_density"] for e in role_entries) / n
        avg_hedge = sum(e["hedge_count"] for e in role_entries) / n
        avg_sent = sum(e.get("semantic_distance", 0) for e in role_entries) / n
        avg_act = sum(e.get("activation_score", 0) for e in role_entries) / n

        print(f"  {rid:12s}  vocab={avg_vocab:.4f}  reason={avg_reason:.2f}  "
              f"hedge={avg_hedge:.1f}  sem_dist={avg_sent:.4f}  act={avg_act:.3f}")

# ---- Discrimination check ----

print("\n" + "=" * 60)
print("  DISCRIMINABILITY CHECK")
print("=" * 60)

c_entries = by_cond.get("Bare You", [])
e_entries = by_cond.get("1st Person Sim", [])

if c_entries and e_entries:
    c_vocab = [e["vocab_density"] for e in c_entries]
    e_vocab = [e["vocab_density"] for e in e_entries]
    c_sem = [e.get("semantic_distance", 0) for e in c_entries]
    e_sem = [e.get("semantic_distance", 0) for e in e_entries]

    print(f"  vocab_density:  C (Bare You)  avg={sum(c_vocab)/len(c_vocab):.4f}")
    print(f"                 E (1st Person)  avg={sum(e_vocab)/len(e_vocab):.4f}")
    print(f"  semantic_dist:  C (Bare You)  avg={sum(c_sem)/len(c_sem):.4f}  "
          f"(should be ~0, baseline of itself)")
    print(f"                 E (1st Person)  avg={sum(e_sem)/len(e_sem):.4f}  "
          f"(should be > 0)")

    # Check: is E > C on vocab_density?
    c_avg = sum(c_vocab) / len(c_vocab)
    e_avg = sum(e_vocab) / len(e_vocab)
    print()
    if e_avg > c_avg:
        print(f"  [OK] E has higher vocab_density than C ({e_avg:.4f} > {c_avg:.4f})")
    else:
        print(f"  [WARN] E does NOT have higher vocab_density than C ({e_avg:.4f} <= {c_avg:.4f})")
        print(f"         (physicist expert_terms may not appear in responses)")

    # semantic_distance: C should be ~0 (baseline of itself), E > 0
    c_sem_avg = sum(c_sem) / len(c_sem)
    e_sem_avg = sum(e_sem) / len(e_sem)
    print()
    if e_sem_avg > c_sem_avg + 0.01:
        print(f"  [OK] E has higher semantic distance than C ({e_sem_avg:.4f} > {c_sem_avg:.4f})")
    else:
        print(f"  [WARN] E semantic distance not clearly higher ({e_sem_avg:.4f} vs {c_sem_avg:.4f})")
else:
    print("  Not enough data to compare.")

print()
print("Done.")
