"""Summarize phase1_8roles_CEF.json results."""
import json
from collections import defaultdict

with open(r'C:\Users\13918\.qclaw\workspace-mirror-vibe\you-as-expert-activator\results\phase1_8roles_CEF.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f'Total entries: {len(data)}\n')

by_cond = defaultdict(lambda: defaultdict(list))
for r in data:
    cond = r['condition']
    role = r['role_id']
    by_cond[role][cond].append(r)

roles = ['physicist','poet','child','salesperson','engineer','historian','philosopher','economist']
conditions = ['C','E','F']
cond_labels = {'C':'Bare You','E':'1st Person','F':'You+Engine'}

# === Activation Score Table ===
print("=" * 80)
print("  ACTIVATION SCORE (8 roles x 3 conditions x 2 questions)")
print("=" * 80)
header = f"{'Role':<14} {'Q':>5}  " + "  ".join(f"{cond_labels[c]:>10}" for c in conditions)
print(header)
print("-" * 80)

for role in roles:
    entries = by_cond[role]
    for qi, (q_key, q_label) in enumerate([('factual','FACT'), ('value','VALU')]):
        scores = []
        for c in conditions:
            matched = [e for e in entries[c] if q_key in e['question_id']]
            scores.append(matched[0]['activation_score'] if matched else None)
        row = f"{role if qi == 0 else '':>14} {q_label:>5}  " + "  ".join(f"{s:10.3f}" if s is not None else f"{'N/A':>10}" for s in scores)
        print(row)
    # Average across questions for this role
    avg_scores = []
    for c in conditions:
        es = entries[c]
        avg = sum(e['activation_score'] for e in es) / len(es) if es else None
        avg_scores.append(avg)
    print(f"{'':>14} {'AVG':>5}  " + "  ".join(f"{s:10.3f}" if s is not None else f"{'N/A':>10}" for s in avg_scores))
    print()

# === Summary: Average per condition across all roles ===
print("=" * 80)
print("  AVERAGE PER CONDITION (across all 8 roles)")
print("=" * 80)
print(f"{'Condition':<14} {'Activation':>10}  {'VocabDen':>10}  {'ReasonDen':>10}  {'SemDist':>10}  {'Hedge':>6}")
print("-" * 65)
for c in conditions:
    entries = [e for role in roles for e in by_cond[role][c]]
    n = len(entries)
    avg_act = sum(e['activation_score'] for e in entries) / n
    avg_voc = sum(e['vocab_density'] for e in entries) / n
    avg_reason = sum(e['reasoning_density'] for e in entries) / n
    avg_sem = sum(e['semantic_distance'] for e in entries) / n
    avg_hedge = sum(e['hedge_count'] for e in entries) / n
    print(f"{cond_labels[c]:<14} {avg_act:10.3f}  {avg_voc:10.3f}  {avg_reason:10.3f}  {avg_sem:10.3f}  {avg_hedge:6.1f}")

# === C->E and C->F improvement per role ===
print("\n" + "=" * 80)
print("  DELTA: E vs C  and  F vs C  (activation_score change)")
print("=" * 80)
print(f"{'Role':<14} {'C':>10}  {'E':>10}  {'F':>10}  {'E-C':>8}  {'F-C':>8}  {'Winner':>10}")
print("-" * 80)
for role in roles:
    entries = by_cond[role]
    if not entries['C'] or not entries['E'] or not entries['F']:
        print(f"{role:<14} {'(missing data)':>10}")
        continue
    avg_c = sum(e['activation_score'] for e in entries['C']) / len(entries['C'])
    avg_e = sum(e['activation_score'] for e in entries['E']) / len(entries['E'])
    avg_f = sum(e['activation_score'] for e in entries['F']) / len(entries['F'])
    delta_e = avg_e - avg_c
    delta_f = avg_f - avg_c
    winner = 'E' if avg_e >= avg_f else 'F'
    print(f"{role:<14} {avg_c:10.3f}  {avg_e:10.3f}  {avg_f:10.3f}  {delta_e:+8.3f}  {delta_f:+8.3f}  {winner:>10}")
