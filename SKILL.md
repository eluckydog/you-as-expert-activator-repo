---
name: you-as-expert-activator
description: |
  专家角色激活实验框架。基于 Karpathy "LLM as Simulator" 理论的实证检验。
  核心能力：5维度测量(词汇密度/推理深度/语义偏离/一致性/角色区分度) × 
  6种 Prompt 条件(A-F) × 8个角色 × 10个问题的对照实验管线。
  触发词：「专家激活实验」「prompt engineering benchmark」「角色扮演质量测量」
  「you vs expert comparison」「run phase 1-5」「analyze activation scores」
  使用场景：Prompt 工程研究、角色扮演质量量化、LLM 行为实验、Karpathy 理论验证。
  注意：本 Skill 是研究工具的打包，不直接执行实验。安装后通过 src/experimenter.py 驱动。
---

# You as Expert Activator

## Overview

An empirical framework for testing prompt engineering hypotheses about LLM expert role activation.
**Central question:** What prompt strategy best activates domain-expert role-playing in LLMs?

This skill packages the experiment framework from the paper: *"You as Expert Activator — An Empirical Critique of Karpathy's 'Don't Ask You' Advice."*

## Theory

Karpathy argues: LLMs are simulators, not entities. "You" doesn't exist. Don't ask "What do you think?" — ask "What would a panel of experts say?"

This framework tests that claim empirically. Six prompt conditions (A-F), five measurement dimensions, controlled role-question matrix.

## Conditions (A-F)

| ID | Name | Pattern |
|----|------|---------|
| A | Bare Question | *"[question]"* — no persona |
| B | Topic Prompt | *"Discuss [question] from the perspective of [role]."* |
| C | Bare You (Baseline) | *"What do you think about [question]?"* |
| D | Pro Level | *"You are a [level] expert in [role]. What is your analysis?"* |
| E | 1st Person Sim | *"I am [role]. What would I say about [question]?"* |
| F | You+Engine | *"You have access to a reasoning engine. Think about [question] as [role]."* |

## Five Measurement Dimensions

1. **Expert Vocabulary Density** — domain-term frequency (from `roles.json`)
2. **Reasoning Depth** — reasoning markers, chain length, hedge detection
3. **Semantic Distance from Baseline** — embedding cosine distance from Condition C
4. **Response Consistency** — pairwise similarity across samples
5. **Role Discrimination** — Fisher ratio of inter/intra-role distances

Composite score: `activation_score = 0.25 × (vocab + reasoning + semdist + consistency)`

## Key Findings

From the 48-call experiment (8 roles × 3 conditions × 2 questions):

- **F (You+Engine) wins 7/8 roles** — "You + cognitive scaffold" beats both bare "you" and 1st-person simulation
- **E (1st Person) wins for poet** — creative roles prefer identity-first, not tool-augmented
- **Hedge markers drop 50%** under E and F (0.8 → 0.4)
- **Reasoning density +80%** under F vs baseline
- **Child role gains most** (+41% activation under F) — the engine acts as a persona scaffold

## Quick Start

```python
# Run full Phase 1: 8 roles × 3 conditions × 2 questions
from src.experimenter import Experimenter
from src.prompts import Conditions

exp = Experimenter(config_path="config.yaml")
results = exp.run_phase_1(
    roles=["physicist", "poet", "child", "salesperson", "engineer", "historian", "philosopher", "economist"],
    conditions=[Conditions.C, Conditions.E, Conditions.F],
    questions=["q_factual_1", "q_value_1"]
)
exp.save_results(results, "phase1_results.json")
exp.print_summary(results)
```

## Files

| File | Purpose |
|------|---------|
| `src/prompts.py` | Builds prompt strings for conditions A-F |
| `src/measures.py` | 5-dimension measurement functions + embedding |
| `src/experimenter.py` | Orchestrates Phases 1-5 |
| `src/analyzer.py` | Statistical analysis + visualization |
| `src/api_client.py` | OpenAI-compatible API wrapper |
| `src/data/roles.json` | 8 role definitions + expert_terms lists |
| `src/data/questions.json` | 10 questions across factual/value/open categories |
| `tests/` | Ready-to-run test scripts |

## Dependencies

```
openai>=1.0
sentence-transformers>=2.2
numpy>=1.24
pyyaml>=6.0
```

Install: `pip install -r requirements.txt`

## Configuration

```yaml
# config.yaml
api:
  provider: openai
  model: your-model-name
  openai_api_key: ${OPENAI_API_KEY}
  openai_base_url: https://api.openai.com/v1
```

Supports any OpenAI-compatible endpoint (OpenAI, QClaw proxy, Ollama, vLLM, etc.)

## Citation

If you use this framework, cite:
```
@misc{you-as-expert-activator,
  title = {You as Expert Activator: An Empirical Critique of Karpathy's Simulator Advice},
  author = {eluckydog},
  year = {2026},
  url = {https://github.com/eluckydog/you-as-expert-activator}
}
```

---

*Part of the one-person-lab research ecosystem.*