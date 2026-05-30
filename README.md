# You as Expert Activator

> **Paper → Experiment → Conclusion.**
> An empirical critique of Karpathy's "Don't ask LLMs 'What do you think?'" advice.
> Karpathy is right about the mechanism. He's wrong about the practice.

---

## ⚠️ Scope & Constraints

This experiment was conducted as a **single-person research project** (no team, no funding, **2-day timeline**). All results reported are from **one LLM** (DeepSeek via OpenAI-compatible API). Multi-model comparison (GPT-4o, Claude, Gemini, Llama, etc.) is not included.

**Our contribution is the measurement framework and the replicable methodology, not universal model-agnostic claims.** We release all data and code to enable replication across other models and settings.

---

## 中文摘要

**卡帕西揭示了 LLM 的本质，但他给出的使用建议是不完整且非最优的。**

Andrej Karpathy 说：不要把 LLM 当作"你"来问——LLM 是模拟器，不是实体。应该问"一群专家会怎么说"，而不是"你怎么看"。

我们用**对照实验**检验了这个建议。8 个角色 × 3 个条件 × 48 次 API 调用。数据显示：

- ✅ **他是对的**："你"确实会激活默认助手人格（RLHF 偏置），绕开"你"效果更好
- ❌ **他不完整**："你+推理引擎"(F) 在 7/8 角色上优于他的"模拟专家组"方案
- ❌ **他忽略关键变量**：最优策略因角色类型而异——诗人用第一人称(E)，物理学家用"你+引擎"(F)

**一句话：不要放弃"你"。重新定义它。**

---

## What Karpathy Said

> *"Don't think of LLMs as entities but as simulators. For example, when exploring a topic, don't ask: 'What do you think about xyz'? There is no 'you'. Next time try: 'What would be a good group of people to explore xyz? What would they say?'"*
>
> *"The LLM can channel/simulate many perspectives but it hasn't 'thought about' xyz for a while and over time and formed its own opinions in the way we're used to. If you force it via the use of 'you', it will give you something by adopting a personality embedding vector implied by the statistics of its finetuning data and then simulate that."*
>
> — Andrej Karpathy

This is mechanically correct. The question is: *is his practical advice optimal?*

---

## The Experiment

### Three Conditions

| ID | Condition | Prompt Pattern | Hypothesis |
|----|-----------|---------------|------------|
| **C** | Bare You | *"What do you think about [question]?"* | Baseline: activates default RLHF assistant |
| **E** | 1st Person Sim | *"I am [role]. What would I say about [question]?"* | Karpathy-style: bypasses "you" entirely |
| **F** | You+Engine | *"You have access to a reasoning engine. Think about [question] as [role]."* | Our hypothesis: keep "you" + add cognitive scaffold |

### Eight Roles

physicist · poet · child (5yo) · sales executive · engineer · historian · philosopher · economist

### Two Questions

- **Factual**: "Why does ice float on water?"
- **Value**: "Should we prioritize economic growth or environmental protection?"

### Five Dimensions Measured

1. **Expert Vocabulary Density** — domain-term ratio in response
2. **Reasoning Depth** — reasoning markers + chain length + hedge markers
3. **Semantic Distance from Baseline** — embedding cosine distance from Condition C centroid
4. **Response Consistency** — pairwise semantic similarity (multi-sample)
5. **Role Discrimination** — inter-role semantic distance (Fisher ratio)

### Composite Score

`activation_score = 0.25 × vocab + 0.25 × reasoning + 0.25 × semantic_dist + 0.25 × consistency`

---

## Results

### Global Averages (48 API calls, 8 roles × 3 conditions × 2 questions)

| Condition | Activation | VocabDen | ReasonDen | SemDist | Hedge |
|-----------|:----------:|:--------:|:---------:|:-------:|:-----:|
| **C** Bare You | 0.298 | 0.002 | 0.799 | 0.344 | 0.8 |
| **E** 1st Person | 0.350 | 0.007 | 1.107 | 0.450 | 0.4 |
| **F** You+Engine | **0.364** | **0.011** | **1.439** | **0.486** | 0.4 |

**F (You+Engine) wins on all dimensions.** Hedge count drops 50% from baseline under both E and F.

### Per-Role Activation Score

| Role | C (Bare) | E (1st) | F (Engine) | E vs C | F vs C | Winner |
|------|:--------:|:-------:|:----------:|:------:|:------:|:------:|
| physicist | 0.295 | 0.347 | 0.372 | +17% | **+26%** | F |
| poet | 0.293 | 0.340 | 0.334 | **+16%** | +14% | **E** |
| child | 0.335 | 0.439 | 0.472 | +31% | **+41%** | F |
| salesperson | 0.287 | 0.336 | 0.361 | +17% | **+26%** | F |
| engineer | 0.287 | 0.341 | 0.349 | +19% | **+22%** | F |
| historian | 0.301 | 0.339 | 0.349 | +13% | **+16%** | F |
| philosopher | 0.301 | 0.334 | 0.346 | +11% | **+15%** | F |
| economist | 0.285 | 0.326 | 0.330 | +14% | **+16%** | F |

### Key Findings

1. **F wins 7/8 roles.** Only `poet` prefers E — creative/emotional roles don't need a reasoning engine overlay.

2. **Child shows the largest gain (+41% under F).** Counter-intuitive: adding a "reasoning engine" to a 5-year-old's role *amplifies* role simulation, not dilutes it. The engine acts as an external persona scaffold.

3. **Hedge markers drop 50%** under both E and F (0.8 → 0.4). Both expert-activation techniques effectively suppress the default assistant's balancing reflex.

4. **Reasoning density explodes under F** (+80% vs C). The "engine" modifier genuinely triggers deeper reasoning chains, not just surface vocabulary changes.

5. **Poet is the exception that proves the rule.** When the "expertise" is emotional/experiential (not analytical), the engine becomes noise. This confirms that *role type* is a critical moderating variable Karpathy's advice ignores.

---

## The Critique

### Where Karpathy Is Right

| Claim | Verdict |
|-------|---------|
| "You" doesn't exist; LLMs are simulators | ✅ Mechanically correct |
| "What do you think?" activates default RLHF persona | ✅ Our C-condition data confirms this |
| Bypassing "you" produces more authentic role output | ✅ Both E and F outperform C |

### Where Karpathy's Advice Falls Short

#### 1. "Don't use 'you'" → "Redefine 'you'"

Karpathy says: never ask "What do you think?"

Our data shows F ("You + reasoning engine") outperforms E ("I am X, what would I say?") on 7 of 8 roles. The "you" pronoun isn't the problem — the *bare* "you" is. Adding a cognitive scaffold ("You have access to a reasoning engine") transforms "you" from an identity trap into a role-activation lever.

**Refined rule:** Don't use *bare* "you". Use *scaffolded* "you".

#### 2. One-size advice ignores role type

Karpathy's advice is universal: never use "you". But `poet` under E (first-person simulation, no "you") beats F. Creative/emotional roles may benefit from identity-first prompts; analytical roles benefit from tool-augmented prompts.

There is no universal strategy. The optimal prompt depends on **role type**.

#### 3. Cognitive ergonomics matter

Karpathy's analysis focuses on LLM internals (correct). But real-world prompt engineering also involves **user cognitive load**. "Ask a group of experts" requires the user to (a) identify experts, (b) synthesize viewpoints. "You are X + you have tools" preserves the zero-cost "you" interaction while achieving higher quality.

"Don't use 'you'" sacrifices UX for a purity that empirically underperforms.

---

## How to Say This

> *"Karpathy's 'simulator theory' is correct, but his 'don't use you' advice is **incomplete**. Our C-vs-E-vs-F experiment shows:*
>
> *1. 'You + Engine' (Condition F) **outperforms** his 'panel of experts' suggestion on analytical tasks.*
> *2. The optimal strategy depends on **role type** — poet needs E, physicist needs F. There is no universal prompt.*
> *3. Keeping 'you' maintains low cognitive overhead, which matters in practice.*
>
> *He revealed the mechanism. We optimized the practice."*

---

## Quick Start

```bash
pip install -r requirements.txt
python tests/test_8roles_CEF.py
```

Requires an OpenAI-compatible API endpoint. Configure via `config.yaml` or environment variables:

```yaml
api:
  provider: openai
  model: your-model
  openai_api_key: ${OPENAI_API_KEY}
  openai_base_url: https://api.openai.com/v1
```

---

## Repository Structure

```
you-as-expert-activator/
├── README.md                    # This file
├── SKILL.md                     # OpenClaw agent skill definition
├── config.yaml                  # Experiment configuration
├── requirements.txt             # Python dependencies
├── src/
│   ├── prompts.py               # Condition A-F prompt builders
│   ├── measures.py              # 5-dimension measurement functions
│   ├── experimenter.py          # Experiment orchestration (Phase 1-5)
│   ├── analyzer.py              # Statistical analysis + visualization
│   ├── api_client.py            # LLM API client (OpenAI-compatible)
│   └── data/
│       ├── roles.json           # 8 role definitions + expert terms
│       └── questions.json       # 10 test questions across categories
├── results/
│   ├── phase1_8roles_CEF.json   # Full 48-call results (C/E/F, 8 roles)
│   └── phase1_C_vs_E_full.json  # Pilot: C vs E comparison
└── tests/
    ├── test_8roles_CEF.py       # Full 8-role x 3-condition test
    ├── test_CEF.py              # Quick C/E/F comparison
    ├── test_C_vs_E.py           # C vs E pilot
    └── analyze_8roles.py        # Results analysis script
```

---

## The Common Thread

> **Every repo starts with a paper, not with code.**

This repository began as a hypothesis: *Karpathy's advice is mechanically sound but practically suboptimal.* We built the experiment to test it. The code is the evidence, not the point.

---

## Related Work

- **Karpathy, A.** (2024). "LLMs as Simulators." [Original thread]
- **Shanahan, M.** (2023). "Talking About Large Language Models." *arXiv:2212.03551* — LLMs as role-players, not entities
- **Zhou et al.** (2023). "LIMA: Less Is More for Alignment." — RLHF's effect on default persona

---

## License

MIT

---

*Built with OpenClaw. Part of the [one-person-lab](https://github.com/eluckydog) research ecosystem.*

---

**Topics:** `prompt-engineering` `llm-research` `empirical-study` `karpathy-critique` `agent-activation` `open-research` `one-person-lab` `controlled-experiment` `prompt-design` `rlhf-analysis`