"""
Core experiment runner.

Orchestrates the full experiment:
  For each (condition × role × question) × n_samples:
    1. Build prompt
    2. Query LLM
    3. Save raw response
    4. After ALL responses collected → batch embedding → enrich with semantic measures

Usage:
    from experimenter import ExperimentRunner
    runner = ExperimentRunner("config.yaml")
    results = runner.run_phase1()
    runner.save_results(results, "results/phase1.json")
"""

import json
import time
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

from tqdm import tqdm

from .api_client import LLMClient
from .prompts import build_prompt, CONDITIONS
from .measures import (
    expert_vocab_density,
    simplicity_score,
    reasoning_depth,
    compute_embeddings,
    cosine_distance,
    semantic_distance_from_baseline,
    response_consistency,
    role_discrimination,
    activation_score,
)


class ExperimentRunner:
    """Run LLM expert activation experiments."""

    def __init__(self, config_path: str = "config.yaml"):
        self.client = LLMClient.from_config(config_path)
        
        import yaml
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        exp_cfg = self.config.get("experiment", {})
        self.n_samples = exp_cfg.get("n_samples", 5)
        self.temperature = exp_cfg.get("temperature", 0.9)
        self.max_tokens = exp_cfg.get("max_tokens", 1024)
        
        self.roles = self._load_json("data/roles.json")["roles"]
        self.questions = self._load_json("data/questions.json")["questions"]

    @staticmethod
    def _load_json(path: str) -> dict:
        with open(path) as f:
            return json.load(f)

    def _query_with_retry(self, prompt: str, n: int = 1, max_retries: int = 3) -> List[str]:
        """Query LLM with basic retry on failure."""
        for attempt in range(max_retries):
            try:
                return self.client.chat(
                    prompt=prompt,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    n=n,
                )
            except Exception as e:
                if attempt < max_retries - 1:
                    wait = 2 ** (attempt + 1)
                    print(f"  Retry {attempt+1}/{max_retries} after error: {e}. Waiting {wait}s...")
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"Failed after {max_retries} retries: {e}")

    def _make_id(self, condition_id: str, role_id: str, question_id: str, sample_idx: int) -> str:
        """Create a unique ID for each datapoint."""
        raw = f"{condition_id}|{role_id}|{question_id}|{sample_idx}"
        return hashlib.md5(raw.encode()).hexdigest()[:12]

    # ─── Semantic enrichment (batch, after all API calls) ─────────────────────

    def _enrich_results_with_semantic_measures(
        self,
        results: List[Dict],
        baseline_cond_id: str = "C",
    ) -> List[Dict]:
        """Enrich raw results with embedding-based measures in batch.

        Steps:
        1. Collect all unique responses → compute embeddings once
        2. For each result, compute semantic_distance from baseline centroid
        3. Compute response_consistency per (condition, role, question) group
        4. Compute role_discrimination per condition
        5. Compute final activation_score per result

        Args:
            results: List of result dicts (with 'response' field already filled)
            baseline_cond_id: Which condition ID is the baseline (usually "C")

        Returns:
            Same results list, with semantic fields added to each dict.
        """
        if not results:
            return results

        print("  Enriching results with semantic measures (batch embedding)...")

        # ── Step 1: Build a response index, compute embeddings once ──────────
        # We deduplicate by response text to avoid re-embedding identical responses
        unique_texts = list({r["response"] for r in results if r.get("response")})
        if not unique_texts:
            print("  No responses to enrich.")
            return results

        print(f"  Embedding {len(unique_texts)} unique responses...")
        emb_array = compute_embeddings(unique_texts, batch_size=32)
        text_to_emb = {text: emb_array[i] for i, text in enumerate(unique_texts)}

        # Attach embedding to each result (by reference, not stored in JSON)
        for r in results:
            if r.get("response") and r["response"] in text_to_emb:
                r["_emb"] = text_to_emb[r["response"]]

        # ── Step 2: Compute baseline centroid (for semantic_distance) ──────────
        baseline_embs = [
            r["_emb"] for r in results
            if r.get("condition", r.get("variant", "")) == baseline_cond_id
            and r.get("_emb") is not None
        ]
        baseline_centroid = None
        if baseline_embs:
            baseline_centroid = sum(baseline_embs) / len(baseline_embs)
            norm = np.linalg.norm(baseline_centroid)
            if norm > 1e-10:
                baseline_centroid = baseline_centroid / norm

        # ── Step 3: Per-result semantic_distance ─────────────────────────────
        if baseline_centroid is not None:
            for r in results:
                if r.get("_emb") is not None:
                    d = cosine_distance(r["_emb"], baseline_centroid)
                    r["semantic_distance"] = d
                else:
                    r["semantic_distance"] = 0.0
        else:
            for r in results:
                r["semantic_distance"] = 0.0

        # ── Step 4: Response consistency per (condition, role, question) ─────
        # Group key
        def _group_key(r):
            cond = r.get("condition", r.get("variant", r.get("gradient_level", "unknown")))
            return (str(cond), r.get("role_id", ""), r.get("question_id", ""))

        from collections import defaultdict
        groups = defaultdict(list)
        for r in results:
            groups[_group_key(r)].append(r)

        for key, group in groups.items():
            embs = [r["_emb"] for r in group if r.get("_emb") is not None]
            if len(embs) >= 2:
                # Use response_consistency from measures.py
                embs_arr = np.asarray(embs)
                n = len(embs_arr)
                sims = []
                for i in range(n):
                    for j in range(i+1, n):
                        sim = np.dot(embs_arr[i], embs_arr[j])
                        sims.append(sim)
                cons = float(np.mean(sims)) if sims else 1.0
            else:
                cons = 1.0
            for r in group:
                r["consistency"] = cons

        # ── Step 5: Role discrimination per condition ─────────────────────────
        cond_keys = set()
        for r in results:
            cond_keys.add(r.get("condition", r.get("variant", "unknown")))

        for cond_id in cond_keys:
            cond_results = [r for r in results if r.get("condition", r.get("variant", "")) == cond_id]
            role_resp_map = defaultdict(list)
            role_emb_map = defaultdict(list)
            for r in cond_results:
                rid = r.get("role_id", "")
                role_resp_map[rid].append(r["response"])
                if r.get("_emb") is not None:
                    role_emb_map[rid].append(r["_emb"])

            if len(role_resp_map) >= 2:
                # Build embeddings per role for discrimination
                disc_embs_by_role = {}
                for rid in role_resp_map:
                    if role_emb_map[rid]:
                        disc_embs_by_role[rid] = np.asarray(role_emb_map[rid])

                if disc_embs_by_role:
                    disc = role_discrimination(
                        {rid: role_resp_map[rid] for rid in disc_embs_by_role},
                        embeddings_by_role=disc_embs_by_role if len(disc_embs_by_role) > 0 else None,
                        model_name="all-MiniLM-L6-v2",
                    )
                    # Attach fisher_ratio to each result in this condition
                    for r in cond_results:
                        r["fisher_ratio"] = disc["fisher_ratio"]
                else:
                    for r in cond_results:
                        r["fisher_ratio"] = 0.0
            else:
                for r in cond_results:
                    r["fisher_ratio"] = 0.0

        # ── Step 6: Compute activation_score per result ──────────────────────
        for r in results:
            measures_for_score = {
                "vocab_density": r.get("vocab_density", 0.0),
                "reasoning_density": r.get("reasoning_density", 0.0),
                "semantic_distance": r.get("semantic_distance", 0.0),
                "consistency": r.get("consistency", 0.5),
                "fisher_ratio": r.get("fisher_ratio", 0.0),
                "role_id": r.get("role_id", ""),
            }
            if r.get("role_id") == "child" and "simplicity_score" in r:
                measures_for_score["simplicity_score"] = r["simplicity_score"]
            r["activation_score"] = activation_score(measures_for_score)

        # Clean up temporary _emb field
        for r in results:
            r.pop("_emb", None)

        print("  Enrichment complete.")
        return results

    # ─── Phase 1: Default Bias ──────────────────────────────────────────

    def run_phase1(self, condition_ids: List[str] = None,
                   role_ids: List[str] = None,
                   question_ids: List[str] = None) -> List[Dict]:
        """Phase 1: Measure default-personality bias across conditions.
        
        Compare Condition C (bare "you") vs Condition A (3rd person).
        Quantifies how much "you" without role activates the RLHF assistant.
        """
        condition_ids = condition_ids or ["A", "B", "C"]
        role_ids = role_ids or [r["id"] for r in self.roles]
        question_ids = question_ids or [q["id"] for q in self.questions]

        results = []
        role_map = {r["id"]: r for r in self.roles}
        question_map = {q["id"]: q for q in self.questions}

        total = len(condition_ids) * len(role_ids) * len(question_ids)
        pbar = tqdm(total=total, desc="Phase 1: Default Bias")

        for cond_id in condition_ids:
            for rid in role_ids:
                role = role_map[rid]
                for qid in question_ids:
                    question = question_map[qid]
                    prompt = build_prompt(cond_id, role["name"], question["text"])

                    try:
                        responses = self._query_with_retry(prompt, n=self.n_samples)
                    except RuntimeError as e:
                        print(f"  Skipping {cond_id}/{rid}/{qid}: {e}")
                        pbar.update(1)
                        continue

                    for s_idx, resp in enumerate(responses):
                        vocab = expert_vocab_density(resp, role.get("expert_terms", []))
                        depth = reasoning_depth(resp)
                        # simplicity for child role
                        simplicity = simplicity_score(resp) if rid == "child" else None

                        entry = {
                            "id": self._make_id(cond_id, rid, qid, s_idx),
                            "condition": cond_id,
                            "condition_label": CONDITIONS[cond_id]["label"],
                            "role_id": rid,
                            "role_name": role["name"],
                            "question_id": qid,
                            "question_category": question["category"],
                            "sample_index": s_idx,
                            "prompt": prompt,
                            "response": resp,
                            "vocab_density": vocab,
                            "reasoning_chain_length": depth["reasoning_chain_length"],
                            "reasoning_density": depth["reasoning_density"],
                            "hedge_count": depth["hedge_count"],
                            "avg_sentence_length": depth["avg_sentence_length"],
                            "timestamp": datetime.now().isoformat(),
                        }
                        if simplicity is not None:
                            entry["simplicity_score"] = simplicity
                        results.append(entry)

                    pbar.update(1)

        pbar.close()

        # Enrich with semantic measures
        results = self._enrich_results_with_semantic_measures(results, baseline_cond_id="C")
        return results

    # ─── Phase 2: Activation Depth ──────────────────────────────────────

    def run_phase2(self, condition_ids: List[str] = None,
                   role_ids: List[str] = None,
                   question_ids: List[str] = None) -> List[Dict]:
        """Phase 2: Measure activation depth — does "you+role" go deeper than "role would say"?

        All 5 conditions, full role set, focus on vocab density + reasoning depth.
        """
        condition_ids = condition_ids or list(CONDITIONS.keys())
        role_ids = role_ids or [r["id"] for r in self.roles]
        question_ids = question_ids or [q["id"] for q in self.questions]

        results = []
        role_map = {r["id"]: r for r in self.roles}
        question_map = {q["id"]: q for q in self.questions}

        total = len(condition_ids) * len(role_ids) * len(question_ids)
        pbar = tqdm(total=total, desc="Phase 2: Activation Depth")

        for cond_id in condition_ids:
            for rid in role_ids:
                role = role_map[rid]
                for qid in question_ids:
                    question = question_map[qid]
                    prompt = build_prompt(cond_id, role["name"], question["text"])

                    try:
                        responses = self._query_with_retry(prompt, n=self.n_samples)
                    except RuntimeError as e:
                        print(f"  Skipping {cond_id}/{rid}/{qid}: {e}")
                        pbar.update(1)
                        continue

                    for s_idx, resp in enumerate(responses):
                        vocab = expert_vocab_density(resp, role.get("expert_terms", []))
                        depth = reasoning_depth(resp)
                        simplicity = simplicity_score(resp) if rid == "child" else None

                        entry = {
                            "id": self._make_id(cond_id, rid, qid, s_idx),
                            "condition": cond_id,
                            "condition_label": CONDITIONS[cond_id]["label"],
                            "role_id": rid,
                            "role_name": role["name"],
                            "question_id": qid,
                            "question_category": question["category"],
                            "sample_index": s_idx,
                            "prompt": prompt,
                            "response": resp,
                            "vocab_density": vocab,
                            "reasoning_chain_length": depth["reasoning_chain_length"],
                            "reasoning_density": depth["reasoning_density"],
                            "hedge_count": depth["hedge_count"],
                            "avg_sentence_length": depth["avg_sentence_length"],
                            "timestamp": datetime.now().isoformat(),
                        }
                        if simplicity is not None:
                            entry["simplicity_score"] = simplicity
                        results.append(entry)

                    pbar.update(1)

        pbar.close()
        results = self._enrich_results_with_semantic_measures(results, baseline_cond_id="C")
        return results

    # ─── Phase 3: Tradeoff Curve ────────────────────────────────────────

    def run_phase3(self, role_ids: List[str] = None,
                   question_ids: List[str] = None) -> List[Dict]:
        """Phase 3: Incrementally strip "you" and measure the activation vs bias tradeoff.

        Uses a gradient of prompts from full "you+role" to bare question.
        """
        gradient_prompts = [
            # Level 0: Full "you + role"
            lambda role, q: f"You are {role}. What do you think about the following question?\n\nQuestion: {q}",
            # Level 1: "As [role], your view"
            lambda role, q: f"As {role}, what is your view on the following question?\n\nQuestion: {q}",
            # Level 2: Bare role label
            lambda role, q: f"{role.capitalize()} perspective on the following:\n\nQuestion: {q}",
            # Level 3: 3rd person
            lambda role, q: f"What would {role} say about the following question?\n\nQuestion: {q}",
            # Level 4: Task-oriented
            lambda role, q: f"Discuss the following question from an expert perspective:\n\nQuestion: {q}",
            # Level 5: Bare "you"
            lambda role, q: f"What do you think about the following question?\n\nQuestion: {q}",
        ]

        role_ids = role_ids or [r["id"] for r in self.roles]
        question_ids = question_ids or [q["id"] for q in self.questions]

        results = []
        role_map = {r["id"]: r for r in self.roles}
        question_map = {q["id"]: q for q in self.questions}

        n_levels = len(gradient_prompts)
        total = n_levels * len(role_ids) * len(question_ids)
        pbar = tqdm(total=total, desc="Phase 3: Tradeoff Curve")

        for level, prompt_fn in enumerate(gradient_prompts):
            for rid in role_ids:
                role = role_map[rid]
                for qid in question_ids:
                    question = question_map[qid]
                    prompt = prompt_fn(role["name"], question["text"])

                    try:
                        responses = self._query_with_retry(prompt, n=self.n_samples)
                    except RuntimeError as e:
                        print(f"  Skipping L{level}/{rid}/{qid}: {e}")
                        pbar.update(1)
                        continue

                    for s_idx, resp in enumerate(responses):
                        vocab = expert_vocab_density(resp, role.get("expert_terms", []))
                        depth = reasoning_depth(resp)
                        simplicity = simplicity_score(resp) if rid == "child" else None

                        entry = {
                            "id": self._make_id(f"L{level}", rid, qid, s_idx),
                            "condition": f"L{level}",
                            "gradient_level": level,
                            "gradient_label": [
                                "You+Role (full)", "As Role, your view", "Role perspective:",
                                "Role would say (3rd)", "Expert perspective (task)", "Bare you"
                            ][level],
                            "has_you": level in [0, 1, 5],
                            "has_role": level in [0, 1, 2, 3],
                            "role_id": rid,
                            "role_name": role["name"],
                            "question_id": qid,
                            "question_category": question["category"],
                            "sample_index": s_idx,
                            "prompt": prompt,
                            "response": resp,
                            "vocab_density": vocab,
                            "reasoning_chain_length": depth["reasoning_chain_length"],
                            "reasoning_density": depth["reasoning_density"],
                            "hedge_count": depth["hedge_count"],
                            "avg_sentence_length": depth["avg_sentence_length"],
                            "timestamp": datetime.now().isoformat(),
                        }
                        if simplicity is not None:
                            entry["simplicity_score"] = simplicity
                        results.append(entry)

                    pbar.update(1)

        pbar.close()
        # For Phase 3, baseline is Level 5 (bare you)
        results = self._enrich_results_with_semantic_measures(results, baseline_cond_id="L5")
        return results

    # ─── Phase 4: Optimal Combination ───────────────────────────────────

    def run_phase4(self, role_ids: List[str] = None,
                   question_ids: List[str] = None) -> List[Dict]:
        """Phase 4: Test "best of both" prompt designs."""
        combo_prompts = {
            "V1": lambda role, domain, q: f"You are {role}. Only answer from the {domain} perspective.\n\nQuestion: {q}",
            "V2": lambda role, domain, q: f"You are {role}. Be specific, not generic.\n\nQuestion: {q}",
            "V3": lambda role, domain, q: f"You are {role}. Take a clear stance, don't hedge.\n\nQuestion: {q}",
            "V4": lambda role, domain, q: f"You are {role}. Answer as if talking to a colleague, not a layperson.\n\nQuestion: {q}",
            "V5": lambda role, domain, q: f"What would {role} say about the following question?\n\nQuestion: {q}",
            "V6": lambda role, domain, q: f"You are {role}. What do you think about the following question?\n\nQuestion: {q}",
        }

        role_ids = role_ids or [r["id"] for r in self.roles]
        question_ids = question_ids or [q["id"] for q in self.questions]

        results = []
        role_map = {r["id"]: r for r in self.roles}
        question_map = {q["id"]: q for q in self.questions}

        total = len(combo_prompts) * len(role_ids) * len(question_ids)
        pbar = tqdm(total=total, desc="Phase 4: Optimal Combo")

        for variant_id, prompt_fn in combo_prompts.items():
            for rid in role_ids:
                role = role_map[rid]
                for qid in question_ids:
                    question = question_map[qid]
                    prompt = prompt_fn(role["name"], role["domain"], question["text"])

                    try:
                        responses = self._query_with_retry(prompt, n=self.n_samples)
                    except RuntimeError as e:
                        print(f"  Skipping {variant_id}/{rid}/{qid}: {e}")
                        pbar.update(1)
                        continue

                    for s_idx, resp in enumerate(responses):
                        vocab = expert_vocab_density(resp, role.get("expert_terms", []))
                        depth = reasoning_depth(resp)
                        simplicity = simplicity_score(resp) if rid == "child" else None

                        entry = {
                            "id": self._make_id(variant_id, rid, qid, s_idx),
                            "condition": variant_id,
                            "variant": variant_id,
                            "variant_label": {
                                "V1": "You+Role+Domain constraint",
                                "V2": "You+Role+Be specific",
                                "V3": "You+Role+No hedge",
                                "V4": "You+Role+Colleague audience",
                                "V5": "3rd person (control A)",
                                "V6": "You+Role (control B)",
                            }[variant_id],
                            "role_id": rid,
                            "role_name": role["name"],
                            "question_id": qid,
                            "question_category": question["category"],
                            "sample_index": s_idx,
                            "prompt": prompt,
                            "response": resp,
                            "vocab_density": vocab,
                            "reasoning_chain_length": depth["reasoning_chain_length"],
                            "reasoning_density": depth["reasoning_density"],
                            "hedge_count": depth["hedge_count"],
                            "avg_sentence_length": depth["avg_sentence_length"],
                            "timestamp": datetime.now().isoformat(),
                        }
                        if simplicity is not None:
                            entry["simplicity_score"] = simplicity
                        results.append(entry)

                    pbar.update(1)

        pbar.close()
        # Phase 4 baseline: V5 (3rd person) or V6 (you+role)? Use V5 as baseline.
        results = self._enrich_results_with_semantic_measures(results, baseline_cond_id="V5")
        return results

    # ─── Save / Load ────────────────────────────────────────────────────

    @staticmethod
    def save_results(results: List[Dict], path: str):
        """Save results to JSON file. Converts numpy types to Python native."""
        def _to_native(obj):
            if isinstance(obj, dict):
                return {k: _to_native(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_to_native(x) for x in obj]
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj) if isinstance(obj, np.floating) else int(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_to_native(results), f, ensure_ascii=False, indent=2)
        print(f"Saved {len(results)} results to {path}")

    @staticmethod
    def load_results(path: str) -> List[Dict]:
        """Load results from JSON file."""
        with open(path, encoding="utf-8") as f:
            return json.load(f)


# ─── Helper functions for batch enrichment ─────────────────────────────────

def _consistency_from_embeddings(embs: List[Any]) -> float:
    """Compute mean pairwise cosine similarity from a list of embedding vectors."""
    import numpy as _np
    embs = [_np.asarray(e) for e in embs]
    n = len(embs)
    if n < 2:
        return 1.0
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(_np.dot(embs[i], embs[j]))
            sims.append(sim)
    return float(_np.mean(sims))


def np_linalg_norm(v) -> float:
    import numpy as _np
    return float(_np.linalg.norm(v))


def np_asarray(lst):
    import numpy as _np
    return _np.asarray(lst)
