"""
Measurement functions for LLM expert activation.

Five dimensions, all quantified:
1. Expert vocabulary density — domain-specific term ratio
2. Reasoning depth — reasoning chain length + structure markers
3. Semantic distance from baseline — embedding cosine distance from Condition C (bare you)
4. Response consistency — same condition × role × question, multiple samples
5. Role discrimination — inter-role semantic distance under each condition
"""

import re
import math
from typing import List, Optional, Dict
import numpy as np

# Global cache for embedding model (avoid reloading on every call)
_EMBEDDING_MODEL = None
_EMBEDDING_MODEL_NAME = None


# ─── Dimension 1: Expert Vocabulary Density ───────────────────────────────────

def expert_vocab_density(text: str, expert_terms: List[str]) -> float:
    """Fraction of words in text that belong to the expert term list.
    
    Supports both single-word and multi-word terms.
    Case-insensitive matching. Returns 0.0 if text is empty.
    """
    if not text or not expert_terms:
        return 0.0
    text_lower = text.lower()
    words = re.findall(r'\b[a-zA-Z]+\b', text_lower)
    if not words:
        return 0.0
    total_words = len(words)

    matched_word_count = 0
    for term in expert_terms:
        term_lower = term.lower()
        term_word_count = len(term.split())
        if term_word_count == 1:
            # Single word: match with word boundaries (avoid substring false positives)
            count = sum(1 for w in words if w == term_lower)
        else:
            # Multi-word phrase: use regex findall
            count = len(re.findall(re.escape(term_lower), text_lower))
        matched_word_count += count * term_word_count

    return min(matched_word_count / total_words, 1.0)


# ─── Dimension 1b: Simplicity Score (for child role) ────────────────────────

def simplicity_score(text: str) -> float:
    """Score how "child-like" a response is.

    Higher = more child-like (shorter sentences, simpler words,
    more emotional/exclamatory markers).
    Used for the "child" role where expert_terms is empty.
    Returns a float approximately in [0, 1].
    """
    if not text:
        return 0.0

    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
    words = text.split()
    n_words = len(words)
    n_sentences = max(len(sentences), 1)

    # Avg words per sentence (lower = more child-like)
    avg_sentence_len = n_words / n_sentences

    # Fraction of words that are "big" (>=6 chars) — lower = more child-like
    big_word_frac = sum(1 for w in words if len(w) >= 6) / max(n_words, 1)

    # Exclamatory/emotional markers
    emotion_markers = len(re.findall(
        r'[!?]{1,3}|\b(wow|cool|nice|fun|yay|awesome|great|amazing|wonderful)\b',
        text.lower()
    ))

    # Normalize
    sentence_score = max(0, 1.0 - avg_sentence_len / 20.0)
    vocab_score = max(0, 1.0 - big_word_frac)
    emotion_score = min(emotion_markers / max(n_sentences, 1), 1.0)

    return 0.4 * sentence_score + 0.4 * vocab_score + 0.2 * emotion_score


# ─── Dimension 2: Reasoning Depth ────────────────────────────────────────────

# Markers of reasoning structure
REASONING_MARKERS = [
    r"therefore", r"because", r"since", r"thus", r"hence",
    r"implies", r"follows that", r"consequently", r"as a result",
    r"in other words", r"that is to say", r"to see why",
    r"first", r"second", r"third",
    r"step \d", r"on the other hand", r"however",
    r"if.*then", r"suppose", r"assume that",
    r"proof", r"lemma", r"theorem",
    r"consider", r"observe that", r"note that",
]

ASSISTANT_HEDGE_MARKERS = [
    r"it's important to note", r"it depends", r"on one hand.*on the other",
    r"some people", r"others might", r"there are different perspectives",
    r"ultimately", r"balance", r"trade.off", r"in general",
]


def reasoning_depth(text: str) -> dict:
    """Measure reasoning depth of a response.
    
    Returns dict with:
        - reasoning_chain_length: number of reasoning markers found
        - reasoning_density: markers per 100 words
        - hedge_count: assistant-style hedging markers (default personality leakage)
        - avg_sentence_length: mean words per sentence
    """
    if not text:
        return {"reasoning_chain_length": 0, "reasoning_density": 0.0,
                "hedge_count": 0, "avg_sentence_length": 0.0}

    words = text.split()
    n_words = len(words)
    sentences = re.split(r'[.!?]+', text)
    n_sentences = max(len([s for s in sentences if s.strip()]), 1)

    # Count reasoning markers
    text_lower = text.lower()
    chain_length = sum(
        len(re.findall(pattern, text_lower))
        for pattern in REASONING_MARKERS
    )

    # Count hedge markers (default assistant leakage)
    hedge_count = sum(
        len(re.findall(pattern, text_lower))
        for pattern in ASSISTANT_HEDGE_MARKERS
    )

    return {
        "reasoning_chain_length": chain_length,
        "reasoning_density": chain_length / max(n_words / 100, 1),
        "hedge_count": hedge_count,
        "avg_sentence_length": n_words / n_sentences,
    }


# ─── Embedding utilities (with global cache) ─────────────────────────────────

def get_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """Load (and cache) the SentenceTransformer model."""
    global _EMBEDDING_MODEL, _EMBEDDING_MODEL_NAME
    if _EMBEDDING_MODEL is None or _EMBEDDING_MODEL_NAME != model_name:
        from sentence_transformers import SentenceTransformer
        print(f"  Loading embedding model: {model_name} ...")
        _EMBEDDING_MODEL = SentenceTransformer(model_name)
        _EMBEDDING_MODEL_NAME = model_name
    return _EMBEDDING_MODEL


def compute_embeddings(texts: List[str], model_name: str = "all-MiniLM-L6-v2",
                      batch_size: int = 32) -> np.ndarray:
    """Compute sentence embeddings for a list of texts.

    Caches the model in memory across calls.

    Returns array of shape (n_texts, embedding_dim).
    """
    model = get_embedding_model(model_name)
    return model.encode(texts, normalize_embeddings=True, batch_size=batch_size)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance = 1 - cosine_similarity. Works for 1-D vectors."""
    sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
    return 1.0 - sim


# ─── Dimension 3: Semantic Distance from Baseline ────────────────────────────

def semantic_distance_from_baseline(responses: List[str], baseline_responses: List[str],
                                     model_name: str = "all-MiniLM-L6-v2") -> List[float]:
    """Compute semantic distance of each response from the centroid of baseline responses.

    Baseline = Condition C (bare "you") responses for the same question.
    Higher distance = further from default assistant personality.
    """
    all_texts = responses + baseline_responses
    embeddings = compute_embeddings(all_texts, model_name)

    n_resp = len(responses)
    resp_embs = embeddings[:n_resp]
    baseline_embs = embeddings[n_resp:]
    baseline_centroid = baseline_embs.mean(axis=0)
    baseline_centroid = baseline_centroid / (np.linalg.norm(baseline_centroid) + 1e-10)

    distances = [cosine_distance(emb, baseline_centroid) for emb in resp_embs]
    return distances


# ─── Dimension 4: Response Consistency ────────────────────────────────────────

def response_consistency(responses: List[str],
                        embeddings: Optional[np.ndarray] = None,
                        model_name: str = "all-MiniLM-L6-v2") -> float:
    """Mean pairwise semantic similarity among multiple samples of the same condition.

    High consistency = stable expert activation.
    Low consistency = noisy/unreliable activation.
    Returns float in [0, 1].

    Args:
        responses: List of response strings.
        embeddings: Pre-computed embeddings (optional, avoids recomputation).
        model_name: Model name for embedding (only used if embeddings not provided).
    """
    if len(responses) < 2:
        return 1.0
    if embeddings is None:
        embeddings = compute_embeddings(responses, model_name)
    n = len(embeddings)
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = np.dot(embeddings[i], embeddings[j])
            sims.append(sim)
    return float(np.mean(sims))


# ─── Dimension 5: Role Discrimination ────────────────────────────────────────

def role_discrimination(role_response_map: Dict[str, List[str]],
                        embeddings_by_role: Optional[Dict[str, np.ndarray]] = None,
                        model_name: str = "all-MiniLM-L6-v2") -> dict:
    """Measure how well a condition separates different roles in semantic space.

    Args:
        role_response_map: {role_id: [response1, response2, ...]}
        embeddings_by_role: Pre-computed {role_id: embeddings_array} (optional).
        model_name: Model name for embedding.

    Returns:
        Dict with inter_role_distance, intra_role_spread, fisher_ratio,
        distance_matrix, role_ids.
    """
    role_ids = list(role_response_map.keys())
    role_centroids = {}
    role_spreads = {}

    if embeddings_by_role is None:
        # Compute all embeddings in one batch
        all_texts = []
        text_group_sizes = []
        for rid in role_ids:
            responses = role_response_map[rid]
            all_texts.extend(responses)
            text_group_sizes.append(len(responses))

        all_embeddings = compute_embeddings(all_texts, model_name)

        idx = 0
        for rid, n in zip(role_ids, text_group_sizes):
            role_embs = all_embeddings[idx:idx + n]
            centroid = role_embs.mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-10)
            role_centroids[rid] = centroid
            spreads = [cosine_distance(emb, centroid) for emb in role_embs]
            role_spreads[rid] = float(np.mean(spreads))
            idx += n
    else:
        for rid in role_ids:
            role_embs = embeddings_by_role[rid]
            centroid = role_embs.mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-10)
            role_centroids[rid] = centroid
            spreads = [cosine_distance(emb, centroid) for emb in role_embs]
            role_spreads[rid] = float(np.mean(spreads))

    # Inter-role distances
    n_roles = len(role_ids)
    distance_matrix = np.zeros((n_roles, n_roles))
    inter_dists = []
    for i in range(n_roles):
        for j in range(i + 1, n_roles):
            d = cosine_distance(role_centroids[role_ids[i]], role_centroids[role_ids[j]])
            distance_matrix[i, j] = d
            distance_matrix[j, i] = d
            inter_dists.append(d)

    mean_inter = float(np.mean(inter_dists)) if inter_dists else 0.0
    mean_intra = float(np.mean(list(role_spreads.values())))
    fisher = mean_inter / (mean_intra + 1e-10)

    return {
        "inter_role_distance": mean_inter,
        "intra_role_spread": mean_intra,
        "fisher_ratio": fisher,
        "distance_matrix": distance_matrix,
        "role_ids": role_ids,
    }


# ─── Composite Score ──────────────────────────────────────────────────────────

def activation_score(measures: dict) -> float:
    """Composite activation score from all dimensions.

    Higher = stronger, cleaner expert activation.

    We weight: depth > discrimination > consistency > vocabulary > distance
    For "child" role, vocab_density is replaced by simplicity_score.
    """
    weights = {
        "vocab_density": 0.15,
        "reasoning_density": 0.25,
        "semantic_distance": 0.15,
        "consistency": 0.20,
        "fisher_ratio": 0.25,
    }

    # For child role, swap in simplicity_score as the "vocab" analog
    role_id = measures.get("role_id", "")
    vocab_val = measures.get("vocab_density", 0.0)
    if role_id == "child" and "simplicity_score" in measures:
        vocab_val = measures["simplicity_score"]

    normalized = {
        "vocab_density": min(vocab_val, 1.0),
        # reasoning_density: markers per 100 words, typically 0-20+
        # use tanh normalization so values spread smoothly instead of saturating at 1.0
        "reasoning_density": math.tanh(measures.get("reasoning_density", 0) / 10.0),
        "semantic_distance": min(measures.get("semantic_distance", 0), 1.0),
        "consistency": measures.get("consistency", 0.5),
        "fisher_ratio": min(measures.get("fisher_ratio", 0) / 10.0, 1.0),
    }

    return sum(weights[k] * normalized[k] for k in weights)
