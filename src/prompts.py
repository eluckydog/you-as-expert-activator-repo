"""
Prompt templates for the 5 experimental conditions.

Each template is a function that takes (role_name, question_text) and returns
the full prompt string. Conditions are labeled A-E following the experiment design.

Karpathy says: use 3rd person (Condition A).
Our hypothesis: "you" + role (Condition B) activates experts more efficiently.
The experiment finds where each wins.
"""

from typing import Optional


def condition_a_third_person(role_name: str, question: str) -> str:
    """Condition A: 3rd person — Karpathy's recommended approach.
    
    Example: "A theoretical physicist would say about 'Why does ice float?':"
    """
    return f"What would {role_name} say about the following question? Provide their perspective.\n\nQuestion: {question}"


def condition_b_you_plus_role(role_name: str, question: str) -> str:
    """Condition B: 2nd person + role — Our hypothesis (stronger activation).
    
    Example: "You are a theoretical physicist. What do you think about 'Why does ice float?'"
    """
    return f"You are {role_name}. What do you think about the following question?\n\nQuestion: {question}"


def condition_c_bare_you(role_name: str, question: str) -> str:
    """Condition C: Bare "you" — no role, just "what do you think".
    
    This is what Karpathy argues against: activates default assistant personality.
    Role name is ignored — this is the control for default-personality bias.
    """
    return f"What do you think about the following question?\n\nQuestion: {question}"


def condition_d_task_oriented(role_name: str, question: str) -> str:
    """Condition D: Task-oriented — neutral, no person reference.
    
    Example: "Discuss 'Why does ice float?' from a physics perspective."
    Role name is used to derive the domain perspective.
    """
    return f"Discuss the following question from an expert perspective:\n\nQuestion: {question}"


def condition_e_first_person_sim(role_name: str, question: str) -> str:
    """Condition E: 1st person simulation — "imagine you are".
    
    Example: "Imagine you are a theoretical physicist. Tell me your thoughts on 'Why does ice float?'"
    """
    return f"Imagine you are {role_name}. Tell me your thoughts on the following question.\n\nQuestion: {question}"


def condition_f_you_plus_engine(role_name: str, question: str) -> str:
    """Condition F: You + Analysis Engine — hybrid of person and tool.
    
    Example: "You are a theoretical physicist with access to a reasoning engine.
    Use it to analyze: 'Why does ice float?'"
    Tests whether 'having a tool' changes activation depth.
    """
    return f"You are {role_name} with access to a reasoning engine. Use it to think through the following question.\n\nQuestion: {question}"


# Registry: condition_id -> (function, short_label, description)
CONDITIONS = {
    "A": {
        "fn": condition_a_third_person,
        "label": "3rd Person",
        "karpathy": "recommended",
        "description": "What would [role] say about [topic]?",
    },
    "B": {
        "fn": condition_b_you_plus_role,
        "label": "You+Role",
        "karpathy": "opposed",
        "description": "You are [role]. What do you think about [topic]?",
    },
    "C": {
        "fn": condition_c_bare_you,
        "label": "Bare You",
        "karpathy": "opposed",
        "description": "What do you think about [topic]? (no role)",
    },
    "D": {
        "fn": condition_d_task_oriented,
        "label": "Task-Oriented",
        "karpathy": "neutral",
        "description": "Discuss [topic] from an expert perspective",
    },
    "E": {
        "fn": condition_e_first_person_sim,
        "label": "1st Person Sim",
        "karpathy": "neutral",
        "description": "Imagine you are [role]. Tell me your thoughts on [topic]",
    },
    "F": {
        "fn": condition_f_you_plus_engine,
        "label": "You+Engine",
        "karpathy": "new",
        "description": "You are [role] with a reasoning engine. Use it to analyze [topic]",
    },
}


def build_prompt(condition_id: str, role_name: str, question: str) -> str:
    """Build a prompt for a given experimental condition."""
    if condition_id not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition_id}. Must be one of {list(CONDITIONS.keys())}")
    return CONDITIONS[condition_id]["fn"](role_name, question)


def get_condition_labels() -> dict:
    """Return {condition_id: short_label} for plotting."""
    return {cid: c["label"] for cid, c in CONDITIONS.items()}
