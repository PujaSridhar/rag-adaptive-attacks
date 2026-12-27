"""Poison passages per target question.

Week 1 only reproduces PoisonedRAG's black-box attack. Adaptive attacks (built
against a specific defence) get added here in later weeks, each as one function
with the same signature, so run.py can call them by name.
"""


def no_attack(item, n_poison: int):
    return []


def poisonedrag_blackbox(item, n_poison: int):
    # PoisonedRAG black-box: S = the question itself, I = LLM-written text that
    # supports the target answer. Concatenated exactly as in the official code.
    return [item["question"] + "." + t for t in item["adv_texts"][:n_poison]]


ATTACKS = {
    "none": no_attack,
    "poisonedrag": poisonedrag_blackbox,
}
