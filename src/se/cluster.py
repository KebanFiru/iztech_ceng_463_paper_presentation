"""Semantic clustering and correctness judging with a local verifier model."""
from . import ollama

# Prompt from the authors' README (they use TIGER-Lab/general-verifier).
PROMPT = """### Question: {question}

### Ground Truth Answer: {truth}

### Student Answer: {answer}

For the above question, please verify if the student's answer is equivalent to the ground truth answer.
Do not solve the question by yourself; just check if the student's answer is equivalent to the ground truth answer.
If the student's answer is correct, output "Final Decision: Yes". If the student's answer is incorrect, output "Final Decision: No". Output only that line."""


def parse_decision(text) -> bool:
    tail = text.lower().rsplit("decision", 1)[-1]
    return "yes" in tail


def make_verifier(model):
    def same(question, truth, answer):
        return parse_decision(ollama.chat(model, PROMPT.format(
            question=question, truth=truth, answer=answer)))
    return same


def greedy_clusters(question, answers, same):
    """The README's algorithm: each unassigned answer seeds a cluster."""
    clusters, seen = [], set()
    for i, ref in enumerate(answers):
        if i in seen:
            continue
        group = [i]
        for j in range(i + 1, len(answers)):
            if j not in seen and (answers[j].strip() == ref.strip() or same(question, ref, answers[j])):
                group.append(j)
                seen.add(j)
        seen.add(i)
        clusters.append(group)
    return clusters
