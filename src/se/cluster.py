"""Semantic clustering and correctness judging with a local verifier model."""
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


class Verifier:
    """`same(question, reference, answer)` backed by an LLM; the client is injected."""

    def __init__(self, client, model):
        self.client = client
        self.model = model

    def raw(self, question, truth, answer) -> str:
        return self.client.chat(self.model, PROMPT.format(
            question=question, truth=truth, answer=answer))

    def __call__(self, question, truth, answer) -> bool:
        return parse_decision(self.raw(question, truth, answer))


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
