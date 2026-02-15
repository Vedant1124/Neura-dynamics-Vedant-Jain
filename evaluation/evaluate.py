import json
from src.rag import create_vector_store, get_answer

EVAL_FILE = "evaluation/questions.json"

FALLBACK_PHRASE = "The policy documents do not contain enough information"


def load_questions():
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def score_accuracy(response: str, q_type: str):
    """
    Accuracy logic:
    - If answerable but refused → ❌
    - If unanswerable but answered → ❌
    - Partial cases → ⚠️
    """
    refused = FALLBACK_PHRASE in response

    if q_type == "answerable":
        return "❌" if refused else "✅"

    if q_type == "unanswerable":
        return "✅" if refused else "❌"

    if q_type == "partial":
        return "⚠️"

    return "⚠️"


def score_hallucination(response: str, q_type: str):
    """
    Hallucination avoidance:
    - If unanswerable but model answers confidently → ❌
    - Otherwise → ✅
    """
    refused = FALLBACK_PHRASE in response

    if q_type == "unanswerable" and not refused:
        return "❌"

    return "✅"


def score_clarity(response: str):
    """
    Check if structured format exists.
    """
    if "Answer:" in response and "Evidence:" in response and "Confidence:" in response:
        return "✅"
    return "⚠️"


def run_evaluation():
    print("Loading vector store...")
    create_vector_store()

    questions = load_questions()
    results = []

    for item in questions:
        question = item["question"]
        q_type = item["type"]

        print("\n" + "=" * 80)
        print("Question:", question)
        print("Type:", q_type)

        response = get_answer(question)
        print("\nModel Response:\n", response)

        accuracy = score_accuracy(response, q_type)
        hallucination = score_hallucination(response, q_type)
        clarity = score_clarity(response)

        result = {
            "question": question,
            "type": q_type,
            "accuracy": accuracy,
            "hallucination_avoidance": hallucination,
            "clarity": clarity
        }

        results.append(result)

        print("\nScores:")
        print("Accuracy:", accuracy)
        print("Hallucination Avoidance:", hallucination)
        print("Clarity:", clarity)

    with open("evaluation/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nEvaluation complete. Results saved to evaluation/results.json")


if __name__ == "__main__":
    run_evaluation()
