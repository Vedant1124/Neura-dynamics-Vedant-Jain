from src.rag import create_vector_store, get_answer


def main():
    print("Creating vector store...")
    create_vector_store()
    print("Vector store ready!\n")

    while True:
        question = input("Ask a policy question (or type 'exit'): ")

        if question.lower() == "exit":
            break

        answer = get_answer(question)
        print("\n--- Response ---")
        print(answer)
        print("\n")


if __name__ == "__main__":
    main()
