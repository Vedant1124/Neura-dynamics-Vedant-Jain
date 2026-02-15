import os
import re
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document



DATA_PATH = "data"


def clean_text(text: str) -> str:
    """
    Basic cleaning:
    - Remove extra whitespace
    - Remove repeated line breaks
    """
    text = re.sub(r"\s+", " ", text)  # collapse multiple spaces/newlines
    return text.strip()


def load_documents(data_path: str = DATA_PATH) -> List[Document]:
    """
    Load all .txt files from data folder
    and return LangChain Document objects.
    """
    documents = []

    for filename in os.listdir(data_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(data_path, filename)

            with open(file_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

            cleaned = clean_text(raw_text)

            doc = Document(
                page_content=cleaned,
                metadata={"source": filename}
            )

            documents.append(doc)

    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Chunk documents into smaller pieces
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)

    print(f"Loaded {len(docs)} documents")
    print(f"Created {len(chunks)} chunks")
    print("\nSample chunk:\n")
    print(chunks[0].page_content)
    print("\nMetadata:", chunks[0].metadata)
