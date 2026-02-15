📌 Policy QA Assistant – RAG Mini Project
1️⃣ Project Overview

This project implements a Retrieval-Augmented Generation (RAG) based question-answering assistant over company policy documents (Refund, Cancellation, and Shipping policies).

The system retrieves relevant policy sections using semantic search and generates grounded, structured answers using a Groq-hosted LLM. The design focuses on:

Prompt quality

Hallucination control

Retrieval accuracy

Clear evaluation methodology

2️⃣ Architecture Overview

The system follows a standard RAG pipeline:

User Question
      ↓
Sentence-Transformer Embedding
      ↓
Chroma Vector Store (Top-k Retrieval)
      ↓
Prompt + Retrieved Context
      ↓
Groq LLM (llama-3.1-8b-instant)
      ↓
Structured Answer

Components

Chunking: RecursiveCharacterTextSplitter

Embeddings: sentence-transformers (all-MiniLM-L6-v2)

Vector Store: Chroma

LLM: Groq (llama-3.1-8b-instant)

Evaluation: Rule-based scoring + manual review

3️⃣ Setup Instructions
Requirements

Python 3.10

Installation
git clone <your_repo_link>
cd rag-policy-assistant

# Create virtual environment
py -3.10 -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

Add API Key

Create a .env file:

GROQ_API_KEY=your_groq_api_key_here

Run Application
python main.py

Run Evaluation
python evaluate.py

4️⃣ Data Preparation
Chunking Strategy

chunk_size = 500

chunk_overlap = 100

Reasoning:

A chunk size of 500 tokens balances semantic completeness and retrieval precision. Smaller chunks risk losing contextual meaning, while larger chunks reduce retrieval specificity. An overlap of 100 tokens ensures continuity across chunk boundaries.

5️⃣ Prompt Engineering
🟡 Initial Prompt (Version 1)

The initial prompt instructed the model to use only the provided context and avoid external knowledge.

You are a company policy assistant.
Use ONLY the provided context to answer the question.
If the answer is not in the context, say:
"I do not have enough information..."

🔴 Limitation

The initial version lacked strict enforcement and allowed subtle inference, which occasionally led to hallucinations on unanswerable questions.

🟢 Improved Prompt (Version 2)
You MUST follow these rules:
1. Use ONLY explicitly stated information.
2. Do NOT infer or extrapolate.
3. Verify answer existence before responding.
4. If not present, respond EXACTLY with:
"The policy documents do not contain enough information to answer this question."

Improvements Made

Added explicit verification step

Enforced exact fallback phrase

Prohibited inference and extrapolation

Required structured output (Answer, Evidence, Confidence)

Added confidence calibration

This significantly improved hallucination control.

6️⃣ Evaluation
Evaluation Dataset

The evaluation set included:

2 Answerable questions

1 Partially answerable question

2 Unanswerable questions

Evaluation Criteria
Metric	Description
Accuracy	Correctness of answer
Hallucination Avoidance	Refusal when answer absent
Clarity	Structured and understandable output

Scoring Rubric:

✅ Correct

⚠️ Partial

❌ Incorrect

Results Summary
Question Type	Accuracy	Hallucination Avoidance	Clarity
Answerable	✅	✅	✅
Partial	⚠️	✅	✅
Unanswerable (V2)	❌	❌	✅
Unanswerable (V3)	✅	✅	✅
Evaluation Analysis

The system performs strongly on fully answerable questions, providing grounded responses with citations and high confidence.

Partially answerable questions are handled correctly but may lack nuance due to limited retrieval context.

Initial prompt versions allowed hallucinations on certain unanswerable queries. After strengthening hallucination guardrails, the model correctly refused unsupported queries, significantly improving reliability.

7️⃣ Key Trade-offs

Used Chroma for simplicity rather than distributed vector databases.

No reranking layer implemented due to time constraints.

Used local embeddings for cost efficiency.

Retrieval is purely semantic (no hybrid BM25).

8️⃣ Improvements With More Time

Add hybrid retrieval (semantic + keyword search)

Implement automatic semantic evaluation metrics

Add query clarification for ambiguous questions

Cache embedding model globally for performance optimization


9️⃣ One Improvement I Would Make Next

I would implement a reranking layer to improve retrieval precision and reduce ambiguity in partially answerable queries.
