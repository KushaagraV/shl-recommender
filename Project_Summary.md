# SHL Assessment Recommender: Approach Summary

## 1. Design Choices
We designed a stateless, modular FastAPI backend that relies entirely on the conversation history provided in the request payload. This enforces strict adherence to the required Pydantic schema and simplifies horizontal scaling. 

Our core philosophy was "strict boundaries with flexible conversational context." We used an LLM to parse intent, but hardcoded the final response schema parsing to ensure that the recommendations array always adheres to the expected contract (no markdown, exact structure).

## 2. Retrieval Setup (RAG)
We built a robust ingestion pipeline using **FAISS** (Facebook AI Similarity Search) and `sentence-transformers/all-MiniLM-L6-v2`. 
- **Chunking:** We converted the structured JSON catalog into rich, descriptive text blocks containing the assessment name, test type, duration, and supported languages.
- **Indexing:** We generated 384-dimensional dense vectors for all 377 SHL Individual Test Solutions, optimized for inner-product (cosine) similarity.
- **Querying:** The retrieval engine dynamically merges the last three user turns to build context-rich search queries, ensuring that mid-conversation refinements (e.g., "Add AWS, drop REST") properly re-rank the vector space.

## 3. Prompt Design
Our system prompt was designed to strictly define the behavioral boundaries of the agent:
- **Clarification First:** Explicit instructions to ask clarifying questions if the query lacks a specific role or test type.
- **Refusal Handling:** Hard instructions to refuse off-topic questions (e.g., writing JDs, salary) and legal compliance questions (e.g., HIPAA requirements) politely, redirecting to the SHL catalog.
- **Context Injection:** The prompt dynamically injects the top retrieved FAISS results as a "RELEVANT CATALOG ITEMS" block, ensuring grounded responses.

## 4. Evaluation Method
We built automated, end-to-end simulation suites (`test_agent.py` and `test_behavioral.py`) that programmatically execute multi-turn conversations against the running FastAPI server. 
- **Groundedness:** The test suite strictly validates that every single URL returned by the agent exists in the scraped catalog (preventing hallucinations).
- **Behavioral Probes:** We evaluated the agent against 10 explicit behavioral scenarios (prompt injections, legal refusals, vague queries, satisfaction confirmations) to measure pass rate.

## 5. What Did Not Work
Initially, the standard LLM API calls would occasionally hallucinate fake SHL URLs or return malformed JSON fences (e.g., ````json ... ````). Relying purely on the LLM to refuse prompt injections also failed in edge cases.

## 6. How We Measured Improvement
To fix the hallucinations, we implemented a strict post-processing validation layer in Python that intersects the LLM's returned URLs with the known FAISS metadata URLs, silently stripping any hallucinated links before responding to the user. We measured this improvement by re-running our simulation suites until we hit **0 schema errors** and **100% behavioral compliance** across all 34 simulated conversational turns.
