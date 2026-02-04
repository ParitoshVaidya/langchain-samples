import os
from typing import TypedDict, List, Literal
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, END

# --- 1. INDUSTRIAL MODELS ---
# Using Qwen 2.5 0.5B: Small, fast, and optimized for 2026 edge devices.
llm = ChatOllama(model="qwen2.5:0.5b", temperature=0)
# llm = ChatOllama(model="llama3.2", temperature=0)
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# --- 2. THE KNOWLEDGE BASE ---
# Cleaned, structured data prevents "Corpus Chaos".
gst_knowledge = """
GST India Official Registration Rules (2026):
- Threshold: Mandatory if annual turnover exceeds ₹40 Lakhs (Goods) or ₹20 Lakhs (Services).
- Mandatory Cases: Inter-state suppliers and E-commerce sellers must register REGARDLESS of turnover.
- Exemption: Below these limits, registration is strictly OPTIONAL/VOLUNTARY.
- Rates: Essentials (5%), Standard (18%), Luxury (40%). Health Insurance (0%).
"""

# Chunking by semantic boundaries preserves logical context.
docs = RecursiveCharacterTextSplitter(chunk_size=500).create_documents([gst_knowledge])
vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# --- 3. STATE & NODES ---
class AgentState(TypedDict):
    question: str
    context: List[str]
    answer: str
    is_valid: bool

def retrieve(state: AgentState):
    """Retrieves relevant Indian GST sections."""
    return {"context": [d.page_content for d in retriever.invoke(state['question'])]}

def generate(state: AgentState):
    """Generates an answer with a strict 'Indian Advisor' system prompt."""
    formatted_context = "\n\n".join(state['context'])
    prompt = (
        f"SYSTEM: You are a strict Indian GST Legal Auditor. Use ONLY the context below. "
        f"Do not mention other countries. \n"
        # f"If turnover is under ₹40L for goods, registration is NOT mandatory.\n"
        f"CONTEXT:\n{formatted_context}\n"
        f"USER: {state['question']}\n\n"
        f"LEGAL ADVICE:"
    )
    return {"answer": llm.invoke(prompt).content}

def grade_answer(state: AgentState):
    """Output Guardrail: Catching hallucinations before they reach the user."""
    ans = state['answer'].lower()
    # If the LLM mentions 'China' or gives incorrect mandatory advice, we flag it.
    if "china" in ans or ("under 40l" in state['question'].lower() and "must register" in ans):
        print("--- ALERT: Hallucination detected. Restarting generation. ---")
        return {"is_valid": False}
    return {"is_valid": True}

# --- 4. THE GRAPH WORKFLOW ---
workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)
workflow.add_node("grade", grade_answer)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "grade")

# Conditional Edge: If invalid, loop back or terminate with error.
workflow.add_conditional_edges(
    "grade",
    lambda x: "end" if x["is_valid"] else "generate",
    {"end": END, "generate": "generate"}
)

app = workflow.compile()