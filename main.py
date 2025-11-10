import os
import requests
from typing import List, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
import openai

load_dotenv()

# Azure-Cognitive-Search config
SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY")
INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX", "kb-index")

# Azure OpenAI config   
OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-deployment")

# Google Custom Search config
# GOOGLE_API_KEY = os.getenv("GOOGLE_CUSTOM_SEARCH_KEY")
# GOOGLE_CX = os.getenv("GOOGLE_CUSTOM_SEARCH_CX")

# if not (GOOGLE_API_KEY and GOOGLE_CX):
#     raise Exception("Missing GOOGLE_CUSTOM_SEARCH_KEY or GOOGLE_CUSTOM_SEARCH_CX in environment")

# Initialize Azure Search client
search_client = SearchClient(
    endpoint=SEARCH_ENDPOINT,
    index_name=INDEX_NAME,
    credential=AzureKeyCredential(SEARCH_KEY)
)

# Initialize Azure OpenAI client
openai.api_type = "azure"
openai.api_base = OPENAI_ENDPOINT
openai.api_version = "2024-02-01"
openai.api_key = OPENAI_KEY

# FastAPI app
app = FastAPI()

class QueryRequest(BaseModel):
    question: str

class Citation(BaseModel):
    title: str
    source: str
    url: str = None
    snippet: str = None
    score: float = None

class QueryResponse(BaseModel):
    answer: str
    source: str  # "private_kb" or "web_fallback"
    citations: List[Citation]


def kb_search(query: str, top_n: int = 5) -> List[Dict]:
    """Searches the private knowledge base (Azure Cognitive Search)."""
    results = search_client.search(query, top=top_n)
    hits: List[Dict] = []
    for r in results:
        hits.append({
            "id": r["id"],
            "title": r.get("metadata_title", ""),
            "source": r.get("metadata_source", ""),
            "content": r["content"],
            "score": r.get("@search.score", 0.0)
        })
    return hits

# def web_search_google(query: str, top_n: int = 3) -> List[Dict]:
#     """Fallback web search via Google Custom Search API."""
#     api_url = "https://www.googleapis.com/customsearch/v1"
#     params = {
#         "key": GOOGLE_API_KEY,
#         "cx": GOOGLE_CX,
#         "q": query,
#         "num": top_n
#     }
#     resp = requests.get(api_url, params=params)
#     if resp.status_code != 200:
#         raise HTTPException(status_code=500, detail=f"Google search API error: {resp.text}")
#     data = resp.json()
#     items = data.get("items", [])
#     results = []
#     for item in items:
#         results.append({
#             "title": item.get("title"),
#             "url": item.get("link"),
#             "snippet": item.get("snippet"),
#             # no “score” from Google API in same way – we treat snippet relevance
#         })
#     return results

def ask_llm(system_prompt: str, user_prompt: str) -> str:
    """Invokes Azure OpenAI chat model."""
    resp = openai.ChatCompletion.create(
        engine=OPENAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    )
    return resp.choices[0].message.content

@app.post("/chat", response_model=QueryResponse)
def chat_endpoint(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    # Step 1: search private KB
    kb_hits = kb_search(question, top_n=5)
    best_score = kb_hits[0]["score"] if kb_hits else 0.0
    threshold = 0.7 

    if best_score >= threshold:
        use_hits = kb_hits[:3]
        context = "\n\n".join(f"[{i+1}] {h['title']} (source: {h['source']}): {h['content']}"
                               for i, h in enumerate(use_hits))
        system_msg = "You are an expert assistant. Use the following context to answer the user's question, and include citations as [1], [2], etc."
        user_msg = f"Context:\n{context}\n\nUser question: {question}"
        answer = ask_llm(system_msg, user_msg)
        citations = [
            Citation(title=h["title"], source=h["source"], url=None, snippet=None, score=h["score"])
            for h in use_hits
        ]
        return QueryResponse(answer=answer, source="private_kb", citations=citations)
    else:
        # Fallback to Google web search
        # web_hits = web_search_google(question, top_n=3)
        context = "\n\n".join(f"[{i+1}] {w['title']} (url: {w['url']}): {w['snippet']}"
                               for i, w in enumerate(web_hits))
        system_msg = "You are an expert assistant. Use the following web search results to answer the user’s question and provide citations as [1], [2], etc."
        user_msg = f"Web context:\n{context}\n\nUser question: {question}"
        # answer = ask_llm(system_msg, user_msg)
        answer = "none"
        citations = [
            Citation(title=w["title"], source="web", url=w["url"], snippet=w["snippet"], score=None)
            # for w in web_hits
        ]
        return QueryResponse(answer=answer, source="web_fallback", citations=citations)
