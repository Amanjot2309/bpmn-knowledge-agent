import os
import uuid
import requests
from typing import List, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential
import openai

# load environment variables
from dotenv import load_dotenv
load_dotenv()

SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")
SEARCH_KEY = os.getenv("AZURE_SEARCH_KEY")
INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX", "kb-index")

OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY")
OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-deployment")

BING_KEY = os.getenv("BING_KEY")
BING_ENDPOINT = "https://api.bing.microsoft.com/v7.0/search"

# Initialize clients
search_client = SearchClient(endpoint=SEARCH_ENDPOINT,
                             index_name=INDEX_NAME,
                             credential=AzureKeyCredential(SEARCH_KEY))

openai.api_type = "azure"
openai.api_base = OPENAI_ENDPOINT
openai.api_version = "2024-02-01"
openai.api_key = OPENAI_KEY

app = FastAPI()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    source: str
    citations: List[Dict]

def kb_search(query: str, top_n: int = 5):
    results = search_client.search(query, top=top_n)
    hits = []
    for r in results:
        hits.append({
            "id": r["id"],
            "title": r.get("metadata_title",""),
            "source": r.get("metadata_source",""),
            "content": r["content"],
            "score": r.get("@search.score", 0)
        })
    return hits

def web_search(query: str, top_n: int = 3):
    headers = {"Ocp-Apim-Subscription-Key": BING_KEY}
    params = {"q": query, "count": top_n}
    resp = requests.get(BING_ENDPOINT, headers=headers, params=params)
    if resp.status_code != 200:
        raise HTTPException(status_code=500, detail="Web search failed")
    data = resp.json()
    results = []
    for item in data.get("webPages", {}).get("value", []):
        results.append({"name": item["name"], "url": item["url"], "snippet": item["snippet"]})
    return results

def ask_llm(system_prompt: str, user_prompt: str):
    resp = openai.ChatCompletion.create(
        engine=OPENAI_DEPLOYMENT,
        messages=[
            {"role":"system", "content": system_prompt},
            {"role":"user", "content": user_prompt}
        ]
    )
    return resp.choices[0].message.content

@app.post("/chat", response_model=QueryResponse)
def chat_endpoint(req: QueryRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    hits = kb_search(q, top_n=5)
    best_score = hits[0]["score"] if hits else 0
    threshold = 0.7
    if best_score >= threshold:
        # Use KB
        # Format context: top 3
        use_hits = hits[:3]
        context = "\n\n".join(f"[{i+1}] {h['title']} (source: {h['source']}): {h['content']}"
                              for i, h in enumerate(use_hits))
        system_msg = "You are an expert assistant. Use the following context to answer the user’s question and include citation numbers."
        user_msg = f"Context:\n{context}\n\nUser question: {q}"
        ans = ask_llm(system_msg, user_msg)
        return QueryResponse(answer=ans, source="private_kb", citations=use_hits)
    else:
        # Fallback to web
        web_hits = web_search(q, top_n=3)
        context = "\n\n".join(f"[{i+1}] {w['name']} (url: {w['url']}): {w['snippet']}"
                              for i, w in enumerate(web_hits))
        system_msg = "You are an expert assistant. Use the following web search snippets to answer the user’s question and provide citations as [1], [2] etc."
        user_msg = f"Web context:\n{context}\n\nUser question: {q}"
        ans = ask_llm(system_msg, user_msg)
        return QueryResponse(answer=ans, source="web_fallback", citations=web_hits)
