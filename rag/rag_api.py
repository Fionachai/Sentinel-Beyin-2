import json
import faiss
import numpy as np
import requests
from fastapi import FastAPI
from sentence_transformers import SentenceTransformer

# Initialize FastAPI
app = FastAPI()

# Load Data
with open("12B1_golden.json", "r", encoding="utf-8") as file:
    data = json.load(file)

# Load Embedding Model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract snippets
snippets = [item["text"] for q in data["questions"] if "snippets" in q for item in q["snippets"]]

# Convert snippets to vector embeddings
embeddings = np.array(embedding_model.encode(snippets)).astype('float32')

# Store in FAISS Index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Retrieve Relevant Text
def retrieve_relevant_text(query, top_k=3):
    query_embedding = np.array(embedding_model.encode([query])).astype('float32')
    distances, indices = index.search(query_embedding, top_k)
    retrieved_text = [snippets[idx] for idx in indices[0]]
    return "\n".join(retrieved_text)

# Call Groq API for Answer Generation
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

def generate_response(query):
    retrieved_text = retrieve_relevant_text(query)
    
    prompt = f"Use the following information to answer the question:\n{retrieved_text}\n\nQuestion: {query}\nAnswer:"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "llama3-8b-8192",
        "messages": [
            {"role": "system", "content": "You are an expert providing precise medical information."},
            {"role": "user", "content": prompt}
        ]
    }

    response = requests.post(GROQ_API_URL, headers=headers, json=payload)
    
    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    else:
        return f"Error: {response.text}"

# API Route to Get Answers
@app.get("/query/")
def get_answer(query: str):
    return {"query": query, "answer": generate_response(query)}

# Run API with: uvicorn rag_api:app --reload
