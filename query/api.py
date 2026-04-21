from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import os
from sentence_transformers import SentenceTransformer
from stable_baselines3 import PPO

# Define data models
class QueryRequest(BaseModel):
    query: str

class BatchQueryRequest(BaseModel):
    queries: List[str]

class QueryResponse(BaseModel):
    query: str
    selected_model: str
    model_index: int

# Create FastAPI app
app = FastAPI(title="Model Selector API")

# Load the embedding model
encoder = SentenceTransformer('all-MiniLM-L6-v2')

# Load the pre-trained model
try:
    trained_model = PPO.load("model_selector_agent")
    print("Pre-trained model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    trained_model = None

def route_query(query, model):
    state = encoder.encode(query).astype(np.float32)
    action, _ = model.predict(state, deterministic=True)
    # Convert NumPy array to Python integer
    action_index = int(action)
    model_names = {
        0: "RAG + Claude (medical)",
        1: "TinyLLaMA (education)",
        2: "Claude (general)"
    }
    return {"selected_model": model_names[action_index], "model_index": action_index}

@app.get("/healthcheck")
async def healthcheck():
    return {"status": "ok"}

@app.post("/route", response_model=dict)
async def route(query_req: QueryRequest):
    global trained_model
    
    # Check if model is loaded
    if trained_model is None:
        raise HTTPException(
            status_code=500, 
            detail="Model not loaded. Please make sure 'model_selector_agent.zip' exists."
        )
    
    query = query_req.query
    
    # Route query
    try:
        result = route_query(query, trained_model)
        return {
            "status": "success", 
            "query": query,
            "selected_model": result["selected_model"],
            "model_index": result["model_index"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch_route", response_model=dict)
async def batch_route(batch_req: BatchQueryRequest):
    global trained_model
    
    # Check if model is loaded
    if trained_model is None:
        raise HTTPException(
            status_code=500, 
            detail="Model not loaded. Please make sure 'model_selector_agent.zip' exists."
        )
    
    queries = batch_req.queries
    
    # Route queries
    try:
        results = []
        for query in queries:
            result = route_query(query, trained_model)
            results.append({
                "query": query,
                "selected_model": result["selected_model"],
                "model_index": result["model_index"]
            })
        
        return {
            "status": "success", 
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Error handler for graceful error responses
@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": str(exc)},
    )

# For direct execution
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)