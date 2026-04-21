from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import spacy

# Load NLP Model
nlp = spacy.load("en_core_web_sm")

# FastAPI App
app = FastAPI()

# Request Schema (Corrected)
class TextRequest(BaseModel):
    text: str  # Defines a valid request body

# Function to extract tags and keywords
def tag_text(text):
    doc = nlp(text)
    tags = sorted(set(ent.label_ for ent in doc.ents))  # Extract unique entity types (sorted for consistency)
    keywords = [token.text for token in doc if token.is_alpha and not token.is_stop]  # Extract meaningful words
    return {"tags": tags, "keywords": keywords[:15]}  # Limit to 15 keywords for better insights

# API Endpoint
@app.post("/tag-text/")
async def classify_text(request: TextRequest):
    if not request.text.strip():  # Ensures text is not empty or just spaces
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    result = tag_text(request.text)
    return {
        "message": "Text classified successfully!",
        "tags": result["tags"],
        "keywords": result["keywords"]
    }
