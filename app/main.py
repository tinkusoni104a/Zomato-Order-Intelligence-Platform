import pickle
from fastapi import FastAPI

# 1. Create the fastapi app
app=FastAPI()

@app.get("/")
def home():
    return "Welcome to the Zomato Orader Inetelligence platform"

@app.get("/health")
def health():
    return {"status":"ok"}


class ChatRequest(BaseModel):
    question: str


@app.post("/ask")
def ask(req: ChatRequest):
    try:
        answer = ask_llm(req.question)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {type(e).__name__}")
