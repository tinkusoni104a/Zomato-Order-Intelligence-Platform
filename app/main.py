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
