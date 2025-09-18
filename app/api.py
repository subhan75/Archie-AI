from fastapi import FastAPI, UploadFile, Form
import shutil
import os
from app.ingest import ingest
from app.query import query_rag
from app.config import DATA_PATH
import uvicorn

app = FastAPI()

@app.post("/ingest")
async def ingest_file(file: UploadFile):
    file_path = os.path.join(DATA_PATH, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    message = ingest(file_path)
    return {"status": "success", "message": message}

@app.post("/query")
async def query_docs(question: str = Form(...)):
    response = query_rag(question)
    return response
