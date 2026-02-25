import os
import requests
import time
import uuid
import logging
from collections import defaultdict
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rouge_score import rouge_scorer

# ----------------------
# Load Environment
# ----------------------

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env file")

API_URL = "https://openrouter.ai/api/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "http://localhost:8000",
    "X-Title": "GenAI Academic Project"
}

# ----------------------
# Logging Setup
# ----------------------

logging.basicConfig(
    filename="usage.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ----------------------
# Initialize FastAPI
# ----------------------

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
def serve_home():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

# ----------------------
# In-Memory Conversation Store
# ----------------------

conversation_store = defaultdict(list)

# ----------------------
# Request Models
# ----------------------

class TextRequest(BaseModel):
    prompt: str

class SummaryRequest(BaseModel):
    text: str

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None

# ----------------------
# Improved System Prompts
# ----------------------

SYSTEM_WRITER = """
You are an expert AI assistant.
- Provide structured responses.
- Use bullet points where helpful.
- Be concise but informative.
- Avoid hallucinations.
"""

SYSTEM_SUMMARY = """
Summarize the following text clearly and concisely.
Focus on key ideas only.
"""

# ----------------------
# OpenRouter Call with Retry + Logging
# ----------------------

def call_openrouter(messages, retries=3):

    for attempt in range(retries):

        try:
            start_time = time.time()

            payload = {
                "model":"mistralai/mistral-7b-instruct",
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 300
            }

            response = requests.post(API_URL, headers=HEADERS, json=payload)

            latency = round(time.time() - start_time, 2)

            if response.status_code == 200:
                data = response.json()
                reply = data["choices"][0]["message"]["content"]

                logging.info(f"Success | Latency: {latency}s")

                return reply

            elif response.status_code in [429, 500]:
                logging.warning(f"Retry attempt {attempt+1} | Status: {response.status_code}")
                time.sleep(2)
                continue

            else:
                logging.error(f"Error {response.status_code}: {response.text}")
                raise HTTPException(status_code=500, detail=response.text)

        except Exception as e:
            logging.error(f"Exception: {str(e)}")
            if attempt == retries - 1:
                raise HTTPException(status_code=500, detail=str(e))
            time.sleep(2)

# ----------------------
# Text Generation
# ----------------------

@app.post("/generate")
def generate_text(request: TextRequest):

    reply = call_openrouter([
        {"role": "system", "content": SYSTEM_WRITER},
        {"role": "user", "content": request.prompt}
    ])

    return {"generated_text": reply}

# ----------------------
# Summarization
# ----------------------

@app.post("/summarize")
def summarize_text(request: SummaryRequest):

    reply = call_openrouter([
        {"role": "system", "content": SYSTEM_SUMMARY},
        {"role": "user", "content": request.text}
    ])

    return {"summary": reply}

# ----------------------
# Chatbot with Memory
# ----------------------

@app.post("/chat")
def chat(request: ChatRequest):

    session_id = request.session_id or str(uuid.uuid4())

    history = conversation_store[session_id]

    history.append({"role": "user", "content": request.message})

    reply = call_openrouter(history)

    history.append({"role": "assistant", "content": reply})

    # Limit conversation memory
    if len(history) > 10:
        conversation_store[session_id] = history[-10:]

    return {
        "session_id": session_id,
        "reply": reply
    }

# ----------------------
# Evaluation Endpoint (ROUGE)
# ----------------------

@app.post("/evaluate")
def evaluate_text(request: SummaryRequest):

    generated = call_openrouter([
        {"role": "system", "content": SYSTEM_SUMMARY},
        {"role": "user", "content": request.text}
    ])

    reference = " ".join(request.text.split(".")[:2])

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, generated)

    return {
        "generated_summary": generated,
        "rouge_scores": scores
    }