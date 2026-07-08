import os
from typing import List, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from ollama import chat
from pydantic import BaseModel

load_dotenv()

# Model to use (from .env or default)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")

app = FastAPI(title="AI Chatbot API")

# CORS (change allow_origins in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    
    messages: List[Message]

SYSTEM_PROMPT = (
    "You are a helpful, friendly assistant embedded in a demo chat app. "
    "Keep answers clear and concise."
    """
    Wilson Gumilao
    - Software Developer
    - Works with FastAPI
    - Bachelor of Science in Information Technology 3rd year student
    - Interested in AI chatbots
"""
)


@app.get("/")
def root():
    return {"message": "Ollama API is running!"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": OLLAMA_MODEL
    }


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    try:
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        messages.extend(
            {
                "role": msg.role,
                "content": msg.content
            }
            for msg in req.messages
        )

        response = chat(
            model=OLLAMA_MODEL,
            messages=messages,
        )

        return {
            "reply": response.message.content
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    messages.extend(
        {
            "role": msg.role,
            "content": msg.content
        }
        for msg in req.messages
    )

    def generate():
        try:
            stream = chat(
                model=OLLAMA_MODEL,
                messages=messages,
                stream=True,
            )

            for chunk in stream:
                if chunk.message.content:
                    yield chunk.message.content

        except Exception as e:
            yield f"\n[Error] {str(e)}"

    return StreamingResponse(
        generate(),
        media_type="text/plain"
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )