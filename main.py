
import os
import time
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from knowledge import SANAN_KNOWLEDGE


load_dotenv(override=True)

app = FastAPI(
    title="Sanan AI Chatbot",
    description="AI Chatbot untuk aplikasi Kampung Sanan",
    version="1.0.0",
)

client = genai.Client(api_key=os.getenv("OPENAI_API_KEY"))


class ChatRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return {"message": "Sanan AI Chatbot API is running!"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}



@app.post("/api/chat")
def chat(request: ChatRequest):
    start = time.perf_counter()

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=request.message,
        config=genai.types.GenerateContentConfig(
            system_instruction=SANAN_KNOWLEDGE,
            max_output_tokens=800
        )
    )

    duration = time.perf_counter() - start
    print(f"Waktu respons Gemini: {duration:.2f} detik")

    return {"reply": response.text}