import os
import json
import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
import requests

load_dotenv()

app = FastAPI(title="AI Course Recommendation API", version="2.3")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise Exception("Missing GROQ_API_KEY in .env file")


class QueryInput(BaseModel):
    query: str


def extract_json_from_text(text: str):
    """Extracts valid JSON even if Groq includes text/markdown."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{(?:[^{}]|(?R))*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        raise HTTPException(status_code=500, detail="Groq returned invalid JSON after cleanup.")


@app.post("/recommend")
def recommend_courses(input: QueryInput):
    user_query = input.query.lower()

    # ✅ Smarter video detection
    video_keywords = ["video", "videos", "youtube", "through videos", "via video", "video tutorials"]
    wants_videos = any(keyword in user_query for keyword in video_keywords)

    if wants_videos:
        prompt = f"""
        The user wants learning resources for: "{user_query}".

        Respond ONLY in valid JSON (no markdown, no text outside JSON).

        Return EXACTLY:
        - 3 courses (with details)
        - 3 YouTube videos

        Each course must have:
        - title
        - description
        - url (a real, complete URL)
        - image (a real, complete, publicly accessible URL, NOT example.com)
        - rating
        - price
        - platform (Coursera, Udemy, edX, etc.)

        Each video must have:
        - title
        - url (a real, complete URL)

        JSON format:
        {{
          "courses": [...],
          "videos": [...]
        }}
        """
    else:
        prompt = f"""
        The user wants learning resources for: "{user_query}".

        Respond ONLY in valid JSON (no markdown, no text outside JSON).

        Return EXACTLY:
        - 3 courses (with details)
        - 3 blogs

        Each course must have:
        - title
        - description
        - url
        - image
        - rating
        - price
        - platform (Coursera, Udemy, edX, etc.)

        Each blog must have:
        - title
        - url

        JSON format:
        {{
          "courses": [...],
          "blogs": [...]
        }}
        """

    # 🧠 Call Groq API
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "llama-3.1-8b-instant",
            "messages": [
                {"role": "system", "content": "You are a JSON-only API. Respond ONLY in raw JSON. Never include explanations or markdown."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.6
        },
        timeout=60
    )

    if response.status_code != 200:
        raise HTTPException(status_code=response.status_code, detail=response.text)

    try:
        content = response.json()
        groq_text = content["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(status_code=500, detail="Groq response was not valid JSON")

    result = extract_json_from_text(groq_text)

    # ✅ Enforce final output structure
    if wants_videos:
        result.setdefault("videos", [])
        result.pop("blogs", None)
    else:
        result.setdefault("blogs", [])
        result.pop("videos", None)

    return result


@app.get("/")
def home():
    return {"message": "Welcome to the AI Course Recommendation API! Use POST /recommend"}
