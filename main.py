import os
import json
import requests
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# -------------------------------------------------------------------------
# Load environment variables
# -------------------------------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
UNSPLASH_ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY")

app = FastAPI(title="AI Course & Video Recommendation API", version="2.2")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Helper: Fetch Unsplash image (always valid)
# -------------------------------------------------------------------------
def get_image_for_topic(topic: str) -> str:
    """Fetch a reliable image URL for a topic using Unsplash."""
    try:
        if not UNSPLASH_ACCESS_KEY:
            topic_q = topic.replace(" ", "+")
            return f"https://source.unsplash.com/800x450/?{topic_q},education,learning"

        headers = {
            "Accept-Version": "v1",
            "Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}",
        }
        params = {"query": topic, "orientation": "landscape"}
        r = requests.get("https://api.unsplash.com/photos/random", headers=headers, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        return data.get("urls", {}).get("regular") or data.get("urls", {}).get("full")
    except Exception as e:
        logger.warning(f"Unsplash fetch failed: {e}")
        return "https://images.unsplash.com/photo-1503676260728-1c00da094a0b?fit=crop&w=800&q=80"

# -------------------------------------------------------------------------
# Helper: Validate course URL & fallback
# -------------------------------------------------------------------------
def validate_or_replace_url(title: str, url: str, platform: str) -> str:
    """Check if a URL is valid; otherwise, generate a working fallback search URL."""
    try:
        r = requests.head(url, allow_redirects=True, timeout=5)
        if r.status_code == 200:
            return r.url
    except Exception:
        pass

    # Fallback URLs for main platforms
    search_term = title.replace(" ", "+")
    if "udemy" in platform.lower():
        return f"https://www.udemy.com/courses/search/?q={search_term}"
    elif "coursera" in platform.lower():
        return f"https://www.coursera.org/search?query={search_term}"
    elif "edx" in platform.lower():
        return f"https://www.edx.org/search?q={search_term}"
    else:
        return f"https://www.google.com/search?q={search_term}+online+course"

# -------------------------------------------------------------------------
# Request model
# -------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str
    source_type: str = "blog"  # "video" or "blog"

# -------------------------------------------------------------------------
# Fetch data from Groq
# -------------------------------------------------------------------------
def fetch_from_groq(prompt: str) -> dict:
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="Missing GROQ_API_KEY in environment")

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": "llama-3.1-8b-instant",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
    }

    response = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=body, timeout=30)
    if response.status_code != 200:
        raise HTTPException(status_code=500, detail=f"Groq API error: {response.text}")

    content = response.json()["choices"][0]["message"]["content"].strip()
    try:
        # Clean markdown/json
        if "```" in content:
            content = content.split("```")[-2] if "```json" in content else content.split("```")[1]
        content = content.strip()
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end != -1:
            content = content[start : end + 1]
        data = json.loads(content)
        return data
    except Exception as e:
        logger.error(f"Groq JSON parse error: {e}")
        raise HTTPException(status_code=500, detail="Groq returned invalid JSON after cleanup.")

# -------------------------------------------------------------------------
# Main /recommend endpoint
# -------------------------------------------------------------------------
@app.post("/recommend")
def recommend_courses(req: QueryRequest):
    query = req.query
    source_type = req.source_type.lower()

    if "video" in source_type or "youtube" in source_type:
        prompt = (
            f"Recommend 3 online courses and 3 YouTube videos about {query}. "
            "Each course must include title, description, url, rating (1-5), price, and platform. "
            "Each YouTube video must include title and url. Respond ONLY in JSON with keys: courses, videos."
        )
    else:
        prompt = (
            f"Recommend 3 online courses and 3 blogs about {query}. "
            "Each course must include title, description, url, rating (1-5), price, and platform. "
            "Each blog must include title and url. Respond ONLY in JSON with keys: courses, blogs."
        )

    data = fetch_from_groq(prompt)

    # Validate course URLs and attach images
    for course in data.get("courses", []):
        title = course.get("title", query)
        url = course.get("url", "")
        platform = course.get("platform", "Coursera")
        course["url"] = validate_or_replace_url(title, url, platform)
        course["image"] = get_image_for_topic(title)

    return data

# -------------------------------------------------------------------------
# Root endpoint
# -------------------------------------------------------------------------
@app.get("/")
def home():
    return {
        "message": "🎓 Course & Video Recommendation API is live!",
        "usage": {
            "POST /recommend": {"query": "python and java", "source_type": "blog or video"},
        },
    }
