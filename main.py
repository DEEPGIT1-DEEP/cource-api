import os
import json
import regex as re
from typing import List, Union, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv
import requests

# Load environment variables (e.g., GROQ_API_KEY)
load_dotenv()

# --- Configuration and Initialization ---
app = FastAPI(title="AI Course Recommendation API", version="2.5") # Updated version

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    # Use standard logging or exit for production. Raising an exception is fine for development.
    raise Exception("Missing GROQ_API_KEY in .env file or environment.")


# --- Pydantic Data Models for Output Validation ---

class CourseDetail(BaseModel):
    title: str
    description: str
    url: str = Field(..., description="Full course URL.")
    image: str = Field(..., description="Publicly accessible image URL.")
    rating: float
    price: float
    platform: str = Field(..., description="e.g., Coursera, Udemy, edX, etc.")


class BlogDetail(BaseModel):
    title: str
    url: str


class VideoDetail(BaseModel):
    title: str
    url: str


class RecommendationOutput(BaseModel):
    # This model will dynamically validate the output structure
    courses: List[CourseDetail]
    blogs: Optional[List[BlogDetail]] = None
    videos: Optional[List[VideoDetail]] = None


# --- Utility Functions ---

class QueryInput(BaseModel):
    query: str


def extract_json_from_text(text: str):
    """
    Attempts to extract and parse valid JSON from text, handling Groq's occasional
    markdown (```json) or extra commentary.
    """
    text = text.strip()

    # 1. Clean up markdown fences and comments
    text = re.sub(r'```json\n|```', '', text, flags=re.IGNORECASE).strip()

    # 2. Aggressive search for the outermost JSON object {}
    match = re.search(r'\{(?:[^{}]|(?R))*\}', text, re.DOTALL)

    if match:
        json_string = match.group(0)
        try:
            return json.loads(json_string)
        except json.JSONDecodeError as e:
            # If the JSON is slightly malformed (e.g., trailing comma), return the string
            # and let the final Pydantic validation raise a clear error.
            raise HTTPException(status_code=500, detail=f"Extracted string is invalid JSON: {e}")

    raise HTTPException(status_code=500, detail="Groq did not return a parsable JSON object.")


# --- FastAPI Endpoint ---

@app.post("/recommend", response_model=RecommendationOutput)
def recommend_courses(input: QueryInput):
    user_query = input.query.lower()

    # ✅ Smarter video detection
    video_keywords = ["video", "videos", "youtube", "through videos", "via video", "video tutorials"]
    wants_videos = any(keyword in user_query for keyword in video_keywords)

    # --- Dynamic Prompt Generation ---
    if wants_videos:
        # Pydantic model requires either 'blogs' or 'videos', but not both.
        # We explicitly tell Groq what to return.
        format_detail = """
        - 3 YouTube videos
        Each video must have: title, url.
        JSON format: {"courses": [...], "videos": [...]}
        """
        key_check = "videos"
    else:
        format_detail = """
        - 3 blogs
        Each blog must have: title, url.
        JSON format: {"courses": [...], "blogs": [...]}
        """
        key_check = "blogs"

    # 💡 MODIFIED PROMPT WITH STRICT IMAGE URL CONSTRAINTS
    prompt = f"""
    The user wants learning resources for: "{user_query}".

    Respond ONLY in raw JSON (do not include markdown fences like ```json or any commentary).

    Return EXACTLY:
    - 3 courses (with details)
    {format_detail}

    Each course must have:
    - title
    - description
    - url (a real, complete URL)
    - image (For testing purposes, use this guaranteed working image URL for ALL courses: [https://i.imgur.com/Gj3H6xK.png](https://i.imgur.com/Gj3H6xK.png))
    - rating (float, e.g., 4.5)
    - price (float, e.g., 49.99 or 0.0)
    - platform (Coursera, Udemy, edX, etc.)
    """

    # 🧠 Call Groq API
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "system",
                     "content": "You are a JSON-only API. Respond ONLY in raw JSON. Never include explanations, markdown, or text outside the final JSON object."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.6
            },
            timeout=60
        )
        response.raise_for_status()  # Raise exception for bad status codes (4xx or 5xx)

    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="Groq API request timed out.")
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=503, detail=f"Groq API request failed: {e}")

    # --- Process Groq Response ---
    try:
        content: Dict[str, Any] = response.json()
        groq_text: str = content["choices"][0]["message"]["content"]
    except (KeyError, IndexError, json.JSONDecodeError):
        raise HTTPException(status_code=500, detail="Failed to parse outer Groq response.")

    # 1. Extract the raw JSON object from the text
    result_dict = extract_json_from_text(groq_text)

    # 2. Enforce final output structure using Pydantic validation
    try:
        # Use the RecommendationOutput model to validate and structure the data
        final_output = RecommendationOutput.parse_obj(result_dict)
    except ValidationError as e:
        # This catches errors if the model missed a required field, used wrong types, etc.
        raise HTTPException(status_code=500, detail=f"Groq output validation failed: {e.errors()}")

    # 3. Clean up the output structure for the user (only keep one of 'blogs' or 'videos')
    response_data = final_output.dict(exclude_none=True)

    # Final check to ensure we return the correct key (blogs or videos)
    if key_check not in response_data:
        # This means Groq failed to provide the requested key despite the prompt
        raise HTTPException(status_code=500, detail=f"Groq did not provide the required '{key_check}' list.")

    return response_data


@app.get("/")
def home():
    return {"message": "Welcome to the AI Course Recommendation API! Use POST /recommend"}