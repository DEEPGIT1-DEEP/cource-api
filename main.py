from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import Dict
import uvicorn
import re

app = FastAPI(title="Student Recommendation API", version="0.1.0")

# --- Request Model ---
class QueryInput(BaseModel):
    query: str

# --- Static Course, Blog, Video Data ---
COURSES = [
    {"title": "AI for Beginners: A Comprehensive Guide",
     "url": "https://www.coursera.org/learn/ai-for-everyone"},
    {"title": "Microsoft Azure Fundamentals: Cloud Computing",
     "url": "https://learn.microsoft.com/en-us/certifications/azure-fundamentals/"},
    {"title": "Object-Oriented Programming with Java",
     "url": "https://www.udemy.com/course/java-the-complete-java-developer-course/"}
]

BLOGS = [
    {"title": "Top 10 AI Trends in 2025",
     "url": "https://emerj.com/ai-sector-overviews/ai-trends/"},
    {"title": "Getting Started with Cloud Computing",
     "url": "https://www.redhat.com/en/topics/cloud-computing/what-is-cloud-computing"},
    {"title": "Understanding OOP Concepts in Java",
     "url": "https://www.geeksforgeeks.org/object-oriented-programming-oops-concept-in-java/"}
]

VIDEOS = [
    {"title": "AI & ML Full Course 2025 | Complete Artificial Intelligence",
     "url": "https://www.youtube.com/watch?v=N8svLoC2eNA"},
    {"title": "Cloud Computing Full Course 2025 | Cloud Computing Explained",
     "url": "https://www.youtube.com/watch?v=F9i4_1u5Mzk"},
    {"title": "How to Learn and Get Started with MLOps & AIOps",
     "url": "https://www.youtube.com/watch?v=-JqW619Zljo"}
]


# --- Main Endpoint ---
@app.post("/recommend")
async def recommend(input_data: QueryInput) -> Dict:
    query = input_data.query.lower()

    # detect if user wants videos
    wants_videos = bool(re.search(r"\b(video|videos|vidoes)\b", query))

    if wants_videos:
        return {"courses": COURSES, "videos": VIDEOS}
    else:
        return {"courses": COURSES, "blogs": BLOGS}


# --- Run App ---
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
