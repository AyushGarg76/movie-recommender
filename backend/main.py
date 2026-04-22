"""
Movie Recommender - FastAPI Backend
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import os
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

load_dotenv()

app = FastAPI(
    title="Movie Recommender API",
    description="A content-based and collaborative movie recommendation system.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS – allow the Streamlit frontend to reach this API
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Globals – populated once the model is loaded
# ---------------------------------------------------------------------------
MODEL_DIR = Path(__file__).parent / "models"
movies_df: pd.DataFrame | None = None
similarity_matrix: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Helper – lazy-load the serialised artefacts
# ---------------------------------------------------------------------------
def load_model() -> bool:
    global movies_df, similarity_matrix
    movies_path = MODEL_DIR / "movies.pkl"
    similarity_path = MODEL_DIR / "similarity.pkl"

    if not movies_path.exists() or not similarity_path.exists():
        return False

    with open(movies_path, "rb") as f:
        movies_df = pickle.load(f)
    with open(similarity_path, "rb") as f:
        similarity_matrix = pickle.load(f)
    return True


# Load on startup (silently fails if .pkl files don't exist yet)
load_model()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class RecommendRequest(BaseModel):
    movie_title: str
    top_n: int = 10


class MovieRecommendation(BaseModel):
    title: str
    similarity_score: float


class RecommendResponse(BaseModel):
    query: str
    recommendations: list[MovieRecommendation]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
async def root():
    return {"message": "Movie Recommender API is running 🎬"}


@app.get("/health", tags=["Health"])
async def health_check():
    model_loaded = movies_df is not None and similarity_matrix is not None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "total_movies": len(movies_df) if model_loaded else 0,
    }


@app.get("/movies", tags=["Movies"])
async def list_movies(limit: int = 50, offset: int = 0):
    """Return a paginated list of all movies."""
    if movies_df is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")
    titles = movies_df["title"].tolist()
    return {
        "total": len(titles),
        "movies": titles[offset : offset + limit],
    }


@app.post("/recommend", response_model=RecommendResponse, tags=["Recommendations"])
async def recommend(req: RecommendRequest):
    """Return top-N similar movies for the given title."""
    if movies_df is None or similarity_matrix is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    # Case-insensitive title match
    mask = movies_df["title"].str.lower() == req.movie_title.lower()
    if not mask.any():
        raise HTTPException(status_code=404, detail=f"Movie '{req.movie_title}' not found.")

    idx = movies_df[mask].index[0]
    scores = list(enumerate(similarity_matrix[idx]))
    # Sort descending, skip self
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1 : req.top_n + 1]

    recommendations = [
        MovieRecommendation(
            title=movies_df.iloc[i]["title"],
            similarity_score=round(float(score), 4),
        )
        for i, score in scores
    ]

    return RecommendResponse(query=req.movie_title, recommendations=recommendations)


@app.post("/reload-model", tags=["Admin"])
async def reload_model():
    """Force-reload the model artefacts from disk."""
    success = load_model()
    if not success:
        raise HTTPException(status_code=404, detail="Model files not found in models/ directory.")
    return {"message": "Model reloaded successfully."}


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        reload=True,
    )
