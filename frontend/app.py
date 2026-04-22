"""
Movie Recommender – Streamlit Frontend
Run with:  streamlit run app.py
"""

import streamlit as st
import requests
import os

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #e0e0e0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255,255,255,0.1);
    }

    /* Card style for recommendations */
    .movie-card {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 12px;
        backdrop-filter: blur(8px);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .movie-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    }
    .movie-title { font-size: 1.05rem; font-weight: 600; color: #fff; }
    .movie-score { font-size: 0.85rem; color: #a78bfa; margin-top: 4px; }

    /* Gradient button */
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #4f46e5);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.8rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    /* Header hero */
    .hero { text-align: center; padding: 2.5rem 0 1rem; }
    .hero h1 { font-size: 2.8rem; font-weight: 700;
                background: linear-gradient(90deg, #a78bfa, #60a5fa);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .hero p  { color: #94a3b8; font-size: 1.1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Config ───────────────────────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")


# ── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def fetch_movies() -> list[str]:
    """Fetch the complete movie list from the backend (cached 5 min)."""
    try:
        resp = requests.get(f"{API_BASE}/movies", params={"limit": 5000}, timeout=10)
        resp.raise_for_status()
        return resp.json().get("movies", [])
    except Exception:
        return []


def get_recommendations(title: str, top_n: int) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE}/recommend",
            json={"movie_title": title, "top_n": top_n},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot connect to the backend. Is the FastAPI server running?")
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"❌ {detail}")
    return None


def check_api_health() -> dict | None:
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        return resp.json()
    except Exception:
        return None


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    top_n = st.slider("Number of recommendations", min_value=1, max_value=20, value=10)
    st.divider()

    st.markdown("## 🔗 API Status")
    health = check_api_health()
    if health:
        status_color = "🟢" if health.get("model_loaded") else "🟡"
        st.markdown(f"{status_color} **Backend:** Online")
        st.markdown(f"🎬 **Movies indexed:** {health.get('total_movies', 0):,}")
        if not health.get("model_loaded"):
            st.warning("Model not loaded – train the model first (see notebook/).")
    else:
        st.markdown("🔴 **Backend:** Offline")
        st.caption("Start the server with `uvicorn main:app --reload` from backend/")

    st.divider()
    st.markdown("### About")
    st.caption(
        "This app uses content-based filtering with cosine similarity "
        "on TF-IDF vectorised movie metadata."
    )

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
      <h1>🎬 Movie Recommender</h1>
      <p>Discover movies you'll love based on what you already enjoy.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ── Main search area ─────────────────────────────────────────────────────────
col_search, col_btn = st.columns([4, 1])

movies_list = fetch_movies()

with col_search:
    if movies_list:
        selected_movie = st.selectbox(
            "🔍 Search for a movie",
            options=[""] + movies_list,
            format_func=lambda x: "Type to search…" if x == "" else x,
            label_visibility="collapsed",
        )
    else:
        selected_movie = st.text_input(
            "🔍 Enter a movie title",
            placeholder="e.g. The Dark Knight",
            label_visibility="collapsed",
        )

with col_btn:
    search_clicked = st.button("✨ Recommend", use_container_width=True)

# ── Results ──────────────────────────────────────────────────────────────────
if search_clicked and selected_movie:
    with st.spinner("Finding similar movies…"):
        result = get_recommendations(selected_movie, top_n)

    if result:
        recs = result.get("recommendations", [])
        st.markdown(f"### 🍿 Top {len(recs)} picks similar to **{selected_movie}**")
        st.markdown("")

        for rank, rec in enumerate(recs, start=1):
            score_pct = int(rec["similarity_score"] * 100)
            st.markdown(
                f"""
                <div class="movie-card">
                  <span class="movie-title">#{rank} &nbsp; {rec['title']}</span><br/>
                  <span class="movie-score">
                    Similarity: {'█' * (score_pct // 10)}{'░' * (10 - score_pct // 10)}
                    &nbsp; {score_pct}%
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

elif search_clicked and not selected_movie:
    st.warning("Please select or type a movie title first.")

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center;color:#475569;font-size:0.8rem;'>"
    "Movie Recommender · Built with FastAPI + Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
