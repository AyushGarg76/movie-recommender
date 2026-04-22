# 🎬 Movie Recommender

A full-stack movie recommendation system using **content-based filtering** with cosine similarity on TF-IDF vectorised movie metadata.

| Layer      | Technology                          |
|------------|-------------------------------------|
| Backend    | FastAPI + Uvicorn                   |
| Frontend   | Streamlit                           |
| ML Model   | scikit-learn (TF-IDF + Cosine Sim)  |
| Notebook   | Jupyter                             |

---

## Project Structure

```
movie-recommender/
├── backend/
│   ├── main.py              # FastAPI REST API
│   ├── requirements.txt
│   ├── .env.example         # Copy to .env and fill in secrets
│   └── models/              # Trained .pkl artefacts (git-ignored)
├── frontend/
│   ├── app.py               # Streamlit UI
│   └── requirements.txt
├── notebook/
│   └── model_training.ipynb # Data prep + model training
├── venv/                    # Python virtual environment (git-ignored)
├── .gitignore
└── README.md
```

---

## Quick-Start

### 1 – Clone & activate the virtual environment

```bash
git clone <repo-url>
cd movie-recommender

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2 – Install dependencies

```bash
# Backend
pip install -r backend/requirements.txt

# Frontend (can share the same venv)
pip install -r frontend/requirements.txt
```

### 3 – Configure environment variables

```bash
cp backend/.env.example backend/.env
# Edit backend/.env and add your TMDB_API_KEY (optional)
```

### 4 – Train the model

Open `notebook/model_training.ipynb` in Jupyter and run all cells.  
This will generate `backend/models/movies.pkl` and `backend/models/similarity.pkl`.

```bash
jupyter notebook notebook/model_training.ipynb
```

### 5 – Start the backend

```bash
cd backend
uvicorn main:app --reload
# API docs → http://localhost:8000/docs
```

### 6 – Start the frontend

```bash
cd frontend
streamlit run app.py
# UI → http://localhost:8501
```

---

## API Reference

| Method | Endpoint       | Description                          |
|--------|----------------|--------------------------------------|
| GET    | `/`            | Health ping                          |
| GET    | `/health`      | Detailed health + model status       |
| GET    | `/movies`      | Paginated list of all movies         |
| POST   | `/recommend`   | Get top-N recommendations            |
| POST   | `/reload-model`| Hot-reload model artefacts from disk |

### Example – POST `/recommend`

```json
{
  "movie_title": "The Dark Knight",
  "top_n": 5
}
```

---

## How It Works

1. **Data ingestion** – Load the TMDB / MovieLens dataset in the notebook.
2. **Feature engineering** – Combine genres, keywords, cast, crew, and overview into a single "tag" string.
3. **Vectorisation** – Apply `TfidfVectorizer` to convert tags into numeric vectors.
4. **Similarity** – Compute pairwise cosine similarity across all movies.
5. **Serialisation** – Pickle the DataFrame and similarity matrix to `backend/models/`.
6. **Serving** – FastAPI reads the artefacts and returns ranked recommendations via REST.
7. **UI** – Streamlit consumes the API and renders a polished, searchable interface.

---

## Contributing

Pull requests are welcome! Please open an issue first to discuss major changes.

## License

[MIT](https://choosealicense.com/licenses/mit/)
