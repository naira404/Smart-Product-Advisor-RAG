"""
app.py
======
Streamlit RAG Product Advisor
------------------------------
Retrieves semantically relevant customer reviews from ChromaDB and sends
them to the Groq LLM (llama-3.3-70b-versatile) for three tasks:

  1. Summarise overall sentiment
  2. Extract pros & cons
  3. Answer a specific user question (optional)

Prerequisites
-------------
  1. Run `python ingest.py` to populate ChromaDB first.
  2. Set GROQ_API_KEY in a `.env` file or as an environment variable.
  3. Launch with `streamlit run app.py`

Environment variables
---------------------
  GROQ_API_KEY   (required) your Groq API key
"""

from json import encoder
import os
import time
import chromadb
import streamlit as st
from chromadb.config import Settings
from dotenv import load_dotenv
from groq import Groq, APIError, APIConnectionError, RateLimitError
from sentence_transformers import SentenceTransformer
import joblib

st.set_page_config(
    page_title="AI Product Advisor",
    page_icon="🛍️",
    layout="centered",
)

# ── Load .env if present (local dev convenience) ──────────────────────────────
load_dotenv()


# ── Constants (must match ingest.py) ─────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "product_reviews")
EMBEDDING_MODEL    = "all-MiniLM-L6-v2"
LLM_MODEL          = "llama-3.3-70b-versatile"
TOP_K              = 15          # number of reviews to retrieve per query
MAX_REVIEWS_TO_LLM = 15          # reviews forwarded to the LLM (≤ TOP_K)
ML_MODEL_PATH = "best_ml_model.pkl"
TFIDF_PATH = "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"

# ─────────────────────────────────────────────────────────────────────────────
# Cached resource loaders  (Streamlit runs the app on every interaction;
# @st.cache_resource ensures heavy objects are created only once per session)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🔧 Loading embedding model…")
def load_embedding_model() -> SentenceTransformer:
    """Load the SentenceTransformer model once and cache it."""
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


@st.cache_resource(show_spinner="🗄️ Connecting to ChromaDB…")
def load_chroma_collection() -> chromadb.Collection:
    """
    Open the persistent ChromaDB client and return the reviews collection.
    Raises a clear error if the collection doesn't exist (ingest not run).
    """
    client = chromadb.PersistentClient(
        path=CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME not in existing:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' not found in {CHROMA_PERSIST_DIR}.\n"
            "Please run  `python ingest.py`  first to populate the vector store."
        )
    return client.get_collection(COLLECTION_NAME)


@st.cache_resource
def load_sentiment_assets():
    model = joblib.load(ML_MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)
    encoder = joblib.load(LABEL_ENCODER_PATH)
    return model, tfidf, encoder


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval layer
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_reviews(
    query: str,
    collection: chromadb.Collection,
    model: SentenceTransformer,
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Embed the query and return the top-k most similar reviews from ChromaDB.

    Returns a list of dicts:
        [{"text": str, "sentiment": str | None, "distance": float}, …]
    """
    query_embedding = model.encode([query], convert_to_numpy=True)

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    reviews: list[dict] = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        reviews.append(
            {
                "text": doc,
                "sentiment": meta.get("sentiment"),       # may be None
                "distance": round(dist, 4),               # cosine distance (lower = closer)
            }
        )

    return reviews


def predict_sentiment(text, model, tfidf, encoder):
    vec = tfidf.transform([text])
    pred = model.predict(vec)
    label = encoder.inverse_transform(pred)[0]
    return label


# ─────────────────────────────────────────────────────────────────────────────
# LLM helpers  (prompt engineering preserved from the original notebook)
# ─────────────────────────────────────────────────────────────────────────────

def _call_llm(
    client: Groq,
    system_prompt: str,
    user_message: str,
    temperature: float = 0.3,
) -> str:
    """
    Single LLM call wrapper with basic error handling.
    Raises a user-friendly RuntimeError on API failures.
    """
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            temperature=temperature,
            max_tokens=1024,
        )
        return response.choices[0].message.content
    except RateLimitError:
        raise RuntimeError("⚠️ Groq rate limit reached. Please wait a moment and retry.")
    except APIConnectionError:
        raise RuntimeError("⚠️ Could not connect to Groq API. Check your internet connection.")
    except APIError as e:
        raise RuntimeError(f"⚠️ Groq API error: {e}")


def summarize_reviews(
    client: Groq,
    reviews_list: list[str],
    product_name: str = "this product",
) -> str:
    """
    Ask the LLM for a concise 3-4 sentence summary of the reviews.
    Prompt preserved from the original notebook.
    """
    combined = "\n---\n".join(reviews_list[:MAX_REVIEWS_TO_LLM])

    system_prompt = """
You are an expert product analyst.
Your job is to read customer reviews and provide clear, objective summaries.
Always be concise, factual, and helpful.
""".strip()

    user_message = f"""
Here are customer reviews for {product_name}:

{combined}

Please provide a concise summary (3-4 sentences) of what customers think about this product.
Focus on the most mentioned points. Be objective.
""".strip()

    return _call_llm(client, system_prompt, user_message)


def extract_pros_cons(
    client: Groq,
    reviews_list: list[str],
    product_name: str = "this product",
) -> dict:
    """
    Ask the LLM to return structured pros/cons from the reviews.
    Prompt and parsing logic preserved from the original notebook.
    """
    combined = "\n---\n".join(reviews_list[:MAX_REVIEWS_TO_LLM])

    system_prompt = """
You are a product review analyst.
Extract the main pros and cons from customer reviews.
Return ONLY in this exact format, nothing else:

PROS:
- [pro 1]
- [pro 2]
- [pro 3]

CONS:
- [con 1]
- [con 2]
- [con 3]
""".strip()

    user_message = f"""
Reviews for {product_name}:

{combined}

Extract the top pros and cons (max 5 each) based on what customers mention most.
""".strip()

    raw_output = _call_llm(client, system_prompt, user_message, temperature=0.2)

    # ── Parse structured output ───────────────────────────────────────────
    pros, cons = [], []
    current_section = None
    for line in raw_output.split("\n"):
        line = line.strip()
        if "PROS:" in line.upper():
            current_section = "pros"
        elif "CONS:" in line.upper():
            current_section = "cons"
        elif line.startswith("-") and current_section == "pros":
            pros.append(line[1:].strip())
        elif line.startswith("-") and current_section == "cons":
            cons.append(line[1:].strip())

    return {"pros": pros, "cons": cons, "raw": raw_output}


def answer_question(
    client: Groq,
    question: str,
    reviews_list: list[str],
    product_name: str = "this product",
) -> str:
    """
    Ask the LLM to answer a specific user question using the reviews as context.
    Prompt preserved from the original notebook.
    """
    combined = "\n---\n".join(reviews_list[:MAX_REVIEWS_TO_LLM])

    system_prompt = """
You are a helpful and concise product advisor.
Answer the user's question about the product based ONLY on the provided reviews.
If the information is not available in the reviews, state that you don't know.
""".strip()

    user_message = f"""
Reviews for {product_name}:

{combined}

Question: {question}

Answer concisely:
""".strip()

    return _call_llm(client, system_prompt, user_message, temperature=0.1)


# ─────────────────────────────────────────────────────────────────────────────
# Streamlit UI
# ─────────────────────────────────────────────────────────────────────────────

def render_header() -> None:
    st.title("🛍️ AI Product Advisor")
    st.caption(
        "Powered by **ChromaDB** · **SentenceTransformers** · **Groq LLaMA-3.3-70B**"
    )
    st.divider()


def render_api_key_input() -> str | None:
    """
    Return the Groq API key from the environment or a sidebar text input.
    Returns None if neither source provides a key.
    """
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key

    with st.sidebar:
        st.header("⚙️ Configuration")
        key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_…",
            help="Get your free key at https://console.groq.com",
        )
        st.caption(
            "You can also set `GROQ_API_KEY` in a `.env` file "
            "to avoid entering it every session."
        )
    return key or None


def render_sidebar_info(collection: chromadb.Collection) -> None:
    """Display collection stats and how-to guide in the sidebar."""
    with st.sidebar:
        st.divider()
        st.header("📊 Vector Store")
        count = collection.count()
        st.metric("Reviews indexed", f"{count:,}")
        st.caption(f"Collection: `{COLLECTION_NAME}`")
        st.caption(f"Embedding model: `{EMBEDDING_MODEL}`")
        st.caption(f"LLM: `{LLM_MODEL}`")

        st.divider()
        st.header("ℹ️ How to use")
        st.markdown(
            """
1. Type a **product or topic** to search (e.g. *coffee*, *dog food*).
2. Optionally add a **specific question** you want answered.
3. Click **Analyse Reviews**.
4. The AI will retrieve the most relevant reviews and provide:
   - 📝 **Summary**
   - ✅ **Pros & Cons**
   - 💬 **Direct answer** (if you asked a question)
"""
        )


def render_results(
    product_query: str,
    reviews: list[dict],
    summary: str,
    pros_cons: dict,
    answer: str | None,
    elapsed: float,
) -> None:
    """Render the full analysis result in the main area."""

    st.success(
        f"✅ Analysis complete in **{elapsed:.1f}s** — "
        f"based on **{len(reviews)}** semantically similar reviews."
    )

    # ── Summary ───────────────────────────────────────────────────────────
    st.subheader("📝 Summary")
    st.info(summary)

    # ── Pros & Cons ───────────────────────────────────────────────────────
    col_pros, col_cons = st.columns(2)

    with col_pros:
        st.subheader("✅ Pros")
        if pros_cons["pros"]:
            for pro in pros_cons["pros"]:
                st.markdown(f"- {pro}")
        else:
            st.caption("No pros extracted.")

    with col_cons:
        st.subheader("❌ Cons")
        if pros_cons["cons"]:
            for con in pros_cons["cons"]:
                st.markdown(f"- {con}")
        else:
            st.caption("No cons extracted.")

    # ── Answer to specific question ───────────────────────────────────────
    if answer:
        st.divider()
        st.subheader("💬 Answer to Your Question")
        st.success(answer)

    # ── Retrieved reviews expander ────────────────────────────────────────
    with st.expander(f"🔍 View {len(reviews)} retrieved reviews", expanded=False):
        for i, r in enumerate(reviews, start=1):
            sentiment_badge = ""
            if r.get("sentiment"):
                colour = {
                    "positive": "🟢",
                    "negative": "🔴",
                    "neutral":  "🟡",
                }.get(r["sentiment"].lower(), "⚪")
                sentiment_badge = f" {colour} *{r['sentiment']}*"

            st.markdown(
                f"**#{i}**{sentiment_badge} — "
                f"<small>cosine distance: `{r['distance']}`</small>",
                unsafe_allow_html=True,
            )
            st.markdown(f"> {r['text'][:400]}{'…' if len(r['text']) > 400 else ''}")
            st.divider()


# ── Main app ──────────────────────────────────────────────────────────────────

def main() -> None:
    render_header()

    # ── API key ───────────────────────────────────────────────────────────
    api_key = render_api_key_input()
    if not api_key:
        st.warning(
            "🔑 Please enter your **Groq API key** in the sidebar to get started."
        )
        st.stop()

    # ── Load ChromaDB collection ──────────────────────────────────────────
    try:
        collection = load_chroma_collection()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    # ── Sidebar info ──────────────────────────────────────────────────────
    render_sidebar_info(collection)

    # ── Load embedding model ──────────────────────────────────────────────
    embedding_model = load_embedding_model()

    # ── Query form ────────────────────────────────────────────────────────
    st.subheader("🔎 What would you like to research?")

    product_query = st.text_input(
        "Product / topic",
        placeholder="e.g.  coffee,  dog food,  chocolate bars …",
        help="Enter any product name or keyword. The app retrieves the most "
             "relevant reviews from the vector store.",
    )

    user_question = st.text_input(
        "Specific question  (optional)",
        placeholder="e.g.  Is this worth buying for daily use?",
        help="If provided, the AI will answer this question using the retrieved reviews.",
    )

    analyse_btn = st.button("🚀 Analyse Reviews", type="primary", use_container_width=True)

    # ── Run pipeline on button click ──────────────────────────────────────
    if analyse_btn:
        if not product_query.strip():
            st.warning("⚠️ Please enter a product or topic to search for.")
            st.stop()

        with st.spinner("🔍 Retrieving relevant reviews…"):
            reviews = retrieve_reviews(product_query, collection, embedding_model)
        
        # Fixed indentation for the following block
        model, tfidf, encoder = load_sentiment_assets()

        for r in reviews:
            predicted = predict_sentiment(
                r["text"],
                model,
                tfidf,
                encoder
            )
            r["predicted_sentiment"] = predicted

        if not reviews:
            st.error(
                "No reviews found. The vector store may be empty — "
                "please run `python ingest.py` first."
            )
            st.stop()

        # ── Build Groq client ─────────────────────────────────────────────
        groq_client = Groq(api_key=api_key)
        review_texts = [r["text"] for r in reviews]

        t_start = time.time()

        # ── Step 1: Summarise ─────────────────────────────────────────────
        with st.spinner("📝 Generating summary…"):
            try:
                summary = summarize_reviews(groq_client, review_texts, product_query)
            except RuntimeError as e:
                st.error(str(e))
                st.stop()

        # ── Step 2: Pros & Cons ───────────────────────────────────────────
        with st.spinner("⚖️ Extracting pros & cons…"):
            try:
                pros_cons = extract_pros_cons(groq_client, review_texts, product_query)
            except RuntimeError as e:
                st.error(str(e))
                st.stop()

        # ── Step 3: Answer user question (optional) ───────────────────────
        answer: str | None = None
        if user_question.strip():
            with st.spinner("💬 Answering your question…"):
                try:
                    answer = answer_question(
                        groq_client,
                        user_question,
                        review_texts,
                        product_query,
                    )
                except RuntimeError as e:
                    st.error(str(e))
                    st.stop()

        elapsed = time.time() - t_start

        # ── Render results ────────────────────────────────────────────────
        render_results(
            product_query=product_query,
            reviews=reviews,
            summary=summary,
            pros_cons=pros_cons,
            answer=answer,
            elapsed=elapsed,
        )


if __name__ == "__main__":
    main()
    