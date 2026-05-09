# 🛍️ Smart Product Advisor — RAG + Sentiment Analysis + LLMs

An AI-powered product review analysis system that combines:

* Machine Learning
* Deep Learning
* Semantic Search
* Retrieval-Augmented Generation (RAG)
* Large Language Models (LLMs)

to help users understand customer opinions and make smarter purchasing decisions.

---

# 🚀 Features

## ✅ Sentiment Analysis

Built and compared multiple ML/DL models for review classification:

### Machine Learning Models

* Logistic Regression
* Linear SVM
* Random Forest
* XGBoost

### Deep Learning Models

* LSTM
* GRU
* CNN
* BiLSTM

---

## 🧠 Semantic Retrieval

Implemented semantic search using:

* SentenceTransformers (`all-MiniLM-L6-v2`)
* ChromaDB Vector Database

The system retrieves the most semantically relevant customer reviews based on the user's query.

---

## 🤖 LLM-Powered Product Advisor

Integrated Groq + Llama 3.3 70B to:

* Summarize customer opinions
* Extract pros & cons
* Answer product-related questions
* Generate intelligent review insights

---

# 🏗️ Architecture

User Query
↓
Semantic Retrieval (ChromaDB + Embeddings)
↓
Relevant Reviews
↓
Sentiment Prediction (ML Model)
↓
LLM Reasoning (Groq Llama 3.3)
↓
AI Product Advisor Response

---

# 🛠️ Tech Stack

## NLP & ML

* Scikit-learn
* XGBoost
* NLTK
* TF-IDF

## Deep Learning

* TensorFlow / Keras

## Embeddings & RAG

* SentenceTransformers
* ChromaDB

## LLM

* Groq API
* Llama-3.3-70b-versatile

## Frontend

* Streamlit

---

# 📂 Project Structure

```bash
.
├── app.py
├── ingest.py
├── clean_reviews.csv
├── best_ml_model.pkl
├── tfidf_vectorizer.pkl
├── label_encoder.pkl
├── chroma_db/
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

## 1 — Clone the repository

```bash
git clone https://github.com/naira404/Smart-Product-Advisor-RAG.git

cd Smart-Product-Advisor-RAG
```

---

## 2 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## 3 — Add your Groq API key

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

---

## 4 — Build the vector database (run once)

```bash
python ingest.py
```

This step:

* Generates embeddings
* Stores reviews inside ChromaDB
* Builds the retrieval layer

---

## 5 — Launch the application

```bash
streamlit run app.py
```

---

# 📊 Dataset

Amazon Product Reviews Dataset from Kaggle.

Includes:

* Review text
* Review summaries
* Product IDs
* User IDs
* Ratings
* Helpfulness scores

---

# 🔍 Example Use Cases

* “Is this coffee good for daily use?”
* “What are the main complaints about this product?”
* “Would customers recommend this as a gift?”
* “Summarize customer opinions about this product”

---

# 📈 Future Improvements

* Hybrid Retrieval
* Reranking
* Fine-tuned LLMs
* Recommendation System
* Conversational Memory
* Deployment on HuggingFace / Render / AWS

---

# 👨‍💻 Author
Eman Hesham
Doha Sayed
Karima Mahmoud
Fatma Salah
Fatma Abdallah
Noran Ali
Naira Ibrahim
Donia Wael



AI / NLP / RAG Enthusiast
