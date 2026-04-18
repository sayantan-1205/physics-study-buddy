# Physics Study Buddy — Agentic AI Capstone Project

A 24/7 AI-powered physics assistant for B.Tech students, built using LangGraph, ChromaDB, Groq LLaMA3, and Streamlit.

---

## 📌 Problem Statement
B.Tech students struggle to get physics help outside classroom hours. This AI agent answers questions from a verified knowledge base — covering 12 major physics topics — without hallucinating formulas or facts.

---

## 🚀 Features
- 📖 RAG-based knowledge retrieval using ChromaDB (12 physics topics)
- 🧠 Multi-turn conversation memory using LangGraph MemorySaver
- 🔢 Built-in physics calculator for math expressions
- ✅ Self-reflection eval node — retries if faithfulness score < 0.7
- 🌐 Clean Streamlit UI with source attribution

---

## 🛠️ Tech Stack
| Component | Technology |
|---|---|
| LLM | Groq LLaMA 3.1 8B Instant |
| Orchestration | LangGraph StateGraph |
| Vector Database | ChromaDB |
| Embeddings | all-MiniLM-L6-v2 |
| Memory | LangGraph MemorySaver |
| UI | Streamlit |

---

## ⚙️ Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/sayantan-1205/physics-study-buddy.git
cd physics-study-buddy
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Groq API key
Create a `.env` file in the project folder:

GROQ_API_KEY=your_groq_api_key_here

Get a free API key at: https://console.groq.com

### 5. Run the app
```bash
streamlit run capstone_streamlit.py
```
