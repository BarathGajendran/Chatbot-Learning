# 🧠 TechMentor AI

A professional AI-powered technical mentor chatbot built with **Streamlit** and **Google Gemini 2.5 Flash**.

---

## 🚀 Quick Setup

### 1. Clone / Download the project files
Place `app.py`, `requirements.txt`, and `.env` in the same folder.

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your API key
Edit `.env` and paste your Gemini API key:
```
GEMINI_API_KEY=AIza...your_key_here
```
Get a free key at: https://aistudio.google.com/app/apikey

### 5. Run the application
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## ✨ Features

| Feature | Details |
|---|---|
| 💬 Chat Interface | ChatGPT-style with user/bot bubbles |
| 🧠 AI Model | Gemini 2.5 Flash with persistent session |
| 📌 Structured Answers | Definition → Key Points → Example |
| 💾 Export | Download as TXT or PDF |
| 📊 Stats | Live message count and session time |
| 🔑 API Config | Enter key directly in sidebar (no restart needed) |

## 🎯 Special Commands

- **`Teach Me [topic]`** — Full tutorial from scratch with exercises
- **`Build a Project [idea]`** — Architecture, tech stack, and roadmap
- **`Interview Mode`** — Mock technical interview with scoring

---

## 📁 Project Structure

```
techmentor-ai/
├── app.py            # Main Streamlit application
├── requirements.txt  # Python dependencies
├── .env              # API key configuration
└── README.md         # This file
```

---

## 🛠 Tech Stack

- **Python 3.9+**
- **Streamlit** — UI framework
- **google-genai** — Gemini API client
- **fpdf2** — PDF export
- **python-dotenv** — Environment variables
