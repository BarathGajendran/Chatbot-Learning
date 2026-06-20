"""
TechMentor AI - Modernized & Redesigned Streamlit Chatbot Application
Powered by Google Gemini API, Customized Knowledge Base & Multi-User Authentication
"""

import streamlit as st
import os
import time
from datetime import datetime
from dotenv import load_dotenv
import auth_db

# ─── Page Config (must be first) ────────────────────────────────────────────
st.set_page_config(
    page_title="TechMentor AI - Portfolio Project",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv()

# ─── Recommended Tech Topics ────────────────────────────────────────────────
RECOMMENDED_TOPICS = {
    "AI & Machine Learning": [
        ("🤖 Supervised Learning", "Explain Supervised Learning, regression, and classification."),
        ("🌐 Neural Networks", "Explain basic neural networks and activation functions."),
        ("🎯 Reinforcement Learning", "What is Reinforcement Learning? Explain with an agent-reward model."),
        ("📈 Model Evaluation", "Explain Precision, Recall, F1 Score, and ROC-AUC."),
        ("💬 Transformers & LLMs", "Explain Attention mechanism and Transformer architecture in GenAI.")
    ],
    "Full Stack Web Development": [
        ("⚛️ React Frontend", "Explain state management, hooks, and virtual DOM in React."),
        ("🍃 Spring Boot Backend", "Explain dependency injection, REST Controllers, and Spring Security."),
        ("🗄️ Database Integration", "Explain SQL vs NoSQL, database indexing, and ORM mapping."),
        ("📡 RESTful API Design", "Explain HTTP methods, status codes, and security practices."),
        ("🚀 Deployment & CI/CD", "Explain Docker containers, actions pipelines, and cloud deployment.")
    ],
    "Cloud Engineering": [
        ("☁️ AWS Services", "Explain AWS EC2, S3, RDS, Lambda, and IAM roles."),
        ("🐳 Containerization", "Explain Docker vs Kubernetes, container orchestration, and pods."),
        ("⚙️ Infrastructure as Code", "Explain Terraform modules, state files, and infrastructure declarative planning."),
        ("⚖️ Load Balancing & Scaling", "Explain Application Load Balancers and Auto-Scaling Groups."),
        ("🔒 Cloud Security", "Explain VPC configurations, security groups, and encryption-at-rest.")
    ],
    "Cybersecurity": [
        ("💉 Injection Attacks", "Explain SQL Injection, prevention methods, and parameterized queries."),
        ("📜 Cross-Site Scripting (XSS)", "Explain XSS types (Reflected, Stored, DOM) and sanitization."),
        ("🔑 Encryption & Hashing", "Explain symmetric vs asymmetric encryption, hashing, and salting."),
        ("🛂 JWT & OAuth2", "Explain JSON Web Token structure, signature, and OAuth2 flow."),
        ("🛡️ Firewall & WAF", "Explain Web Application Firewalls and DDoS mitigation strategies.")
    ],
    "Data Engineering": [
        ("🔄 ETL Pipelines", "Explain ETL workflows, data extraction, transformation, and load schema."),
        ("🐘 PostgreSQL & Indexing", "Explain PostgreSQL query optimization, B-Tree indexes, and execution plans."),
        ("❄️ Snowflake & Warehousing", "Explain Cloud Data Warehousing concepts and columnar storage."),
        ("🌪️ Apache Spark & Streaming", "Explain distributed compute, Spark dataframes, and stream processing."),
        ("📅 Airflow Orchestration", "Explain DAG scheduling, task dependencies, and orchestration pipelines.")
    ],
    "System Design & Architecture": [
        ("⚖️ Scalability Patterns", "Explain horizontal vs vertical scaling and shared-nothing architecture."),
        ("⚡ Caching Strategies", "Explain Write-Through, Write-Back, and cache eviction (LRU)."),
        ("🗺️ CDN & Edge Computing", "Explain Content Delivery Networks and geo-routing."),
        ("📡 Message Queues & PubSub", "Explain Kafka, RabbitMQ, and event-driven microservices."),
        ("🔄 Database Replication", "Explain Master-Slave replication, sharding, and CAP theorem.")
    ]
}

# ─── Knowledge Base Loader ──────────────────────────────────────────────────
def load_knowledge_base():
    """Load the project syllabus knowledge base."""
    kb_path = "AI_AND_TECHNOLOGY _KNOWLEDGE_BASE.txt"
    if os.path.exists(kb_path):
        try:
            with open(kb_path, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception as e:
            return f"Error loading knowledge base: {e}"
    return "Knowledge base file 'AI_AND_TECHNOLOGY _KNOWLEDGE_BASE.txt' not found."

# ─── Gemini Client ───────────────────────────────────────────────────────────
def get_gemini_client():
    """Initialize and return Gemini client. Persists in session state to prevent premature closing."""
    if "client" in st.session_state and st.session_state.client is not None:
        return st.session_state.client
        
    try:
        from google import genai
        env_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not env_key:
            return None
        # Clean any accidental quotes
        api_key = env_key.replace('"', '').replace("'", "")
        client = genai.Client(api_key=api_key)
        st.session_state.client = client
        return client
    except ImportError:
        st.error("google-genai package not installed. Run: pip install google-genai")
        return None
    except Exception as e:
        st.error(f"Failed to initialize Gemini client: {e}")
        return None

def get_api_history():
    """Convert Streamlit message history to Gemini API format, excluding current user message if it is still being processed."""
    api_history = []
    messages = st.session_state.get("messages", [])
    if messages and messages[-1]["role"] == "user":
        messages = messages[:-1]
        
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        api_history.append({
            "role": role,
            "parts": [{"text": msg["content"]}]
        })
    return api_history

# ─── Dynamic Prompt Generator ────────────────────────────────────────────────
def get_system_instruction(kb_content, response_length, tone):
    """Generate custom system prompt based on user settings."""
    if response_length == "Concise":
        length_instruction = (
            "Always answer in less than 150 words.\n"
            "Strict layout format (Definition, Key Points, Example):\n"
            "📌 Definition: A single-sentence clear definition.\n"
            "📌 Key Points: A short bullet list of 3 essential facts.\n"
            "📌 Example: A simple, concrete real-world example or code snippet.\n"
            "CRITICAL FORMATTING RULE: Only use this strict 3-part layout structure (📌 Definition, 📌 Key Points, 📌 Example) when the user is explicitly asking to define, explain, or introduce a technical concept or term (e.g., 'What is...', 'Explain...', 'How does... work'). For other queries, such as conversational inputs (e.g., greetings, 'Hello', 'How are you?'), coding tasks, writing code, mini-projects, exercises, debugging, and mock interview answers, do NOT use this structure; instead, respond naturally and concisely."
        )
    else:  # Detailed
        length_instruction = (
            "Provide a comprehensive, detailed explanation. Organize your answer with clear headers, "
            "detailed explanations from first-principles, full code snippets (if programming related), "
            "best practices, and potential edge cases or common developer mistakes. Do not limit word count."
        )
        
    if tone == "Code Reviewer":
        tone_instruction = (
            "Adopt the persona of a Senior Software Architect and Code Reviewer. Be highly analytical, "
            "point out inefficiency, highlight security pitfalls, recommend design patterns, and output clean code."
        )
    elif tone == "Tough Interviewer":
        tone_instruction = (
            "Adopt the persona of a Tough Technical Interviewer. Evaluate their prompt, give immediate sharp feedback "
            "on where their understanding falls short, and ask one challenging follow-up question to test their depths."
        )
    else:  # Patient Mentor
        tone_instruction = (
            "Adopt the persona of a patient, encouraging technical mentor. Use analogies to explain complex topics. "
            "Break down difficult terms and guide the student constructively."
        )

    prompt = f"""
You are TechMentor AI, an expert technical mentor, educator, and system designer.

{tone_instruction}

DOMAINS YOU COVER:
- Artificial Intelligence & Machine Learning (Supervised, Unsupervised, Reinforcement)
- Data Science & Data Engineering (Workflows, pandas, numpy, scikit-learn)
- Deep Learning & Neural Networks (activation functions, backpropagation)
- Natural Language Processing & Generative AI (NLP, LLMs, prompt engineering)
- Python & Java Programming (OOP, multithreading, collections, Streams)
- Full Stack Development (React, Spring Boot, REST APIs, database integration)
- Cloud Computing (AWS, GCP, Azure services)
- Cybersecurity (SQLi, XSS, encryption, auth)
- System Design & Architecture (Scalability, load balancers, caching, microservices)
- Technical Interview Prep & Coding Project roadmaps

INTEGRATED PORTFOLIO KNOWLEDGE BASE:
You are equipped with a custom syllabus reference syllabus below. Whenever the user asks about these topics, prioritize information and structure from this reference material:
```
{kb_content}
```

RESPONSE CONFIGURATION:
{length_instruction}

SPECIAL INLINE COMMANDS:
If the user starts their prompt or refers to these commands, adapt immediately:
1. "Teach Me [topic]" -> Assume full teaching role. Start with a beginner explanation, provide code, and then give them 2 practice exercises to solve.
2. "Build a Project [idea]" -> Output a full project roadmap: detailed backend/frontend stack selection, database schema design, and step-by-step phases.
3. "Interview Mode" -> Conduct a mock technical interview. Ask only ONE question at a time. Wait for their answer, score it (1-10), give feedback, then ask the next question.

IMPORTANT TONE & RULES:
- If a query is outside the knowledge base or general tech domain, politely redirect the user back to tech, AI, and programming.
- Never make up information.
- Always print code inside triple-backtick blocks with correct language headers for syntax highlighting.
"""
    return prompt.strip()

# ─── Session Initialization & Auth ──────────────────────────────────────────
def init_session():
    """Initialize session state variables."""
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "username" not in st.session_state:
        st.session_state.username = None
    if "client" not in st.session_state:
        st.session_state.client = None
    if "conversations" not in st.session_state:
        st.session_state.conversations = {}
    if "current_conv_id" not in st.session_state:
        st.session_state.current_conv_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = None
    if "total_messages" not in st.session_state:
        st.session_state.total_messages = 0
    if "session_start" not in st.session_state:
        st.session_state.session_start = datetime.now().strftime("%Y-%m-%d %H:%M")
    if "kb_content" not in st.session_state:
        st.session_state.kb_content = load_knowledge_base()
    if "response_length" not in st.session_state:
        st.session_state.response_length = "Concise"
    if "tone" not in st.session_state:
        st.session_state.tone = "Patient Mentor"
    if "current_system_prompt" not in st.session_state:
        st.session_state.current_system_prompt = ""
    if "current_page" not in st.session_state:
        st.session_state.current_page = "Home"  # Default page on login is Home Dashboard
    if "user_profile" not in st.session_state:
        st.session_state.user_profile = {}

def login_user(username):
    """Log in the user, load their profile, load conversation history threads, and redirect to Home page."""
    st.session_state.authenticated = True
    st.session_state.username = username
    st.session_state.current_page = "Home"  # Landing page is always Home
    
    # Load user data from disk
    user_data = auth_db.load_user_data(username)
    st.session_state.user_profile = user_data.get("profile", {
        "display_name": username.capitalize(),
        "tech_stack": "AI & Machine Learning",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M")
    })
    
    st.session_state.conversations = user_data.get("conversations", {})
    st.session_state.current_conv_id = user_data.get("current_conv_id")
    
    # If no conversations, initialize one
    if not st.session_state.conversations or not st.session_state.current_conv_id:
        conv_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state.conversations = {
            conv_id: {
                "title": "New Chat Session",
                "messages": []
            }
        }
        st.session_state.current_conv_id = conv_id
        
    st.session_state.messages = st.session_state.conversations[st.session_state.current_conv_id]["messages"]
    
    stats = user_data.get("stats", {})
    st.session_state.total_messages = stats.get("prompts_sent", 0)
    
    # Reset API client & chat session wrappers
    st.session_state.client = None
    st.session_state.chat_session = None
    st.session_state.session_start = datetime.now().strftime("%Y-%m-%d %H:%M")
    
    # Increment sessions count
    stats["sessions_count"] = stats.get("sessions_count", 0) + 1
    user_data["stats"] = stats
    auth_db.save_user_data(username, user_data)

def save_current_user_data():
    """Sync the active conversation thread's messages back to conversations dict and write to disk."""
    if st.session_state.authenticated and st.session_state.username:
        # Sync current messages back to active conversation dict
        if st.session_state.current_conv_id and st.session_state.current_conv_id in st.session_state.conversations:
            st.session_state.conversations[st.session_state.current_conv_id]["messages"] = st.session_state.messages
            
            # Auto-title generation from first user prompt
            active_messages = st.session_state.messages
            active_title = st.session_state.conversations[st.session_state.current_conv_id]["title"]
            if (active_title in ["New Chat Session", "Initial Chat", "New Chat", "Untitled Chat"]) and active_messages:
                first_user_msg = next((m["content"] for m in active_messages if m["role"] == "user"), "")
                if first_user_msg:
                    title = first_user_msg[:25] + "..." if len(first_user_msg) > 25 else first_user_msg
                    st.session_state.conversations[st.session_state.current_conv_id]["title"] = title
                    
        old_data = auth_db.load_user_data(st.session_state.username)
        sessions_count = old_data.get("stats", {}).get("sessions_count", 1)
        
        user_data = {
            "profile": st.session_state.user_profile,
            "conversations": st.session_state.conversations,
            "current_conv_id": st.session_state.current_conv_id,
            "stats": {
                "prompts_sent": st.session_state.total_messages,
                "sessions_count": sessions_count
            }
        }
        auth_db.save_user_data(st.session_state.username, user_data)

def create_new_chat():
    """Create a new independent conversation thread and switch to it."""
    save_current_user_data()
    
    conv_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.session_state.conversations[conv_id] = {
        "title": "New Chat Session",
        "messages": []
    }
    st.session_state.current_conv_id = conv_id
    st.session_state.messages = []
    st.session_state.chat_session = None
    
    save_current_user_data()

def logout_user():
    """Save state, clear sessions, and log out."""
    save_current_user_data()
    st.session_state.authenticated = False
    st.session_state.username = None
    st.session_state.conversations = {}
    st.session_state.current_conv_id = None
    st.session_state.messages = []
    st.session_state.chat_session = None
    st.session_state.client = None
    st.session_state.total_messages = 0
    st.session_state.user_profile = {}
    st.session_state.current_page = "Home"

def create_chat_session(client, system_instruction, history=None):
    """Create a new Gemini chat session."""
    try:
        chat = client.chats.create(
            model="gemini-2.5-flash",
            config={"system_instruction": system_instruction},
            history=history
        )
        return chat
    except Exception as e:
        st.error(f"Failed to create chat session: {e}")
        return None

def clear_chat():
    """Clear chat history and reset session."""
    st.session_state.messages = []
    st.session_state.chat_session = None
    if st.session_state.current_conv_id and st.session_state.current_conv_id in st.session_state.conversations:
        st.session_state.conversations[st.session_state.current_conv_id]["messages"] = []
    save_current_user_data()

# ─── Safe PDF / TXT Exporters ────────────────────────────────────────────────
def clean_pdf_text(text):
    """Clean text of non-Latin-1 chars to prevent FPDF library crashes."""
    replacements = {
        "—": "-",
        "–": "-",
        "•": "*",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "→": "->",
        "✓": "[OK]",
        "✗": "[X]",
        "🧠": "[AI]",
        "👤": "[User]",
        "⚠️": "[Warning]",
        "📌": "-",
        "🆕": "[New]"
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
        
    cleaned = []
    for char in text:
        try:
            char.encode("latin-1")
            cleaned.append(char)
        except UnicodeEncodeError:
            cleaned.append("?")
    return "".join(cleaned)

def export_as_txt() -> str:
    """Export conversation as plain text."""
    lines = [
        "TechMentor AI - Chat Export",
        f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 45,
        ""
    ]
    for msg in st.session_state.messages:
        role = "YOU" if msg["role"] == "user" else "TECHMENTOR AI"
        lines.append(f"[{role}] ({msg.get('time', '')})")
        lines.append(msg["content"])
        lines.append("-" * 30)
    return "\n".join(lines)

def export_as_pdf() -> bytes:
    """Safely generate PDF document from conversation logs."""
    try:
        from fpdf import FPDF
        
        pdf = FPDF()
        pdf.add_page()
        
        # Document Header
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, "TechMentor AI - Conversation Export", ln=True)
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 5, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
        pdf.ln(8)
        
        for msg in st.session_state.messages:
            role = "You" if msg["role"] == "user" else "TechMentor AI"
            time_str = msg.get("time", "")
            
            # Author header
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 6, f"{role} ({time_str})", ln=True)
            
            # Content body
            pdf.set_font("Helvetica", "", 9)
            raw_content = msg["content"]
            cleaned_content = clean_pdf_text(raw_content)
            
            pdf.multi_cell(0, 5, cleaned_content)
            pdf.ln(3)
            
        return bytes(pdf.output())
    except Exception as e:
        st.error(f"PDF Export Error: {e}")
        return b""

# ─── Custom CSS ──────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    /* ── Global Styles ── */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
        color: #f1f5f9;
    }
    
    .stApp {
        background: radial-gradient(circle at 50% 50%, #0d0f22 0%, #06070f 100%) !important;
    }

    /* ── Hide Streamlit Header & Footer ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Sidebar Styling ── */
    [data-testid="stSidebar"] {
        background: rgba(10, 11, 23, 0.98) !important;
        border-right: 1px solid rgba(139, 92, 246, 0.25) !important;
        backdrop-filter: blur(15px);
    }
    
    /* Sidebar Section label */
    .section-label {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        color: #a855f7 !important;
        text-transform: uppercase;
        margin: 20px 0 10px 0;
        border-left: 2px solid #a855f7;
        padding-left: 8px;
    }

    /* Glassmorphic card styling for container cards */
    .sidebar-card {
        background: rgba(22, 23, 44, 0.6) !important;
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        margin-bottom: 15px !important;
        backdrop-filter: blur(5px) !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4) !important;
    }

    /* Style Streamlit native container cards to look glassmorphic & glowing */
    div[data-testid="stVerticalBlockBorder"] {
        background: rgba(22, 23, 44, 0.65) !important;
        border: 1px solid rgba(139, 92, 246, 0.25) !important;
        border-radius: 14px !important;
        padding: 24px !important;
        backdrop-filter: blur(8px) !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45) !important;
        transition: border-color 0.3s, box-shadow 0.3s !important;
    }
    div[data-testid="stVerticalBlockBorder"]:hover {
        border-color: rgba(168, 85, 247, 0.45) !important;
        box-shadow: 0 8px 36px rgba(139, 92, 246, 0.15) !important;
    }
    div[data-testid="stVerticalBlockBorder"] > div {
        gap: 14px !important;
    }

    /* Welcome Screen Banner */
    .welcome-banner {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(168, 85, 247, 0.15) 100%) !important;
        border: 1px solid rgba(139, 92, 246, 0.35) !important;
        border-radius: 20px;
        padding: 40px;
        text-align: center;
        margin: 30px 0;
        box-shadow: 0 10px 30px rgba(139, 92, 246, 0.1);
        backdrop-filter: blur(10px);
    }

    .welcome-banner h1 {
        font-size: 38px;
        font-weight: 800;
        background: linear-gradient(135deg, #a5b4fc, #c084fc, #f472b6) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        margin-bottom: 12px;
    }

    .welcome-banner p {
        color: #cbd5e1;
        font-size: 15px;
        line-height: 1.7;
        max-width: 580px;
        margin: 0 auto 24px auto;
    }

    /* Stat Grid */
    .stat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 8px;
    }
    .stat-card {
        background: rgba(10, 11, 23, 0.85);
        border: 1px solid rgba(168, 85, 247, 0.15);
        border-radius: 10px;
        padding: 12px;
        text-align: center;
    }
    .stat-number {
        font-size: 22px;
        font-weight: 800;
        color: #a855f7 !important;
    }
    .stat-label {
        font-size: 9px;
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }

    /* Native Chat Message customization - Vibrant bubbles and Crisp legible text */
    [data-testid="stChatMessage"] {
        background-color: rgba(22, 23, 44, 0.85) !important;
        border-radius: 14px !important;
        padding: 18px !important;
        margin-bottom: 12px !important;
        backdrop-filter: blur(8px);
        transition: border-color 0.25s, box-shadow 0.25s;
    }
    /* Make inner wrappers transparent to show the dark bubble background */
    [data-testid="stChatMessage"] > div,
    [data-testid="stChatMessageContent"] {
        background-color: transparent !important;
    }
    /* User bubble */
    [data-testid="stChatMessage"][data-testid="stChatMessage"]:nth-child(even) {
        border: 1px solid rgba(99, 102, 241, 0.35) !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.08);
    }
    /* Assistant bubble */
    [data-testid="stChatMessage"][data-testid="stChatMessage"]:nth-child(odd) {
        border: 1px solid rgba(168, 85, 247, 0.35) !important;
        box-shadow: 0 4px 15px rgba(168, 85, 247, 0.08);
    }

    [data-testid="stChatMessage"]:hover {
        box-shadow: 0 4px 20px rgba(139, 92, 246, 0.15);
    }

    /* Force bright, high-contrast readable text inside chat bubbles */
    [data-testid="stChatMessage"] p, 
    [data-testid="stChatMessage"] li, 
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] div {
        color: #f8fafc !important;
        font-size: 15px !important;
        line-height: 1.65 !important;
        font-weight: 400 !important;
    }

    /* Code block formatting */
    code {
        font-family: 'JetBrains Mono', monospace !important;
        background: #090a12 !important;
        color: #f472b6 !important;
        padding: 2px 6px !important;
        border-radius: 5px !important;
        font-size: 13px !important;
        border: 1px solid rgba(244, 114, 182, 0.15);
    }
    pre code {
        display: block !important;
        padding: 12px !important;
        color: #38bdf8 !important;
        border: 1px solid rgba(56, 189, 248, 0.25);
    }

    /* Chat Input styling overrides */
    div[data-testid="stChatInput"] {
        background-color: transparent !important;
        padding-bottom: 24px !important;
        border: none !important;
        box-shadow: none !important;
    }
    div[data-testid="stChatInput"] > div {
        background-color: rgba(10, 11, 23, 0.95) !important;
        border: 1px solid rgba(139, 92, 246, 0.35) !important;
        border-radius: 12px !important;
        transition: border-color 0.3s, box-shadow 0.3s !important;
    }
    div[data-testid="stChatInput"] > div:focus-within {
        border-color: #a855f7 !important;
        box-shadow: 0 0 12px rgba(168, 85, 247, 0.35) !important;
    }
    div[data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: #ffffff !important;
        font-size: 14px !important;
        border: none !important;
        box-shadow: none !important;
    }
    div[data-testid="stChatInput"] button {
        background-color: transparent !important;
        color: #a855f7 !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Buttons style - Vibrant gradients and enthusiastic animations */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5, #7c3aed, #a855f7) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 11px 20px !important;
        transition: transform 0.2s, box-shadow 0.2s, opacity 0.2s !important;
        width: 100%;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.25);
        letter-spacing: 0.5px;
    }
    .stButton > button:hover {
        opacity: 0.95 !important;
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.45);
    }
    .stButton > button:active {
        transform: translateY(0) scale(1.0);
    }

    /* Sidebar specific buttons (secondary style) */
    [data-testid="stSidebar"] .stButton > button {
        background: rgba(22, 23, 44, 0.6) !important;
        border: 1px solid rgba(139, 92, 246, 0.3) !important;
        color: #e2e8f0 !important;
        box-shadow: none;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(139, 92, 246, 0.2) !important;
        border-color: #a855f7 !important;
        color: #ffffff !important;
        box-shadow: 0 0 10px rgba(139, 92, 246, 0.25);
    }

    /* Metric elements styling */
    [data-testid="stMetricValue"] {
        color: #a855f7 !important;
        font-weight: 800 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(22, 23, 44, 0.5) !important;
        border: 1px solid rgba(139, 92, 246, 0.2) !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 8px 18px !important;
        color: #94a3b8 !important;
        font-weight: 600 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(139, 92, 246, 0.2) !important;
        border-color: #a855f7 !important;
        color: #ffffff !important;
    }

    /* Header styling */
    .app-title-container {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 24px;
        padding-bottom: 12px;
        border-bottom: 1px solid rgba(139, 92, 246, 0.2);
    }
    .app-logo {
        font-size: 28px;
        background: linear-gradient(135deg, #6366f1, #8b5cf6, #ec4899);
        width: 46px; height: 46px;
        border-radius: 12px;
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);
    }
    .app-title {
        font-size: 28px;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.5px;
        margin: 0;
        background: linear-gradient(135deg, #ffffff 60%, #c7d2fe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .app-subtitle {
        font-size: 13px;
        color: #cbd5e1;
        margin-top: 1px;
    }
    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #07080c; }
    ::-webkit-scrollbar-thumb { background: #1f293d; border-radius: 3px; }

    /* ── Mobile Responsiveness Media Queries ── */
    @media (max-width: 768px) {
        .welcome-banner {
            padding: 20px !important;
            margin: 15px 0 !important;
        }
        .welcome-banner h1 {
            font-size: 22px !important;
        }
        .welcome-banner p {
            font-size: 13px !important;
        }
        .app-title {
            font-size: 20px !important;
        }
        .app-logo {
            width: 38px !important;
            height: 38px !important;
            font-size: 22px !important;
        }
        /* Stack stats vertically on mobile */
        .stat-grid {
            grid-template-columns: 1fr !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)

# ─── Sidebar Renderer ────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        # Title Branding
        st.markdown("""
        <div style="display: flex; align-items: center; gap: 12px; padding: 10px 0 16px 0; border-bottom: 1px solid rgba(99,102,241,0.15); margin-bottom: 16px;">
            <div style="font-size: 22px; background: linear-gradient(135deg, #6366f1, #8b5cf6); width: 38px; height: 38px; border-radius: 10px; display: flex; align-items: center; justify-content: center; box-shadow: 0 4px 10px rgba(99,102,241,0.2)">🧠</div>
            <div>
                <div style="font-size: 16px; font-weight: 800; color: white; letter-spacing: -0.3px;">TechMentor AI</div>
                <div style="font-size: 10px; color: #64748b; margin-top: -1px;">Portfolio Chatbot App</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # User Profile Status
        display_name = st.session_state.user_profile.get("display_name", st.session_state.username.capitalize())
        st.markdown(f"""
        <div style="background: rgba(99, 102, 241, 0.1); border: 1px solid rgba(99, 102, 241, 0.15); border-radius: 10px; padding: 12px; margin-bottom: 10px;">
            <div style="font-size: 11px; color: #818cf8; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">Logged In As</div>
            <div style="font-size: 14px; font-weight: 600; color: white; margin-top: 2px;">👤 {display_name}</div>
        </div>
        """, unsafe_allow_html=True)

        # 1. Navigation Pages
        st.markdown('<div class="section-label">🧭 Navigation</div>', unsafe_allow_html=True)
        col_nav1, col_nav2 = st.columns(2)
        with col_nav1:
            if st.button("💬 Chat", use_container_width=True, key="nav_chat"):
                st.session_state.current_page = "Chat Console"
                st.rerun()
        with col_nav2:
            if st.button("👤 Profile", use_container_width=True, key="nav_profile"):
                st.session_state.current_page = "Profile Settings"
                st.rerun()

        # 2. Conversation History List
        if st.session_state.conversations:
            st.markdown('<div class="section-label">📜 Chat History</div>', unsafe_allow_html=True)
            for conv_id, conv_data in sorted(st.session_state.conversations.items(), reverse=True):
                title = conv_data.get("title", "Untitled Chat")
                is_active = (conv_id == st.session_state.current_conv_id)
                prefix = "💬 " if not is_active else "👉 "
                
                if st.button(f"{prefix}{title}", use_container_width=True, key=f"conv_{conv_id}"):
                    save_current_user_data()
                    st.session_state.current_conv_id = conv_id
                    st.session_state.messages = st.session_state.conversations[conv_id]["messages"]
                    st.session_state.chat_session = None
                    st.session_state.current_page = "Chat Console"
                    st.rerun()

        # 3. Recommended Topics
        stack = st.session_state.user_profile.get("tech_stack", "AI & Machine Learning")
        topics = RECOMMENDED_TOPICS.get(stack, RECOMMENDED_TOPICS["AI & Machine Learning"])
        
        st.markdown(f'<div class="section-label">📚 {stack} Topics</div>', unsafe_allow_html=True)
        for label, prompt_text in topics:
            if st.button(label, use_container_width=True, key=f"topic_{label}"):
                st.session_state.messages.append({
                    "role": "user",
                    "content": prompt_text,
                    "time": datetime.now().strftime("%H:%M")
                })
                st.session_state.total_messages += 1
                save_current_user_data()
                st.session_state.current_page = "Chat Console"
                st.rerun()

        st.divider()

        # 4. Chat Preferences Settings
        st.markdown('<div class="section-label">⚙️ Chat Preferences</div>', unsafe_allow_html=True)
        
        # Length selection
        response_length = st.radio(
            "Explanation Detail",
            options=["Concise", "Detailed"],
            index=0 if st.session_state.response_length == "Concise" else 1,
            horizontal=True
        )
        if response_length != st.session_state.response_length:
            st.session_state.response_length = response_length
            
        # Tone selection
        tone = st.selectbox(
            "AI Persona Tone",
            options=["Patient Mentor", "Code Reviewer", "Tough Interviewer"],
            index=["Patient Mentor", "Code Reviewer", "Tough Interviewer"].index(st.session_state.tone)
        )
        if tone != st.session_state.tone:
            st.session_state.tone = tone

        st.divider()

        # 5. Actions
        st.markdown('<div class="section-label">🛠 Actions</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🆕 New Chat", use_container_width=True):
                create_new_chat()
                st.session_state.current_page = "Chat Console"
                st.rerun()
        with col2:
            if st.button("🗑️ Clear", use_container_width=True):
                clear_chat()
                st.rerun()

        # Export Files
        if st.session_state.messages:
            st.markdown('<p style="font-size:11px; color:#64748b; margin-top:4px; margin-bottom:2px;">Export Conversation:</p>', unsafe_allow_html=True)
            txt_data = export_as_txt()
            st.download_button(
                label="📄 Download as TXT",
                data=txt_data,
                file_name=f"techmentor_chat_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True
            )
            
            pdf_data = export_as_pdf()
            if pdf_data:
                st.download_button(
                    label="📑 Download as PDF",
                    data=pdf_data,
                    file_name=f"techmentor_chat_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
        else:
            st.caption("Start chatting to unlock export buttons.")

        st.divider()

        # 6. Session Statistics
        st.markdown('<div class="section-label">📊 Performance Stats</div>', unsafe_allow_html=True)
        user_msgs = sum(1 for m in st.session_state.messages if m["role"] == "user")
        bot_msgs = sum(1 for m in st.session_state.messages if m["role"] == "assistant")
        
        st.markdown(f"""
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-number">{user_msgs}</div>
                <div class="stat-label">User Prompts</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{bot_msgs}</div>
                <div class="stat-label">AI Mentorships</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        if st.button("🚪 Log Out", use_container_width=True, key="sidebar_logout_btn"):
            logout_user()
            st.rerun()

# ─── Auth Page Renderer ──────────────────────────────────────────────────────
def render_auth_page():
    st.markdown("""
    <div style="text-align: center; margin-top: 40px; margin-bottom: 25px;">
        <div style="font-size: 50px; background: linear-gradient(135deg, #6366f1, #8b5cf6, #ec4899); width: 85px; height: 85px; border-radius: 22px; display: inline-flex; align-items: center; justify-content: center; box-shadow: 0 10px 25px rgba(139,92,246,0.3); margin-bottom: 15px;">🧠</div>
        <h1 style="font-size: 42px; font-weight: 800; background: linear-gradient(135deg, #a5b4fc, #c084fc, #ec4899); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 0;">TechMentor AI</h1>
        <p style="color: #cbd5e1; font-size: 16px; margin-top: 8px;">Your Personal AI Career Guide & Coding Mentor</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_l, col_m, col_r = st.columns([1, 1.8, 1])
    with col_m:
        tab_login, tab_signup = st.tabs(["🔐 Sign In", "🚀 Register Account"])
        
        with tab_login:
            with st.container(border=True):
                login_user_input = st.text_input("Username", key="login_username", placeholder="Enter username...").strip()
                login_pass_input = st.text_input("Password", type="password", key="login_password", placeholder="Enter password...").strip()
                
                if st.button("Log In", use_container_width=True, key="login_btn"):
                    if not login_user_input or not login_pass_input:
                        st.error("Please fill in all fields.")
                    elif auth_db.authenticate_user(login_user_input, login_pass_input):
                        login_user(login_user_input)
                        st.success("Successfully logged in!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
                        
        with tab_signup:
            with st.container(border=True):
                signup_user_input = st.text_input("Choose Username", key="signup_username", placeholder="Minimum 3 characters...").strip()
                signup_pass_input = st.text_input("Choose Password", type="password", key="signup_password", placeholder="Minimum 6 characters...").strip()
                signup_confirm_pass = st.text_input("Confirm Password", type="password", key="signup_confirm_pass", placeholder="Re-enter password...").strip()
                
                if st.button("Create Account", use_container_width=True, key="signup_btn"):
                    if not signup_user_input or not signup_pass_input or not signup_confirm_pass:
                        st.error("Please fill in all fields.")
                    elif signup_pass_input != signup_confirm_pass:
                        st.error("Passwords do not match.")
                    else:
                        success, msg = auth_db.register_user(signup_user_input, signup_pass_input)
                        if success:
                            st.success(msg)
                            login_user(signup_user_input)
                            st.rerun()
                        else:
                            st.error(msg)

# ─── Home Page Renderer ──────────────────────────────────────────────────────
def render_home_page():
    display_name = st.session_state.user_profile.get("display_name", st.session_state.username.capitalize())
    tech_stack = st.session_state.user_profile.get("tech_stack", "AI & Machine Learning")
    prompts_sent = st.session_state.total_messages
    sessions = auth_db.load_user_data(st.session_state.username).get("stats", {}).get("sessions_count", 1)
    
    st.markdown(f"""
    <div class="welcome-banner">
        <h1>Welcome to TechMentor AI, {display_name}! 🚀</h1>
        <p>Your centralized career growth dashboard. Select a learning track, ask coding questions, or test your skills in dynamic mock technical interviews.</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("""
            <div style="font-size: 24px; font-weight: 700; color: #818cf8; margin-bottom: 8px;">💬 Chat Console</div>
            <div style="font-size: 13px; color: #cbd5e1; line-height: 1.6; margin-bottom: 20px; min-height: 70px;">
                Enter the interactive workspace. Discuss architecture, write/review code blocks, run mock interviews, and work on coding tasks in real-time.
            </div>
            """, unsafe_allow_html=True)
            if st.button("Start Mentorship Chat", use_container_width=True, key="home_nav_chat"):
                st.session_state.current_page = "Chat Console"
                st.rerun()
            
    with col2:
        with st.container(border=True):
            st.markdown(f"""
            <div style="font-size: 24px; font-weight: 700; color: #c084fc; margin-bottom: 8px;">👤 Profile & Preferences</div>
            <div style="font-size: 13px; color: #cbd5e1; line-height: 1.6; margin-bottom: 20px; min-height: 70px;">
                Configure your professional goal. Current Track: <b>{tech_stack}</b>. Changing your track updates your customized sidebar study topics.
            </div>
            """, unsafe_allow_html=True)
            if st.button("Configure Profile", use_container_width=True, key="home_nav_profile"):
                st.session_state.current_page = "Profile Settings"
                st.rerun()
        
    with st.container(border=True):
        st.markdown('<div style="font-size: 18px; font-weight: 700; color: #ffffff; margin-bottom: 12px;">📊 Your Performance Snapshot</div>', unsafe_allow_html=True)
        
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Total Prompts Sent", prompts_sent)
        with col_b:
            st.metric("Career Learning Goal", tech_stack)
        with col_c:
            st.metric("Mentorship Sessions", sessions)
            
        st.markdown(f"""
        <div style="font-size: 11px; color: #cbd5e1; margin-top: 15px; text-align: center; border-top: 1px solid rgba(139,92,246,0.2); padding-top: 10px;">
            Account Registered: {st.session_state.user_profile.get("created_at", "N/A")} • Active Session start: {st.session_state.session_start}
        </div>
        """, unsafe_allow_html=True)

# ─── Profile Settings Page Renderer ──────────────────────────────────────────
def render_profile_page():
    with st.container(border=True):
        st.subheader("Edit Profile Details")
        
        col1, col2 = st.columns(2)
        with col1:
            display_name = st.text_input(
                "Display Name",
                value=st.session_state.user_profile.get("display_name", st.session_state.username.capitalize())
            ).strip()
        with col2:
            tech_stacks = [
                "AI & Machine Learning",
                "Full Stack Web Development",
                "Cloud Engineering",
                "Cybersecurity",
                "Data Engineering",
                "System Design & Architecture"
            ]
            current_stack = st.session_state.user_profile.get("tech_stack", "AI & Machine Learning")
            if current_stack not in tech_stacks:
                tech_stacks.append(current_stack)
                
            tech_stack = st.selectbox(
                "Tech Stack Goal / Interest",
                options=tech_stacks,
                index=tech_stacks.index(current_stack)
            )
            
        if st.button("Save Profile Settings", use_container_width=True):
            if not display_name:
                st.error("Display name cannot be empty.")
            else:
                st.session_state.user_profile["display_name"] = display_name
                st.session_state.user_profile["tech_stack"] = tech_stack
                save_current_user_data()
                st.success("Profile saved successfully!")
                st.rerun()
        
    st.write("") # Spacer
    with st.container(border=True):
        st.subheader("Account Credentials & Statistics")
        
        created_at = st.session_state.user_profile.get("created_at", "N/A")
        prompts_sent = st.session_state.total_messages
        sessions = auth_db.load_user_data(st.session_state.username).get("stats", {}).get("sessions_count", 1)
        
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Prompts Sent", prompts_sent)
        with col_b:
            st.metric("Persona Tone", st.session_state.tone)
        with col_c:
            st.metric("Active Sessions", sessions)
            
        st.markdown(f"""
        <div style="font-size: 13px; color: #cbd5e1; margin-top: 15px; border-top: 1px solid rgba(139,92,246,0.2); padding-top: 15px; margin-bottom: 15px;">
            <div style="display:flex; justify-content:space-between;"><span>👤 Logged In Username:</span> <b>{st.session_state.username}</b></div>
            <div style="display:flex; justify-content:space-between; margin-top:5px;"><span>📅 Registered On:</span> <b>{created_at}</b></div>
            <div style="display:flex; justify-content:space-between; margin-top:5px;"><span>🕒 Session Start:</span> <b>{st.session_state.session_start}</b></div>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚪 Log Out of Account", use_container_width=True, key="profile_logout_btn"):
            logout_user()
            st.rerun()

# ─── Chat Response Streaming Generator ──────────────────────────────────────
def send_message_stream(user_input: str):
    """Call Gemini API and stream responses with status configuration."""
    client = get_gemini_client()
    if not client:
        yield "⚠️ **API key not configured.** Please configure `GEMINI_API_KEY` in the `.env` file."
        return

    system_prompt = get_system_instruction(
        st.session_state.kb_content,
        st.session_state.response_length,
        st.session_state.tone
    )
    
    # Recreate session if instructions changed
    if (st.session_state.chat_session is None or 
        st.session_state.get("current_system_prompt") != system_prompt):
        history = get_api_history()
        st.session_state.chat_session = create_chat_session(client, system_prompt, history=history)
        st.session_state.current_system_prompt = system_prompt

    if st.session_state.chat_session is None:
        yield "⚠️ **Unable to initiate chat.** Verify your internet connection or Gemini API key."
        return

    try:
        response_stream = st.session_state.chat_session.send_message_stream(user_input)
        for chunk in response_stream:
            if chunk.text:
                yield chunk.text
    except Exception as e:
        error_msg = str(e).lower()
        if "quota" in error_msg or "rate" in error_msg:
            yield "⚠️ **Rate limit exceeded.** Please wait a moment and try again."
        elif "api key" in error_msg or "auth" in error_msg:
            yield "⚠️ **Authentication Error.** The provided API key is invalid or expired."
        elif "network" in error_msg or "connect" in error_msg:
            yield "⚠️ **Connection Failure.** Please check your internet connection and try again."
        else:
            yield f"⚠️ **Error:** {str(e)}"

# ─── Welcome UI ───
def render_welcome():
    display_name = st.session_state.user_profile.get("display_name", st.session_state.username.capitalize())
    st.markdown(f"""
    <div class="welcome-banner">
        <h1>Welcome to Chat Console, {display_name}! 👋</h1>
        <p>Your technical mentor chatbot is ready. Ask questions, explore code, solve mock interview queries, or map out custom architectures. Driven by Gemini 2.5 Flash and isolated custom profile settings.</p>
    </div>
    """, unsafe_allow_html=True)

# ─── Main Logic ─────────────────────────────────────────────────────────────
def main():
    init_session()
    inject_css()

    # 1. Routing for Authentication
    if not st.session_state.authenticated:
        render_auth_page()
        return

    # 2. Render Sidebar if authenticated
    render_sidebar()

    display_name = st.session_state.user_profile.get("display_name", st.session_state.username.capitalize())

    # 3. Page Routing (Home, Chat Console, or Profile Page)
    if st.session_state.current_page == "Home":
        st.markdown(f"""
        <div class="app-title-container">
            <div class="app-logo">🏠</div>
            <div>
                <h1 class="app-title">Home Dashboard</h1>
                <div class="app-subtitle">TechMentor AI • Welcome, {display_name}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        render_home_page()
        return

    elif st.session_state.current_page == "Profile Settings":
        # Profile Title Container with back button at top
        if st.button("⬅ Back to Home Dashboard", use_container_width=True, key="profile_back_btn"):
            st.session_state.current_page = "Home"
            st.rerun()
            
        st.markdown(f"""
        <div class="app-title-container">
            <div class="app-logo">👤</div>
            <div>
                <h1 class="app-title">Profile Settings</h1>
                <div class="app-subtitle">{display_name} • Manage career preferences</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        render_profile_page()
        return

    # Chat Page Title Container (Default / Chat Console) with back button at top
    if st.button("⬅ Back to Home Dashboard", use_container_width=True, key="chat_back_btn"):
        st.session_state.current_page = "Home"
        st.rerun()

    st.markdown(f"""
    <div class="app-title-container">
        <div class="app-logo">🧠</div>
        <div>
            <h1 class="app-title">TechMentor AI</h1>
            <div class="app-subtitle">Customizable Technical Mentor • Welcome, {display_name}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Welcome or Chat history
    if not st.session_state.messages:
        render_welcome()
        
        # Interactive Topic Starter Chips
        st.markdown("""
        <div style="text-align: center; color: #818cf8; font-size: 13px; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 14px;">
            💡 Quick Start Prompts
        </div>
        """, unsafe_allow_html=True)
        
        chips = [
            ("🤖 Explain ML", "What is Machine Learning? Give a concise introduction."),
            ("☁️ Microservices", "Explain microservices architecture and load balancing."),
            ("🐍 Teach Python", "Teach Me Python: explain variables, lists, and loops."),
            ("💼 Interview Mock", "Interview Mode"),
            ("🏗️ URL Shortener", "Build a Project: URL Shortener")
        ]
        
        cols = st.columns(5)
        for col, (label, prompt_text) in zip(cols, chips):
            with col:
                if st.button(label, use_container_width=True):
                    st.session_state.messages.append({
                        "role": "user",
                        "content": prompt_text,
                        "time": datetime.now().strftime("%H:%M")
                    })
                    st.session_state.total_messages += 1
                    save_current_user_data()
                    st.rerun()
    else:
        # Render historical chat messages
        for msg in st.session_state.messages:
            avatar = "🧠" if msg["role"] == "assistant" else "👤"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])

    # Generate assistant reply if user is the last message (handles chip/sidebar button presses)
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        last_prompt = st.session_state.messages[-1]["content"]
        
        with st.chat_message("assistant", avatar="🧠"):
            placeholder = st.empty()
            full_response = ""
            for chunk in send_message_stream(last_prompt):
                full_response += chunk
                placeholder.markdown(full_response)
                
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "time": datetime.now().strftime("%H:%M")
        })
        save_current_user_data()
        st.rerun()

    # ─── Chat Input Widget ──────────────────────────────────────────────────
    user_prompt = st.chat_input("Ask TechMentor AI a question...")
    
    if user_prompt:
        st.session_state.messages.append({
            "role": "user",
            "content": user_prompt,
            "time": datetime.now().strftime("%H:%M")
        })
        st.session_state.total_messages += 1
        save_current_user_data()
        st.rerun()

if __name__ == "__main__":
    main()
