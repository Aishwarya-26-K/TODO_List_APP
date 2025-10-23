# smart_todo_streamlit.py
# ✨ Cute Pastel AI Smart To-Do App ✨
# Uses ML (TF-IDF + LogisticRegression) for auto-prioritization

import streamlit as st
from datetime import datetime
import dateparser, re, json, os
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib

# ---------------- CONFIG ----------------
st.set_page_config(page_title="🌸  To-Do-List", layout="centered")
MODEL_PATH = Path("models/ai_priority.pkl")
TASKS_PATH = Path("tasks.json")
os.makedirs("models", exist_ok=True)

# ---------------- CSS (Non-white gradient background) ----------------
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Caveat:wght@600&family=Inter:wght@300;400;600&display=swap" rel="stylesheet">
<style>
body {
  background: linear-gradient(120deg, #ffe6f2 0%, #e8faff 50%, #f8f3ff 100%);
  font-family: 'Inter', sans-serif;
}
h1, h2, h3 {
  font-family: 'Caveat', cursive;
  color: #5b21b6;
}
.card {
  background: rgba(255,255,255,0.75);
  backdrop-filter: blur(12px);
  border-radius: 16px;
  padding: 16px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.08);
  margin-bottom: 12px;
}
button, .stButton>button {
  border-radius: 10px;
  background: linear-gradient(90deg,#f472b6,#c084fc);
  color: white;
  font-weight: 600;
  border: none;
  box-shadow: 0 4px 14px rgba(192,132,252,0.25);
}
.task {
  background: rgba(255,255,255,0.6);
  border-radius: 14px;
  padding: 12px;
  box-shadow: 0 6px 18px rgba(0,0,0,0.04);
  margin-bottom: 8px;
}
.priority-high { background: linear-gradient(90deg,#fb7185,#fca5a5); color:white; padding:5px 10px; border-radius:999px; }
.priority-med { background: linear-gradient(90deg,#fcd34d,#fde68a); color:#111; padding:5px 10px; border-radius:999px; }
.priority-low { background: linear-gradient(90deg,#6ee7b7,#a7f3d0); color:#111; padding:5px 10px; border-radius:999px; }
</style>
""", unsafe_allow_html=True)

# ---------------- UTILITIES ----------------
def extract_deadline(text):
    settings = {'PREFER_DATES_FROM': 'future'}
    dt = dateparser.parse(text, settings=settings)
    if dt: return dt
    matches = re.findall(r"(by|on|before)\s+[A-Za-z0-9\s,]+", text, re.IGNORECASE)
    for m in matches:
        dt = dateparser.parse(m, settings=settings)
        if dt: return dt
    return None

def compute_rule_priority(text, deadline):
    text = text.lower()
    keywords = {'urgent':3,'asap':3,'important':2,'today':2,'tomorrow':1,'deadline':2}
    score = sum(v for k,v in keywords.items() if k in text)
    if deadline:
        days = (deadline - datetime.now()).days
        if days <= 0: score += 3
        elif days <= 1: score += 2
        elif days <= 3: score += 1
    if score >= 4: return 'High'
    elif score >= 2: return 'Medium'
    else: return 'Low'

def train_ml():
    texts = [
        "Submit project by tomorrow urgent",
        "Buy groceries",
        "Prepare slides for Monday meeting important",
        "Fix critical bug ASAP",
        "Schedule dentist appointment",
        "Pay electricity bill by Friday",
        "Plan trip next month"
    ]
    labels = ["High","Low","High","High","Low","Medium","Low"]
    model = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1500))
    model.fit(texts, labels)
    joblib.dump(model, MODEL_PATH)
    return model

def load_ml():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

def load_tasks(path=TASKS_PATH):
    """
    Safely load tasks from JSON. If the file is missing, empty, or invalid,
    return an empty list (and do not crash the app).
    """
    if not Path(path).exists():
        return []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            # read content first to handle empty-file case
            text = f.read().strip()
            if not text:
                return []
            data = json.loads(text)
        # convert datetime strings back to datetimes (if any)
        for t in data:
            if t.get('deadline'):
                try:
                    t['deadline'] = dateparser.parse(t['deadline'])
                except Exception:
                    t['deadline'] = None
            if t.get('created'):
                try:
                    t['created'] = dateparser.parse(t['created'])
                except Exception:
                    t['created'] = datetime.now()
        return data
    except (json.JSONDecodeError, ValueError):
        # invalid JSON — return empty list instead of raising
        return []
    except Exception:
        # any other error, be safe and return empty
        return []


def save_tasks(tasks):
    out=[]
    for t in tasks:
        c=dict(t)
        if c.get('deadline'): c['deadline']=c['deadline'].isoformat()
        out.append(c)
    with open(TASKS_PATH,'w',encoding='utf-8') as f:
        json.dump(out,f,indent=2)

# ---------------- STATE ----------------
if 'tasks' not in st.session_state: st.session_state['tasks']=load_tasks()
if 'model' not in st.session_state: st.session_state['model']=load_ml()

# ---------------- HEADER ----------------
st.markdown("<h1>🌸  AI Smart To-Do</h1>", unsafe_allow_html=True)
st.caption("A pastel productivity app with ML-powered prioritization 💫")

# ---------------- INPUT ----------------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    task = st.text_input("✨ Add a new task", placeholder="e.g., Finish report by Friday, urgent")
    use_ml = st.toggle("Use AI prioritization")
    if st.button("Add Task 🌷"):
        if task.strip():
            dl = extract_deadline(task)
            pr = compute_rule_priority(task, dl)
            ml_label = None
            if use_ml and st.session_state['model'] is not None:
                try: ml_label = st.session_state['model'].predict([task])[0]
                except: ml_label = None
            st.session_state['tasks'].insert(0, {
                "text": task, "created": datetime.now().isoformat(),
                "deadline": dl.isoformat() if dl else None,
                "rule_priority": pr, "ml_priority": ml_label, "done": False
            })
            save_tasks(st.session_state['tasks'])
            st.success("Task added!")
            st.rerun()
        else:
            st.warning("Type something first 💭")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- CONTROLS ----------------
col1, col2 = st.columns(2)
if col1.button("🪄 Train AI Model"):
    st.session_state['model'] = train_ml()
    st.success("Model trained and saved!")
if col2.button("🔁 Reload Model"):
    st.session_state['model'] = load_ml()
    st.info("Model reloaded!")

# ---------------- DISPLAY TASKS ----------------
st.markdown("### 🧺 Your Tasks")
tasks = st.session_state['tasks']
if not tasks:
    st.info("No tasks yet — add one above!")
else:
    for i, t in enumerate(tasks):
        pr = t.get("ml_priority") or t.get("rule_priority","Low")
        badge = f"priority-{pr.lower()}"
        dl = t.get("deadline")
        st.markdown(f"""
        <div class="task">
            <span class="{badge}">{pr}</span>
            <b>{t['text']}</b><br>
            <span style="font-size:13px;color:#6b7280;">Deadline: {dl.split('T')[0] if dl else '—'}</span><br>
        </div>
        """, unsafe_allow_html=True)
        cols = st.columns(4)
        if cols[0].button("✅ Done", key=f"done{i}"):
            t["done"]=not t["done"]; save_tasks(tasks); st.rerun()
        if cols[1].button("⬆ Promote", key=f"prom{i}"):
            cur = t.get("rule_priority","Low")
            nxt = {"Low":"Medium","Medium":"High","High":"High"}[cur]
            t["rule_priority"]=nxt; save_tasks(tasks); st.rerun()
        if cols[2].button("🗑 Delete", key=f"del{i}"):
            tasks.pop(i); save_tasks(tasks); st.rerun()

# ---------------- FOOTER ----------------
st.markdown("""
---
<p style='text-align:center;color:#888;font-size:13px;'>Made with 💖 by a pastel-loving developer | ML-powered productivity</p>
""", unsafe_allow_html=True)






