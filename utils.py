"""
utils.py
Helper utilities for Smart To-Do app:
- deadline extraction (dateparser)
- rule-based prioritisation
- persistence (save/load JSON)
- small ML scaffold (train/save/load)
"""
from datetime import datetime
import dateparser
import re
import json
import os

# Keyword weights for rule-based prioritisation
KEYWORD_WEIGHTS = {
    'urgent': 3,
    'asap': 3,
    'important': 2,
    'priority': 2,
    'must': 2,
    'today': 3,
    'tomorrow': 2,
    'by': 1,
    'deadline': 2,
}

def extract_deadline(text):
    """
    Try to extract a datetime from free text using dateparser.
    Returns (datetime or None, matched_string or None).
    """
    settings = {'PREFER_DATES_FROM': 'future'}
    # Try parsing the whole text first
    dt = dateparser.parse(text, settings=settings)
    if dt:
        return dt, None

    # Look for date-like phrases such as 'by Friday', 'on 25th Dec', 'before Monday'
    date_phrases = re.findall(r"(by\s+[A-Za-z0-9,.\-\s]+|on\s+[A-Za-z0-9,.\-\s]+|before\s+[A-Za-z0-9,.\-\s]+)", text, flags=re.IGNORECASE)
    for phrase in date_phrases:
        dt = dateparser.parse(phrase, settings=settings)
        if dt:
            return dt, phrase

    return None, None

def compute_priority_rule_based(text, deadline_dt):
    """
    Compute a numeric score and map to High/Medium/Low.
    Returns (label, score).
    """
    score = 0
    t = (text or "").lower()
    for k, v in KEYWORD_WEIGHTS.items():
        if k in t:
            score += v

    if deadline_dt:
        now = datetime.now()
        delta = deadline_dt - now
        days = delta.total_seconds() / 86400.0
        if days <= 0:
            score += 4  # overdue
        elif days <= 1:
            score += 3
        elif days <= 3:
            score += 2
        elif days <= 7:
            score += 1

    if score >= 5:
        return 'High', score
    elif score >= 2:
        return 'Medium', score
    else:
        return 'Low', score

def pretty_dt(dt):
    if dt is None:
        return ''
    return dt.strftime('%Y-%m-%d %H:%M')

# ---------------- Persistence ----------------
def load_tasks(filename='tasks.json'):
    """
    Load tasks from JSON file. Converts ISO datetime strings back to datetime objects when possible.
    Returns list of task dicts.
    """
    if not os.path.exists(filename):
        return []
    with open(filename, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except Exception:
            return []
    # convert deadlines back to datetime
    for t in data:
        if t.get('deadline'):
            try:
                t['deadline'] = dateparser.parse(t['deadline'])
            except Exception:
                t['deadline'] = None
        # created field may be a string
        if t.get('created'):
            try:
                t['created'] = dateparser.parse(t['created'])
            except Exception:
                t['created'] = datetime.now()
    return data

def save_tasks(tasks, filename='tasks.json'):
    """
    Save tasks to JSON, converting datetimes to ISO strings.
    """
    dump = []
    for t in tasks:
        copy = dict(t)  # shallow copy
        if copy.get('deadline'):
            copy['deadline'] = copy['deadline'].isoformat()
        if copy.get('created'):
            try:
                copy['created'] = copy['created'].isoformat()
            except Exception:
                copy['created'] = datetime.now().isoformat()
        dump.append(copy)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(dump, f, indent=2, ensure_ascii=False)

# ---------------- ML scaffold ----------------
def get_sample_training_data():
    texts = [
        'Submit project report by tomorrow, urgent',
        'Read chapter 4',
        'Prepare slides for Monday meeting — important',
        'Buy groceries',
        'Fix critical bug in assignment (ASAP)',
        'Practice for presentation',
        'Pay electricity bill by 25th Oct',
        'Schedule dentist appointment'
    ]
    labels = ['High', 'Low', 'High', 'Low', 'High', 'Low', 'Medium', 'Low']
    return texts, labels
