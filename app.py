"""
AI-Powered Communication Assistant — Streamlit (single-file app)

Features:
- Load emails from: (A) provided CSV dataset (demo) OR (B) live IMAP (Gmail/Outlook) — optional
- Filter by subject keywords (Support, Query, Request, Help)
- Sentiment (VADER) + Priority scoring (keyword-based) + Info extraction (regex)
- Lightweight RAG over a built-in Knowledge Base using TF-IDF + cosine similarity
- Draft response generation (LLM via OpenAI API if key provided) with empathetic tone; fallback to rule-based template
- Priority queue (urgent first) + review/edit UI; optional SMTP send (stub)
- Analytics: totals, status, sentiment/priority breakdowns, trends
- SQLite persistence for email metadata & resolution status

Run locally:
  pip install streamlit pandas nltk scikit-learn openai python-dotenv
  python -c "import nltk; nltk.download('vader_lexicon')"
  streamlit run app.py   # (rename this file to app.py)

IMAP quick-start (Gmail):
  - Create an app password (2FA required) and use it instead of your normal password.
  - Server: imap.gmail.com, Port: 993 (SSL)
"""

import os
import re
import io
import ssl
import json
import time
import queue
import sqlite3
import imaplib
import email
from email.header import decode_header
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd
import numpy as np
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sentiment
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# LLM (optional)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # Fallback if package not installed

# ---------------------- Config & Constants ----------------------
FILTER_TERMS = ["support", "query", "request", "help"]
PRIORITY_TERMS = {
    # keyword: weight
    "immediately": 5,
    "urgent": 5,
    "asap": 4,
    "critical": 4,
    "cannot access": 4,
    "can't access": 4,
    "down": 3,
    "error": 3,
    "failed": 3,
    "refund": 2,
    "delay": 2,
    "issue": 2,
    "not working": 2,
}

# Basic in-app Knowledge Base (replace with your docs/FAQs)
KB = [
    {
        "id": "kb1",
        "title": "Password reset & account recovery",
        "content": "To reset your password, use the 'Forgot Password' link on the login page. You'll receive an email. If you cannot access the email, contact support to verify your identity and we can reset manually."
    },
    {
        "id": "kb2",
        "title": "Billing & refunds policy",
        "content": "Refunds are processed within 5-7 business days to the original payment method. For duplicate charges or failed transactions, share the last 4 digits, date, and amount."
    },
    {
        "id": "kb3",
        "title": "Service outage & status page",
        "content": "If the service is down, check the status page (status.example.com). We post incident updates, ETAs, and workarounds. Subscribe to updates for alerts."
    },
    {
        "id": "kb4",
        "title": "Shipping & delivery timelines",
        "content": "Standard shipping takes 5-8 business days, expedited 2-3. Delays may occur due to carrier or weather. Tracking is available in your orders page."
    },
    {
        "id": "kb5",
        "title": "Product access & permissions",
        "content": "If you cannot access a product area, confirm your plan includes it and ask your admin to grant the permission. Clearing cache or using an incognito session can help."
    },
]

# ---------------------- Utilities ----------------------
@st.cache_data(show_spinner=False)
def build_kb_index(kb_items: List[Dict[str, str]]):
    docs = [f"{x['title']}\n{x['content']}" for x in kb_items]
    vectorizer = TfidfVectorizer(stop_words="english")
    mat = vectorizer.fit_transform(docs)
    return vectorizer, mat

vectorizer, kb_mat = build_kb_index(KB)


def kb_search(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    if not query:
        return []
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, kb_mat)[0]
    idx = np.argsort(-sims)[:top_k]
    results = []
    for i in idx:
        item = KB[i].copy()
        item["score"] = float(sims[i])
        results.append(item)
    return results


@st.cache_resource(show_spinner=False)
def get_db(conn_str: str = "emails.db"):
    conn = sqlite3.connect(conn_str, check_same_thread=False)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sender TEXT,
            subject TEXT,
            body TEXT,
            received_at TEXT,
            sentiment TEXT,
            priority TEXT,
            priority_score INTEGER,
            extracted_json TEXT,
            kb_context TEXT,
            draft_reply TEXT,
            status TEXT DEFAULT 'pending'
        );
        """
    )
    conn.commit()
    return conn


# ---------------------- Processing ----------------------
@st.cache_resource(show_spinner=False)
def get_sia():
    try:
        nltk.data.find('sentiment/vader_lexicon')
    except LookupError:
        nltk.download('vader_lexicon')
    return SentimentIntensityAnalyzer()


def analyze_sentiment(text: str) -> str:
    sia = get_sia()
    s = sia.polarity_scores(text or "")
    # Compound: [-1, 1]
    if s["compound"] >= 0.25:
        return "Positive"
    elif s["compound"] <= -0.25:
        return "Negative"
    return "Neutral"


def compute_priority(subject: str, body: str) -> Tuple[str, int]:
    text = f"{subject}\n{body}".lower()
    score = 0
    for k, w in PRIORITY_TERMS.items():
        if k in text:
            score += w
    priority = "Urgent" if score >= 4 else "Not urgent"
    return priority, score


PHONE_RE = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ORDER_RE = re.compile(r"(?:order|ticket|case)[\s#:]*([A-Za-z0-9-]{5,})", re.I)


def extract_key_info(text: str) -> Dict[str, Any]:
    phones = list(set(PHONE_RE.findall(text or "")))
    emails = list(set(EMAIL_RE.findall(text or "")))
    orders = ORDER_RE.findall(text or "")
    return {
        "phones": phones,
        "emails": emails,
        "ids": orders,
    }


# ---------------------- LLM Draft Reply ----------------------

def build_prompt(sender: str, subject: str, body: str, sentiment: str, priority: str, kb_hits: List[Dict[str, Any]]):
    kb_bullets = "\n".join([f"- {k['title']}: {k['content']}" for k in kb_hits])
    system = (
        "You are a helpful, empathetic customer support assistant. "
        "Write concise, professional replies that: (1) acknowledge the user's situation, "
        "(2) summarize the issue, (3) provide steps/answer using the knowledge base if relevant, "
        "(4) set expectations (ETAs/next steps), (5) include a friendly closing."
    )
    user = f"""
Customer email from {sender}
Subject: {subject}
Body:
{body}

Detected sentiment: {sentiment}
Priority: {priority}
Relevant knowledge base:
{kb_bullets if kb_bullets else 'None'}
    """
    return system, user


def generate_draft_with_llm(api_key: str, sender: str, subject: str, body: str, sentiment: str, priority: str, kb_hits: List[Dict[str, Any]]):
    if not OpenAI:
        return None
    try:
        client = OpenAI(api_key=api_key)
        system, user = build_prompt(sender, subject, body, sentiment, priority, kb_hits)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return None


def generate_rule_based_reply(sender: str, subject: str, body: str, sentiment: str, priority: str, kb_hits: List[Dict[str, Any]]):
    opening = {
        "Negative": "I'm really sorry you're experiencing this—thanks for flagging it.",
        "Positive": "Thanks for the great note! Happy to help.",
        "Neutral": "Thanks for reaching out—happy to help.",
    }[sentiment]
    kb_line = "\n\nHere are steps that should help:\n" + "\n".join([f"• {k['content']}" for k in kb_hits]) if kb_hits else ""
    urgency = "We've prioritized your request and are treating it as urgent. " if priority == "Urgent" else ""
    closing = "\n\nIf you can share any screenshots or error messages, that would help us resolve this even faster.\n\nBest regards,\nSupport Team"
    return f"Hi {sender.split('@')[0]},\n\n{opening} Based on your message (Subject: '{subject}'), here's a quick summary of what I understand: {body[:200]}...\n\n{urgency}We're on it and will keep you updated.{kb_line}{closing}"


# ---------------------- Email Retrieval ----------------------

def decode_maybe(b):
    if isinstance(b, bytes):
        return b.decode(errors="ignore")
    return b


def imap_fetch(host: str, username: str, password: str, folder: str = "INBOX", port: int = 993, ssl_required: bool = True, limit: int = 50) -> pd.DataFrame:
    msgs = []
    M = None
    try:
        if ssl_required:
            M = imaplib.IMAP4_SSL(host, port)
        else:
            M = imaplib.IMAP4(host, port)
        M.login(username, password)
        M.select(folder)
        typ, data = M.search(None, 'ALL')
        ids = data[0].split()[-limit:]
        for num in reversed(ids):
            typ, msg_data = M.fetch(num, '(RFC822)')
            if typ != 'OK':
                continue
            for response_part in msg_data:
                if isinstance(response_part, tuple):
                    msg = email.message_from_bytes(response_part[1])
                    # Sender
                    sender = msg.get('From', '')
                    # Subject
                    subj_raw = msg.get('Subject', '')
                    dh = decode_header(subj_raw)
                    subject = " ".join([decode_maybe(part) if isinstance(part, bytes) else part for part, enc in dh])
                    # Date
                    date = msg.get('Date', '')
                    # Body
                    body = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            ctype = part.get_content_type()
                            disp = str(part.get('Content-Disposition'))
                            if ctype == 'text/plain' and 'attachment' not in disp:
                                body += decode_maybe(part.get_payload(decode=True) or b'')
                    else:
                        body = decode_maybe(msg.get_payload(decode=True) or b'')
                    msgs.append({
                        'sender': sender,
                        'subject': subject,
                        'body': body,
                        'sent_date': date,
                    })
    except Exception as e:
        st.error(f"IMAP error: {e}")
    finally:
        try:
            if M: M.logout()
        except Exception:
            pass
    return pd.DataFrame(msgs)


# ---------------------- App ----------------------
st.set_page_config(page_title="AI Support Assistant", page_icon="📧", layout="wide")
st.title("📧 AI-Powered Communication Assistant")
st.caption("Analyze emails → prioritize → extract info → draft empathetic responses → track resolution")

conn = get_db()

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Data source", ["Demo dataset (CSV)", "Live IMAP"], index=0)

    api_key = st.text_input("OpenAI API Key (optional)", type="password")

    with st.expander("IMAP settings (optional)"):
        host = st.text_input("IMAP Host", value="imap.gmail.com")
        user = st.text_input("Username / Email", value="")
        pwd = st.text_input("Password / App Password", type="password")
        folder = st.text_input("Folder", value="INBOX")
        limit = st.number_input("Fetch last N emails", min_value=1, max_value=500, value=50)

    st.divider()
    st.markdown("**Filter by subject keywords:** `Support`, `Query`, `Request`, `Help`")

# Load data
if mode == "Demo dataset (CSV)":
    uploaded = st.file_uploader("Upload CSV (columns: sender, subject, body, sent_date)", type=["csv"], accept_multiple_files=False)
    if uploaded:
        df = pd.read_csv(uploaded)
    else:
        # bundled sample path (adjust as needed by the user)
        default_path = "Sample_Support_Emails_Dataset (1).csv"
        if os.path.exists(default_path):
            df = pd.read_csv(default_path)
        else:
            st.info("No file uploaded. Using an empty placeholder dataset.")
            df = pd.DataFrame(columns=["sender", "subject", "body", "sent_date"])
else:
    if user and pwd:
        df = imap_fetch(host, user, pwd, folder=folder, limit=int(limit))
    else:
        st.warning("Enter IMAP credentials to fetch emails, or switch to Demo dataset.")
        df = pd.DataFrame(columns=["sender", "subject", "body", "sent_date"])

# Normalize columns
if not df.empty:
    df.columns = [c.strip().lower() for c in df.columns]
    # Rename common variants
    df = df.rename(columns={"from": "sender", "date": "sent_date"})

# Filter by subject keywords
if not df.empty and "subject" in df.columns:
    mask = df["subject"].fillna("").str.lower().str.contains("|".join(FILTER_TERMS))
    filtered = df[mask].copy()
else:
    filtered = pd.DataFrame(columns=["sender", "subject", "body", "sent_date"])

# Compute NLP + priority + extraction
records = []
for _, row in filtered.iterrows():
    sender = str(row.get("sender", "")).strip()
    subject = str(row.get("subject", "")).strip()
    body = str(row.get("body", "")).strip()
    sent_date = str(row.get("sent_date", "")).strip()

    sentiment = analyze_sentiment(f"{subject}\n{body}")
    priority, pscore = compute_priority(subject, body)
    extracted = extract_key_info(f"{subject}\n{body}")

    # RAG search over KB
    kb_hits = kb_search(f"{subject} {body}")

    # Generate draft
    draft = None
    if api_key:
        draft = generate_draft_with_llm(api_key, sender, subject, body, sentiment, priority, kb_hits)
    if not draft:
        draft = generate_rule_based_reply(sender, subject, body, sentiment, priority, kb_hits)

    records.append({
        "sender": sender,
        "subject": subject,
        "body": body,
        "sent_date": sent_date,
        "sentiment": sentiment,
        "priority": priority,
        "priority_score": pscore,
        "extracted": extracted,
        "kb_hits": kb_hits,
        "draft": draft,
    })

proc = pd.DataFrame(records)

# Persist to DB (upsert-ish by (sender, subject, sent_date))
if not proc.empty:
    cur = conn.cursor()
    for r in records:
        key = (r["sender"], r["subject"], r["body"], r["sent_date"])
        # Check existence
        cur.execute("SELECT id, status FROM emails WHERE sender=? AND subject=? AND body=? AND received_at=?", key)
        row = cur.fetchone()
        if row is None:
            cur.execute(
                "INSERT INTO emails(sender, subject, body, received_at, sentiment, priority, priority_score, extracted_json, kb_context, draft_reply, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')",
                (
                    r["sender"], r["subject"], r["body"], r["sent_date"], r["sentiment"], r["priority"], r["priority_score"],
                    json.dumps(r["extracted"]), json.dumps(r["kb_hits"]), r["draft"]
                )
            )
    conn.commit()

# Reload from DB for display & stats
cur = conn.cursor()
cur.execute("SELECT id, sender, subject, body, received_at, sentiment, priority, priority_score, extracted_json, kb_context, draft_reply, status FROM emails")
rows = cur.fetchall()
cols = ["id", "sender", "subject", "body", "received_at", "sentiment", "priority", "priority_score", "extracted_json", "kb_context", "draft_reply", "status"]
full = pd.DataFrame(rows, columns=cols)

# ---------------------- Analytics ----------------------
st.subheader("📊 Analytics & Stats")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total emails (filtered)", len(full))
with col2:
    st.metric("Urgent", int((full["priority"] == "Urgent").sum()))
with col3:
    st.metric("Resolved", int((full["status"] == "sent").sum()))
with col4:
    st.metric("Pending", int((full["status"] != "sent").sum()))

if not full.empty:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**By sentiment**")
        st.bar_chart(full["sentiment"].value_counts())
    with c2:
        st.markdown("**By priority**")
        st.bar_chart(full["priority"].value_counts())

st.divider()

# ---------------------- Work Queue ----------------------
st.subheader("🧰 Review & Respond (priority queue)")

if full.empty:
    st.info("No emails to display. Upload a CSV or connect IMAP.")
else:
    # Urgent first, then by priority score desc, then newest first
    display_df = full.copy()
    display_df["received_at_dt"] = pd.to_datetime(display_df["received_at"], errors="coerce")
    display_df = display_df.sort_values(by=["priority", "priority_score", "received_at_dt"], ascending=[True, False, False])

    for _, row in display_df.iterrows():
        with st.expander(f"[{row['priority']}] {row['subject']} — {row['sender']}"):
            left, right = st.columns([2, 1])
            with left:
                st.caption(f"Received: {row['received_at']}")
                st.markdown(f"**Sentiment:** {row['sentiment']}")
                st.markdown("**Body:**")
                st.write(row["body"])

                extracted = json.loads(row["extracted_json"]) if row["extracted_json"] else {}
                st.markdown("**Extracted info:**")
                st.json(extracted)

                kb_hits = json.loads(row["kb_context"]) if row["kb_context"] else []
                if kb_hits:
                    st.markdown("**Relevant KB:**")
                    for k in kb_hits:
                        st.markdown(f"- **{k['title']}** — score {k.get('score', 0):.2f}")
                        st.write(k['content'])

            with right:
                st.markdown("**Draft reply:**")
                draft = st.text_area("Edit before sending", value=row["draft_reply"], height=220, key=f"draft_{row['id']}")
                send = st.button("Send / Mark as sent", key=f"send_{row['id']}")
                if send:
                    # Here you could integrate SMTP to actually send the email
                    # For demo: mark as sent
                    cur = conn.cursor()
                    cur.execute("UPDATE emails SET draft_reply=?, status='sent' WHERE id=?", (draft, int(row["id"])) )
                    conn.commit()
                    st.success("Marked as sent ✅")
                    st.rerun()

st.divider()

st.caption("Tip: Add your own KB chunks, wire up SMTP, and deploy. This single-file app is designed to be extended quickly during hackathons.")
