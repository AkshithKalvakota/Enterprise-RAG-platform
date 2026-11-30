import truststore

# Use the operating system's certificate store for HTTPS (fixes antivirus HTTPS scanning locally)
truststore.inject_into_ssl()

import html
import json
import os
import time
import uuid
from pathlib import Path

import requests
import streamlit as st


def _setting(name: str, default: str = "") -> str:
    """Reads a setting from Streamlit secrets (Streamlit Cloud), then environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass  # No secrets file (e.g. running locally without .streamlit/secrets.toml)
    return os.getenv(name, default)


# Backend API Configuration
BACKEND_URL = _setting("BACKEND_URL", "https://enterprise-rag-assistant-6n3h.onrender.com").rstrip("/")
API_BASE_URL = f"{BACKEND_URL}/api/v1"
API_KEY = _setting("API_KEY").strip().strip("\"'")

# Request timeouts in seconds (Render free tier can take ~60s to wake up)
WAKE_TIMEOUT = 90
UPLOAD_TIMEOUT = 120
INDEX_TIMEOUT = 480  # large files on the free tier can take a few minutes (quota pauses)
QUERY_TIMEOUT = 120
SESSION_TIMEOUT = 60

WELCOME_MESSAGE = {"role": "assistant", "content": "Hello! I am your Enterprise AI Assistant. Upload your documents in the sidebar, click **Process & index**, and ask me anything."}
CONNECTION_ERRORS = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)

ASSETS = Path(__file__).parent / "assets"
ASSISTANT_AVATAR = str(ASSETS / "assistant.png")
USER_AVATAR = str(ASSETS / "user.png")
SUGGESTED_QUESTIONS = [
    "Summarise my documents",
    "List the key dates and deadlines",
    "What are the key numbers?",
]
FILE_LABELS = {".pdf": "PDF", ".docx": "DOC", ".pptx": "PPT", ".xlsx": "XLS", ".csv": "CSV",
               ".txt": "TXT", ".md": "MD", ".png": "IMG", ".jpg": "IMG", ".jpeg": "IMG", ".webp": "IMG"}

# Configure the Streamlit page
st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Each browser session gets its own ID, so users only ever see and clear their own documents
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = []


def api_headers() -> dict:
    headers = {"X-Session-ID": st.session_state.session_id}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


def error_detail(response) -> str:
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


def wake_backend() -> bool:
    """Pings the backend, giving a sleeping Render instance time to start."""
    try:
        return requests.get(f"{API_BASE_URL}/status", timeout=WAKE_TIMEOUT).status_code == 200
    except CONNECTION_ERRORS:
        return False


def clear_session_documents():
    response = requests.delete(f"{API_BASE_URL}/session", headers=api_headers(), timeout=SESSION_TIMEOUT)
    response.raise_for_status()


def keep_line_breaks(text: str) -> str:
    """Markdown joins single newlines into one line; two trailing spaces force a line break."""
    return text.replace("\n", "  \n")


def sources_html(sources: list) -> str:
    """Source chips under an answer. File names come from uploads, so they are HTML-escaped."""
    chips = "".join(
        f"<span class='chip'>↳ {html.escape(s['source'])}{' · ' + html.escape(s['location']) if s.get('location') else ''}</span>"
        for s in sources
    )
    return f"<div class='chips'>{chips}</div>"


def document_row(doc: dict) -> str:
    name = html.escape(doc["name"])
    label = FILE_LABELS.get(Path(doc["name"]).suffix.lower(), "FILE")
    meta = "image · read by vision" if label == "IMG" else f"{doc['chunks']} chunk{'s' if doc['chunks'] != 1 else ''}"
    if not doc.get("summary", True):
        # Indexed and searchable, but "summarise my documents" can't include it
        meta += " · <span class='doc-warn'>no summary</span>"
    return (f"<div class='doc-row'><div class='doc-ic'>{label}</div><div class='doc-text'>"
            f"<div class='doc-name' title='{name}'>{name}</div><div class='doc-meta'>{meta}</div></div>"
            f"<div class='doc-ok'>✓</div></div>")


def section_title(text: str, top_margin: int = 0) -> None:
    st.markdown(f"<div class='side-title' style='margin-top:{top_margin}px'>{text}</div>", unsafe_allow_html=True)


# Dark graphite + amber design (colours also set in .streamlit/config.toml)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root { --bg:#0F1115; --panel:#171A21; --line:#2A2F3A; --ink:#E6E8EC; --muted:#8B93A1; --accent:#F59E0B; --accent-soft:#2A2112; --user:#232733; }
html, body, [class*="css"], .stMarkdown, .stButton button, [data-testid="stChatInput"] textarea { font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif !important; }
.stApp { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 880px; padding-top: 1.6rem; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--line); }
.side-title { font-size: 11px; letter-spacing: .09em; text-transform: uppercase; color: var(--muted); font-weight: 600; margin-bottom: 8px; }
.doc-row { display: flex; gap: 10px; align-items: center; padding: 9px 10px; border: 1px solid var(--line); border-radius: 10px; margin-bottom: 8px; background: var(--bg); }
.doc-ic { width: 30px; height: 30px; border-radius: 8px; background: var(--accent-soft); color: var(--accent); display: grid; place-items: center; font-size: 10.5px; font-weight: 700; flex: none; }
.doc-text { min-width: 0; }
.doc-name { font-size: 13px; color: var(--ink); font-weight: 500; line-height: 1.25; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.doc-meta { font-size: 11.5px; color: var(--muted); }
.doc-ok { margin-left: auto; color: var(--accent); font-size: 12px; font-weight: 600; }
.doc-warn { color: #FCA5A5; }
.empty-docs { font-size: 12.5px; color: var(--muted); border: 1px dashed var(--line); border-radius: 10px; padding: 10px; }
.privacy { font-size: 11.5px; color: var(--muted); line-height: 1.5; margin-top: 12px; }
[data-testid="stSidebar"] .stButton button { border-radius: 10px; }
.stButton button[kind="primary"] { background: var(--accent); border-color: var(--accent); color: var(--bg); font-weight: 600; }
[data-testid="stFileUploaderDropzone"] { background: var(--bg); border: 1.5px dashed var(--line); border-radius: 12px; }

/* Header */
.app-head { display: flex; align-items: center; gap: 14px; padding-bottom: 18px; border-bottom: 1px solid var(--line); margin-bottom: 14px; }
.app-mark { width: 44px; height: 44px; border-radius: 12px; background: var(--accent); display: grid; place-items: center; flex: none; }
.app-mark span { width: 0; height: 0; border-left: 9px solid transparent; border-right: 9px solid transparent; border-bottom: 15px solid var(--bg); }
.app-title { font-size: 26px; font-weight: 600; color: var(--ink); line-height: 1.1; }
.app-tag { color: var(--muted); font-size: 14px; margin-top: 3px; }
.status { margin-left: auto; font-size: 12px; color: var(--muted); border: 1px solid var(--line); border-radius: 999px; padding: 5px 11px; background: var(--panel); white-space: nowrap; }
.status b { color: var(--accent); }
.status.idle b { color: var(--muted); }

/* Suggested questions */
.st-key-suggestions .stButton button { border-radius: 10px; background: var(--panel); border: 1px solid var(--line); font-size: 13px; }

/* Chat */
[data-testid="stChatMessage"] { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 14px 16px; margin-bottom: 12px; }
[data-testid="stChatMessage"]:has(.msg-user) { background: var(--user); border-color: var(--user); margin-left: auto; width: fit-content; max-width: 78%; }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color: var(--ink); font-size: 15px; line-height: 1.6; }
.chips { margin-top: 8px; display: flex; flex-wrap: wrap; gap: 6px; }
.chip { font-family: 'IBM Plex Mono', monospace; font-size: 12px; padding: 3px 10px; border-radius: 999px; color: #FBBF24; border: 1px solid #6B4E16; }
[data-testid="stChatInput"] { border-radius: 14px; border: 1px solid var(--line); background: var(--panel); }
</style>
""", unsafe_allow_html=True)

# Application Header
doc_count = len(st.session_state.indexed_docs)
status = (f"<div class='status'><b>●</b> {doc_count} document{'s' if doc_count != 1 else ''} ready</div>" if doc_count
          else "<div class='status idle'><b>○</b> No documents yet</div>")
st.markdown(f"""
<div class="app-head">
  <div class="app-mark"><span></span></div>
  <div><div class="app-title">Enterprise AI Assistant</div>
       <div class="app-tag">Upload your business documents and ask questions in plain English.</div></div>
  {status}
</div>
""", unsafe_allow_html=True)

# Sidebar Configuration
with st.sidebar:
    section_title("Documents", top_margin=6)

    uploaded_files = st.file_uploader(
        "Upload documents (PDF, DOCX, PPTX, XLSX, CSV, TXT, images)",
        type=["pdf", "docx", "pptx", "xlsx", "csv", "txt", "md", "png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button("Process & index", type="primary", use_container_width=True):
        if uploaded_files:
            progress_bar = st.progress(0, text="Waking up server (can take up to a minute)...")

            if not wake_backend():
                progress_bar.empty()
                st.error("🔌 Cannot connect to the backend server. Please try again in a minute.")
                st.stop()

            try:
                # Replace this session's previous documents (other users are not affected)
                progress_bar.progress(10, text="Clearing your previous documents...")
                clear_session_documents()

                files_to_upload = [
                    ("files", (file.name, file.getvalue(), file.type))
                    for file in uploaded_files
                ]

                progress_bar.progress(25, text="Uploading files to server...")
                upload_response = requests.post(
                    f"{API_BASE_URL}/upload", files=files_to_upload, headers=api_headers(), timeout=UPLOAD_TIMEOUT
                )

                if upload_response.status_code == 200:
                    upload_data = upload_response.json()
                    saved_filenames = upload_data.get("saved_files", [])
                    failures = [f"{r['file']}: {r['reason']}" for r in upload_data.get("rejected_files", [])]
                    total_files = len(saved_filenames)
                    indexed_docs = []

                    for i, filename in enumerate(saved_filenames):
                        current_progress = 25 + int(((i + 1) / total_files) * 75)
                        progress_bar.progress(current_progress, text=f"Indexing {filename} (large files can take a few minutes)...")

                        index_response = requests.post(
                            f"{API_BASE_URL}/index/{filename}", headers=api_headers(), timeout=INDEX_TIMEOUT
                        )
                        if index_response.status_code == 200:
                            index_data = index_response.json()
                            indexed_docs.append({
                                "name": filename,
                                "chunks": index_data.get("chunks_indexed", 0),
                                "summary": index_data.get("summary_created", True),
                            })
                        else:
                            failures.append(f"{filename}: {error_detail(index_response)}")

                    index_success_count = len(indexed_docs)
                    st.session_state.indexed_docs = indexed_docs

                    progress_bar.progress(100, text="Indexing complete!")
                    time.sleep(1)
                    progress_bar.empty()

                    if failures:
                        # Kept in session state so the warning survives the rerun below
                        st.session_state.index_failures = failures

                    # Clear chat history automatically since it's a new document
                    st.session_state.messages = [
                        {"role": "assistant", "content": f"Successfully loaded {index_success_count} document(s). Ask me anything!"}
                    ]

                    st.toast(f"✅ Successfully processed {index_success_count} document(s)!", icon="🎉")
                    time.sleep(1)
                    st.rerun()
                else:
                    progress_bar.empty()
                    st.error(f"Failed to upload files: {error_detail(upload_response)}")

            except CONNECTION_ERRORS:
                progress_bar.empty()
                st.error("🔌 Lost connection to the backend server. Please try again.")
            except requests.exceptions.HTTPError as e:
                progress_bar.empty()
                st.error(f"🚨 Error from backend: {error_detail(e.response)}")
        else:
            st.warning("⚠️ Please upload at least one document first.")

    if st.session_state.get("index_failures"):
        st.warning("Some files could not be processed:\n\n" + "\n".join(f"- {f}" for f in st.session_state.index_failures))

    section_title("In this session", top_margin=18)
    if st.session_state.indexed_docs:
        st.markdown("".join(document_row(doc) for doc in st.session_state.indexed_docs), unsafe_allow_html=True)
        if any(not doc.get("summary", True) for doc in st.session_state.indexed_docs):
            st.markdown("<div class='privacy'>⚠️ Files marked <span class='doc-warn'>no summary</span> can still be searched, "
                        "but \"Summarise my documents\" will skip them because their summary couldn't be created. "
                        "Click Process & index again later to retry.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='empty-docs'>No documents indexed yet.</div>", unsafe_allow_html=True)

    section_title("Session", top_margin=18)
    new_chat_col, remove_col = st.columns(2)
    if new_chat_col.button("New chat", use_container_width=True):
        st.session_state.messages = [WELCOME_MESSAGE]
        st.rerun()

    if remove_col.button("Remove files", use_container_width=True):
        try:
            clear_session_documents()
            st.session_state.messages = [WELCOME_MESSAGE]
            st.session_state.index_failures = []
            st.session_state.indexed_docs = []
            st.toast("Your documents were removed.", icon="🗑️")
            time.sleep(1)
            st.rerun()
        except (*CONNECTION_ERRORS, requests.exceptions.HTTPError):
            st.error("🔌 Could not reach the backend server. Please try again.")

    st.markdown("<div class='privacy'>🔒 Private to this browser session. Files are deleted automatically after 24 hours.</div>",
                unsafe_allow_html=True)

# Initialize conversation memory
if "messages" not in st.session_state or len(st.session_state.messages) == 0:
    st.session_state.messages = [WELCOME_MESSAGE]

def show_user_message(text: str) -> None:
    with st.chat_message("user", avatar=USER_AVATAR):
        # Invisible marker: the CSS right-aligns messages that contain it
        st.markdown("<span class='msg-user'></span>", unsafe_allow_html=True)
        st.markdown(text)


# Suggested questions until the user asks their first question
if not any(msg["role"] == "user" for msg in st.session_state.messages):
    with st.container(key="suggestions"):
        for column, question in zip(st.columns(len(SUGGESTED_QUESTIONS)), SUGGESTED_QUESTIONS):
            if column.button(question, use_container_width=True):
                st.session_state.pending_prompt = question

# Display all previous messages in the chat
for message in st.session_state.messages:
    if message["role"] == "user":
        show_user_message(message["content"])
        continue
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        st.markdown(keep_line_breaks(message["content"]))
        if message.get("sources"):
            st.markdown(sources_html(message["sources"]), unsafe_allow_html=True)

# Chat input box (or a clicked suggested question)
typed_prompt = st.chat_input("Ask about your documents…")
prompt = typed_prompt or st.session_state.pop("pending_prompt", None)
if prompt:
    # 1. Display user's prompt in the UI
    show_user_message(prompt)

    # 2. Save user's prompt to memory without using .append()
    st.session_state.messages = st.session_state.messages + [{"role": "user", "content": prompt}]

    # 3. Call the FastAPI /query/stream endpoint with sanitized chat history
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        try:
            clean_history = [
                {"role": msg["role"], "content": str(msg["content"])}
                for msg in st.session_state.messages[:-1]
            ]

            payload = {
                "question": prompt,
                "chat_history": clean_history,
                "top_k": 5
            }

            # The spinner covers retrieval; it disappears once the answer starts arriving
            with st.spinner("Searching your documents..."):
                response = requests.post(
                    f"{API_BASE_URL}/query/stream", json=payload, headers=api_headers(),
                    timeout=QUERY_TIMEOUT, stream=True,
                )

            if response.status_code == 200:
                result = {}

                def answer_pieces():
                    # One JSON event per line: "token" pieces, then "done" (or "error")
                    for line in response.iter_lines(chunk_size=None):
                        if not line:
                            continue
                        event = json.loads(line.decode("utf-8"))
                        if event["type"] == "token":
                            yield keep_line_breaks(event["text"])
                        else:
                            result.update(event)

                # 4. Show the answer as it is written
                st.write_stream(answer_pieces())

                if result.get("type") == "error":
                    st.warning(f"⏳ {result['detail']}")
                else:
                    sources = result.get("sources", [])
                    if sources:
                        st.markdown(sources_html(sources), unsafe_allow_html=True)

                    # 5. Save assistant response to memory without using .append()
                    st.session_state.messages = st.session_state.messages + [
                        {"role": "assistant", "content": result.get("answer", ""), "sources": sources}
                    ]
            elif response.status_code == 429:
                st.error("⏳ Too many questions in a short time. Please wait a minute and try again.")
            elif response.status_code == 503:
                st.warning(f"⏳ {error_detail(response)}")
            else:
                st.error(f"🚨 Error from backend: {error_detail(response)}")

        except CONNECTION_ERRORS:
            st.error("🔌 Cannot connect to the backend server. It may be waking up; please try again in a minute.")
