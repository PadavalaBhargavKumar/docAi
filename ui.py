import streamlit as st
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Configure retry strategy for robust network connectivity
retry_strategy = Retry(
    total=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["POST", "GET"]
)
adapter = HTTPAdapter(max_retries=retry_strategy)
http = requests.Session()
http.mount("https://", adapter)
http.mount("http://", adapter)

# Default URL for the local FastAPI backend
API_URL = "http://localhost:8000"

# Configure the page
st.set_page_config(page_title="DocChat AI", page_icon="🤖", layout="wide")

# Initialize persistent session states for chat histories
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []
if "tox_history" not in st.session_state:
    st.session_state.tox_history = []

# ==========================================
# Sidebar UI Components
# ==========================================
with st.sidebar:
    st.title("🤖 DocChat AI")
    st.markdown("Toggle between app modes:")
    
    # Section toggle (replaces Tabs for a cleaner layout)
    mode = st.radio("App Mode", ["📄 Document Q&A", "🛡️ Toxic Detection"], label_visibility="collapsed")
    
    st.markdown("---")
    
    # Dynamic settings based on mode
    if mode == "🛡️ Toxic Detection":
        st.subheader("⚙️ Settings")
        confidence_threshold = st.slider(
            "Toxicity Confidence Threshold", 
            min_value=0.0, 
            max_value=1.0, 
            value=0.5, 
            step=0.05, 
            help="If the model confidence is below this threshold, toxic flags will be classified as 'Uncertain' to prevent false positives."
        )
        st.markdown("---")
    else:
        confidence_threshold = 0.5 # Default fallback
        
    # Global Actions
    if st.button("🧹 Clear Chat History", use_container_width=True):
        if mode == "📄 Document Q&A":
            st.session_state.qa_history = []
        else:
            st.session_state.tox_history = []
        st.rerun()

    st.caption("Powered by TinyLlama & PEFT LoRA")

# ==========================================
# Main Interface: Document Q&A
# ==========================================
if mode == "📄 Document Q&A":
    st.header("Document Question & Answering")
    st.markdown("Upload a reference document or paste text below, then chat with the model about its content.")
    
    # --- File Uploader Logic ---
    uploaded_file = st.file_uploader("Upload a Document (.txt, .pdf)", type=["txt", "pdf"])
    
    if uploaded_file is not None:
        if st.session_state.get("last_uploaded_file") != uploaded_file.name:
            try:
                if uploaded_file.name.endswith('.txt'):
                    text = uploaded_file.read().decode('utf-8')
                elif uploaded_file.name.endswith('.pdf'):
                    import pypdf
                    pdf_reader = pypdf.PdfReader(uploaded_file)
                    text = "\n".join(page.extract_text() for page in pdf_reader.pages)
                
                # Check for empty files
                if not text.strip():
                    st.warning("The uploaded file is empty or no text could be extracted.")
                    st.session_state.doc_context = ""
                else:
                    st.session_state.doc_context = text
                    st.success(f"Successfully loaded {uploaded_file.name}!")
                    
                st.session_state.last_uploaded_file = uploaded_file.name
            except Exception as e:
                st.error(f"Error reading file: {e}")
                st.session_state.last_uploaded_file = None
    else:
        # User removed the file
        if st.session_state.get("last_uploaded_file") is not None:
            st.session_state.doc_context = ""
            st.session_state.last_uploaded_file = None
    # ---------------------------
    
    document_context = st.text_area(
        "Reference Document Context", 
        height=150, 
        placeholder="Paste the source text here or upload a file above. This context will be sent with every question.", 
        key="doc_context"
    )
    
    # Render existing chat history
    for msg in st.session_state.qa_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Input Trigger
    if question := st.chat_input("Ask a question about the document...", key="qa_input"):
        # Edge case: empty input
        if not document_context.strip():
            st.warning("Please provide a reference document context above first!")
        elif not question.strip():
            st.warning("Please type a valid question.")
        else:
            # Edge case: Warn about truncation
            if len(document_context) > 2000:
                st.toast("Document context exceeds 2000 characters. It will be truncated securely for the model.", icon="✂️")
                
            st.session_state.qa_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
                
            with st.chat_message("assistant"):
                with st.spinner("Analyzing document and generating answer..."):
                    try:
                        response = http.post(f"{API_URL}/ask", json={"document": document_context, "question": question}, timeout=30.0)
                        
                        if response.status_code == 200:
                            data = response.json()
                            answer = data.get("answer", "Not mentioned in the document")
                            st.markdown(answer)
                            st.session_state.qa_history.append({"role": "assistant", "content": answer})
                        elif response.status_code == 422:
                            err = "Validation Error: Please ensure all fields are filled properly."
                            st.error(err)
                            st.session_state.qa_history.append({"role": "assistant", "content": err})
                        else:
                            err = f"Backend Error: {response.json().get('detail', 'Unknown error occurred')}"
                            st.error(err)
                            st.session_state.qa_history.append({"role": "assistant", "content": err})
                    except requests.exceptions.Timeout:
                        err = "Request timed out. The model is taking too long to respond."
                        st.error(err)
                        st.session_state.qa_history.append({"role": "assistant", "content": err})
                    except requests.exceptions.ConnectionError:
                        err = "Could not connect to the API. Ensure FastAPI is running."
                        st.error(err)
                        st.session_state.qa_history.append({"role": "assistant", "content": err})

# ==========================================
# Main Interface: Toxic Detection
# ==========================================
elif mode == "🛡️ Toxic Detection":
    st.header("Toxic Comment Detection")
    st.markdown("Analyze comments dynamically to detect toxicity, abuse, or threats.")
    
    # Render existing chat history
    for msg in st.session_state.tox_history:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                if msg.get("is_error"):
                    st.error(msg["content"])
                else:
                    label = msg["label"]
                    conf = msg["confidence"]
                    
                    # Threshold Logic applied retroactively to history renders
                    if conf < confidence_threshold and label not in ["safe", "unknown"]:
                        st.markdown(f"**Classification:** :orange[UNCERTAIN] (Model guessed {label.upper()} but confidence {conf:.2f} is below slider threshold)")
                    else:
                        label_color = "green" if label == "safe" else "orange" if label == "unknown" else "red"
                        st.markdown(f"**Classification:** :{label_color}[{label.upper()}] (Confidence: {conf:.2f})")
                        
                    st.markdown(f"**Explanation:** {msg['explanation']}")
            else:
                st.markdown(msg["content"])
                
    # Input Trigger
    if comment := st.chat_input("Enter a comment to analyze...", key="tox_input"):
        # Edge case: empty input
        if not comment.strip():
            st.warning("Please provide a valid comment.")
        else:
            # Edge case: warn about truncation
            if len(comment) > 1000:
                st.toast("Comment exceeds 1000 characters. It will be truncated securely for the model.", icon="✂️")
                
            st.session_state.tox_history.append({"role": "user", "content": comment})
            with st.chat_message("user"):
                st.markdown(comment)
                
            with st.chat_message("assistant"):
                with st.spinner("Analyzing sentiment and toxicity..."):
                    try:
                        response = http.post(f"{API_URL}/predict", json={"comment": comment}, timeout=15.0)
                        
                        if response.status_code == 200:
                            data = response.json()
                            label = data.get("label", "unknown").lower()
                            conf = data.get("confidence", 0.0)
                            exp = data.get("explanation", "No explanation provided.")
                            
                            # Threshold Logic applied immediately
                            if conf < confidence_threshold and label not in ["safe", "unknown"]:
                                st.markdown(f"**Classification:** :orange[UNCERTAIN] (Model guessed {label.upper()} but confidence {conf:.2f} is below slider threshold)")
                            else:
                                label_color = "green" if label == "safe" else "orange" if label == "unknown" else "red"
                                st.markdown(f"**Classification:** :{label_color}[{label.upper()}] (Confidence: {conf:.2f})")
                                
                            st.markdown(f"**Explanation:** {exp}")
                            
                            st.session_state.tox_history.append({
                                "role": "assistant",
                                "is_error": False,
                                "label": label,
                                "confidence": conf,
                                "explanation": exp
                            })
                        elif response.status_code == 422:
                            err = "Validation Error: Please ensure the comment is filled."
                            st.error(err)
                            st.session_state.tox_history.append({"role": "assistant", "is_error": True, "content": err})
                        else:
                            err = f"Backend Error: {response.json().get('detail', 'Unknown error occurred')}"
                            st.error(err)
                            st.session_state.tox_history.append({"role": "assistant", "is_error": True, "content": err})
                            
                    except requests.exceptions.Timeout:
                        err = "Request timed out. The model is taking too long to respond."
                        st.error(err)
                        st.session_state.tox_history.append({"role": "assistant", "is_error": True, "content": err})
                    except requests.exceptions.ConnectionError:
                        err = "Could not connect to the API. Ensure FastAPI is running."
                        st.error(err)
                        st.session_state.tox_history.append({"role": "assistant", "is_error": True, "content": err})
