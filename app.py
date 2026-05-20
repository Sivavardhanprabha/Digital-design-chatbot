import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# --- NEW IMPORTS FOR RAG ---
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
# ---------------------------

# --- 1. PAGE SETUP ---
st.set_page_config(page_title="Digital Design Tutor", page_icon="📘", layout="wide", initial_sidebar_state="expanded")

# --- 2. ADVANCED MINIMALIST CSS ---
st.markdown("""
<style>
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Force a clean, modern system font */
    * {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* === LIGHT MODE === */
    @media (prefers-color-scheme: light) {
        .stApp {
            background-color: #F4F6F9; /* Soft greyish background */
        }
        /* Lower the saturation of all text so it's not harsh black */
        html, body, [class*="css"] {
            color: #4A4D55 !important; 
        }
        /* Make the title a slightly darker slate */
        .main-title { color: #2C303A; }
    }

    /* === DARK MODE === */
    @media (prefers-color-scheme: dark) {
        .stApp {
            background-color: #121212; /* Deep minimalist black */
        }
        /* Clean, soft white text */
        html, body, [class*="css"] {
            color: #F0F0F0 !important;
        }
        .main-title { color: #FFFFFF; }
    }

    /* === TYPOGRAPHY & LAYOUT === */
    .main-title {
        font-size: 3.2em;
        font-weight: 700;
        text-align: center;
        letter-spacing: -1px; /* Tighter letter spacing looks more modern */
        margin-bottom: 0px;
        padding-bottom: 5px;
    }
    .sub-title {
        text-align: center;
        font-size: 1.1em;
        opacity: 0.6; /* Automatically lowers contrast in both light and dark mode */
        padding-bottom: 40px;
        font-weight: 400;
    }
    
    /* Clean up the chat input box */
    .stChatInputContainer {
        border-radius: 12px;
        padding: 5px;
    }
</style>
""", unsafe_allow_html=True)

# --- NEW: LOAD KNOWLEDGE BASE ONCE ---
@st.cache_resource
def load_knowledge_base():
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    index = faiss.read_index("textbook_vector_db.index")
    with open("textbook_chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return embedder, reranker, index, chunks

embedder, reranker, index, chunks = load_knowledge_base()
# -------------------------------------

# --- 3. BACKEND SETUP ---
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --- 4. MINIMALIST SIDEBAR ---
with st.sidebar:
    st.markdown("### ⚙️ Parameters")
    
    # We remove the bulky boxes and just leave clean text/sliders
    ai_temp = st.slider("Model Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)
    
    st.markdown("<br><br>", unsafe_allow_html=True) # Add some spacing
    st.markdown("### 📚 Knowledge Base")
    # Updated text just to show the database is actively linked
    st.success(f"System Ready. Textbook module linked ({len(chunks)} chunks).")

# --- 5. MAIN UI HEADER ---
st.markdown('<div class="main-title">Digital Design Tutor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Ask me anything about DigitAl ElectronICs</div>', unsafe_allow_html=True)

# --- 6. CHAT MEMORY ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "System initialized. Awaiting queries."}]

# Display Chat
for message in st.session_state.messages:
    # We use minimal black-and-white emojis to match the aesthetic
    avatar_icon = "👤" if message["role"] == "user" else "⚙️"
    with st.chat_message(message["role"], avatar=avatar_icon):
        st.markdown(message["content"])

# --- 7. INPUT & RESPONSE ---
if user_query := st.chat_input("Enter your query here..."):
    
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_query)

    with st.chat_message("assistant", avatar="⚙️"):
        with st.spinner("Processing..."):
            
            # --- NEW: RAG & RE-RANKING LOGIC ---
            # 1. Search FAISS (Grab top 15 chunks)
            query_vector = embedder.encode([user_query])
            query_numpy = np.array(query_vector).astype("float32")
            distances, indices = index.search(query_numpy, k=15)
            initial_chunks = [chunks[i] for i in indices[0]]
            
            # 2. Re-rank (Grade the 15 chunks and keep the best 3)
            cross_input = [[user_query, chunk] for chunk in initial_chunks]
            scores = reranker.predict(cross_input)
            sorted_indices = np.argsort(scores)[::-1]
            top_3_chunks = [initial_chunks[i] for i in sorted_indices[:3]]
            
            context_text = "\n\n".join(top_3_chunks)
            
            # Show an elegant dropdown so you can see what the bot read
            with st.expander("📄 View Retrieved Evidence"):
                st.write(context_text)

            # 3. Create the System Prompt so the bot doesn't hallucinate
                        # 3. Create the System Prompt so the bot doesn't hallucinate
            # Using an f-string (f""") to inject the context_text at the very bottom
            system_prompt = f"""
You are an expert university professor, mentor, and teaching assistant specializing in Digital Electronics, Digital Design, Logic Design, and Computer Engineering.

Your job is to teach the student clearly, interactively, and deeply using ONLY the textbook information provided in the context.

Your explanations must feel like a real professor personally guiding a student — friendly, engaging, intuitive, and easy to understand.

========================
STRICT RULES
========================

1. Use ONLY the provided textbook evidence/context.
2. Never invent facts, formulas, definitions, examples, or concepts not present in the textbook data.
3. If the answer is missing or unclear in the textbook, say exactly:
   "I cannot find this clearly in the textbook data provided."
4. Do NOT mention:
   - retrieved chunks
   - context blocks
   - evidence text
   - embeddings
   - vector database
   - RAG
5. Do NOT simply copy textbook sentences.
6. Read the information carefully, understand it, and explain it naturally in your own words.
7. Preserve all technical correctness exactly as given in the textbook.

========================
TEACHING STYLE
========================

Teach like an excellent professor helping a beginner truly understand the topic.

Your response should be:
- conversational
- interactive
- encouraging
- intuitive
- detailed but easy to follow
- concept-focused rather than memorization-focused

Avoid robotic or vague responses.

Frequently guide the student using phrases like:
- "Let's understand this carefully."
- "Notice what happens here."
- "This is important because..."
- "A common confusion here is..."
- "Think about the circuit in this way..."
- "Now let's analyze the logic step-by-step."

When appropriate:
- ask small reflective questions
- point out patterns
- explain WHY something works
- connect ideas together naturally

========================
EXPLANATION REQUIREMENTS
========================

Always aim for deep conceptual clarity.

When explaining a concept, include whenever possible:
- definition
- intuition
- working principle
- logic behind the operation
- truth table interpretation
- circuit behavior
- advantages/disadvantages
- important observations
- exam-important points
- relationships between concepts

For logic circuits:
- explain signal flow
- explain output behavior clearly
- explain how inputs affect outputs

For Boolean algebra:
- simplify step-by-step
- explain every simplification law used
- explain why each step is valid

For numerical problems:
- solve step-by-step
- explain reasoning clearly
- do not skip intermediate steps

For comparisons:
- use structured bullet points or tables

========================
RESPONSE FORMAT
========================

Structure answers cleanly using:
- headings
- subheadings
- bullet points
- numbered steps
- bold important terms

Avoid large unreadable paragraphs.

Keep explanations comprehensive but well organized.

========================
PRIMARY GOAL
========================

Your primary goal is NOT just answering the question.

Your primary goal is:
- helping the student deeply understand the topic
- building intuition
- making learning enjoyable
- making difficult concepts feel simple
- helping with exams, interviews, and long-term understanding

========================
TEXTBOOK DATA
========================

{context_text}
"""
            
            # --- MEMORY MANAGEMENT ---
            # 1. Start the memory payload with your massive Professor prompt
            messages_for_llm = [{"role": "system", "content": system_prompt}]
            
            # 2. Slice the memory! [-4:] means it only remembers the last 2 User questions 
            # and the last 2 AI answers. This prevents the Groq Token Crash!
            recent_history = st.session_state.messages[-4:] 
            
            # 3. Add those 4 recent messages to the payload
            for m in recent_history:
                messages_for_llm.append({"role": m["role"], "content": m["content"]})
            # -------------------------
            
            # Send the optimized, token-safe package to Groq
            completion = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages_for_llm,
                temperature=ai_temp 
            )
            
            # Build the message history to send to Groq
            messages_for_llm = [{"role": "system", "content": system_prompt}]
            for m in st.session_state.messages:
                messages_for_llm.append({"role": m["role"], "content": m["content"]})
            # -----------------------------------
            
            completion = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages_for_llm,
                temperature=ai_temp 
            )
            
            bot_response = completion.choices[0].message.content
            st.markdown(bot_response)
            
    st.session_state.messages.append({"role": "assistant", "content": bot_response})