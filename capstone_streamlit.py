
import uuid
import streamlit as st

# ─────────────────────────────────────────
#  Page configuration
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Physics Study Buddy",
    page_icon="P",
    layout="wide",
)

# ─────────────────────────────────────────
#  Load agent (cached — loads once)
# ─────────────────────────────────────────
@st.cache_resource
def load_agent():
    from agent import app, embedder, collection
    return app, embedder, collection

agent_app, embedder, collection = load_agent()

# ─────────────────────────────────────────
#  Session state init
# ─────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "user_name" not in st.session_state:
    st.session_state.user_name = None

# ─────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A5F;
        text-align: center;
        padding: 0.5rem 0 0.2rem 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #5A7FA8;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .topic-badge {
        background-color: #E8F0FE;
        color: #1E3A5F;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.78rem;
        margin: 2px;
        display: inline-block;
    }
    .source-tag {
        background-color: #FFF3CD;
        color: #856404;
        border-radius: 8px;
        padding: 2px 8px;
        font-size: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## Physics Study Buddy")
    st.markdown("An **Agentic AI** assistant for B.Tech Physics students. Ask me anything — concepts, formulas, derivations, or problems!")

    st.markdown("---")
    st.markdown("### 📚 Topics Covered")
    topics = [
        "Newton's Laws", "Kinematics", "Work & Energy",
        "Gravitation", "Waves & SHM", "Thermodynamics",
        "Electrostatics", "Current Electricity", "Magnetism",
        "Optics", "Modern Physics", "Rotational Motion",
    ]
    for t in topics:
        st.markdown(f'<span class="topic-badge">{t}</span>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🛠️ Capabilities")
    st.markdown("- 📖 Knowledge base retrieval (ChromaDB)")
    st.markdown("- 🔢 Physics calculator (math expressions)")
    st.markdown("- 🧠 Multi-turn memory (remembers context)")
    st.markdown("- ✅ Self-reflection quality check")

    st.markdown("---")
    if st.button("🔄 New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.user_name = None
        st.rerun()

    st.markdown("---")
    st.caption(f"Session ID: `{st.session_state.thread_id[:8]}...`")

# ─────────────────────────────────────────
#  MAIN AREA
# ─────────────────────────────────────────
st.markdown('<div class="main-header"> Physics Study Buddy</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Your 24/7 AI-powered B.Tech Physics Assistant</div>', unsafe_allow_html=True)

# Welcome box
if not st.session_state.messages:
    st.info(
        "👋 **Hello! I'm your Physics Study Buddy.**\n\n"
        "Ask me anything about physics — whether it's a concept explanation, a formula derivation, or help with a problem. I'm here to assist you on your physics journey!"
    )

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🎓" if msg["role"] == "user" else "⚛️"):
        st.markdown(msg["content"])
        if msg.get("sources"):
            src_html = " ".join([f'<span class="source-tag">📌 {s}</span>' for s in msg["sources"]])
            st.markdown(f"**Sources:** {src_html}", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  CHAT INPUT
# ─────────────────────────────────────────
user_input = st.chat_input("Ask a question or type a math expression...")

if user_input:
    # Show user message
    with st.chat_message("user", avatar="🎓"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Build state with existing history
    from agent import PhysicsState
    from langchain_core.messages import HumanMessage

    current_messages = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]  # exclude just-added user msg
    ]

    initial_state: PhysicsState = {
        "question": user_input,
        "messages": current_messages,
        "route": "",
        "retrieved": "",
        "sources": [],
        "tool_result": "",
        "answer": "",
        "faithfulness": 1.0,
        "eval_retries": 0,
        "user_name": st.session_state.user_name,
    }

    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.chat_message("assistant", avatar="⚛️"):
        with st.spinner("Thinking..."):
            result = agent_app.invoke(initial_state, config=config)

        answer = result.get("answer", "I'm sorry, I couldn't generate an answer. Please try again.")
        sources = result.get("sources", [])
        faithfulness = result.get("faithfulness", 1.0)
        route = result.get("route", "")

        # Remember user name
        if result.get("user_name"):
            st.session_state.user_name = result["user_name"]

        st.markdown(answer)

        # Metadata row
        col1, col2 = st.columns([3, 1])
        with col1:
            if sources:
                src_html = " ".join([f'<span class="source-tag">📌 {s}</span>' for s in sources])
                st.markdown(f"**Sources:** {src_html}", unsafe_allow_html=True)
        with col2:
            route_icon = {"retrieve": "📖", "tool": "🔢", "memory_only": "💬"}.get(route, "🔍")
            st.caption(f"{route_icon} Route: `{route}` | Faith: `{faithfulness:.2f}`")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
