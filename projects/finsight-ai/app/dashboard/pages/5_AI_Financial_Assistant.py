
import streamlit as st

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="FinSight AI Assistant",
    page_icon="🤖",
    layout="wide",
)

# ==========================================
# 2. CHECK LOCAL AI AVAILABILITY
# ==========================================

try:
    from src.genai.rag_assistant import ask_finsight
    ASSISTANT_AVAILABLE = True

except ImportError:
    ask_finsight = None
    ASSISTANT_AVAILABLE = False


# ==========================================
# 3. PAGE HEADER
# ==========================================

st.title("🤖 FinSight AI Financial Assistant")

st.caption(
    "Ask questions about FinSight AI, financial analytics, "
    "anomaly detection, and explainable machine learning."
)

# ==========================================
# 4. LOCAL-ONLY MESSAGE
# ==========================================

if not ASSISTANT_AVAILABLE:
    st.info(
        "This assistant is available in the local version "
        "of FinSight AI using Ollama and the local knowledge base."
    )

    st.warning(
        "The online demo does not support the local Ollama "
        "AI assistant. The other analytics and ML features "
        "remain available online."
    )

    st.stop()


# ==========================================
# 5. ASSISTANT INFORMATION
# ==========================================

st.info(
    "This assistant uses a local Llama 3.2 model and "
    "retrieves information from FinSight AI documentation. "
    "It does not provide financial advice."
)

# ==========================================
# 6. CHAT HISTORY
# ==========================================

if "finsight_messages" not in st.session_state:
    st.session_state.finsight_messages = []

for message in st.session_state.finsight_messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            st.caption(
                "Sources: " + ", ".join(message["sources"])
            )


# ==========================================
# 7. USER QUESTION
# ==========================================

question = st.chat_input(
    "Ask FinSight AI a question..."
)

if question:

    st.session_state.finsight_messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # ======================================
    # 8. GENERATE AI RESPONSE
    # ======================================

    with st.chat_message("assistant"):

        with st.spinner("Searching knowledge base..."):

            try:
                result = ask_finsight(question)

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                if sources:
                    st.caption(
                        "Sources: " + ", ".join(sources)
                    )

            except Exception as error:

                answer = (
                    "Unable to generate a response. "
                    "Please check that Ollama is running "
                    "and the knowledge base is indexed."
                )

                sources = []

                st.error(answer)
                st.caption(
                    f"Technical details: {error}"
                )

    # ======================================
    # 9. SAVE ASSISTANT RESPONSE
    # ======================================

    st.session_state.finsight_messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )
