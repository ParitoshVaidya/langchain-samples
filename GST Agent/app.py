import streamlit as st

st.set_page_config(page_title="GST Agent", page_icon="⚖️")

st.title("⚖️ GST Agent: AI Engineering Demo")
st.markdown("🚀 **Agentic RAG with Self-Correction Guardrails**")

@st.cache_resource
def get_agent():
    try:
        from agent import app
        return app
    except Exception as e:
        st.error(f"Initialization Error: {e}")
        return None

agent_app = get_agent()

if prompt := st.chat_input("Ask: 'My turnover is 10L, do I need a GST number?'"):
    with st.chat_message("user"):
        st.markdown(prompt)

    if agent_app:
        with st.spinner("🤖 Agentic Logic in progress..."):
            result = agent_app.invoke({"question": prompt})
            with st.chat_message("assistant"):
                st.markdown(result["answer"])
                with st.expander("📚 View Grounding Sources"):
                    for s in result["context"]:
                        st.caption(f"- {s}")