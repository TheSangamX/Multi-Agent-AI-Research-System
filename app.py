"""
Streamlit UI for the Multi-Agent AI Research System.

Run:
    streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from pipeline import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔬", layout="wide")


# =====================================================
# Sidebar: how it works
# =====================================================
with st.sidebar:
    st.header("🔬 How it works")
    st.markdown(
        """
1. **🔎 Search agent** finds reliable sources on the web
2. **📖 Reader agent** opens the best pages and takes notes
3. **✍️ Writer** turns the notes into a structured report
4. **🧐 Critic** scores the report and suggests improvements
5. **🔁 Feedback loop:** if the score is below 7, the report is rewritten once
"""
    )

    # Architecture diagram (only shown if the image exists in the repo)
    diagram = Path(__file__).parent / "assets" / "architecture.png"
    if diagram.exists():
        with st.expander("🧠 Architecture diagram"):
            st.image(str(diagram), width="stretch")

    st.divider()
    st.caption("Built with LangChain, Groq (gpt-oss), Tavily and Streamlit")


# =====================================================
# Header + input
# =====================================================
st.title("🔬 Multi-Agent AI Research System")
st.write("Enter a topic. A team of AI agents will research it and write a reviewed report.")

with st.form("research_form"):
    topic = st.text_input("Research topic", placeholder="Latest developments in electric vehicles")
    submitted = st.form_submit_button("Start research", type="primary")


# =====================================================
# Run the pipeline with live progress
# =====================================================
if submitted:
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.status("Agents are working...", expanded=True) as status:
            try:
                result = run_research(topic.strip(), on_step=st.write)
                st.session_state.result = result     # keep the result after reruns
                status.update(label="Research complete!", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Something went wrong", state="error")
                if "tokens per day" in str(e):
                    st.warning(
                        "Today's free Groq quota for this model is used up. "
                        "Please try again later, or switch the model name in agents.py."
                    )
                else:
                    st.error(f"Error: {e}")
                    st.info("If this is a rate limit error, wait a minute and try again.")


# =====================================================
# Show results
# =====================================================
result = st.session_state.get("result")

if result:
    critique = result["critique"]

    st.divider()
    st.subheader(f"📄 Results for: {result['topic']}")

    # Top summary cards
    col1, col2, col3 = st.columns(3)
    col1.metric("Critic score", f"{critique.score}/10")
    col2.metric("Rewritten", "Yes" if result["rewritten"] else "No")
    col3.metric("Verdict", "Good" if critique.score >= 7 else "Needs work")

    tab_report, tab_review, tab_notes, tab_sources = st.tabs(
        ["📄 Report", "🧐 Review", "📖 Research notes", "🔎 Sources"]
    )

    with tab_report:
        st.markdown(result["report"])
        st.download_button(
            "⬇️ Download report (.md)",
            data=result["report"],
            file_name=f"{result['topic'][:40].replace(' ', '_')}_report.md",
            mime="text/markdown",
        )

    with tab_review:
        st.markdown(f"**Verdict:** {critique.verdict}")

        st.markdown("#### ✅ Strengths")
        for item in critique.strengths:
            st.markdown(f"- {item}")

        st.markdown("#### 🛠️ Improvements")
        for item in critique.improvements:
            st.markdown(f"- {item}")

    with tab_notes:
        st.markdown(result["research_notes"])

    with tab_sources:
        st.markdown(result["search_output"])