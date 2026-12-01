# 🔬 Multi-Agent AI Research System

A team of AI agents that researches any topic on the web, writes a structured report, and then reviews its own work.

Enter a topic → agents search the web, read the best sources, write a report, score it, and rewrite it if the score is low.

**🔗 Live demo:** [thesangamx-multi-agent-ai-research-system.streamlit.app](https://thesangamx-multi-agent-ai-research-system.streamlit.app)

![App screenshot](assets/screenshot.png)

---

## ✨ Features

- **🔎 Search agent**: decides what to search and finds reliable sources (Tavily)
- **📖 Reader agent**: picks the most useful pages and extracts key facts (BeautifulSoup)
- **✍️ Writer**: turns the research notes into a structured Markdown report
- **🧐 Critic**: scores the report (1–10) with strengths and improvements, using structured output (Pydantic)
- **🔁 Self-improving feedback loop**: if the score is below 7, the writer rewrites the report once using the critic's feedback
- **⏳ Rate-limit handling**: automatically waits and retries when the API's per-minute limit is reached
- **🖥️ Streamlit UI**: live progress for every step, tabs for report / review / notes / sources, and a download button

---

## 🧠 How it works

```mermaid
flowchart LR
    A[Topic] --> B[🔎 Search agent]
    B --> C[📖 Reader agent]
    C --> D[✍️ Writer]
    D --> E[🧐 Critic]
    E -- score ≥ 7 --> F[✅ Final report]
    E -- score < 7 --> G[🔁 Rewrite with feedback]
    G --> E
```

**Detailed architecture** (which file does what, and how data moves between them):

![Architecture diagram](assets/architecture.png)

**Design choice: agents vs chains**

| Step | Built with | Why |
|---|---|---|
| Search | `create_agent` + `web_search` tool | The LLM decides what and how many times to search |
| Read | `create_agent` + `scrape_url` tool | The LLM decides which URLs are worth reading |
| Write | LCEL chain (`prompt \| model \| parser`) | Fixed task: research in, report out |
| Critique | LCEL chain + `with_structured_output` | Fixed task with a strict output schema |

Rule: **if the LLM needs to decide → agent. If the task is fixed → chain.**

---

## 📄 Sample output

Example run for the topic **"Claude Fable 5.2"**: the critic scored the report **8/10**, so no rewrite was needed.

👉 [View the full sample report (PDF)](assets/sample-report-claude-fable-5-2.pdf)

---

## 🛠️ Tech stack

- **LangChain** (`create_agent`, LCEL chains, tools)
- **Groq**: `openai/gpt-oss-20b` and `openai/gpt-oss-120b`
- **Tavily**: web search API
- **BeautifulSoup + requests**: web scraping
- **Pydantic**: structured output for the critic
- **Streamlit**: web UI
- **uv**: package management

---

## 📁 Project structure

```
├── assets/         # screenshot, architecture diagram and sample report
├── tools.py        # web_search and scrape_url tools
├── agents.py       # search agent, reader agent, writer chain, critic chain
├── pipeline.py     # runs all steps in order + feedback loop + rate-limit retry
├── app.py          # Streamlit UI
├── requirements.txt
└── pyproject.toml
```

---

## 🚀 Run it locally

**1. Clone the repo**
```bash
git clone https://github.com/TheSangamX/Multi-Agent-AI-Research-System.git
cd Multi-Agent-AI-Research-System
```

**2. Install dependencies** (with [uv](https://docs.astral.sh/uv/))
```bash
uv sync
```
or with pip:
```bash
pip install -r requirements.txt
```

**3. Add your API keys**

Create a `.env` file in the project folder:
```
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
```
Both have free tiers: [Groq](https://console.groq.com) and [Tavily](https://tavily.com).

**4. Run the app**
```bash
streamlit run app.py
```

You can also run the pipeline in the terminal:
```bash
python pipeline.py
```

---

## ☁️ Deployment

The app is deployed on **Streamlit Community Cloud**. API keys are added in the app's **Secrets** settings (not in the repo):
```toml
GROQ_API_KEY = "your_groq_key"
TAVILY_API_KEY = "your_tavily_key"
```

---

## ⚠️ Notes on free-tier limits

Groq's free tier has per-minute and per-day token limits for each model. To stay within them, this project:
- splits the work across two models (separate limits),
- limits how much page text is sent to the LLM,
- waits and retries automatically on per-minute limits.

If a model's daily limit is reached, change `AGENT_MODEL_NAME` / `WRITER_MODEL_NAME` in `agents.py`.

---

## 🔮 Future improvements

- Let users enter their own API key in the UI
- Export the report as PDF
- Run search and reading for multiple sub-questions in parallel
- Add source credibility scoring
- Handle people with the same name (entity disambiguation) when researching a person

---

## 👤 Author

**Sangam Gupta**: [GitHub](https://github.com/TheSangamX) · [Portfolio](https://www.sangamgupta.in)