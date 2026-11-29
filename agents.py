"""
Agents and chains for the research system.

- search_agent : decides what to search and finds good sources   (agent + web_search)
- reader_agent : picks the best URL and reads it in depth         (agent + scrape_url)
- writer_chain : turns the research into a structured report      (LCEL chain)
- critic_chain : reviews the report and gives a score + feedback  (LCEL chain + Pydantic)

Rule used here:
    LLM decides what to do  -> agent  (create_agent)
    Fixed task              -> chain  (prompt | model | parser)

Rate limits:
    Groq's free tier allows 8000 tokens per minute PER MODEL.
    So the work is split across two models to share the load.
"""

from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from tools import scrape_url, web_search

load_dotenv()


# =====================================================
# Models (different models = separate rate limits)
# =====================================================
# Change these names if one model's daily quota runs out.
# gpt-oss-20b and gpt-oss-120b each have their own daily token limit on Groq.
AGENT_MODEL_NAME = "groq:openai/gpt-oss-120b"   # switch back to gpt-oss-20b tomorrow
WRITER_MODEL_NAME = "groq:openai/gpt-oss-120b"

# Model for the tool-using agents (search, reader)
agent_model = init_chat_model(
    AGENT_MODEL_NAME,
    temperature=0,
    max_retries=6,
    max_tokens=2000,
    reasoning_effort="low",
)

# Stronger model for writing the report
writer_model = init_chat_model(
    WRITER_MODEL_NAME,
    temperature=0,
    max_retries=6,
    max_tokens=2000,
    reasoning_effort="low",
)

# Same strong model for reviewing, but with a smaller output limit
critic_model = init_chat_model(
    WRITER_MODEL_NAME,
    temperature=0,
    max_retries=6,
    max_tokens=800,
    reasoning_effort="low",
)


# =====================================================
# 1. Search Agent
# =====================================================
SEARCH_PROMPT = """You are a research search specialist.
Your job: find the most relevant and reliable sources for the given topic.

- Use the web_search tool (you may search 1-2 times with different queries if needed).
- Choose sources that fit the topic:
  * For a general topic: official sites, well-known publications, research.
  * For a person or company: their own website, GitHub, LinkedIn, and news about them.
- Do not add dates or numbers that are not in the search results.
- Return ONLY a short list of the 5 best sources: title, URL and a one-line summary each.
- Do not use tables. Keep the whole answer under 250 words."""

search_agent = create_agent(
    agent_model,
    tools=[web_search],
    system_prompt=SEARCH_PROMPT,
)


# =====================================================
# 2. Reader Agent
# =====================================================
READER_PROMPT = """You are a research reader.
You will receive search results with URLs.

- Pick the 2 most useful URLs and read them with the scrape_url tool.
- Do not scrape YouTube, LinkedIn, Instagram, X or Facebook (they cannot be read),
  but you can still use their search snippets.
- If a page fails to load, skip it and try another URL.
- Extract the key facts, numbers, dates and insights related to the topic.
- Return clear notes and mention which URL each fact came from.
- Keep your notes under 400 words."""

reader_agent = create_agent(
    agent_model,
    tools=[scrape_url],
    system_prompt=READER_PROMPT,
)


# =====================================================
# 3. Writer Chain
# =====================================================
writer_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert research writer. Write clear, well-structured, factual reports "
     "in Markdown. Use ONLY the research provided. Do not invent facts, dates or numbers."),
    ("human",
     "Topic: {topic}\n\n"
     "Research notes:\n{research}\n\n"
     "Write a report with these sections:\n"
     "1. Introduction\n"
     "2. Key Findings (bullet points)\n"
     "3. Detailed Analysis\n"
     "4. Conclusion\n"
     "5. Sources (list the URLs used)"),
])

writer_chain = writer_prompt | writer_model | StrOutputParser()


# =====================================================
# 4. Critic Chain (structured output)
# =====================================================
class Critique(BaseModel):
    """Review of a research report."""
    score: int = Field(description="Overall quality score from 1 (poor) to 10 (excellent)")
    strengths: List[str] = Field(description="What the report does well (at most 4 items)")
    improvements: List[str] = Field(description="Specific suggestions to improve the report (at most 4 items)")
    verdict: str = Field(description="One-line overall verdict")


critic_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict but fair research report reviewer. Judge accuracy, structure, "
     "depth, clarity and use of sources. "
     "Always fill ALL fields: score, strengths, improvements and verdict. "
     "Give at most 4 strengths and at most 4 improvements."),
    ("human", "Topic: {topic}\n\nReport:\n{report}\n\nReview this report."),
])

# json_schema = strict mode: the model must return every field of Critique
critic_chain = critic_prompt | critic_model.with_structured_output(Critique, method="json_schema")


# =====================================================
# Quick test: runs only with `python agents.py`
# =====================================================
if __name__ == "__main__":
    topic = "Latest developments in AI agents"

    result = search_agent.invoke(
        {"messages": [{"role": "user", "content": f"Find sources about: {topic}"}]}
    )
    print("===== SEARCH AGENT OUTPUT =====")
    print(result["messages"][-1].content)