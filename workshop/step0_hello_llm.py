"""
STEP 0 — GCP wiring + hello LLM
================================
Goal: One file. Vertex AI auth working. LLM responds.

Teaching moment:
  - ADC (Application Default Credentials) vs API key string.
  - `gcloud auth application-default login` writes a credential file;
    ChatGoogleGenerativeAI picks it up automatically — no key in code.
  - Passing project= switches the same class to Vertex AI backend.
  - Billing goes through your GCP project (and your GCP credits).

Setup before running:
  gcloud services enable aiplatform.googleapis.com
  gcloud auth application-default login
  Set VERTEXAI_PROJECT in your .env or export it in the shell.
"""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
PROJECT_ID = os.environ.get("VERTEXAI_PROJECT", "your-gcp-project-id")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    project=PROJECT_ID,
)

response = llm.invoke(
    "You are a technical interviewer. Ask me one concise system design question."
)

# response.content may be a list of blocks in langchain-google-genai 4.x
content = response.content
if isinstance(content, list):
    content = " ".join(
        b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text"
    )
print(content)
