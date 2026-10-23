# The YouTube video series:

**How to Turn a LangGraph AI Agent into a Real CLI Tool:** https://youtu.be/pqg4TVD3FSY

**Building AI Agents with LangGraph + Google Gemini:** [Watch Here](https://youtube.com/live/E7kZoRpHWvo)

**The AI Architecture Cheat Sheet: Models, Tools & MCP:** https://youtu.be/RJbOTFCX_u8

**DeepSeek Harness Explained**: Why "Everything Is a Plugin" Changes EVERYTHING: https://youtu.be/pYcPKlbJCFo

### A Hands-On Workshop

**What we're building**: An AI Job Interviewer agent that conducts technical interviews, evaluates candidate answers, and adapts its questions based on performance.

**Why this is cool**: By the end, you'll have a stateful, multi-step AI agent that reasons, uses tools, remembers context, and makes decisions -- all running for free.

---

## Prerequisites & Setup (Do this BEFORE the workshop)

### 1. Get a Free Google Gemini API Key

1. Go to [Google AI Studio](https://aistudio.google.com/)
2. Sign in with your Google account
3. Click **"Get API Key"** in the top menu
4. Click **"Create API Key"**
5. Copy the key -- you'll need it soon

> **Cost**: Completely free. Google AI Studio gives you 20 requests/minute for Gemini 2.5 Flash. More than enough for our workshop.

### 2. Set Up Your Python Environment

```bash
# Create a project folder
mkdir ai-interviewer && cd ai-interviewer

# Create a virtual environment (Python 3.10+ required)
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install langgraph langchain-google-genai

# Set your API key
export GOOGLE_API_KEY="your-key-here"  # On Windows: set GOOGLE_API_KEY=your-key-here
```

### 3. Verify Everything Works

Create a file called `verify.py`:

```python
from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
response = model.invoke("Say 'Ready to build agents!' in a fun way")
print(response.content)
```

Run it:
```bash
python 0_verify.py
```

If you see a fun response, you're all set!

---

## Workshop Agenda

| Time | Section | What You'll Learn |
|------|---------|-------------------|
| 0:00 - 0:15 | Part 1: Why Agents? | Concepts, LangGraph architecture |
| 0:15 - 0:40 | Part 2: Your First Graph | StateGraph, nodes, edges, state |
| 0:40 - 1:05 | Part 3: Adding Brains | Tools, ReAct pattern, conditional routing |
| 1:05 - 1:20 | Part 4: Memory & Persistence | Checkpointers, multi-turn conversations |
| 1:20 - 1:30 | Part 5: Wrap-Up | What's next, resources, Q&A |

---

## Part 1: Why Agents? (15 min)

### The Problem with Simple Chatbots

A regular chatbot is like a vending machine: you put in a question, you get out an answer. Done.

An **agent** is more like a coworker: it can think about what to do, use tools to look things up, make decisions, change its approach, and remember what happened before.

### What is LangGraph?

**LangGraph** is a framework for building AI agents as **graphs** -- think of it as a flowchart for AI:

```
       +-------+
       | START |
       +---+---+
           |
     +-----v-----+
     |  Ask a     |
     |  Question  |
     +-----+------+
           |
     +-----v------+       +----------+
     |  Evaluate   +------>  Look up  |
     |  Answer     |       |  rubric  |
     +-----+------+       +----+-----+
           |                    |
     +-----v------+<-----------+
     |  Decide:    |
     |  Next Q or  |
     |  Wrap Up?   |
     +-----+------+
           |
       +---v---+
       |  END  |
       +-------+
```

**Key concepts** (we'll code all of these today):

| Concept | What it is | Analogy |
|---------|-----------|---------|
| **State** | Data that flows through the graph | The clipboard your agent carries around |
| **Nodes** | Functions that do work | Stations on an assembly line |
| **Edges** | Connections between nodes | Conveyor belts |
| **Conditional Edges** | Dynamic routing | "If X, go left. If Y, go right." |
| **Checkpointer** | Saves state between runs | Auto-save in a video game |

---

## Part 2: Your First Graph -- The Interviewer AI Agent

### Part 1.1: The Skeleton (Basic Graph)
In this step, we build the basic structure: the State (memory) and a simple Node (function).

Create a file named `1_basic.py`:

```python
import os
from typing import Annotated, TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# 1. Define State
# The "clipboard" that holds data as it moves through the graph.
class InterviewState(TypedDict):
    # add_messages: Appends new messages to the history instead of overwriting
    messages: Annotated[list, add_messages]
    candidate_name: str
    job_role: str

# 2. Define the LLM
if not os.environ.get("GOOGLE_API_KEY"):
    print("Error: GOOGLE_API_KEY is not set!")
    exit(1)

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

# 3. Define Nodes
def greet_node(state: InterviewState):
    """Generates a greeting."""
    name = state["candidate_name"]
    role = state["job_role"]

    greeting = (
        f"Hello {name}! I'm your AI interviewer for the {role} position. "
        "Let's start: Tell me about yourself."
    )
    # We return ONLY the update (the new message)
    return {"messages": [("assistant", greeting)]}

# 4. Build Graph
builder = StateGraph(InterviewState)
builder.add_node("greeter", greet_node)

builder.add_edge(START, "greeter")
builder.add_edge("greeter", END)

graph = builder.compile()

# 5. Run It
if __name__ == "__main__":
    print("--- Running Basic Graph ---")
    initial_state = {
        "candidate_name": "Alice",
        "job_role": "Python Developer",
        "messages": []
    }
    result = graph.invoke(initial_state)
    print(result["messages"][-1].content)
```

Run it: python `1_basic.py`

### Part 1.2: Adding Brains (Tools & Routing)

Now we make the agent smart. We give it Tools to look up requirements and score answers, and a Conditional Edge to decide when to use them.

Create a file named `2_tools.py`

```python
from typing import Annotated, TypedDict, Literal
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# --- STATE ---
class InterviewState(TypedDict):
    messages: Annotated[list, add_messages]
    candidate_name: str
    job_role: str

# --- TOOLS ---
@tool
def get_job_requirements(role: str) -> str:
    """Returns the required skills for a specific job role."""
    data = {
        "Python Developer": "Must know: Python, Django/Flask, SQL, Git.",
        "Data Scientist": "Must know: Pandas, Scikit-Learn, SQL, Statistics.",
    }
    return data.get(role, "General coding skills and problem solving.")

@tool
def score_answer(answer: str) -> str:
    """Scores the candidate's answer on a scale of 1-5."""
    # Simple logic for demo purposes
    score = 3
    if "experience" in answer.lower(): score += 1
    if "built" in answer.lower(): score += 1
    return f"Score: {score}/5. Analysis: Candidate mentioned relevant keywords."

tools = [get_job_requirements, score_answer]

# --- LLM WITH TOOLS ---
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.6)
llm_with_tools = llm.bind_tools(tools)

# --- NODES ---
def chatbot_node(state: InterviewState):
    """Decides what to do: call a tool or speak to the user."""
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

def tools_node(state: InterviewState):
    """Executes the tool calls requested by the LLM."""
    last_message = state["messages"][-1]
    results = []
    
    # Map tool names to actual functions
    tool_map = {t.name: t for t in tools}
    
    for tool_call in last_message.tool_calls:
        selected_tool = tool_map[tool_call["name"]]
        output = selected_tool.invoke(tool_call["args"])
        results.append(
            ToolMessage(content=str(output), tool_call_id=tool_call["id"])
        )
    return {"messages": results}

# --- ROUTING LOGIC ---
def should_continue(state: InterviewState) -> Literal["tools", "end"]:
    last_message = state["messages"][-1]
    # If LLM wants to use tools, go to 'tools' node
    if last_message.tool_calls:
        return "tools"
    # Otherwise, stop and wait for user input
    return "end"

# --- GRAPH ---
builder = StateGraph(InterviewState)

builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", tools_node)

builder.add_edge(START, "chatbot")

# Conditional Edge: Chatbot -> (Tools OR End)
builder.add_conditional_edges(
    "chatbot",
    should_continue,
    {"tools": "tools", "end": END}
)

# Tool Edge: Tools -> Chatbot (Loop back so LLM can read the tool output)
builder.add_edge("tools", "chatbot")

graph = builder.compile()

# --- RUN IT ---
if __name__ == "__main__":
    print("--- Running Tool Graph ---")
    
    # We simulate a conversation history where the user just answered
    simulation_state = {
        "candidate_name": "Bob",
        "job_role": "Python Developer",
        "messages": [
            ("user", "Hi, I'm applying for Python Developer. What do I need to know?"),
        ]
    }
    
    # The agent should call 'get_job_requirements' then answer
    events = graph.stream(simulation_state)
    for event in events:
        for key, value in event.items():
            print(f"\n[Node: {key}]")
            # Print the last message content from this node
            if "messages" in value:
                print(value["messages"][-1])
```

Run it: python `2_tools.py`

Observe how it enters the 'tools' node, gets the requirements, and loops back to 'chatbot' to give the final answer.

### Part 1.3: The Final Agent (Memory & Loop)
This is the complete application. We add MemorySaver to remember the conversation across turns and an Interactive Loop so you can actually chat with it.

Create a file named `3_final.py`

```python
import uuid
from typing import Annotated, TypedDict, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# ================= STATE =================
class InterviewState(TypedDict):
    messages: Annotated[list, add_messages]
    candidate_name: str
    job_role: str
    question_count: int  # Track how many questions asked

# ================= TOOLS =================
@tool
def get_job_requirements(role: str) -> str:
    """Get technical requirements for a role."""
    reqs = {
        "Backend": "Python, SQL, API design, scalable systems.",
        "Frontend": "React, CSS, Accessibility, State management.",
    }
    return reqs.get(role, "General software engineering skills.")

@tool
def evaluate_response(response: str) -> str:
    """Analyze the candidate's response for quality."""
    # In a real app, this might call another LLM or use complex logic
    length = len(response.split())
    if length < 5:
        return "Assessment: Too short. Ask them to elaborate."
    return "Assessment: Good length. Verify specific technical details next."

tools = [get_job_requirements, evaluate_response]

# ================= MODEL =================
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
llm_with_tools = llm.bind_tools(tools)

# ================= NODES =================
def interviewer_node(state: InterviewState):
    """Main logic: Interview the candidate."""
    name = state["candidate_name"]
    role = state["job_role"]
    count = state.get("question_count", 0)
    
    # System prompt injection
    system_msg = (
        f"You are an expert technical interviewer for a {role} position. "
        f"Candidate name: {name}. "
        f"You have asked {count} questions so far. "
        "Goal: Assess their skills. Use tools to check requirements or evaluate answers. "
        "Be professional but encouraging. Keep questions concise."
    )
    
    # We prepend the system message to the history for this call only
    messages = [("system", system_msg)] + state["messages"]
    
    response = llm_with_tools.invoke(messages)
    
    # If the response is text (not a tool call), we count it as a question
    # (unless it's just the very first greeting)
    is_question = bool(response.content and not response.tool_calls)
    new_count = count + 1 if is_question else count
    
    return {"messages": [response], "question_count": new_count}

def tool_node(state: InterviewState):
    """Execute tools."""
    last_msg = state["messages"][-1]
    tool_map = {t.name: t for t in tools}
    results = []
    
    for call in last_msg.tool_calls:
        tool_func = tool_map[call["name"]]
        res = tool_func.invoke(call["args"])
        results.append(ToolMessage(content=str(res), tool_call_id=call["id"]))
        
    return {"messages": results}

# ================= ROUTING =================
def router(state: InterviewState) -> Literal["tools", "end"]:
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "tools"
    return "end"

# ================= GRAPH BUILD =================
builder = StateGraph(InterviewState)

builder.add_node("interviewer", interviewer_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "interviewer")
builder.add_conditional_edges("interviewer", router, {"tools": "tools", "end": END})
builder.add_edge("tools", "interviewer")

# ADD MEMORY
memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

# ================= MAIN LOOP =================
if __name__ == "__main__":
    print("--- AI INTERVIEWER LIVE ---")
    name = input("Your Name: ") or "Guest"
    role = input("Role (Backend/Frontend): ") or "Backend"
    
    # Unique thread ID for this conversation
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    
    # Initialize State
    initial_update = {
        "candidate_name": name, 
        "job_role": role, 
        "question_count": 0,
        # Injection to start the conversation
        "messages": [("user", "I am ready for my interview.")] 
    }
    
    # First turn (Agent starts)
    for event in graph.stream(initial_update, config=config):
        for val in event.values():
            if "messages" in val:
                msg = val["messages"][-1]
                if msg.content:
                    print(f"\nAI: {msg.content}")

    # Conversation Loop
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["quit", "exit"]:
            break
            
        # Stream the agent's response
        # We only pass the NEW message. MemorySaver loads the rest.
        for event in graph.stream({"messages": [("user", user_input)]}, config=config):
            for val in event.values():
                if "messages" in val:
                    msg = val["messages"][-1]
                    # Only print actual text, not internal tool messages
                    if msg.content and not msg.tool_calls:
                        print(f"\nAI: {msg.content}")
```

Run it: python `3_final.py`

### Common Issues
1. **"No module named langchain_google_genai"** -- `pip install langchain-google-genai`
2. **"Invalid API key"** -- Check `GOOGLE_API_KEY` env var is set
3. **Rate limiting** -- Gemini free tier is 20 RPM. If hit, wait 60 seconds
4. **Tool calls not working** -- Make sure you're using `llm_with_tools`, not `llm`
5. **Empty responses** -- Some Gemini models return tool calls without content. The ReAct loop handles this
