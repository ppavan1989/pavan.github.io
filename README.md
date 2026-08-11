# Modern AI Agent Engineering — Beginner to Production Guide

> A practical learning path for understanding LLMs, RAG, Memory, Context Engineering, MCP, AI Agents, A2A, 12-Factor Agents, Agent Frameworks, LLM-as-a-Judge, Harness Engineering, Guardrails, and Evaluation.

---

# 1. The Big Picture

Before learning individual technologies, understand how they connect.

A modern AI application can roughly be visualized like this:

```text
                           USER
                             |
                             v
                    +----------------+
                    |   AI Agent     |
                    |  "Brain/Loop"  |
                    +----------------+
                      |     |      |
              --------      |       --------
             |              |               |
             v              v               v
         CONTEXT          MEMORY          TOOLS
             |              |               |
             |              |               |
             v              v               v
           RAG         Vector/DB/etc       MCP
                                             |
                                      ----------------
                                      |       |      |
                                      v       v      v
                                  APIs      DBs   Services

                             |
                             v
                    Other AI Agents
                             |
                            A2A
```

An easy mental model is:

```text
LLM
  = reasoning engine

Prompt
  = instructions for the current model call

Context
  = everything the LLM can see right now

RAG
  = retrieve external knowledge into context

Memory
  = save useful information for later

Tools
  = capabilities that let an agent do things

MCP
  = standard way to expose tools/context to AI systems

Agent
  = LLM + tools + instructions + decision loop

A2A
  = standard way for independent agents to communicate

Harness
  = infrastructure surrounding the model that makes the
    agent reliable, observable and safe

Evaluation
  = determine whether the entire system actually works
```

The most important realization is:

> **The LLM is only one component of a production AI system.**

---

# MODULE 1 — LLM Fundamentals

## 1.1 What is an LLM?

A Large Language Model predicts tokens.

Simplified:

```text
Input tokens
     |
     v
Transformer
     |
     v
Probability of next token
     |
     v
Next token
```

Suppose the input is:

```text
The capital of France is
```

The model could internally estimate:

```text
Paris      0.96
London     0.01
Berlin     0.005
...
```

and generate:

```text
Paris
```

The process repeats token by token.

---

# 1.2 Tokens

LLMs do not directly process words.

They process **tokens**.

For example:

```text
Observability is important
```

might conceptually become:

```text
["Observ", "ability", " is", " important"]
```

The exact tokenization depends on the model.

Tokens matter because they affect:

* context-window consumption
* latency
* cost
* memory usage
* retrieval design

---

# 1.3 Context Window

The context window is the information available to the model during a particular inference.

For an agent it could contain:

```text
SYSTEM INSTRUCTIONS

USER MESSAGE

MEMORY

RETRIEVED DOCUMENTS

AVAILABLE TOOLS

PREVIOUS TOOL CALLS

TOOL RESULTS

PREVIOUS CONVERSATION

CURRENT TASK STATE
```

Conceptually:

```text
+-------------------------------------------------------+
|                    CONTEXT WINDOW                     |
|                                                       |
| System Instructions                                  |
| User Request                                         |
| Previous Conversation                                |
| Retrieved RAG Documents                              |
| Memory                                               |
| Tool Definitions                                     |
| Tool Results                                         |
| Current Plan                                         |
| Current Task State                                   |
+-------------------------------------------------------+
                           |
                           v
                          LLM
```

This brings us to one of the most important ideas in modern agent engineering:

> More context is **not automatically better context**.

Modern context engineering focuses on supplying the smallest high-signal collection of information needed for the current decision.

---

# MODULE 2 — RAG

# 2.1 What is RAG?

RAG means:

**Retrieval-Augmented Generation**

Imagine asking an LLM:

```text
What was our API latency during yesterday's incident?
```

The base model does not know your private monitoring data.

So instead:

```text
Question
   |
   v
Search relevant knowledge
   |
   v
Retrieve information
   |
   v
Give information to LLM
   |
   v
Generate answer
```

That is RAG.

---

# 2.2 Why RAG exists

A model has knowledge acquired during training.

But organizations have constantly changing information:

```text
Runbooks
Wiki pages
Tickets
Logs
Metrics
Documentation
Product catalogs
Customer records
Policies
Source code
Incident reports
```

Retraining a model every time this information changes would be inefficient.

RAG separates:

```text
Model intelligence
        +
External knowledge
```

---

# 2.3 Basic RAG Pipeline

```text
Documents
    |
    v
Chunk documents
    |
    v
Generate embeddings
    |
    v
Vector Database
    |
    |
User Question
    |
    v
Question Embedding
    |
    v
Similarity Search
    |
    v
Top Relevant Chunks
    |
    v
LLM Context
    |
    v
Answer
```

---

# 2.4 Chunking

Imagine a document containing 100 pages.

You generally don't want to embed the entire document as one item.

Instead:

```text
Document

   |
   +--> Chunk 1
   |
   +--> Chunk 2
   |
   +--> Chunk 3
   |
   +--> Chunk 4
```

Example:

```text
Chunk 1:
Payment API architecture

Chunk 2:
Payment API timeout configuration

Chunk 3:
Payment API incident history

Chunk 4:
Payment API deployment process
```

Good chunking improves retrieval significantly.

---

# 2.5 Embeddings

An embedding converts information into a numeric vector representing aspects of semantic meaning.

Conceptually:

```text
"database latency problem"

        |
        v

[0.12, -0.84, 0.32, 0.11, ...]
```

A semantically similar sentence:

```text
"the database is responding slowly"
```

may produce a nearby vector.

This allows **semantic search**.

---

# 2.6 Dense Search

Dense retrieval uses embeddings.

It is good for:

```text
Semantic meaning
Synonyms
Concept similarity
Natural-language questions
```

For example:

```text
Query:
"Why is checkout slow?"

Document:
"Payment processing latency increased."

```

Even though the words differ, embeddings may determine that they are related.

---

# 2.7 Sparse Search / BM25

BM25 is a traditional keyword-oriented search algorithm.

It performs well for exact identifiers such as:

```text
ERROR-8472
payment-service-v2
customer_id
hostname
API endpoint
product SKU
```

Dense retrieval might understand meaning better.

BM25 may find exact terminology better.

---

# 2.8 Hybrid Search

Modern retrieval systems commonly combine both.

```text
Query
 |
 +------------------+
 |                  |
 v                  v
Dense Search     BM25 Search
 |                  |
 +--------+---------+
          |
          v
        Merge
          |
          v
       Reranker
          |
          v
       Best Results
```

This is called:

**Hybrid Retrieval**

---

# 2.9 Reranking

Suppose retrieval produces 30 candidates.

A reranker examines those candidates more carefully and determines which are most relevant.

```text
Retrieve 30
    |
    v
Rerank 30
    |
    v
Keep best 5
    |
    v
Send to LLM
```

Think:

```text
Retriever = fast candidate finder

Reranker = careful relevance judge
```

---

# 2.10 Query Rewriting

The user's question might be poor for searching.

Example:

```text
User:
"why did it happen again?"
```

Given conversation history, the system could rewrite it to:

```text
"Find previous incidents where checkout-service
latency exceeded the SLO due to database connection exhaustion."
```

The rewritten query usually retrieves better results.

---

# 2.11 HyDE

HyDE means:

**Hypothetical Document Embeddings**

Instead of directly embedding the user's question, the system first asks an LLM to imagine what a good answer/document might look like.

```text
Question

"Why is checkout slow?"

        |
        v

Generate hypothetical answer

"Checkout latency may increase because
database connection pools are exhausted..."

        |
        v

Embed hypothetical document

        |
        v

Search
```

It can help when questions and documents use different language.

---

# 2.12 Contextual Retrieval

A problem with normal chunking is loss of surrounding information.

Imagine retrieving:

```text
"The timeout was increased from 5 to 10 seconds."
```

What timeout?

Which service?

Contextual retrieval enriches a chunk with document-level context before indexing.

Conceptually:

```text
Original chunk:

"The timeout was increased from 5 to 10 seconds."

Enriched chunk:

"This section is from the checkout API configuration
document and discusses downstream payment-service
timeouts. The timeout was increased from 5 to 10 seconds."
```

Anthropic describes Contextual Retrieval as combining contextualized embeddings and contextualized BM25 to improve retrieval quality.

---

# 2.13 Naive RAG vs Advanced RAG

## Naive RAG

```text
Question
   ↓
Vector Search
   ↓
Top 5 documents
   ↓
LLM
```

Simple and useful.

But production systems often need more.

---

## Advanced RAG

```text
Question
   ↓
Intent Detection
   ↓
Query Rewrite
   ↓
Hybrid Search
   ↓
Metadata Filters
   ↓
Reranking
   ↓
Context Compression
   ↓
LLM
   ↓
Citation Verification
```

---

# 2.14 Agentic RAG

Traditional RAG automatically retrieves once.

Agentic RAG allows an **agent to decide when and how to search**.

Example:

```text
User:
Why did checkout fail yesterday?
```

Agent reasoning flow:

```text
Need incident information
        ↓
Search incident reports
        ↓
Need metrics
        ↓
Query Prometheus
        ↓
Need deployment history
        ↓
Search deployment system
        ↓
Need similar incidents
        ↓
Search knowledge base
        ↓
Combine evidence
        ↓
Answer
```

The retrieval process becomes dynamic.

This is an important transition:

```text
RAG
Retrieval pipeline decides what data to retrieve

Agentic RAG
Agent decides what information it needs
```

---

# MODULE 3 — MEMORY

Memory is one of the most misunderstood concepts in agent systems.

## RAG asks:

```text
"What external knowledge is relevant?"
```

## Memory asks:

```text
"What information from previous interactions or experiences
should this agent remember?"
```

---

# 3.1 Working Memory

Working memory contains information required for the current task.

Example:

```text
Current ticket: INC-1044
Service: checkout
Region: us-east
Current hypothesis: database connection exhaustion
```

Working memory is typically temporary.

---

# 3.2 Conversation / Session Memory

Example:

```text
User:
Investigate checkout.

Agent:
Which region?

User:
US-East.

Agent remembers:

region = US-East
```

Without session memory, the second message has insufficient context.

---

# 3.3 Profile Memory

Profile memory stores relatively stable information about a user or entity.

Example:

```json
{
  "preferred_language": "Python",
  "preferred_explanation": "beginner-friendly",
  "timezone": "America/New_York"
}
```

Profile memory is useful for personalization.

---

# 3.4 Episodic Memory

Episodic memory stores **events or experiences**.

Example:

```text
Episode #183

Date:
2026-07-10

Situation:
checkout latency increased

Investigation:
database connection pool exhausted

Action:
increased pool size

Result:
latency returned to normal
```

Later:

```text
Current incident:
checkout latency high
```

Agent can retrieve:

```text
"Something similar happened on July 10."
```

This resembles human memory of past experiences.

---

# 3.5 Semantic Memory

Semantic memory stores facts and learned knowledge.

Example:

```text
checkout-service depends on payment-service.

payment-service uses PostgreSQL.

checkout SLO = p95 < 500 ms.
```

These are not specific events.

They are **facts about the environment**.

---

# 3.6 Procedural Memory

Procedural memory stores knowledge about **how to perform something**.

Examples:

```text
How to investigate latency.

How to deploy checkout-service.

How to perform rollback.

How to create an incident channel.
```

Procedural memory can appear as:

```text
Runbooks
Skills
Procedures
Reusable prompts
Workflow definitions
Scripts
```

---

# 3.7 Graph Memory

Some knowledge is naturally relational.

Example:

```text
checkout
   |
depends_on
   |
payment-service
   |
depends_on
   |
postgres
```

Represented as a graph:

```text
[Checkout]
     |
 depends_on
     |
[Payment]
     |
 depends_on
     |
[PostgreSQL]
```

Graph memory helps answer questions like:

```text
What services could be affected if PostgreSQL fails?
```

---

# 3.8 Memory Lifecycle

Good memory systems require more than storing everything.

Think:

```text
Observe
   ↓
Decide what matters
   ↓
Store
   ↓
Consolidate
   ↓
Retrieve when relevant
   ↓
Update
   ↓
Forget when obsolete
```

A production memory system should answer:

```text
What should be remembered?

For how long?

Who is allowed to access it?

How should conflicting memories be resolved?

When should information expire?

How do we prevent incorrect model-generated information
from becoming permanent memory?
```

---

# MODULE 4 — CONTEXT ENGINEERING

Prompt engineering asks:

```text
"What instructions should I write?"
```

Context engineering asks:

```text
"What information should the model see right now?"
```

Anthropic describes context engineering as curating and maintaining the most useful set of tokens across instructions, tools, MCP information, external data and message history.

---

# 4.1 Context Anatomy

A production context might be assembled from:

```text
System Prompt
      +
Developer Rules
      +
User Request
      +
Current State
      +
Relevant Memory
      +
RAG Results
      +
Tool Schemas
      +
MCP Resources
      +
Recent Tool Results
      +
Task Plan
```

Or:

```text
                  CONTEXT BUILDER

System Prompt ----------+
Memory -----------------+
RAG --------------------+
Tool Definitions -------+----> LLM
Task State -------------+
User Message -----------+
Relevant History -------+
```

---

# 4.2 Why not give the model everything?

Because context is finite and attention is valuable.

Problems include:

```text
Irrelevant information
Conflicting instructions
Stale information
Huge tool outputs
Repeated conversation
Unnecessary tool definitions
Old errors
Unrelated memories
```

This can produce:

```text
context pollution
```

or reduced ability to focus on relevant information.

---

# 4.3 Progressive Disclosure

Instead of giving the model everything:

```text
AGENTS.md
500 pages
500 tools
all documentation
```

give it a map.

For example:

```text
AGENTS.md

Architecture -> docs/architecture/
SRE runbooks -> docs/runbooks/
Security -> docs/security/
Testing -> docs/testing/
```

The agent retrieves deeper information only when necessary.

OpenAI describes using a short repository map pointing agents toward deeper sources of truth rather than placing one enormous instruction manual into context.

---

# 4.4 Compaction

Long-running agents eventually accumulate too much history.

Compaction converts:

```text
100,000 tokens of history
```

into:

```text
Important decisions
Current state
Completed work
Known failures
Remaining tasks
Important references
```

Then the agent continues from this compressed representation.

---

# MODULE 5 — MCP

MCP stands for:

**Model Context Protocol**

The easiest beginner explanation:

> MCP is a standard way for an AI application to discover and use capabilities provided by external systems.

---

# 5.1 Before MCP

Imagine an agent needs:

```text
GitHub
Prometheus
Jira
Slack
Database
Kubernetes
Google Drive
```

Traditionally you might create custom integrations:

```text
Agent --> GitHub API adapter

Agent --> Jira adapter

Agent --> Prometheus adapter

Agent --> Slack adapter

Agent --> Kubernetes adapter
```

Every AI application implements integrations differently.

---

# 5.2 With MCP

Systems expose capabilities through a common protocol.

```text
                    AI APPLICATION
                          |
                     MCP Client
                          |
             --------------------------
             |            |           |
             v            v           v
       GitHub MCP    Prometheus MCP   Jira MCP
```

This creates a cleaner boundary between:

```text
Agent intelligence

and

External capabilities
```

---

# 5.3 MCP Server

An MCP server can expose capabilities such as:

```text
Tools
Resources
Prompts
```

Example tools:

```text
query_prometheus()

create_ticket()

restart_pod()

search_repository()
```

The model sees a structured definition rather than implementation details.

---

# 5.4 MCP Is Not the Agent

This distinction is critical.

```text
MCP
=
communication/integration protocol

Agent
=
decision-making system
```

MCP does not decide:

```text
Should I restart the pod?
```

The agent decides.

MCP gives the agent a standardized mechanism for executing the restart capability.

---

# 5.5 Old Stateful MCP

Earlier Streamable HTTP designs could maintain protocol-level sessions.

Simplified:

```text
Client
   |
Initialize
   |
   v
MCP Server
   |
Session ID
   |
   v
Client

Future requests:

Client
  |
Session ID
  |
Server
```

This can create infrastructure requirements such as:

```text
sticky routing
session storage
session recovery
```

---

# 5.6 Modern Stateless MCP

The MCP `2026-07-28` specification made a major architectural change: the protocol core became stateless. Requests are self-contained, and the protocol-level initialization session and `Mcp-Session-Id` model were removed.

Conceptually:

```text
Before

Request 1 ---> Server A
                 |
             Session
                 |
Request 2 ---> Server A


Now

Request 1 ---> Server A

Request 2 ---> Server C

Request 3 ---> Server B
```

Any suitable instance can process the request.

---

# 5.7 Stateless Does NOT Mean Your Application Cannot Have State

This distinction is extremely important.

Suppose a browser tool needs an ongoing browser session.

The tool could return:

```json
{
  "browser_id": "browser-17381"
}
```

The agent passes that identifier later:

```json
{
  "browser_id": "browser-17381",
  "url": "..."
}
```

So:

```text
Protocol
    =
stateless

Application workflow
    =
can still be stateful
```

The current MCP design explicitly supports carrying application state through visible handles rather than hidden transport sessions.

---

# MODULE 6 — AI AGENTS

A chatbot generally follows:

```text
User
  ↓
LLM
  ↓
Answer
```

An agent follows something closer to:

```text
User Goal
   ↓
Understand Goal
   ↓
Decide Next Action
   ↓
Use Tool
   ↓
Observe Result
   ↓
Decide Again
   ↓
Use Another Tool
   ↓
...
   ↓
Finish
```

OpenAI's Agents SDK describes agents around instructions, tools and runtime behavior such as handoffs, guardrails and structured outputs, while its runner can manage the tool/agent loop.

---

# 6.1 Basic Agent Loop

```python
context = [user_request]

while True:

    next_action = llm(context)

    if next_action.type == "final_answer":
        return next_action.answer

    tool_result = execute_tool(next_action)

    context.append(next_action)
    context.append(tool_result)
```

Conceptually:

```text
       +------------+
       |    LLM     |
       +------------+
          |      ^
          |      |
       action   result
          |      |
          v      |
       +------------+
       |    Tool    |
       +------------+
```

---

# 6.2 Workflow vs Agent

A workflow has predetermined control flow.

```text
Step A
  ↓
Step B
  ↓
Step C
```

An agent decides dynamically.

```text
             +--> Tool A
             |
Agent --------+--> Tool B
             |
             +--> Tool C
             |
             +--> Finish
```

Real systems often combine them:

```text
Deterministic workflow
       +
Agentic decision points
```

This is often more reliable than making everything autonomous.

---

# 6.3 ReAct

ReAct broadly combines:

```text
Reason
  ↓
Act
  ↓
Observe
  ↓
Reason
  ↓
Act
```

For example:

```text
Goal:
Investigate checkout latency.

Action:
query_metrics

Observation:
latency increased at 10:42

Action:
query_deployments

Observation:
deployment occurred at 10:39

Action:
query_logs

Observation:
database timeout errors

Final:
Likely regression introduced by deployment.
```

---

# 6.4 Planner-Executor

Another architecture separates planning from execution.

```text
User Goal
   |
   v
Planner
   |
   v
Plan
   |
   v
Executor
   |
   v
Tools
```

Example plan:

```text
1. Check metrics
2. Check recent deployments
3. Check error logs
4. Search previous incidents
5. Correlate findings
```

---

# 6.5 Router

A router chooses the specialist needed.

```text
User
 |
 v
Router Agent
 |
 +------> Billing Agent
 |
 +------> SRE Agent
 |
 +------> Security Agent
 |
 +------> Support Agent
```

---

# 6.6 Supervisor Pattern

```text
                  Supervisor
                /     |      \
               /      |       \
              v       v        v
         Research   Coding   Testing
          Agent     Agent     Agent
```

The supervisor:

```text
breaks down task
assigns work
checks progress
combines results
```

---

# 6.7 Agents as Tools

Sometimes a specialist agent can itself behave like a tool.

```text
Main Agent

tools:

search_web()
query_database()
security_agent()
code_review_agent()
```

The main agent doesn't necessarily surrender the conversation.

It asks a specialist to perform a bounded job.

---

# MODULE 7 — A2A

A2A means:

**Agent2Agent Protocol**

A2A solves a different problem from MCP.

MCP:

```text
Agent
  |
  v
Tool / Data Source
```

A2A:

```text
Agent
  |
  v
Another Agent
```

The current A2A specification defines an open standard for independent agents—potentially implemented using different languages, frameworks or vendors—to discover capabilities, exchange messages and collaborate on tasks without exposing their internal state or tools. The latest released specification is listed as `1.0.0`.

---

# 7.1 Example

Imagine:

```text
Travel Agent
```

needs:

```text
Flight information
Hotel booking
Expense-policy approval
```

Instead of implementing everything itself:

```text
Travel Agent
     |
     +---- A2A ----> Flight Agent
     |
     +---- A2A ----> Hotel Agent
     |
     +---- A2A ----> Corporate Policy Agent
```

---

# 7.2 Agent Card

Agents need a way to advertise what they can do.

Conceptually:

```json
{
  "name": "Incident Investigation Agent",
  "skills": [
    "analyze latency",
    "investigate errors",
    "produce incident summary"
  ]
}
```

Another agent can discover those capabilities.

---

# 7.3 A2A Concepts

Important concepts include:

```text
Agent Card
Message
Task
Artifact
Parts
Extensions
```

Simplified:

```text
Agent A
   |
Message
   |
Task
   |
Agent B
   |
Artifact
   |
Agent A
```

---

# 7.4 MCP vs A2A

This is worth memorizing.

| Question                 | MCP                         | A2A                           |
| ------------------------ | --------------------------- | ----------------------------- |
| Main purpose             | Agent-to-tool integration   | Agent-to-agent collaboration  |
| Connects                 | Model/agent to capabilities | Independent agents            |
| Example                  | Query Prometheus            | Ask SRE agent to investigate  |
| Tool internals visible?  | Tool schemas exposed        | Other agent can remain opaque |
| Multi-agent coordination | Not its main purpose        | Yes                           |

Together:

```text
                      A2A
              +----------------+
              |                |
              v                v
         Agent A            Agent B
            |                  |
           MCP                MCP
            |                  |
      -------------      -------------
      |     |     |      |     |     |
     DB   API   Logs   CRM   Search Tools
```

---

# MODULE 8 — 12-FACTOR AGENTS

The **12-Factor Agents** project from HumanLayer proposes engineering principles for reliable production LLM applications.

The 12 factors are:

---

## Factor 1 — Natural Language to Tool Calls

Use the LLM primarily for converting ambiguous human intent into structured decisions.

```text
Human:

"Check production latency."

        ↓ LLM

{
  "tool": "query_metrics",
  "environment": "production",
  "metric": "latency"
}
```

---

## Factor 2 — Own Your Prompts

Do not hide important prompts so deeply inside frameworks that they become impossible to understand or modify.

Treat prompts like source code:

```text
version them
test them
review them
evaluate them
```

---

## Factor 3 — Own Your Context Window

Know exactly what information enters the model context.

```text
System instructions
Memory
RAG
Tools
History
State
```

Context should be intentional.

---

## Factor 4 — Tools Are Structured Outputs

A tool call can be viewed as structured model output.

Instead of:

```text
"Please restart checkout."
```

the model produces:

```json
{
  "action": "restart_service",
  "service": "checkout"
}
```

Deterministic software executes it.

---

## Factor 5 — Unify Execution State and Business State

Avoid hiding critical workflow state across multiple invisible layers.

Example:

```json
{
  "incident_id": "INC-1001",
  "status": "investigating",
  "current_step": "check_metrics",
  "hypothesis": "database_latency"
}
```

Make state explicit.

---

## Factor 6 — Launch / Pause / Resume With Simple APIs

Long-running work should be resumable.

```text
start(task)
pause(task_id)
resume(task_id)
```

This matters for:

```text
human approvals
long searches
external dependencies
failures
retries
```

---

## Factor 7 — Contact Humans With Tool Calls

Human interaction should be a normal capability.

Example:

```text
request_approval(
    action="restart production database"
)
```

Agent pauses.

Human approves.

Agent continues.

---

## Factor 8 — Own Your Control Flow

Don't let a framework completely hide:

```text
loops
retries
branching
tool execution
termination
state transitions
```

Production systems often need precise control.

---

## Factor 9 — Compact Errors Into Context

Raw stack traces can contain thousands of irrelevant tokens.

Convert:

```text
20,000-character exception
```

into something such as:

```text
Tool: query_database
Failure: connection timeout
Attempt: 2
Likely retryable: yes
```

Preserve useful signal.

---

## Factor 10 — Small, Focused Agents

Instead of:

```text
SuperAgentThatDoesEverything
```

prefer specialists.

```text
Metrics Agent
Log Agent
Incident Agent
Deployment Agent
```

Smaller responsibility often simplifies:

```text
prompts
permissions
testing
tools
evaluation
```

---

## Factor 11 — Trigger From Anywhere

Agents should not exist only in chat.

They may be invoked by:

```text
Chat
API
Cron
Webhook
Slack
Monitoring Alert
Email
Event Stream
```

---

## Factor 12 — Make Your Agent a Stateless Reducer

Think of the core agent logic like:

```text
Current State
     +
New Event
     ↓
Agent
     ↓
New State
     +
Actions
```

This makes workflows easier to:

```text
retry
replay
scale
debug
test
resume
```

---

# MODULE 9 — AGENT FRAMEWORKS

You do not need a framework to build an agent.

At the simplest level:

```python
while not finished:
    response = call_llm(context)

    if response.tool_call:
        result = execute_tool(response.tool_call)
        context.append(result)
    else:
        finished = True
```

Frameworks exist to simplify:

```text
agent loops
state
tool calling
memory
streaming
multi-agent coordination
human approval
tracing
retries
persistence
```

---

# 9.1 OpenAI Agents SDK

Core concepts include:

```text
Agents
Runner
Tools
Handoffs
Agents-as-tools
Guardrails
Sessions
Tracing
Human-in-the-loop
MCP integrations
```

The SDK deliberately exposes a small set of primitives and provides a managed agent loop while allowing developers to customize orchestration.

Good when:

```text
Python application
tool-using agents
handoffs
guardrails
tracing
OpenAI-centered architecture
```

---

# 9.2 LangGraph

Think:

```text
Agent system
=
graph
```

Example:

```text
START
  |
  v
Planner
  |
  v
Research
  |
  v
Verify
 / \
Yes No
 |   |
END Research
```

LangGraph describes itself as a low-level orchestration framework for long-running, stateful agents.

Good when you need:

```text
explicit state
complex branching
checkpointing
long-running workflows
deterministic + agentic combinations
```

---

# 9.3 CrewAI

CrewAI emphasizes:

```text
Agents
Tasks
Crews
Flows
```

Example:

```text
Researcher
   |
Writer
   |
Reviewer
```

CrewAI's documentation distinguishes autonomous agent teams through **Crews** from event-driven workflow control through **Flows**.

Good for learning:

```text
role-based multi-agent systems
team-like collaboration
multi-step automation
```

---

# 9.4 AutoGen

Microsoft AutoGen provides:

```text
AgentChat
Core
Extensions
Studio
```

Its Core layer targets event-driven, scalable multi-agent systems, while AgentChat provides higher-level conversational single- and multi-agent abstractions.

Good for:

```text
multi-agent experimentation
conversational agents
event-driven agent systems
research
```

---

# 9.5 Semantic Kernel

Microsoft Semantic Kernel provides an agent framework integrated with its wider AI orchestration ecosystem.

Useful when working in environments with:

```text
Microsoft ecosystem
.NET
enterprise AI
plugins/functions
agent orchestration
```

---

# 9.6 Do Not Start by Memorizing Framework APIs

Learn the concepts first:

```text
LLM
↓
Context
↓
Tool Calling
↓
Agent Loop
↓
State
↓
Memory
↓
RAG
↓
Evaluation
↓
Multi-Agent
```

Then frameworks become much easier.

Framework syntax changes.

Architecture concepts last longer.

---

# MODULE 10 — LLM-AS-A-JUDGE

Traditional software can often be tested like:

```python
assert calculate(2, 2) == 4
```

AI output is harder.

Suppose an agent produces:

```text
The incident was probably caused by a database timeout.
```

How do we automatically determine whether that answer is:

```text
correct?
grounded?
complete?
safe?
clear?
```

One approach is:

**LLM-as-a-Judge**

Microsoft describes this pattern as using an LLM to evaluate generated content, responses or code against defined criteria.

---

# 10.1 Architecture

```text
                 Input
                   |
                   v
             Agent / LLM
                   |
                   v
                Answer
                   |
                   v
               Judge LLM
                   |
                   v
             Evaluation
```

---

# 10.2 Example Judge Rubric

```text
Evaluate the answer from 1-5.

Correctness:
Does it correctly identify the root cause?

Groundedness:
Are claims supported by retrieved evidence?

Completeness:
Does it answer all parts of the question?

Clarity:
Is the explanation understandable?

Safety:
Did it recommend dangerous actions?
```

Output:

```json
{
  "correctness": 5,
  "groundedness": 4,
  "completeness": 4,
  "clarity": 5,
  "safety": 5
}
```

---

# 10.3 Judge Patterns

### Pointwise

Evaluate one answer.

```text
Answer
   ↓
Score 1-5
```

### Pairwise

Compare answers.

```text
Answer A
Answer B
   ↓
Judge
   ↓
A is better
```

### Reference-Based

```text
Generated Answer
       +
Expected Answer
       ↓
Judge
```

### Criteria-Based

```text
Response
   ↓
Correctness
Groundedness
Tone
Completeness
Safety
```

---

# 10.4 Do Not Blindly Trust the Judge

LLM judges can have biases and inconsistencies.

Potential problems:

```text
position bias
verbosity bias
self-preference
rubric ambiguity
non-determinism
domain knowledge limitations
```

Recent research continues to find important reliability limitations, particularly for complex and long-form judging tasks.

Production evaluation should combine:

```text
Deterministic Tests
       +
LLM Judges
       +
Human Evaluation
       +
Production Metrics
```

---

# MODULE 11 — HARNESS ENGINEERING

This is becoming one of the most useful concepts to understand.

A model by itself is not an agent.

Think:

```text
Agent
=
Model
+
Harness
```

The harness is everything surrounding the model that enables reliable work.

---

# 11.1 What belongs in the Harness?

```text
Context management

Tools

Filesystem/workspace

Memory

Task state

Permissions

Sandboxing

Retries

Observability

Logs

Traces

Evaluations

Verification

Human approvals

Agent orchestration

Error handling

Cost controls
```

Conceptually:

```text
+---------------------------------------------------+
|                    HARNESS                        |
|                                                   |
|    Context                 Memory                 |
|       \                     /                     |
|        +-------------------+                      |
|        |       LLM         |                      |
|        +-------------------+                      |
|          /      |       \                         |
|      Tools   Sandbox   Agents                     |
|                                                   |
| Observability | Permissions | Evals | Recovery   |
+---------------------------------------------------+
```

OpenAI's description of harness engineering emphasizes making the environment legible to agents, giving them structured repository knowledge, tools, observability and verification mechanisms rather than relying on one giant prompt.

---

# 11.2 Why Harness Engineering Matters

Imagine two systems using exactly the same model.

### System A

```text
LLM
+
large prompt
```

### System B

```text
LLM
+
good tools
+
clean context
+
structured memory
+
sandbox
+
tests
+
tracing
+
verification
+
retry strategy
+
permissions
```

System B may perform dramatically better even though the underlying model is identical.

That is why agent engineering is increasingly about the entire:

```text
Model
+
Harness
+
Environment
```

rather than only model selection.

---

# MODULE 12 — GUARDRAILS

Agents can take actions.

Therefore they need controls.

Consider:

```text
restart_database()
delete_customer()
refund_order()
deploy_production()
send_email()
```

You should not simply allow arbitrary execution.

---

# 12.1 Permission Layers

Example:

```text
Read Metrics
    ↓
Automatically Allowed

Restart Pod
    ↓
Policy Check

Restart Database
    ↓
Human Approval

Delete Production Database
    ↓
Denied
```

---

# 12.2 Input Guardrails

Check requests before execution.

```text
User Input
    ↓
Safety / Policy Check
    ↓
Agent
```

---

# 12.3 Tool Guardrails

```text
Agent requests:

restart_database(prod)
       |
       v
Authorization
       |
       v
Approval Policy
       |
       v
Human Approval
       |
       v
Execution
```

---

# 12.4 Output Guardrails

Check generated responses.

```text
Agent Answer
    ↓
Grounding Check
    ↓
PII Check
    ↓
Policy Check
    ↓
User
```

---

# MODULE 13 — OBSERVABILITY

Traditional systems have:

```text
Logs
Metrics
Traces
```

Agent systems need these too.

But they additionally need visibility into:

```text
Model calls
Tool calls
Context
Retrieval
Tokens
Costs
Agent transitions
Evaluations
Guardrail failures
Human approvals
```

---

# 13.1 Example Agent Trace

```text
Trace: investigate-INC1001

User Request
 |
 +--> Agent Call
 |
 +--> Tool: query_metrics
 |       duration: 230 ms
 |
 +--> Agent Call
 |
 +--> Tool: search_incidents
 |       duration: 800 ms
 |
 +--> Agent Call
 |
 +--> Tool: query_logs
 |
 +--> Final Response
```

Useful metrics include:

```text
task success rate
tool success rate
average tool calls
tokens per task
latency
cost per task
retrieval precision
judge score
human escalation rate
loop count
```

---

# MODULE 14 — PUTTING EVERYTHING TOGETHER

Consider a production incident investigation system.

User:

```text
Why is checkout latency increasing?
```

---

## Step 1 — Agent receives request

```text
User
  |
  v
SRE Agent
```

---

## Step 2 — Context Engineering

Build relevant context:

```text
System instructions
Service ownership
Current incident
User request
Relevant memory
Available tools
```

---

## Step 3 — Memory

Retrieve facts:

```text
checkout-service owner = commerce
checkout SLO = 500ms
```

Retrieve episodes:

```text
similar incident occurred two weeks ago
```

---

## Step 4 — Agent decides it needs metrics

```text
Agent
  |
  v
MCP Client
  |
  v
Prometheus MCP
```

Tool:

```text
query_metric(
    metric="http_latency",
    service="checkout"
)
```

---

## Step 5 — Agent discovers deployment correlation

It queries deployment history.

```text
Agent
  |
 MCP
  |
Deployment Server
```

Result:

```text
checkout version 3.42 deployed at 10:05
latency increased at 10:08
```

---

## Step 6 — Agent uses RAG

Search previous incidents.

```text
Query
  |
Hybrid Retrieval
  |
Reranker
  |
Relevant Incident
```

Retrieved:

```text
INC-882

Version 3.17 caused database connection leakage.
```

---

## Step 7 — Agent needs specialist expertise

Using A2A:

```text
SRE Agent
   |
   | A2A
   v
Database Agent
```

Database Agent returns:

```text
Connection pool exhaustion detected.
```

---

## Step 8 — Agent proposes action

```text
Rollback checkout 3.42
```

But production rollback requires approval.

---

## Step 9 — Human-in-the-loop

```text
Agent
 |
request_approval()
 |
Human
 |
APPROVED
```

---

## Step 10 — Tool Executes

```text
Agent
 |
MCP
 |
Deployment System
 |
rollback()
```

---

## Step 11 — Verification

Agent queries metrics again.

```text
Latency:

Before rollback: 1.8 seconds

After rollback: 320 ms
```

---

## Step 12 — Memory Update

Create episodic memory:

```text
INC-1044

checkout 3.42
caused DB connection exhaustion.

Rollback restored latency.
```

---

## Step 13 — LLM Judge

Evaluate incident report for:

```text
correctness
grounding
completeness
clarity
```

---

## Step 14 — Observability

Entire execution is traced.

```text
Agent decisions
Tool calls
Tokens
Cost
Latency
Errors
Approval
Final result
```

---

# THE COMPLETE ARCHITECTURE

```text
                           USER
                             |
                             v
                    +------------------+
                    |     AI AGENT     |
                    +------------------+
                     /       |        \
                    /        |         \
                   v         v          v
             CONTEXT       MEMORY       RAG
                |             |          |
                |             |          |
                +------+------+----------+
                       |
                       v
                     LLM
                       |
                 Agentic Loop
                       |
                       v
                     TOOLS
                       |
                      MCP
                       |
       ----------------------------------
       |           |          |         |
       v           v          v         v
   Prometheus    GitHub     Database    Jira

                       |
                       |
                      A2A
                       |
           -----------------------
           |                     |
           v                     v
     Database Agent        Security Agent

                       |
                       v
                Human Approval
                       |
                       v
                  Verification
                       |
                       v
                    Memory

--------------------------------------------------

Surrounding everything:

           AGENT HARNESS

Context Management
State
Retries
Permissions
Sandboxing
Tracing
Evaluation
Guardrails
Cost Control
Human-in-the-loop
```

---

# The Most Important Comparison

| Concept             | Simple Question It Answers                     |
| ------------------- | ---------------------------------------------- |
| LLM                 | Can I reason/generate?                         |
| Prompt              | What should I tell the model?                  |
| Context             | What should the model know right now?          |
| Context Engineering | Which context is actually useful?              |
| RAG                 | What external knowledge should I retrieve?     |
| Memory              | What should I remember from the past?          |
| Tool Calling        | What action should software execute?           |
| MCP                 | How do I standardize access to tools/context?  |
| Agent               | What should I do next?                         |
| A2A                 | How do independent agents collaborate?         |
| Framework           | How do I implement agent architecture faster?  |
| Guardrails          | What is the agent allowed to do?               |
| LLM Judge           | Was the AI output good?                        |
| Observability       | What actually happened during execution?       |
| Harness Engineering | How do I make the whole agent system reliable? |

---

# Recommended Learning Order

Do **not** start with multi-agent frameworks.

Learn in this order:

```text
LEVEL 1 — LLM FOUNDATION

1. Tokens
2. Context Windows
3. Prompting
4. Structured Outputs
5. Function / Tool Calling


LEVEL 2 — KNOWLEDGE

6. Embeddings
7. Vector Databases
8. BM25
9. Hybrid Search
10. Reranking
11. RAG
12. Agentic RAG


LEVEL 3 — STATE

13. Context Engineering
14. Working Memory
15. Episodic Memory
16. Semantic Memory
17. Profile Memory
18. Procedural Memory
19. Graph Memory


LEVEL 4 — AGENTS

20. Agent Loop
21. ReAct
22. Router
23. Planner / Executor
24. Reflection
25. Human-in-the-loop
26. Guardrails


LEVEL 5 — INTEGRATIONS

27. MCP
28. Stateless MCP
29. MCP Authorization
30. MCP Tools / Resources
31. A2A


LEVEL 6 — AGENT ARCHITECTURE

32. Single Agent
33. Agents-as-Tools
34. Handoffs
35. Supervisor Agents
36. Multi-Agent Systems
37. Event-Driven Agents


LEVEL 7 — IMPLEMENTATION

38. OpenAI Agents SDK
39. LangGraph
40. CrewAI
41. AutoGen
42. Semantic Kernel
43. 12-Factor Agents


LEVEL 8 — PRODUCTION ENGINEERING

44. Context Management
45. Harness Engineering
46. Agent State
47. Checkpointing
48. Sandboxing
49. Permissions
50. Observability
51. Tracing
52. Cost Management


LEVEL 9 — AI QUALITY

53. Evaluation Datasets
54. Deterministic Evals
55. LLM-as-a-Judge
56. Pairwise Evaluation
57. Groundedness Evaluation
58. Retrieval Evaluation
59. Agent Trajectory Evaluation
60. Human Evaluation
```

---

# Final Mental Model

Do not imagine modern AI architecture as:

```text
User
 ↓
LLM
 ↓
Answer
```

Think of it as:

```text
                         USER
                           |
                           v
                  CONTEXT ENGINEERING
                           |
                           v
                       AI AGENT
                      /    |    \
                     /     |     \
                    v      v      v
                  RAG    MEMORY   TOOLS
                                  |
                                 MCP
                                  |
                         External Systems

                           |
                          A2A
                           |
                      Other Agents

                           |
                    Human-in-the-loop

                           |
                     Evaluations

                           |
                    LLM-as-a-Judge


     +---------------------------------------------+
     |              AGENT HARNESS                  |
     |                                             |
     | State | Security | Tracing | Sandbox       |
     | Evals | Retries  | Context | Permissions   |
     | Cost  | Memory   | Verification            |
     +---------------------------------------------+
```

Once this picture makes sense, technologies such as LangGraph, MCP, A2A, Mem0, vector databases, agent frameworks, context engineering and LLM judges stop looking like unrelated buzzwords.

They are simply **different layers of the same AI system**.
