# Mastering Chunking Strategies + LangGraph Syntax

A practical guide for RAG builders: how to split documents well, how to choose a strategy, and how to wire the pipeline together in LangGraph.

## Part 1: Chunking Fundamentals

### Why chunking matters

Embedding models and LLMs have limited context, and retrieval works best when each unit of text carries one coherent idea. Chunks that are too big dilute the embedding (many topics blur into one vector) and waste prompt tokens. Chunks that are too small lose context, so the retrieved text can't answer the question on its own. Most RAG quality problems trace back to chunking before they trace back to the model.

### The three knobs

- **Chunk size**: typically 200 to 1000 tokens for general prose. Start at about 400 to 512 tokens.
- **Overlap**: 10 to 20 percent of chunk size, so ideas that straddle a boundary appear in both chunks.
- **Boundaries**: where you are allowed to cut (characters, sentences, paragraphs, headings, code blocks). Good boundaries matter more than exact size.

Measure size in **tokens**, not characters, because the embedding model and the LLM both count tokens.

### The core trade-off

| Smaller chunks | Larger chunks |
| --- | --- |
| Precise retrieval | More context per hit |
| Higher chance of missing context | Higher chance of noise |
| More vectors, more cost | Fewer vectors, cheaper index |
| Good for factoid Q&A | Good for summarization and reasoning |

## Part 2: The Strategies

### 1. Fixed-size chunking

Split every N tokens or characters regardless of content. Fast and predictable, but it cuts sentences in half. Use it only as a baseline.

```python
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(separator='', chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(text)
```

### 2. Recursive character splitting (the default to start with)

Tries a hierarchy of separators (paragraph, then line, then sentence, then word) and only falls back to a smaller separator when a piece is still too big. It respects natural boundaries most of the time.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name='cl100k_base',
    chunk_size=512,
    chunk_overlap=64,
    separators=['\n\n', '\n', '. ', ' ', ''],
)
chunks = splitter.split_documents(docs)
```

**Use when:** general prose, mixed documents, first version of any pipeline.

### 3. Structure-aware chunking

Use the document's own structure: Markdown or HTML headers, PDF sections, table rows, slide boundaries. Keep the header path as metadata so each chunk knows where it lives.

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

headers = [('#', 'h1'), ('##', 'h2'), ('###', 'h3')]
md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers)
sections = md_splitter.split_text(markdown_text)
# Each section has metadata like {'h1': 'Setup', 'h2': 'Install'}
```

A common pattern is to split by headers first, then run a recursive splitter on any section that is still too long.

**Use when:** documentation, wikis, manuals, legal and policy documents, anything with headings.

### 4. Semantic chunking

Embed sentences, then start a new chunk where the similarity between neighbouring sentences drops sharply (a topic shift).

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

splitter = SemanticChunker(
    OpenAIEmbeddings(),
    breakpoint_threshold_type='percentile',
    breakpoint_threshold_amount=95,
)
chunks = splitter.split_text(text)
```

**Pros:** topically coherent chunks. **Cons:** costs embedding calls at ingest time, produces uneven chunk sizes, and in several benchmarks does not beat a well-tuned recursive splitter. Test before adopting.

### 5. Sentence-window chunking

Index single sentences (very precise embeddings), but when a sentence is retrieved, return it together with N sentences on each side. You get precision at search time and context at generation time.

### 6. Parent-child (small-to-big) retrieval

Split into large parent chunks (about 1500 to 2000 tokens) and small child chunks (about 200 to 400 tokens). Embed and search the children, but return the parent to the LLM.

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,          # stores child embeddings
    docstore=InMemoryStore(),         # stores parents
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)
retriever.add_documents(docs)
```

**Use when:** answers need surrounding context but you still want sharp retrieval. This is one of the highest-value upgrades over plain chunking.

### 7. Contextual chunking (contextual retrieval)

Before embedding each chunk, have an LLM write a one or two sentence description of where the chunk sits in the whole document, and prepend it. This fixes chunks like 'The company grew 3% over the previous quarter', which are meaningless on their own. Combine with BM25 (keyword search) and a reranker for the best results. Use prompt caching to keep the per-chunk cost low.

### 8. Proposition or agentic chunking

An LLM rewrites text into self-contained statements (propositions) or decides chunk boundaries itself. Highest quality for dense factual text, highest cost and latency. Reserve it for small, high-value corpora.

### 9. Late chunking

Run a long-context embedding model over the whole document first, then pool token embeddings into chunk vectors. Each chunk embedding therefore carries document-level context. Needs a model that supports it.

### 10. Code-aware chunking

Split on functions, classes, and modules instead of lines. Use a language-aware splitter or a tree-sitter parser.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON, chunk_size=800, chunk_overlap=0
)
```

## Part 3: Choosing a Strategy

| Content type | Start with | Upgrade to |
| --- | --- | --- |
| Generic prose, articles | Recursive, 400 to 512 tokens, 10 to 15% overlap | Parent-child |
| Docs, wikis, manuals | Markdown/HTML header split + recursive | Contextual headers in chunk text |
| Legal, contracts, policies | Clause or section based | Parent-child + contextual retrieval |
| Chat logs, transcripts | Speaker-turn windows | Sliding window with summaries |
| Source code | Language-aware splitter | AST-based, function-level |
| Tables, spreadsheets | One row or logical block per chunk, with header repeated | Table summaries + raw table |
| PDFs with layout | Layout-aware parser first, then structure split | Multimodal parsing |
| Dense facts, small corpus | Proposition chunking | Agentic chunking |

### Practical decision flow

1. Does the document have reliable structure? Split on it.
2. Is each section still too long? Recursive split inside the section.
3. Do answers need surrounding context? Add parent-child or sentence-window.
4. Are chunks ambiguous out of context? Add contextual retrieval.
5. Still failing? Add hybrid search (vector + BM25) and a reranker before touching chunking again.

## Part 4: Metadata and Hygiene

- Always attach metadata: source, title, section path, page number, date, document ID, chunk index.
- Prepend a short header (title and section) to the chunk text itself so the embedding sees it.
- Clean text before splitting: remove boilerplate, navigation, repeated headers and footers, broken hyphenation.
- Deduplicate near-identical chunks.
- Keep tables, code blocks, and lists intact. Never split in the middle of one if you can avoid it.
- Store the chunking config (size, overlap, splitter version) with the index so you can reproduce and compare runs.

## Part 5: Evaluating Chunking

Don't guess; measure.

1. Build a test set of 50 to 200 real questions with known answer passages.
2. For each chunking config, index the corpus and measure **retrieval metrics**: hit rate or recall@k, MRR, nDCG.
3. Measure **answer quality**: faithfulness, answer correctness, context precision and recall (tools such as Ragas or your own LLM-as-judge).
4. Vary one thing at a time: size (256, 512, 1024), overlap (0, 10%, 20%), splitter type.
5. Look at failures by hand. Read the retrieved chunks for 20 failed queries; the pattern (cut mid-thought, missing context, noise) tells you what to change.

### Common failure patterns

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Answer is split across two chunks | Boundary cut, no overlap | More overlap, structure-aware splitting |
| Retrieved chunk is on topic but useless | Missing context | Parent-child, contextual retrieval |
| Irrelevant chunks rank high | Chunks too large or multi-topic | Smaller chunks, header-based split |
| Exact terms (IDs, names) not found | Pure vector search | Hybrid search with BM25 |
| Right chunk retrieved but ranked low | Weak ranking | Add a reranker |
| Tables returned as garbage | Text extraction flattened them | Table-aware parser |

## Part 6: Mastery Roadmap

1. **Week 1**: Build a baseline with recursive splitting (512 tokens, 64 overlap). Create your evaluation set.
2. **Week 2**: Add structure-aware splitting and metadata. Compare against the baseline.
3. **Week 3**: Implement parent-child retrieval and sentence-window retrieval. Compare.
4. **Week 4**: Add contextual retrieval, hybrid search, and reranking.
5. **Week 5**: Try semantic and proposition chunking on a subset; check whether the extra cost pays off.
6. **Ongoing**: Re-evaluate whenever the corpus, embedding model, or LLM changes.

## Part 7: LangGraph Syntax Cheat Sheet

LangGraph models an application as a **graph**: a shared **state**, **nodes** (functions that read and update state), and **edges** (what runs next). Install with `pip install langgraph langchain-openai`.

### 7.1 Minimal graph

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    answer: str

def answer_node(state: State) -> dict:
    return {'answer': f"You asked: {state['question']}"}

builder = StateGraph(State)
builder.add_node('answer', answer_node)
builder.add_edge(START, 'answer')
builder.add_edge('answer', END)

graph = builder.compile()
result = graph.invoke({'question': 'What is chunking?'})
print(result['answer'])
```

Key rules: a node receives the full state and returns a **partial update** (a dict). Every graph needs an entry (`START`) and a finish (`END`).

### 7.2 State and reducers

By default, a returned key **overwrites** the old value. Use `Annotated` with a reducer to merge instead.

```python
from typing import Annotated, TypedDict
from operator import add
from langgraph.graph.message import add_message
from langgraph.graph import MessagesState

class State(TypedDict):
    messages: Annotated[list, add_message]   # appends and merges by message ID
    docs: Annotated[list[str], add]          # concatenates lists
    count: int                               # overwritten each time

# Shortcut: a prebuilt state with a messages key
class RagState(MessagesState):
    context: list[str]
    question: str
```

Note: the message reducer is named `add_messages` in the library (`from langgraph.graph.message import add_messages`). Use that exact name in your code.

You can also define separate input and output schemas: `StateGraph(State, input_schema=In, output_schema=Out)`.

### 7.3 Nodes

```python
def node(state: State) -> dict: ...                    # plain function
async def anode(state: State) -> dict: ...             # async works too
def with_config(state: State, config: RunnableConfig): # access config (thread_id, etc.)
    ...

builder.add_node('name', node)
builder.add_node(node)          # name defaults to the function name
```

Any LangChain runnable (a chain, a model, a retriever wrapped in a function) can be a node.

### 7.4 Edges

```python
builder.add_edge(START, 'retrieve')          # normal edge
builder.add_edge('retrieve', 'generate')
builder.add_edge('generate', END)
builder.add_edge(['a', 'b'], 'join')         # wait for both a and b, then run join
```

If one node has two outgoing normal edges, both targets run **in parallel** in the same step (fan-out).

### 7.5 Conditional edges (branching and loops)

```python
from typing import Literal

def route(state: State) -> Literal['rewrite', 'generate']:
    return 'generate' if state['docs'] else 'rewrite'

builder.add_conditional_edges('retrieve', route)

# Or with an explicit mapping from return value to node name
builder.add_conditional_edges(
    'retrieve',
    route,
    {'rewrite': 'rewrite_query', 'generate': 'generate'},
)
```

Loops are just edges that point backward: `builder.add_edge('rewrite_query', 'retrieve')`. Add a counter in state to cap retries.

### 7.6 Command: update state and route in one step

```python
from langgraph.types import Command

def grade(state: State) -> Command[Literal['generate', 'rewrite']]:
    ok = len(state['docs']) > 0
    return Command(
        update={'graded': ok},
        goto='generate' if ok else 'rewrite',
    )
```

### 7.7 Send: dynamic fan-out (map-reduce)

```python
from langgraph.types import Send

def fan_out(state: State):
    return [Send('summarize_chunk', {'chunk': c}) for c in state['chunks']]

builder.add_conditional_edges('split', fan_out, ['summarize_chunk'])
```

Each `Send` runs the target node with its own input. Combine with a reducer (like `add`) on the output key to collect the results.

### 7.8 Compile, run, stream

```python
graph = builder.compile()

graph.invoke({'question': 'hi'})                          # final state

for update in graph.stream({'question': 'hi'}, stream_mode='updates'):
    print(update)                                         # per-node updates

# stream_mode options: 'values', 'updates', 'messages', 'custom', 'debug'

await graph.ainvoke({...})                                # async
async for chunk in graph.astream({...}): ...
```

### 7.9 Persistence and memory (checkpointers)

```python
from langgraph.checkpoint.memory import InMemorySaver

graph = builder.compile(checkpointer=InMemorySaver())

config = {'configurable': {'thread_id': 'user-42'}}
graph.invoke({'messages': [('user', 'Hello')]}, config)
graph.invoke({'messages': [('user', 'What did I just say?')]}, config)  # remembers

graph.get_state(config)                 # current state snapshot
list(graph.get_state_history(config))   # time travel through checkpoints
```

For production use a database-backed saver (for example `langgraph.checkpoint.postgres.PostgresSaver` or the SQLite saver, installed as separate packages). For memory that is shared across threads, use a **store** (`from langgraph.store.memory import InMemoryStore`, passed as `compile(store=...)`).

### 7.10 Human-in-the-loop

```python
from langgraph.types import interrupt, Command

def approval(state: State):
    decision = interrupt({'question': 'Approve this answer?', 'answer': state['answer']})
    return {'approved': decision == 'yes'}

graph = builder.compile(checkpointer=InMemorySaver())   # checkpointer is required

graph.invoke({'question': 'hi'}, config)                # pauses at interrupt
graph.invoke(Command(resume='yes'), config)             # resumes with the human's value
```

### 7.11 Tools and agents

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolNode, tools_condition, create_react_agent

@tool
def search_docs(query: str) -> str:
    'Search the knowledge base.'
    return '...'

tools = [search_docs]
llm = ChatOpenAI(model='gpt-4o-mini').bind_tools(tools)

def agent(state: MessagesState):
    return {'messages': [llm.invoke(state['messages'])]}

builder = StateGraph(MessagesState)
builder.add_node('agent', agent)
builder.add_node('tools', ToolNode(tools))
builder.add_edge(START, 'agent')
builder.add_conditional_edges('agent', tools_condition)  # goes to 'tools' or END
builder.add_edge('tools', 'agent')
graph = builder.compile()

# One-line version
agent_graph = create_react_agent(ChatOpenAI(model='gpt-4o-mini'), tools)
```

### 7.12 Subgraphs

```python
sub = StateGraph(SubState)
# ... add nodes and edges ...
sub_graph = sub.compile()

parent = StateGraph(State)
parent.add_node('research', sub_graph)    # a compiled graph is a node
```

If parent and child states differ, wrap the subgraph in a function node that maps fields in and out.

### 7.13 Useful extras

```python
from langgraph.types import RetryPolicy
builder.add_node('call_api', fn, retry_policy=RetryPolicy(max_attempts=3))

graph.invoke(inputs, config={'recursion_limit': 50})   # cap steps to avoid runaway loops

print(graph.get_graph().draw_mermaid())                # visualize the graph
```

## Part 8: Putting It Together: an Adaptive RAG Graph

A small graph that retrieves, checks relevance, rewrites the query when retrieval is poor, and then answers. It is a good vehicle for testing different chunking strategies, because you can swap the retriever without touching the graph.

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model='gpt-4o-mini')

class RagState(TypedDict):
    question: str
    docs: list
    answer: str
    retries: int

def retrieve(state: RagState):
    docs = retriever.invoke(state['question'])   # your retriever (parent-child, hybrid, ...)
    return {'docs': docs}

def grade(state: RagState) -> Literal['generate', 'rewrite']:
    if state['docs'] or state.get('retries', 0) >= 2:
        return 'generate'
    return 'rewrite'

def rewrite(state: RagState):
    better = llm.invoke(f"Rewrite this search query: {state['question']}").content
    return {'question': better, 'retries': state.get('retries', 0) + 1}

def generate(state: RagState):
    context = '\n\n'.join(d.page_content for d in state['docs'])
    prompt = f"Answer using only this context:\n{context}\n\nQuestion: {state['question']}"
    return {'answer': llm.invoke(prompt).content}

builder = StateGraph(RagState)
builder.add_node('retrieve', retrieve)
builder.add_node('rewrite', rewrite)
builder.add_node('generate', generate)

builder.add_edge(START, 'retrieve')
builder.add_conditional_edges('retrieve', grade)
builder.add_edge('rewrite', 'retrieve')
builder.add_edge('generate', END)

app = builder.compile()
print(app.invoke({'question': 'How does parent-child retrieval work?'})['answer'])
```

## Quick Reference

| Task | Syntax |
| --- | --- |
| Create graph | `StateGraph(State)` |
| Add node | `builder.add_node('name', fn)` |
| Add edge | `builder.add_edge('a', 'b')` |
| Branch | `builder.add_conditional_edges('a', router)` |
| Entry and exit | `START`, `END` |
| Merge state | `Annotated[list, reducer]` |
| Route plus update | `Command(update=..., goto=...)` |
| Dynamic fan-out | `Send('node', payload)` |
| Memory | `compile(checkpointer=InMemorySaver())` plus `thread_id` |
| Pause for human | `interrupt(value)` and `Command(resume=value)` |
| Prebuilt agent | `create_react_agent(model, tools)` |
| Stream | `graph.stream(inputs, stream_mode='updates')` |

**Note:** LangGraph and LangChain move quickly. Import paths and class names occasionally change between versions, so check the official docs for your installed version if an import fails.
