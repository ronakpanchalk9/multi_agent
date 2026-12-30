# RawNex

RawNex is a Streamlit workspace for asking questions about data, managing AWS data lake files, and researching the web. A main agent routes each query to one of three specialists and returns its answer in the chat interface.

## What it does

| Specialist | Capabilities |
| --- | --- |
| Data Lake Agent | Lists buckets and files, retrieves metadata, and can upload, download, copy, move, or delete files. |
| Insights Analyst | Analyzes local files with Pandas and Python to answer questions and identify trends. |
| Web Research Agent | Searches the web with DuckDuckGo and summarizes results. |

The interface keeps chat history for display. Each query is sent independently to the main agent. Data lake requests can modify or delete files, and the analyst can execute generated Python locally. Review requests before sending them.

## Tech stack

- **Streamlit** for the chat interface and agent sidebar
- **LangGraph** for routing and specialist workflows
- **LangChain** and **langchain-openai** for tools, messages, and model calls
- **OpenAI** for the language model configured in `utils/llm_utils.py`
- **Pandas** for data analysis
- **Boto3** for AWS S3 operations
- **DuckDuckGo Search (DDGS)** for web search
- **uv** for Python dependencies and environment management

## Setup and launch

### 1. Install dependencies

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if it is not already available. From the project root, run

```bash
uv sync
```

The project uses Python 3.12 or newer. The `.python-version` file selects 3.12.

### 2. Configure environment variables

Create a `.env` file in the project root with your values.

```dotenv
OPENAI_API_KEY=your_openai_api_key
AWS_ACCESS_KEY=your_aws_access_key
AWS_SECRET_KEY=your_aws_secret_key
AWS_REGION=your_aws_region
```

The OpenAI key and access to the model configured in `utils/llm_utils.py` are required for agent requests. AWS credentials and region are used for data lake operations. The `.env` file is ignored by Git.

### 3. Start the interface

From the project root, run

```bash
uv run --no-sync --with streamlit streamlit run frontend.py
```

Streamlit prints the local URL in the terminal. The command adds Streamlit to the run environment without changing the project dependencies.

## Analyze local files

Place files in `uploads/`, then reference them in a query. For example

```text
Analyze booking trends in ../uploads/bookings.csv.
```

The agent worker runs from `agents/`, so `../uploads/` points to the project’s uploads folder. The frontend retries failed comma parsing with a semicolon separator when the CSV header indicates semicolon-delimited data. For other formats, specify the separator in your query.

The `uploads/` directory is ignored by Git. Provide files separately when setting up another copy of the project.

## Project layout

```text
frontend.py                 Streamlit UI and agent worker
agents/                     Main router and specialist agents
models/                     Agent state schemas
utils/                      Model, AWS, and web helpers
uploads/                    Local files for analysis
.streamlit/config.toml      Light theme configuration
```
