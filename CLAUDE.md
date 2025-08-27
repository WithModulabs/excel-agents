# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

This project uses uv for package management and .env files for configuration. Use these commands for development:

```bash
# Set up environment variables (first time only)
cp .env.example .env
# Edit .env file to add your OPENAI_API_KEY

# Install dependencies
uv sync

# Run the Streamlit application
uv run streamlit run main.py

# Add new dependencies
uv add <package-name>

# Add development dependencies
uv add --dev <package-name>
```

### Environment Variables

- `OPENAI_API_KEY`: Required OpenAI API key for LLM functionality
- `OPENAI_MODEL`: Optional model override (default: gpt-4-turbo)

## High-Level Architecture

This is a Streamlit-based AI Excel analysis application that combines LangChain agents with LangGraph workflow orchestration for data analysis and insight generation.

### Core Components

**Multi-Agent System**: The application uses a two-stage agent workflow:
- **Data Analysis Agent**: Uses LangChain's pandas dataframe agent to analyze Excel data and answer user questions
- **Insight Summarizer Agent**: Transforms technical analysis results into business-friendly reports with actionable insights

**LangGraph Workflow**: Implements a sequential graph with two nodes:
- `data_analyst` → `insight_summarizer` → END
- State management through `AgentState` TypedDict containing dataframe, question, analysis results, and chat history

**Streamlit Interface**: 
- File upload for Excel files (.xlsx)
- API key management in sidebar
- Real-time chat interface for follow-up questions
- Displays analysis reports in structured format (분석 과정 + 핵심 결과 및 인사이트)

### Key Dependencies

The application relies on:
- `streamlit` for the web interface
- `langchain-openai` for LLM integration (GPT-4-turbo)
- `langchain-experimental` for pandas dataframe agents
- `langgraph` for workflow orchestration
- `pandas` for data manipulation

### Korean Language Context

The application is designed for Korean-speaking users, with Korean prompts and UI text. The system specializes in marketing data analysis and generates business reports suitable for non-technical marketing teams.

### Session State Management

Critical session variables:
- `messages`: System messages during analysis
- `chat_history`: User-AI conversation pairs
- `analysis_df`: Uploaded dataframe
- `report`: Generated analysis report