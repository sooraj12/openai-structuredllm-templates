# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a LangChain OpenAI integration project for generating structured JSON output using multiple approaches. The project demonstrates JSON mode, Pydantic schemas, tool calling, and advanced reasoning capabilities with OpenAI models including GPT-5, o1, o3, and other reasoning models.

## Development Commands

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Set up environment
cp .env.example .env
# Edit .env file with your OpenAI API key
```

### Running Examples
```bash
# Run main demo
python src/main.py

# Run specific examples
python src/examples/basic_json.py
python src/examples/pydantic_schema.py
python src/examples/advanced_tool.py
python src/examples/reasoning_examples.py

# Run LangSmith tracing examples
python src/examples/langsmith_examples.py
```

### Testing
No test framework is currently configured. When adding tests, check README.md for testing approach.

## Architecture

### Core Components

**StructuredOutputGenerator** (`src/main.py`): Main class providing multiple methods for structured output:
- `generate_with_pydantic_schema()` - Uses Pydantic models for validation
- `generate_with_json_mode()` - Uses OpenAI's native JSON mode
- `generate_with_tool_calling()` - Uses function calling approach
- `generate_with_reasoning()` - Uses reasoning models (GPT-5, o1, o3)
- `generate_ultrathink()` - Maximum reasoning effort for complex problems
- `generate_comparative()` - Compare regular vs reasoning model outputs

**Configuration** (`config.py`): Centralized configuration management with support for:
- OpenAI and Azure OpenAI settings
- Reasoning model configurations with effort levels (minimal/low/medium/high)
- Model presets for different reasoning capabilities
- LangSmith tracing and observability configuration

**Schemas** (`src/models/schemas.py`): Pydantic models including:
- Business schemas: ProductAnalysis, ContentSummary, DataExtraction, TaskResult
- Technical schemas: CodeAnalysis, ResponseFormatter, UserProfile
- Reasoning schemas: ReasoningAnalysis, ProblemSolving, StrategicThinking, EthicalReasoning, ScientificReasoning, CreativeReasoning, ComparativeAnalysis

### Key Design Patterns

- **Schema-driven**: All structured output uses Pydantic models for type safety
- **Multi-approach**: Supports different OpenAI integration methods for flexibility
- **Reasoning-first**: Advanced reasoning capabilities with configurable effort levels
- **Environment-based**: Configuration through .env files with validation

## Environment Configuration

Required environment variables:
- `OPENAI_API_KEY`: Your OpenAI API key
- `DEFAULT_MODEL`: Model name (default: gpt-4o)
- `DEFAULT_TEMPERATURE`: Model temperature (default: 0.0)
- `DEFAULT_MAX_TOKENS`: Max tokens (default: 1000)

Optional reasoning model settings:
- `REASONING_MODEL`: Reasoning model (default: gpt-5)
- `REASONING_EFFORT`: Effort level (minimal/low/medium/high, default: high)
- `REASONING_VERBOSITY`: Response detail level (low/medium/high)

## LangSmith Tracing & Observability

LangSmith provides powerful observability, monitoring, and debugging capabilities for your AI applications. All methods in the `StructuredOutputGenerator` class support automatic tracing when LangSmith is configured.

### LangSmith Setup

1. **Get LangSmith API Key**:
   - Sign up at [https://smith.langchain.com/](https://smith.langchain.com/)
   - Create a new API key in your account settings

2. **Configure Environment Variables**:
```bash
# Required for LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=ls_your_api_key_here

# Optional LangSmith settings
LANGSMITH_ENDPOINT=https://api.smith.langchain.com  # Default endpoint
LANGSMITH_PROJECT=default  # Project name for organizing traces
LANGSMITH_WORKSPACE_ID=your_workspace_id  # Required for org-scoped keys
```

### LangSmith Environment Variables

**Required (for tracing)**:
- `LANGSMITH_TRACING`: Enable/disable tracing (true/false)
- `LANGSMITH_API_KEY`: Your LangSmith API key

**Optional**:
- `LANGSMITH_ENDPOINT`: API endpoint (default: https://api.smith.langchain.com)
- `LANGSMITH_PROJECT`: Project name for organizing traces (default: "default")
- `LANGSMITH_WORKSPACE_ID`: Workspace ID (required for organization-scoped API keys)

### Running Examples with Tracing

```bash
# Run examples with tracing enabled
python src/examples/langsmith_examples.py

# All existing examples now support tracing
python src/examples/basic_json.py
python src/examples/pydantic_schema.py
python src/examples/reasoning_examples.py
```

### Tracing Features

**Automatic Tracing**:
- All `StructuredOutputGenerator` methods are automatically traced
- OpenAI API calls are captured with full request/response details
- Reasoning model calls include effort levels and metadata
- Error tracking with full stack traces

**Manual Tracing**:
- Use `@traceable` decorator for custom functions
- Manual trace management with `RunTree` for complex workflows
- Hierarchical traces for multi-step operations

**Metadata Enrichment**:
- Model configurations and parameters
- Reasoning effort levels and model types
- User context and business data
- Performance metrics and timing

### Viewing Traces

Once tracing is enabled, view your traces at:
- **Dashboard**: [https://smith.langchain.com/](https://smith.langchain.com/)
- Navigate to your project to see all traces
- Filter by model, time range, or trace status
- Debug errors and performance issues

### Benefits

**Development**:
- Debug complex reasoning workflows
- Monitor model performance and costs
- Track prompt engineering experiments

**Production**:
- Monitor application performance
- Alert on errors or performance issues
- Analyze user interactions and model behavior

## Model Support

**Regular Models**: GPT-4o, GPT-4, GPT-3.5-turbo
**Reasoning Models**: GPT-5, o1, o1-mini, o3, o3-mini, o4-mini

Each reasoning model has different capabilities:
- Some support reasoning effort configuration
- Some support verbosity control
- Different token limits and optimization for specific use cases