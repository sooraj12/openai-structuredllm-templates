# LangChain OpenAI Structured JSON Output Project

A comprehensive Python project demonstrating how to use LangChain with OpenAI models to generate structured JSON output using multiple approaches.

## 🚀 Features

- **Multiple Output Methods**: JSON mode, Pydantic schemas, and tool calling
- **Advanced Reasoning**: Full support for GPT-5, o1, o3, and other reasoning models
- **UltraThink Capabilities**: Deep analytical reasoning with step-by-step analysis
- **Type-Safe Schemas**: Comprehensive Pydantic models for various use cases
- **Comparative Analysis**: Compare regular vs reasoning model outputs
- **Reasoning Effort Control**: Configurable reasoning depth (minimal to high)
- **Production-Ready**: Environment-based configuration and error handling
- **Comprehensive Examples**: Real-world scenarios and reasoning demonstrations
- **Extensible Architecture**: Easy to add new schemas and reasoning patterns

## 📋 Table of Contents

- [Installation](#installation)
- [Configuration](#configuration)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Reasoning & UltraThink](#reasoning--ultrathink)
- [Project Structure](#project-structure)
- [Available Schemas](#available-schemas)
- [API Documentation](#api-documentation)
- [Advanced Usage](#advanced-usage)
- [Contributing](#contributing)
- [License](#license)

## 🛠 Installation

### Prerequisites

- Python 3.8 or higher
- OpenAI API key

### Install Dependencies

```bash
# Clone or download the project
cd search-query

# Install required packages
pip install -r requirements.txt
```

## ⚙️ Configuration

### 1. Set Up Environment Variables

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
DEFAULT_MODEL=gpt-4o
DEFAULT_TEMPERATURE=0.0
DEFAULT_MAX_TOKENS=1000
```

### 2. Model Configuration

The project is configured to use `gpt-4o` by default. When GPT-5 becomes available, simply update the `DEFAULT_MODEL` in your `.env` file:

```env
DEFAULT_MODEL=gpt-5
```

### 3. Azure OpenAI (Optional)

If using Azure OpenAI, add these additional variables:

```env
AZURE_OPENAI_API_KEY=your_azure_key
AZURE_OPENAI_ENDPOINT=your_azure_endpoint
AZURE_OPENAI_API_VERSION=2024-02-15-preview
```

## 🚀 Quick Start

### Basic Usage

```python
from src.main import StructuredOutputGenerator
from src.models.schemas import ProductAnalysis

# Initialize the generator
generator = StructuredOutputGenerator()

# Generate structured output using Pydantic schema
result = generator.generate_with_pydantic_schema(
    prompt="Analyze the iPhone 15 Pro Max",
    schema=ProductAnalysis,
    system_message="You are a product analyst."
)

print(f"Product: {result.product_name}")
print(f"Rating: {result.rating_estimate}/5.0")
print(f"Recommendation: {result.recommendation}")
```

### Run Demo Examples

```bash
# Run the main demo
python src/main.py

# Run specific examples
python src/examples/basic_json.py
python src/examples/pydantic_schema.py
python src/examples/advanced_tool.py
```

## 📚 Usage Examples

### 1. Basic JSON Mode

```python
from src.main import StructuredOutputGenerator

generator = StructuredOutputGenerator()

result = generator.generate_with_json_mode(
    prompt="Create a weather report for NYC",
    system_message="Respond with valid JSON format"
)

print(result)  # Returns a dictionary
```

### 2. Pydantic Schema Validation

```python
from src.models.schemas import ContentSummary

generator = StructuredOutputGenerator()

result = generator.generate_with_pydantic_schema(
    prompt="Summarize this article about AI...",
    schema=ContentSummary
)

# Type-safe access to structured data
print(result.title)
print(result.key_points)
print(result.priority)
```

### 3. Tool Calling Approach

```python
from src.models.schemas import ResponseFormatter

generator = StructuredOutputGenerator()

result = generator.generate_with_tool_calling(
    prompt="What are the benefits of renewable energy?",
    schema=ResponseFormatter
)

print(result.answer)
print(result.confidence)
print(result.followup_questions)
```

## 🧠 Reasoning & UltraThink

This project now includes advanced reasoning capabilities using OpenAI's reasoning models (GPT-5, o1, o3, o4-mini) for deep analytical thinking and complex problem-solving.

### 🎯 Reasoning Models

The project supports multiple reasoning models with different capabilities:

| Model | Description | Best For | Reasoning Effort | Verbosity Control |
|-------|-------------|----------|------------------|-------------------|
| **GPT-5** | Latest reasoning model with integrated capabilities | General reasoning, strategic thinking | ✓ | ✓ |
| **o1** | Advanced mathematical and logical reasoning | Math problems, logical analysis | ✓ | ✗ |
| **o1-mini** | Lightweight reasoning for cost-effective solutions | Quick analysis, basic reasoning | ✓ | ✗ |
| **o3** | Enhanced reasoning for scientific applications | Scientific reasoning, research analysis | ✓ | ✓ |
| **o3-mini** | Balanced reasoning with moderate complexity | Balanced analysis, efficient processing | ✓ | ✓ |
| **o4-mini** | Next-gen compact reasoning | Creative reasoning, innovation | ✓ | ✓ |

### 🚀 UltraThink Mode

UltraThink represents the highest level of reasoning capability, designed for the most complex analytical challenges:

```python
from src.main import StructuredOutputGenerator
from src.models.schemas import ReasoningAnalysis

generator = StructuredOutputGenerator()

# UltraThink for complex problems
result = generator.generate_ultrathink(
    prompt="Analyze the ethical implications of AGI development timing considering technological, geopolitical, and existential factors.",
    schema=ReasoningAnalysis
)

# Access detailed reasoning
print(f"Reasoning Steps: {len(result.reasoning_steps)}")
print(f"Confidence Level: {result.confidence_level}")
print(f"Alternative Approaches: {result.alternative_approaches}")
```

### 📊 Reasoning Effort Levels

Control the depth of analysis with configurable effort levels:

```python
# Different reasoning effort levels
efforts = ["minimal", "low", "medium", "high"]

for effort in efforts:
    result = generator.generate_with_reasoning(
        prompt="What are the key challenges in quantum computing?",
        schema=ReasoningAnalysis,
        reasoning_effort=effort
    )
```

| Effort Level | Description | Use Case | Relative Cost | Relative Time |
|--------------|-------------|-----------|---------------|---------------|
| **Minimal** | Quick reasoning with basic analysis | Simple questions, fast responses | 1x | 1x |
| **Low** | Light reasoning for straightforward problems | Clear problems with obvious solutions | 2x | 2x |
| **Medium** | Moderate reasoning for complex problems | Multi-faceted problems requiring analysis | 4x | 3x |
| **High** | Deep reasoning for complex challenges | Complex problems requiring thorough analysis | 8x | 5x |

### 🔬 Reasoning Examples

#### 1. Complex Mathematical Reasoning

```python
from src.examples.reasoning_examples import demo_complex_math_reasoning

# Solve advanced calculus problems with step-by-step reasoning
result = demo_complex_math_reasoning()
```

#### 2. Strategic Business Analysis

```python
from src.examples.reasoning_examples import demo_strategic_business_thinking

# Comprehensive strategic business analysis
result = demo_strategic_business_thinking()
```

#### 3. Ethical Dilemma Analysis

```python
from src.examples.reasoning_examples import demo_ethical_dilemma_reasoning

# Multi-framework ethical analysis
result = demo_ethical_dilemma_reasoning()
```

#### 4. Scientific Hypothesis Formation

```python
from src.examples.reasoning_examples import demo_scientific_hypothesis_reasoning

# Scientific method and experimental design
result = demo_scientific_hypothesis_reasoning()
```

#### 5. Creative Problem Solving

```python
from src.examples.reasoning_examples import demo_creative_problem_solving

# Innovation and creative thinking
result = demo_creative_problem_solving()
```

### ⚖️ Comparative Analysis

Compare regular model outputs with reasoning model outputs:

```python
from src.models.schemas import ComparativeAnalysis

# Compare approaches
result = generator.generate_comparative(
    prompt="Should we prioritize AI safety or AI capability advancement?",
    reasoning_schema=ComparativeAnalysis
)

print("Regular Model:", result["regular_response"].answer)
print("Reasoning Model Winner:", result["reasoning_response"].overall_winner)
print("Value Added:", result["reasoning_response"].reasoning_value_added)
```

### 🛠 Configuration

Set up reasoning models in your `.env` file:

```env
# Reasoning model configuration
REASONING_MODEL=gpt-5
REASONING_EFFORT=high
REASONING_VERBOSITY=medium
```

Or configure programmatically:

```python
from config import Config

# Get reasoning model info
models = Config.get_available_reasoning_models()
best_model = Config.get_best_reasoning_model_for("mathematical reasoning")

# Print all available reasoning models
Config.print_reasoning_models_info()
```

### 📈 Performance Considerations

**When to Use Reasoning Models:**
- Complex analytical problems requiring deep thought
- Multi-step problem solving
- Ethical dilemmas with multiple stakeholders
- Scientific hypothesis formation
- Strategic planning and analysis
- Mathematical proofs and complex calculations

**When to Use Regular Models:**
- Simple factual questions
- Basic content generation
- Straightforward categorization
- Quick responses needed
- Cost-sensitive applications

**Cost & Time Trade-offs:**
- Reasoning models use more tokens and take longer
- Higher reasoning effort = higher cost but better quality
- Use minimal effort for simpler reasoning tasks
- Reserve high effort for complex challenges

### 🎪 Running UltraThink Demonstrations

Run comprehensive reasoning demonstrations:

```bash
# Run all UltraThink examples
python src/examples/reasoning_examples.py

# Run specific reasoning example
python -c "from src.examples.reasoning_examples import demo_complex_math_reasoning; demo_complex_math_reasoning()"
```

### 🧩 Custom Reasoning Schemas

Create your own reasoning schemas for specialized use cases:

```python
from pydantic import BaseModel, Field
from typing import List

class CustomReasoningSchema(BaseModel):
    domain: str = Field(description="Problem domain")
    complexity_factors: List[str] = Field(description="Factors that make this complex")
    reasoning_chain: List[str] = Field(description="Chain of reasoning steps")
    confidence_assessment: float = Field(description="Confidence in reasoning", ge=0.0, le=1.0)
    alternative_perspectives: List[str] = Field(description="Alternative viewpoints considered")

# Use with reasoning generator
result = generator.generate_with_reasoning(
    prompt="Your complex problem here",
    schema=CustomReasoningSchema,
    reasoning_effort="high"
)
```

## 📁 Project Structure

```
search-query/
├── requirements.txt              # Python dependencies
├── .env.example                 # Environment template
├── config.py                    # Configuration management with reasoning support
├── README.md                    # This file
├── src/
│   ├── __init__.py
│   ├── main.py                  # Main StructuredOutputGenerator with reasoning methods
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py           # Pydantic models + reasoning schemas
│   └── examples/
│       ├── __init__.py
│       ├── basic_json.py        # JSON mode examples
│       ├── pydantic_schema.py   # Pydantic examples
│       ├── advanced_tool.py     # Tool calling examples
│       └── reasoning_examples.py # UltraThink reasoning demonstrations
```

## 🎯 Available Schemas

The project includes comprehensive Pydantic schemas for various use cases:

### Business & Analysis
- **ProductAnalysis**: E-commerce product evaluation
- **ContentSummary**: Article and content summarization
- **DataExtraction**: Structured data extraction from text
- **TaskResult**: Project and task analysis

### Technical
- **CodeAnalysis**: Code quality and security analysis
- **ResponseFormatter**: General Q&A formatting
- **UserProfile**: User profiling from text data

### 🧠 Reasoning Schemas (NEW)
- **ReasoningAnalysis**: Deep analytical thinking with step-by-step reasoning
- **ProblemSolving**: Multi-step problem decomposition and solution planning
- **StrategicThinking**: Long-term strategic planning and analysis
- **EthicalReasoning**: Complex ethical dilemma evaluation with multiple frameworks
- **ScientificReasoning**: Hypothesis formation and scientific method application
- **CreativeReasoning**: Creative problem solving with innovation techniques
- **ComparativeAnalysis**: Compare regular vs reasoning model outputs
- **ReasoningStep**: Individual step in a reasoning process (supporting schema)

### Custom Fields
- **Priority**: `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`
- **Sentiment**: `POSITIVE`, `NEGATIVE`, `NEUTRAL`, `MIXED`

## 📖 API Documentation

### StructuredOutputGenerator Class

Main class for generating structured output with OpenAI models.

#### Constructor

```python
StructuredOutputGenerator(model_name=None, temperature=None)
```

- `model_name`: OpenAI model name (defaults to config)
- `temperature`: Model temperature (defaults to config)

#### Methods

##### `generate_with_pydantic_schema(prompt, schema, system_message=None)`

Generate output using a Pydantic schema for validation.

**Parameters:**
- `prompt` (str): User prompt
- `schema` (Type[BaseModel]): Pydantic model class
- `system_message` (str, optional): System context

**Returns:** Instance of the Pydantic model

##### `generate_with_json_mode(prompt, system_message=None)`

Generate output using OpenAI's native JSON mode.

**Parameters:**
- `prompt` (str): User prompt
- `system_message` (str, optional): System context

**Returns:** Dictionary with JSON data

##### `generate_with_tool_calling(prompt, schema, system_message=None)`

Generate output using the tool calling approach.

**Parameters:**
- `prompt` (str): User prompt
- `schema` (Type[BaseModel]): Pydantic model to use as tool
- `system_message` (str, optional): System context

**Returns:** Instance of the Pydantic model

#### 🧠 Reasoning Methods (NEW)

##### `generate_with_reasoning(prompt, schema, system_message=None, reasoning_effort="high", reasoning_model=None)`

Generate structured output using reasoning models with specified effort level.

**Parameters:**
- `prompt` (str): User prompt
- `schema` (Type[BaseModel]): Pydantic model class
- `system_message` (str, optional): System context
- `reasoning_effort` (str): Reasoning effort level (minimal, low, medium, high)
- `reasoning_model` (str, optional): Specific reasoning model to use

**Returns:** Instance of the Pydantic model with structured reasoning data

##### `generate_ultrathink(prompt, schema, system_message=None)`

Generate output with maximum reasoning effort for complex problems.

**Parameters:**
- `prompt` (str): Complex problem requiring deep reasoning
- `schema` (Type[BaseModel]): Pydantic model class
- `system_message` (str, optional): System context

**Returns:** Instance of the Pydantic model with ultra-deep reasoning

##### `generate_comparative(prompt, regular_schema=None, reasoning_schema=None, system_message=None)`

Compare outputs from regular model vs reasoning model for the same prompt.

**Parameters:**
- `prompt` (str): Prompt to analyze with both models
- `regular_schema` (Type[BaseModel], optional): Schema for regular model output
- `reasoning_schema` (Type[BaseModel], optional): Schema for reasoning model output
- `system_message` (str, optional): System context

**Returns:** Dictionary with regular and reasoning model outputs

## 🔥 Advanced Usage

### Custom Schemas

Create your own Pydantic schemas:

```python
from pydantic import BaseModel, Field
from typing import List

class CustomAnalysis(BaseModel):
    title: str = Field(description="Analysis title")
    findings: List[str] = Field(description="Key findings")
    confidence: float = Field(description="Confidence score", ge=0.0, le=1.0)

# Use with the generator
generator = StructuredOutputGenerator()
result = generator.generate_with_pydantic_schema(
    prompt="Analyze this data...",
    schema=CustomAnalysis
)
```

### Error Handling

```python
from config import Config

try:
    Config.validate_config()
    generator = StructuredOutputGenerator()
    result = generator.generate_with_pydantic_schema(prompt, schema)
except ValueError as e:
    print(f"Configuration error: {e}")
except Exception as e:
    print(f"Generation error: {e}")
```

### Batch Processing

```python
prompts = [
    "Analyze product A",
    "Analyze product B",
    "Analyze product C"
]

results = []
generator = StructuredOutputGenerator()

for prompt in prompts:
    result = generator.generate_with_pydantic_schema(
        prompt=prompt,
        schema=ProductAnalysis
    )
    results.append(result)
```

## 🤝 Contributing

### Development Setup

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Set up environment variables
4. Run tests: `python -m pytest` (if tests are added)

### Adding New Schemas

1. Define your Pydantic model in `src/models/schemas.py`
2. Add it to the imports in `src/models/__init__.py`
3. Create example usage in the appropriate example file
4. Update this README

### Code Style

- Follow PEP 8 guidelines
- Use type hints
- Add docstrings to classes and methods
- Include field descriptions in Pydantic models

## 🎖️ Best Practices

### Schema Design
- Use descriptive field names and descriptions
- Include validation constraints where appropriate
- Group related fields logically
- Use enums for categorical data

### Prompt Engineering
- Be specific about the desired output format
- Provide context through system messages
- Include examples in prompts when helpful
- Use consistent terminology

### Error Handling
- Validate configuration before running
- Handle API rate limits gracefully
- Provide meaningful error messages
- Log important operations

## 🔮 Future Enhancements

- [ ] Add support for streaming responses
- [ ] Implement caching mechanisms
- [ ] Add more business domain schemas
- [ ] Create web API interface
- [ ] Add comprehensive test suite
- [ ] Implement async/await support

## 📄 License

This project is licensed under the MIT License. See the LICENSE file for details.

## 🆘 Support

If you encounter issues:

1. Check your OpenAI API key configuration
2. Verify you're using a supported model
3. Review the error messages in the console
4. Check the examples for correct usage patterns

For additional help, please create an issue in the project repository.

## 🙏 Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) for the excellent framework
- [OpenAI](https://openai.com) for the powerful language models
- [Pydantic](https://pydantic.dev) for robust data validation

---

**Note**: This project uses `gpt-4o` as the default model. When GPT-5 becomes available, you can easily switch by updating the `DEFAULT_MODEL` configuration.