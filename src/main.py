"""
Main application demonstrating LangChain with OpenAI for structured JSON output.

This module provides the core functionality for generating structured JSON output
using LangChain and OpenAI models with different approaches.
"""

from typing import Any, Dict, Type, Union
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from config import Config

# LangSmith imports for tracing
try:
    from langsmith import traceable
    from langsmith.wrappers import wrap_openai
    import openai
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    def traceable(*args, **kwargs):
        """Fallback decorator when LangSmith is not available."""
        def decorator(func):
            return func
        return decorator if args and callable(args[0]) else decorator
from src.models.schemas import (
    ProductAnalysis,
    ContentSummary,
    DataExtraction,
    UserProfile,
    TaskResult,
    ResponseFormatter,
    CodeAnalysis,
    # Reasoning schemas
    ReasoningAnalysis,
    ProblemSolving,
    StrategicThinking,
    EthicalReasoning,
    ScientificReasoning,
    CreativeReasoning,
    ComparativeAnalysis,
)


class StructuredOutputGenerator:
    """Main class for generating structured JSON output using LangChain and OpenAI."""

    def __init__(self, model_name: str = None, temperature: float = None, enable_tracing: bool = None):
        """
        Initialize the structured output generator.

        Args:
            model_name: OpenAI model name (defaults to config value)
            temperature: Model temperature (defaults to config value)
            enable_tracing: Override LangSmith tracing setting (defaults to config value)
        """
        # Validate configuration
        Config.validate_config()

        # Set model parameters
        self.model_name = model_name or Config.DEFAULT_MODEL
        self.temperature = temperature if temperature is not None else Config.DEFAULT_TEMPERATURE

        # Set up tracing
        self.tracing_enabled = enable_tracing if enable_tracing is not None else Config.is_langsmith_enabled()
        if self.tracing_enabled and LANGSMITH_AVAILABLE:
            Config.setup_langsmith_env()

        # Initialize the ChatOpenAI model
        model_config = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": Config.DEFAULT_MAX_TOKENS,
        }

        # Add API key if available
        if Config.OPENAI_API_KEY:
            model_config["api_key"] = Config.OPENAI_API_KEY

        # Add base URL if specified
        if Config.OPENAI_API_BASE:
            model_config["base_url"] = Config.OPENAI_API_BASE

        self.model = ChatOpenAI(**model_config)

        # Set up OpenAI client for direct API calls with tracing if enabled
        if self.tracing_enabled and LANGSMITH_AVAILABLE:
            self.openai_client = wrap_openai(openai.Client(api_key=Config.OPENAI_API_KEY))
        else:
            self.openai_client = None

    @traceable(name="generate_with_pydantic_schema")
    def generate_with_pydantic_schema(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system_message: str = None,
    ) -> BaseModel:
        """
        Generate structured output using a Pydantic schema.

        Args:
            prompt: User prompt
            schema: Pydantic model class to structure the output
            system_message: Optional system message for context

        Returns:
            Instance of the Pydantic model with structured data
        """
        # Create model with structured output
        structured_model = self.model.with_structured_output(schema)

        # Prepare messages
        messages = []
        if system_message:
            messages.append(SystemMessage(content=system_message))
        messages.append(HumanMessage(content=prompt))

        # Generate structured output
        result = structured_model.invoke(messages)

        # Add metadata for tracing if enabled
        if self.tracing_enabled and hasattr(result, '__dict__'):
            # Store metadata in trace context
            trace_metadata = {
                "method": "pydantic_schema",
                "schema_name": schema.__name__,
                "model_name": self.model_name,
                "temperature": self.temperature,
                "system_message_provided": bool(system_message)
            }

        return result

    @traceable(name="generate_with_json_mode")
    def generate_with_json_mode(self, prompt: str, system_message: str = None) -> Dict[str, Any]:
        """
        Generate structured output using OpenAI's JSON mode.

        Args:
            prompt: User prompt
            system_message: Optional system message for context

        Returns:
            Dictionary with structured JSON data
        """
        # Create model with JSON mode
        json_model = self.model.with_structured_output(method="json_mode")

        # Prepare messages
        messages = []
        if system_message:
            messages.append(SystemMessage(content=system_message))

        # Add instruction to return JSON
        json_prompt = f"{prompt}\n\nPlease return your response as a valid JSON object."
        messages.append(HumanMessage(content=json_prompt))

        # Generate JSON output
        result = json_model.invoke(messages)
        return result

    @traceable(name="generate_with_tool_calling")
    def generate_with_tool_calling(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system_message: str = None,
    ) -> BaseModel:
        """
        Generate structured output using tool calling approach.

        Args:
            prompt: User prompt
            schema: Pydantic model class to use as a tool
            system_message: Optional system message for context

        Returns:
            Instance of the Pydantic model with structured data
        """
        # Bind the schema as a tool to the model
        model_with_tools = self.model.bind_tools([schema])

        # Prepare messages
        messages = []
        if system_message:
            messages.append(SystemMessage(content=system_message))

        # Add instruction to use the tool
        tool_prompt = f"{prompt}\n\nPlease use the {schema.__name__} tool to structure your response."
        messages.append(HumanMessage(content=tool_prompt))

        # Generate response with tool call
        ai_msg = model_with_tools.invoke(messages)

        # Extract and validate the tool call arguments
        if ai_msg.tool_calls:
            tool_call_args = ai_msg.tool_calls[0]["args"]
            return schema.model_validate(tool_call_args)
        else:
            raise ValueError("Model did not generate a tool call")

    # Reasoning-Specific Methods for UltraThink Capabilities

    @traceable(name="generate_with_reasoning")
    def generate_with_reasoning(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system_message: str = None,
        reasoning_effort: str = "high",
        reasoning_model: str = None,
    ) -> BaseModel:
        """
        Generate structured output using reasoning models with specified effort level.

        Args:
            prompt: User prompt
            schema: Pydantic model class to structure the output
            system_message: Optional system message for context
            reasoning_effort: Reasoning effort level (minimal, low, medium, high)
            reasoning_model: Specific reasoning model to use (overrides default)

        Returns:
            Instance of the Pydantic model with structured data from reasoning model
        """
        # Use reasoning model if specified, otherwise use configured model
        model_name = reasoning_model or self.model_name

        # Create reasoning model configuration
        model_config = {
            "model": model_name,
            "temperature": self.temperature,
            "max_tokens": Config.DEFAULT_MAX_TOKENS,
        }

        # Add reasoning parameters if supported by the model
        if reasoning_effort and model_name in ["gpt-5", "o1", "o1-mini", "o3", "o3-mini", "o4-mini"]:
            model_config["reasoning_effort"] = reasoning_effort

        # Add API key if available
        if Config.OPENAI_API_KEY:
            model_config["api_key"] = Config.OPENAI_API_KEY

        reasoning_model = ChatOpenAI(**model_config)
        structured_model = reasoning_model.with_structured_output(schema)

        # Prepare messages with reasoning context
        messages = []

        # Enhanced system message for reasoning
        reasoning_system = f"""
        You are an advanced reasoning AI with deep analytical capabilities.
        Please think step-by-step and provide thorough analysis.
        {system_message if system_message else ""}

        Use your reasoning capabilities to:
        1. Break down the problem systematically
        2. Consider multiple perspectives and approaches
        3. Identify assumptions and potential biases
        4. Evaluate evidence and uncertainty
        5. Provide clear, well-justified conclusions
        """

        messages.append(SystemMessage(content=reasoning_system))
        messages.append(HumanMessage(content=prompt))

        result = structured_model.invoke(messages)
        return result

    @traceable(name="generate_ultrathink")
    def generate_ultrathink(
        self,
        prompt: str,
        schema: Type[BaseModel],
        system_message: str = None,
    ) -> BaseModel:
        """
        Generate output with maximum reasoning effort for complex problems.
        This method uses the highest reasoning settings for deep analysis.

        Args:
            prompt: Complex problem requiring deep reasoning
            schema: Pydantic model class to structure the output
            system_message: Optional system message for context

        Returns:
            Instance of the Pydantic model with ultra-deep reasoning
        """
        ultrathink_system = f"""
        You are operating in ULTRATHINK mode - use maximum reasoning capability.
        This requires exceptional depth of analysis and consideration.

        {system_message if system_message else ""}

        ULTRATHINK requirements:
        - Explore the problem from multiple angles and perspectives
        - Consider second and third-order effects
        - Question your own assumptions repeatedly
        - Look for hidden complexities and edge cases
        - Synthesize insights across different domains of knowledge
        - Provide confidence assessments for your reasoning
        - Identify what you don't know and areas of uncertainty
        - Consider alternative interpretations and solutions
        """

        return self.generate_with_reasoning(
            prompt=prompt,
            schema=schema,
            system_message=ultrathink_system,
            reasoning_effort="high"
        )

    @traceable(name="generate_comparative")
    def generate_comparative(
        self,
        prompt: str,
        regular_schema: Type[BaseModel] = None,
        reasoning_schema: Type[BaseModel] = None,
        system_message: str = None,
    ) -> Dict[str, BaseModel]:
        """
        Compare outputs from regular model vs reasoning model for the same prompt.

        Args:
            prompt: Prompt to analyze with both models
            regular_schema: Schema for regular model output
            reasoning_schema: Schema for reasoning model output (defaults to ComparativeAnalysis)
            system_message: Optional system message for context

        Returns:
            Dictionary with regular and reasoning model outputs
        """
        # Default schemas
        if not regular_schema:
            regular_schema = ResponseFormatter
        if not reasoning_schema:
            reasoning_schema = ComparativeAnalysis

        # Generate with regular model
        regular_result = self.generate_with_pydantic_schema(
            prompt=prompt,
            schema=regular_schema,
            system_message=system_message
        )

        # Generate comparative analysis with reasoning model
        comparative_prompt = f"""
        Analyze this problem using both regular and reasoning approaches:

        Problem: {prompt}

        Regular model response: {regular_result}

        Now provide a comprehensive reasoning analysis and compare the approaches.
        """

        reasoning_result = self.generate_with_reasoning(
            prompt=comparative_prompt,
            schema=reasoning_schema,
            system_message="Compare regular vs reasoning model responses for this problem."
        )

        return {
            "regular_response": regular_result,
            "reasoning_response": reasoning_result
        }


@traceable(name="demo_product_analysis")
def demo_product_analysis():
    """Demonstrate product analysis with structured output."""
    generator = StructuredOutputGenerator()

    prompt = """
    Analyze the following product: 'Apple iPhone 15 Pro Max with 256GB storage'.
    Consider its features, target market, pricing, and overall value proposition.
    """

    system_message = """
    You are a product analyst with expertise in consumer electronics.
    Provide a comprehensive analysis of the given product.
    """

    result = generator.generate_with_pydantic_schema(
        prompt=prompt,
        schema=ProductAnalysis,
        system_message=system_message
    )

    print("Product Analysis Results:")
    print(f"Product: {result.product_name}")
    print(f"Category: {result.category}")
    print(f"Price Range: {result.price_range}")
    print(f"Rating: {result.rating_estimate}/5.0")
    print(f"Sentiment: {result.sentiment}")
    print(f"Recommendation: {result.recommendation}")
    return result


@traceable(name="demo_content_summary")
def demo_content_summary():
    """Demonstrate content summarization with structured output."""
    generator = StructuredOutputGenerator()

    content = """
    Artificial Intelligence is transforming industries worldwide. From healthcare
    to finance, AI technologies are enabling new capabilities and improving
    efficiency. Machine learning algorithms can now process vast amounts of data
    to identify patterns and make predictions. Natural language processing
    allows computers to understand and generate human language. Computer vision
    enables machines to interpret visual information. However, AI also raises
    important ethical considerations around privacy, bias, and job displacement
    that organizations must address carefully.
    """

    prompt = f"Summarize the following content: {content}"

    result = generator.generate_with_pydantic_schema(
        prompt=prompt,
        schema=ContentSummary
    )

    print("\\nContent Summary Results:")
    print(f"Title: {result.title}")
    print(f"Main Topic: {result.main_topic}")
    print(f"Summary: {result.summary}")
    print(f"Key Points: {', '.join(result.key_points)}")
    print(f"Priority: {result.priority}")
    return result


def demo_json_mode():
    """Demonstrate basic JSON mode output."""
    generator = StructuredOutputGenerator()

    prompt = """
    Create a profile for a fictional software developer including their name,
    skills, experience level, and favorite programming languages.
    """

    system_message = "You are helpful assistant that generates developer profiles."

    result = generator.generate_with_json_mode(
        prompt=prompt,
        system_message=system_message
    )

    print("\\nJSON Mode Results:")
    print(result)
    return result


if __name__ == "__main__":
    """Run demonstration examples."""
    print("LangChain OpenAI Structured Output Demo")
    print("=" * 50)

    try:
        # Run demonstrations
        demo_product_analysis()
        demo_content_summary()
        demo_json_mode()

        print("\\n" + "=" * 50)
        print("Demo completed successfully!")

    except Exception as e:
        print(f"Error during demo: {e}")
        print("Please check your configuration and API key.")