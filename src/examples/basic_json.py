"""
Basic JSON mode example using LangChain and OpenAI.

This example demonstrates how to use OpenAI's native JSON mode with LangChain
to generate structured JSON output without predefined schemas.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from config import Config
import json

# LangSmith imports for tracing
try:
    from langsmith import traceable
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    def traceable(*args, **kwargs):
        """Fallback decorator when LangSmith is not available."""
        def decorator(func):
            return func
        return decorator if args and callable(args[0]) else decorator


@traceable(name="basic_json_example")
def basic_json_example():
    """Demonstrate basic JSON mode functionality."""
    # Validate configuration
    Config.validate_config()

    # Initialize model with JSON mode
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    # Enable JSON mode
    json_model = model.with_structured_output(method="json_mode")

    # Define the prompt
    prompt = """
    Create a detailed weather report for New York City including:
    - Current temperature
    - Weather conditions
    - Humidity
    - Wind speed and direction
    - 3-day forecast
    - Weather alerts (if any)

    Please return the response as a valid JSON object.
    """

    system_message = """
    You are a weather reporting assistant. Always respond with valid JSON format.
    Use realistic weather data and include all requested information.
    """

    # Generate JSON response
    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=prompt)
    ]

    result = json_model.invoke(messages)

    print("Basic JSON Mode Example")
    print("=" * 30)
    print("Generated JSON:")
    print(json.dumps(result, indent=2))

    return result


@traceable(name="random_data_json_example")
def random_data_json_example():
    """Generate random structured data in JSON format."""
    # Initialize model
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=0.7,  # Higher temperature for more randomness
        api_key=Config.OPENAI_API_KEY
    )

    json_model = model.with_structured_output(method="json_mode")

    prompt = """
    Generate a random dataset of 5 fictional employees for a tech company.
    Each employee should have:
    - id (unique number)
    - name
    - position
    - department
    - salary
    - hire_date
    - skills (array)
    - performance_rating (1-10)

    Return as a JSON object with an "employees" array.
    """

    result = json_model.invoke([HumanMessage(content=prompt)])

    print("\\nRandom Data JSON Example")
    print("=" * 30)
    print("Generated Employee Data:")
    print(json.dumps(result, indent=2))

    return result


@traceable(name="flexible_json_analysis")
def flexible_json_analysis():
    """Demonstrate flexible JSON analysis without rigid schema."""
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    json_model = model.with_structured_output(method="json_mode")

    text_to_analyze = """
    The quarterly sales report shows that our company achieved $2.5 million in revenue,
    which represents a 15% increase from last quarter. The marketing department spent
    $300,000 on advertising campaigns, while the sales team consisted of 12 people.
    Our top-selling product was the Pro Series laptop, accounting for 40% of sales.
    Customer satisfaction scores averaged 4.2 out of 5, and we received 1,847 customer
    support tickets. The company plans to hire 5 new employees next quarter.
    """

    prompt = f"""
    Analyze the following business text and extract key information into JSON format:

    {text_to_analyze}

    Create a JSON structure that captures:
    - Financial metrics
    - Departmental information
    - Product performance
    - Customer metrics
    - Future plans

    Organize the data logically and include relevant context.
    """

    result = json_model.invoke([HumanMessage(content=prompt)])

    print("\\nFlexible JSON Analysis Example")
    print("=" * 30)
    print("Analyzed Business Data:")
    print(json.dumps(result, indent=2))

    return result


if __name__ == "__main__":
    """Run all basic JSON examples."""
    try:
        basic_json_example()
        random_data_json_example()
        flexible_json_analysis()

        print("\\nAll basic JSON examples completed successfully!")

    except Exception as e:
        print(f"Error running examples: {e}")
        print("Please check your configuration and API key.")