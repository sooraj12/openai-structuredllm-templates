"""
Pydantic schema example using LangChain and OpenAI.

This example demonstrates how to use Pydantic models with LangChain's
`with_structured_output()` method to generate type-safe, validated JSON output.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from config import Config
from src.models.schemas import (
    ProductAnalysis,
    ContentSummary,
    DataExtraction,
    UserProfile,
    CodeAnalysis,
    Sentiment,
    Priority
)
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


@traceable(name="product_analysis_example")
def product_analysis_example():
    """Demonstrate product analysis using Pydantic schema."""
    # Initialize model
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    # Create structured model
    structured_model = model.with_structured_output(ProductAnalysis)

    prompt = """
    Analyze the Tesla Model Y electric SUV. Consider its features, pricing,
    target market, environmental impact, and overall value proposition.
    """

    system_message = """
    You are an automotive expert specializing in electric vehicles.
    Provide a comprehensive analysis based on current market data.
    """

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=prompt)
    ]

    result = structured_model.invoke(messages)

    print("Pydantic Product Analysis Example")
    print("=" * 40)
    print(f"Product: {result.product_name}")
    print(f"Category: {result.category}")
    print(f"Price Range: {result.price_range}")
    print(f"Target Audience: {result.target_audience}")
    print(f"Sentiment: {result.sentiment}")
    print(f"Rating: {result.rating_estimate}/5.0")
    print(f"Key Features: {', '.join(result.key_features)}")
    print(f"Pros: {', '.join(result.pros)}")
    print(f"Cons: {', '.join(result.cons)}")
    print(f"Recommendation: {result.recommendation}")

    return result


@traceable(name="content_summary_example")
def content_summary_example():
    """Demonstrate content summarization using Pydantic schema."""
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    structured_model = model.with_structured_output(ContentSummary)

    article_content = """
    Climate change is one of the most pressing challenges of our time. Rising global
    temperatures are causing sea levels to rise, weather patterns to shift, and
    ecosystems to change dramatically. The primary cause is the increased concentration
    of greenhouse gases in the atmosphere, particularly carbon dioxide from burning
    fossil fuels. Governments worldwide are implementing policies to reduce emissions,
    including carbon taxes, renewable energy incentives, and international agreements
    like the Paris Climate Accord. Individual actions also matter, such as reducing
    energy consumption, using public transportation, and supporting sustainable
    businesses. The transition to clean energy is creating new jobs and economic
    opportunities, though it also presents challenges for traditional industries.
    Immediate action is crucial to limit warming to 1.5°C above pre-industrial levels
    and avoid the most catastrophic impacts of climate change.
    """

    prompt = f"Summarize and analyze the following article about climate change: {article_content}"

    result = structured_model.invoke([HumanMessage(content=prompt)])

    print("\\nPydantic Content Summary Example")
    print("=" * 40)
    print(f"Title: {result.title}")
    print(f"Main Topic: {result.main_topic}")
    print(f"Summary: {result.summary}")
    print(f"Priority: {result.priority}")
    print(f"Reading Time: {result.reading_time_minutes} minutes")
    print(f"Key Points:")
    for i, point in enumerate(result.key_points, 1):
        print(f"  {i}. {point}")
    print(f"Tags: {', '.join(result.tags)}")
    print(f"Main Takeaway: {result.takeaway}")

    return result


@traceable(name="data_extraction_example")
def data_extraction_example():
    """Demonstrate data extraction using Pydantic schema."""
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    structured_model = model.with_structured_output(DataExtraction)

    unstructured_text = """
    Meeting Minutes - Q4 Planning Session
    Date: December 15, 2024
    Attendees: Sarah Johnson (CEO), Mike Chen (CTO), Lisa Rodriguez (Marketing Director)
    Location: San Francisco HQ, Conference Room A

    Key Discussion Points:
    - Q4 revenue target: $2.5 million
    - New product launch scheduled for January 2025
    - Hiring plan: 15 new employees across engineering and sales
    - Marketing budget increase to $500,000
    - Office expansion to Austin, Texas by March 2025

    Action Items:
    1. Mike to finalize technical specifications by December 20
    2. Lisa to prepare marketing campaign by January 5
    3. Sarah to approve budget allocation by December 18
    4. HR to post job openings by January 2

    Next meeting: January 8, 2025 at 2:00 PM PST
    """

    prompt = f"Extract structured data from the following meeting minutes: {unstructured_text}"

    result = structured_model.invoke([HumanMessage(content=prompt)])

    print("\\nPydantic Data Extraction Example")
    print("=" * 40)
    print(f"Source Type: {result.source_type}")
    print(f"Confidence Score: {result.confidence_score}")
    print("Extracted Entities:")
    for entity_type, entities in result.extracted_entities.items():
        print(f"  {entity_type}: {', '.join(entities)}")
    print(f"Dates: {', '.join(result.dates)}")
    print(f"Locations: {', '.join(result.locations)}")
    print("Key Numbers:")
    for key, value in result.key_numbers.items():
        print(f"  {key}: {value}")
    print("Action Items:")
    for i, item in enumerate(result.action_items, 1):
        print(f"  {i}. {item}")

    return result


@traceable(name="code_analysis_example")
def code_analysis_example():
    """Demonstrate code analysis using Pydantic schema."""
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    structured_model = model.with_structured_output(CodeAnalysis)

    code_sample = '''
def calculate_total(items):
    total = 0
    for item in items:
        if item['price'] > 0:
            total += item['price'] * item['quantity']
    return total

def process_order(order_data):
    items = order_data.get('items', [])
    customer_id = order_data['customer_id']
    total = calculate_total(items)

    # Apply discount if customer is premium
    if order_data.get('is_premium'):
        total = total * 0.9

    return {
        'customer_id': customer_id,
        'total': total,
        'status': 'processed'
    }
    '''

    prompt = f"Analyze the following Python code for quality, security, and best practices: {code_sample}"

    result = structured_model.invoke([HumanMessage(content=prompt)])

    print("\\nPydantic Code Analysis Example")
    print("=" * 40)
    print(f"Language: {result.language}")
    print(f"Complexity: {result.complexity}")
    print(f"Maintainability Score: {result.maintainability_score}/10")
    print(f"Documentation Quality: {result.documentation_quality}")
    print(f"Overall Rating: {result.overall_rating}")

    if result.issues_found:
        print("Issues Found:")
        for i, issue in enumerate(result.issues_found, 1):
            print(f"  {i}. {issue}")

    if result.suggestions:
        print("Suggestions:")
        for i, suggestion in enumerate(result.suggestions, 1):
            print(f"  {i}. {suggestion}")

    return result


if __name__ == "__main__":
    """Run all Pydantic schema examples."""
    try:
        product_analysis_example()
        content_summary_example()
        data_extraction_example()
        code_analysis_example()

        print("\\nAll Pydantic schema examples completed successfully!")

    except Exception as e:
        print(f"Error running examples: {e}")
        print("Please check your configuration and API key.")