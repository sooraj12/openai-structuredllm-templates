"""
Advanced tool calling example using LangChain and OpenAI.

This example demonstrates how to use the tool calling approach with LangChain
to generate structured output by binding Pydantic schemas as tools.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from config import Config
from src.models.schemas import (
    ResponseFormatter,
    TaskResult,
    UserProfile,
    ContentSummary,
)
from typing import List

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


@traceable(name="response_formatter_tool_example")
def response_formatter_tool_example():
    """Demonstrate response formatting using tool calling."""
    # Initialize model
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    # Bind the ResponseFormatter schema as a tool
    model_with_tools = model.bind_tools([ResponseFormatter])

    prompt = """
    What are the main benefits of using renewable energy sources like solar and wind power?
    """

    system_message = """
    You are an energy expert. Use the ResponseFormatter tool to structure your response
    with clear answers, confidence levels, and helpful follow-up information.
    """

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=prompt)
    ]

    # Invoke the model
    ai_msg = model_with_tools.invoke(messages)

    print("Advanced Tool Calling Example - Response Formatter")
    print("=" * 60)

    if ai_msg.tool_calls:
        # Extract the tool call arguments
        tool_call_args = ai_msg.tool_calls[0]["args"]

        # Validate using Pydantic
        formatted_response = ResponseFormatter.model_validate(tool_call_args)

        print(f"Answer: {formatted_response.answer}")
        print(f"Confidence: {formatted_response.confidence}")
        print(f"Sources: {', '.join(formatted_response.sources)}")
        print("Follow-up Questions:")
        for i, question in enumerate(formatted_response.followup_questions, 1):
            print(f"  {i}. {question}")
        print(f"Related Topics: {', '.join(formatted_response.related_topics)}")

        if formatted_response.explanation:
            print(f"Additional Explanation: {formatted_response.explanation}")

        return formatted_response
    else:
        print("No tool call was generated")
        return None


@traceable(name="task_analysis_tool_example")
def task_analysis_tool_example():
    """Demonstrate task analysis using tool calling."""
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    # Bind TaskResult as a tool
    model_with_tools = model.bind_tools([TaskResult])

    prompt = """
    Analyze the task of implementing a machine learning model for customer churn prediction
    in an e-commerce company. Consider the challenges, resources needed, timeline, and outcomes.
    """

    system_message = """
    You are a project management expert specializing in data science projects.
    Use the TaskResult tool to provide a comprehensive analysis of this ML project.
    """

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=prompt)
    ]

    ai_msg = model_with_tools.invoke(messages)

    print("\\nAdvanced Tool Calling Example - Task Analysis")
    print("=" * 60)

    if ai_msg.tool_calls:
        tool_call_args = ai_msg.tool_calls[0]["args"]
        task_analysis = TaskResult.model_validate(tool_call_args)

        print(f"Task: {task_analysis.task_name}")
        print(f"Status: {task_analysis.status}")
        print(f"Success Rate: {task_analysis.success_rate}%")
        print(f"Duration: {task_analysis.duration_estimate}")

        print("Resources Used:")
        for resource in task_analysis.resources_used:
            print(f"  - {resource}")

        print("Challenges:")
        for challenge in task_analysis.challenges_encountered:
            print(f"  - {challenge}")

        print("Solutions:")
        for solution in task_analysis.solutions_applied:
            print(f"  - {solution}")

        print("Next Steps:")
        for step in task_analysis.next_steps:
            print(f"  - {step}")

        print(f"Lessons Learned: {task_analysis.lessons_learned}")

        return task_analysis
    else:
        print("No tool call was generated")
        return None


@traceable(name="multi_tool_example")
def multi_tool_example():
    """Demonstrate using multiple tools in sequence."""
    model = ChatOpenAI(
        model=Config.DEFAULT_MODEL,
        temperature=Config.DEFAULT_TEMPERATURE,
        api_key=Config.OPENAI_API_KEY
    )

    # Bind multiple schemas as tools
    model_with_tools = model.bind_tools([UserProfile, ContentSummary])

    user_text = """
    Hi there! I'm Alex, a 28-year-old software engineer working at a fintech startup.
    I love building scalable web applications using Python and React. In my free time,
    I enjoy hiking, reading science fiction novels, and contributing to open source projects.
    I'm particularly interested in machine learning and blockchain technology.
    My goal is to become a tech lead within the next two years and eventually start
    my own company. I prefer working in small, agile teams and value work-life balance.
    """

    prompt = f"""
    First, create a user profile from this text, then summarize the content.

    Text: {user_text}

    Please use the appropriate tool for each task.
    """

    messages = [HumanMessage(content=prompt)]

    # This might require multiple calls to get both tools used
    print("\\nAdvanced Tool Calling Example - Multi-Tool Usage")
    print("=" * 60)

    # First call - let's see what tool the model chooses
    ai_msg = model_with_tools.invoke(messages)

    if ai_msg.tool_calls:
        tool_call = ai_msg.tool_calls[0]
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        if tool_name == "UserProfile":
            user_profile = UserProfile.model_validate(tool_args)
            print("User Profile Generated:")
            print(f"Name: {user_profile.name}")
            print(f"Age Group: {user_profile.age_group}")
            print(f"Profession: {user_profile.profession}")
            print(f"Interests: {', '.join(user_profile.interests)}")
            print(f"Communication Style: {user_profile.communication_style}")
            print(f"Goals: {', '.join(user_profile.goals)}")

        elif tool_name == "ContentSummary":
            content_summary = ContentSummary.model_validate(tool_args)
            print("Content Summary Generated:")
            print(f"Title: {content_summary.title}")
            print(f"Main Topic: {content_summary.main_topic}")
            print(f"Summary: {content_summary.summary}")
            print(f"Key Points: {', '.join(content_summary.key_points)}")

    return ai_msg


@traceable(name="complex_analysis_tool_example")
def complex_analysis_tool_example():
    """Demonstrate complex analysis combining multiple approaches."""
    model = ChatOpenAI(
        model="gpt-4o",  # Use the most capable model for complex tasks
        temperature=0.1,  # Low temperature for consistent analysis
        api_key=Config.OPENAI_API_KEY
    )

    # First, use structured output for analysis
    structured_model = model.with_structured_output(ResponseFormatter)

    business_scenario = """
    A mid-sized e-commerce company is experiencing a 20% decline in customer retention
    over the past quarter. Their customer support response time has increased to 48 hours,
    website load times have slowed by 30%, and they've had two major outages this month.
    The marketing team wants to increase ad spend, but the engineering team says they need
    to focus on infrastructure improvements first. The CEO is concerned about Q4 performance
    and is considering hiring more staff across all departments.
    """

    analysis_prompt = f"""
    Analyze this business situation and provide strategic recommendations:

    {business_scenario}

    Consider the root causes, priorities, and action plan.
    """

    system_message = """
    You are a business strategy consultant with expertise in e-commerce operations.
    Provide a comprehensive analysis with actionable recommendations.
    """

    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=analysis_prompt)
    ]

    result = structured_model.invoke(messages)

    print("\\nAdvanced Tool Calling Example - Complex Business Analysis")
    print("=" * 70)
    print(f"Strategic Analysis: {result.answer}")
    print(f"Confidence Level: {result.confidence}")
    print("Recommended Actions:")
    for i, question in enumerate(result.followup_questions, 1):
        print(f"  {i}. {question}")
    print(f"Key Focus Areas: {', '.join(result.related_topics)}")

    return result


if __name__ == "__main__":
    """Run all advanced tool calling examples."""
    try:
        response_formatter_tool_example()
        task_analysis_tool_example()
        multi_tool_example()
        complex_analysis_tool_example()

        print("\\nAll advanced tool calling examples completed successfully!")

    except Exception as e:
        print(f"Error running examples: {e}")
        print("Please check your configuration and API key.")