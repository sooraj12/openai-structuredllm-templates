"""
Comprehensive LangSmith tracing examples demonstrating advanced observability features.

This module showcases various LangSmith capabilities including:
- Automatic tracing with @traceable decorator
- Manual trace management with RunTree
- Hierarchical trace structures
- Metadata enrichment and error tracking
- Performance monitoring and debugging
"""

import json
import time
from typing import Dict, List, Any, Optional
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from config import Config
from src.main import StructuredOutputGenerator
from src.models.schemas import (
    ProductAnalysis,
    ContentSummary,
    ResponseFormatter,
    ReasoningAnalysis,
)

# LangSmith imports
try:
    from langsmith import traceable
    from langsmith.run_trees import RunTree
    from langsmith.wrappers import wrap_openai
    import openai
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    print("⚠️ LangSmith not available. Install with: pip install langsmith")

    def traceable(*args, **kwargs):
        """Fallback decorator when LangSmith is not available."""
        def decorator(func):
            return func
        return decorator if args and callable(args[0]) else decorator


class LangSmithTraceManager:
    """Manages LangSmith tracing configurations and utilities."""

    def __init__(self):
        """Initialize trace manager with current configuration."""
        self.config = Config.get_langsmith_config()
        self.tracing_enabled = Config.is_langsmith_enabled()

        if self.tracing_enabled:
            Config.setup_langsmith_env()
            print("✅ LangSmith tracing initialized")
            Config.print_langsmith_info()
        else:
            print("❌ LangSmith tracing disabled")

    def print_trace_url(self, run_id: Optional[str] = None):
        """Print the URL to view traces in LangSmith."""
        if self.tracing_enabled and run_id:
            base_url = "https://smith.langchain.com"
            print(f"🔗 View trace: {base_url}/o/{Config.LANGSMITH_WORKSPACE_ID}/projects/{Config.LANGSMITH_PROJECT}/r/{run_id}")


@traceable(name="simple_openai_call")
def simple_openai_tracing_example():
    """Demonstrate basic OpenAI call tracing with wrapped client."""
    print("\n" + "="*60)
    print("🔍 Simple OpenAI Call Tracing Example")
    print("="*60)

    if not LANGSMITH_AVAILABLE or not Config.is_langsmith_enabled():
        print("❌ LangSmith not configured. Skipping tracing example.")
        return None

    # Create wrapped OpenAI client for automatic tracing
    client = wrap_openai(openai.Client(api_key=Config.OPENAI_API_KEY))

    # Simple chat completion with automatic tracing
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful assistant that explains concepts clearly."},
            {"role": "user", "content": "Explain what LangSmith is in one sentence."}
        ],
        temperature=0.7,
        max_tokens=100
    )

    result = response.choices[0].message.content
    print(f"Response: {result}")

    # Metadata is automatically captured by the wrapper
    print("✅ Trace automatically captured in LangSmith")

    return result


@traceable(name="hierarchical_trace_example")
def hierarchical_trace_example():
    """Demonstrate hierarchical tracing with nested function calls."""
    print("\n" + "="*60)
    print("🏗️ Hierarchical Trace Example")
    print("="*60)

    # This function will be the parent trace
    user_query = "What are the benefits of renewable energy?"

    # Call child functions that will create nested traces
    preprocessed_query = preprocess_query(user_query)
    response = generate_response(preprocessed_query)
    formatted_output = postprocess_response(response)

    print(f"Final Result: {formatted_output}")
    return formatted_output


@traceable(name="preprocess_query")
def preprocess_query(query: str) -> str:
    """Preprocess user query (child trace)."""
    # Simulate some preprocessing work
    time.sleep(0.1)
    processed = query.strip().lower()
    print(f"Preprocessed query: {processed}")
    return processed


@traceable(name="generate_response")
def generate_response(query: str) -> str:
    """Generate response using LangChain (child trace)."""
    if not Config.is_langsmith_enabled():
        return "LangSmith not configured"

    # This will create another nested trace within the hierarchy
    generator = StructuredOutputGenerator()

    result = generator.generate_with_pydantic_schema(
        prompt=f"Answer this question: {query}",
        schema=ResponseFormatter,
        system_message="Provide a clear, informative response."
    )

    return result.answer


@traceable(name="postprocess_response")
def postprocess_response(response: str) -> str:
    """Postprocess the response (child trace)."""
    # Simulate postprocessing
    time.sleep(0.05)
    formatted = f"✨ {response.strip()}"
    print(f"Postprocessed response: {formatted}")
    return formatted


def manual_trace_management_example():
    """Demonstrate manual trace management using RunTree."""
    print("\n" + "="*60)
    print("🛠️ Manual Trace Management Example")
    print("="*60)

    if not LANGSMITH_AVAILABLE or not Config.is_langsmith_enabled():
        print("❌ LangSmith not configured. Skipping manual trace example.")
        return

    # Create a parent run manually
    parent_run = RunTree(
        name="Multi-Step Analysis Pipeline",
        run_type="chain",
        inputs={"query": "Analyze the impact of AI on healthcare"},
        project_name=Config.LANGSMITH_PROJECT
    )
    parent_run.post()

    try:
        # Step 1: Data Collection (child run)
        data_collection_run = parent_run.create_child(
            name="Data Collection",
            run_type="tool",
            inputs={"task": "collect healthcare AI research"}
        )
        data_collection_run.post()

        # Simulate data collection
        time.sleep(0.2)
        collected_data = ["AI diagnostics", "telemedicine", "drug discovery"]

        data_collection_run.end(outputs={"data": collected_data})
        data_collection_run.patch()
        print(f"✅ Data collected: {collected_data}")

        # Step 2: Analysis (child run)
        analysis_run = parent_run.create_child(
            name="AI Analysis",
            run_type="llm",
            inputs={
                "data": collected_data,
                "model": Config.DEFAULT_MODEL
            }
        )
        analysis_run.post()

        # Perform analysis using our generator
        generator = StructuredOutputGenerator()
        analysis_result = generator.generate_with_pydantic_schema(
            prompt="Analyze the impact of AI on healthcare based on: " + ", ".join(collected_data),
            schema=ResponseFormatter,
            system_message="You are a healthcare technology expert."
        )

        analysis_run.end(outputs={
            "analysis": analysis_result.answer,
            "confidence": analysis_result.confidence,
            "sources": analysis_result.sources
        })
        analysis_run.patch()
        print(f"✅ Analysis completed with confidence: {analysis_result.confidence}")

        # Step 3: Report Generation (child run)
        report_run = parent_run.create_child(
            name="Report Generation",
            run_type="chain",
            inputs={"analysis": analysis_result.answer}
        )
        report_run.post()

        # Generate final report
        report = f"""
        Healthcare AI Impact Report
        =========================

        Analysis: {analysis_result.answer}

        Confidence Level: {analysis_result.confidence}
        Sources: {', '.join(analysis_result.sources)}

        Generated at: {datetime.now().isoformat()}
        """

        report_run.end(outputs={"report": report})
        report_run.patch()
        print("✅ Report generated successfully")

        # Complete parent run
        parent_run.end(outputs={
            "final_report": report,
            "steps_completed": 3,
            "total_duration": "successful"
        })

    except Exception as e:
        # Handle errors and log them in the trace
        error_run = parent_run.create_child(
            name="Error Handler",
            run_type="tool",
            inputs={"error": str(e)}
        )
        error_run.post()
        error_run.end(error=f"Pipeline failed: {e}")
        error_run.patch()

        parent_run.end(error=f"Pipeline failed at step: {e}")

    finally:
        # Always patch the parent run
        result = parent_run.patch()
        if hasattr(result, 'result'):
            run_result = result.result()
            if hasattr(run_result, 'id'):
                print(f"🔗 Manual trace ID: {run_result.id}")


@traceable(name="error_tracking_example")
def error_tracking_example():
    """Demonstrate error tracking and debugging with traces."""
    print("\n" + "="*60)
    print("🐛 Error Tracking Example")
    print("="*60)

    try:
        # Intentionally cause an error to demonstrate tracing
        problematic_operation()

    except Exception as e:
        print(f"❌ Caught error: {e}")

        # The error is automatically captured in the trace
        # This helps with debugging production issues
        print("✅ Error automatically captured in LangSmith trace")

        # Return error information
        return {"error": str(e), "status": "failed"}


@traceable(name="problematic_operation")
def problematic_operation():
    """A function that intentionally fails to demonstrate error tracing."""
    # Simulate some work before failing
    time.sleep(0.1)

    # This will be captured in the trace with full error context
    raise ValueError("This is a simulated error for tracing demonstration")


@traceable(name="metadata_enrichment_example")
def metadata_enrichment_example():
    """Demonstrate adding rich metadata to traces."""
    print("\n" + "="*60)
    print("📊 Metadata Enrichment Example")
    print("="*60)

    # Rich metadata gets automatically captured by @traceable
    user_context = {
        "user_id": "user_123",
        "session_id": "session_456",
        "experiment_group": "control",
        "feature_flags": ["new_ui", "enhanced_reasoning"]
    }

    business_data = {
        "company_size": "mid-market",
        "industry": "technology",
        "use_case": "customer_support"
    }

    # This metadata helps with filtering and analyzing traces
    generator = StructuredOutputGenerator()

    result = generator.generate_with_reasoning(
        prompt="What are the key considerations for implementing AI in customer support?",
        schema=ReasoningAnalysis,
        system_message="You are an AI implementation consultant.",
        reasoning_effort="high"
    )

    print(f"Analysis completed with {len(result.reasoning_steps)} reasoning steps")
    print(f"Final confidence: {result.confidence_level}")

    # All the metadata above is captured in the trace
    return {
        "result": result,
        "user_context": user_context,
        "business_data": business_data
    }


@traceable(name="performance_monitoring_example")
def performance_monitoring_example():
    """Demonstrate performance monitoring with LangSmith."""
    print("\n" + "="*60)
    print("⚡ Performance Monitoring Example")
    print("="*60)

    start_time = time.time()

    # Test different model configurations for performance
    models_to_test = ["gpt-3.5-turbo", "gpt-4o"]
    results = {}

    for model in models_to_test:
        model_start = time.time()

        result = test_model_performance(model)

        model_duration = time.time() - model_start
        results[model] = {
            "duration": model_duration,
            "result": result
        }

        print(f"✅ {model} completed in {model_duration:.2f}s")

    total_duration = time.time() - start_time

    print(f"🏁 Total performance test duration: {total_duration:.2f}s")

    # Performance data is automatically captured in traces
    return {
        "total_duration": total_duration,
        "model_results": results,
        "performance_summary": "Completed performance comparison"
    }


@traceable(name="test_model_performance")
def test_model_performance(model_name: str) -> str:
    """Test performance of a specific model."""
    generator = StructuredOutputGenerator(model_name=model_name)

    # Use a consistent test prompt for fair comparison
    result = generator.generate_with_pydantic_schema(
        prompt="Explain quantum computing in simple terms.",
        schema=ResponseFormatter,
        system_message="You are an expert science communicator."
    )

    return result.answer


def comprehensive_trace_demo():
    """Run a comprehensive demonstration of all LangSmith features."""
    print("\n" + "🚀 "+"="*60)
    print("🧠 COMPREHENSIVE LANGSMITH TRACING DEMONSTRATION")
    print("="*60 + " 🚀")

    # Initialize trace manager
    trace_manager = LangSmithTraceManager()

    if not trace_manager.tracing_enabled:
        print("\n❌ LangSmith tracing is not enabled.")
        print("To enable tracing:")
        print("1. Set LANGSMITH_TRACING=true in your .env file")
        print("2. Set LANGSMITH_API_KEY=your_api_key in your .env file")
        print("3. Get your API key from: https://smith.langchain.com/")
        return

    print(f"\n📋 Running comprehensive trace demonstrations...")
    print(f"Project: {Config.LANGSMITH_PROJECT}")
    print(f"Endpoint: {Config.LANGSMITH_ENDPOINT}")

    # Run all demonstration examples
    examples = [
        ("Simple OpenAI Tracing", simple_openai_tracing_example),
        ("Hierarchical Traces", hierarchical_trace_example),
        ("Manual Trace Management", manual_trace_management_example),
        ("Error Tracking", error_tracking_example),
        ("Metadata Enrichment", metadata_enrichment_example),
        ("Performance Monitoring", performance_monitoring_example),
    ]

    results = {}

    for example_name, example_func in examples:
        try:
            print(f"\n🔄 Running: {example_name}")
            start_time = time.time()

            result = example_func()

            duration = time.time() - start_time
            results[example_name] = {
                "status": "success",
                "duration": duration,
                "result": result
            }

            print(f"✅ Completed: {example_name} ({duration:.2f}s)")

        except Exception as e:
            print(f"❌ Failed: {example_name} - {e}")
            results[example_name] = {
                "status": "failed",
                "error": str(e)
            }

    # Summary
    print("\n" + "🎯 " + "="*60)
    print("📊 DEMONSTRATION SUMMARY")
    print("="*60 + " 🎯")

    successful = len([r for r in results.values() if r["status"] == "success"])
    total = len(results)

    print(f"✅ Successful examples: {successful}/{total}")

    if successful > 0:
        avg_duration = sum(r["duration"] for r in results.values() if "duration" in r) / successful
        print(f"⚡ Average duration: {avg_duration:.2f}s")

        print(f"\n🔗 View all traces at: https://smith.langchain.com/")
        print(f"📁 Project: {Config.LANGSMITH_PROJECT}")

    for example_name, result in results.items():
        status_icon = "✅" if result["status"] == "success" else "❌"
        print(f"  {status_icon} {example_name}: {result['status']}")

    print(f"\n🎉 LangSmith demonstration completed!")
    print(f"📖 All traces are now available in your LangSmith dashboard")

    return results


if __name__ == "__main__":
    """Run the comprehensive LangSmith tracing demonstration."""
    try:
        Config.validate_config()
        comprehensive_trace_demo()

    except Exception as e:
        print(f"❌ Demo execution error: {e}")
        print("Please check your configuration and API keys.")