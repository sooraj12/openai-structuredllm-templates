"""
Reasoning and UltraThink examples demonstrating advanced AI reasoning capabilities.

This module showcases the power of reasoning models like GPT-5, o1, o3, and o4-mini
for complex analytical tasks, problem-solving, and deep thinking scenarios.
"""

import json
from typing import Dict, Any
from datetime import datetime
from src.main import StructuredOutputGenerator

# LangSmith imports for enhanced tracing
try:
    from langsmith import traceable
    from langsmith.run_trees import RunTree
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    def traceable(*args, **kwargs):
        """Fallback decorator when LangSmith is not available."""
        def decorator(func):
            return func
        return decorator if args and callable(args[0]) else decorator
from src.models.schemas import (
    ReasoningAnalysis,
    ProblemSolving,
    StrategicThinking,
    EthicalReasoning,
    ScientificReasoning,
    CreativeReasoning,
    ComparativeAnalysis,
)
from config import Config


class UltraThinkDemonstrator:
    """Demonstration class for UltraThink reasoning capabilities."""

    def __init__(self, reasoning_model: str = "gpt-5"):
        """Initialize with specified reasoning model."""
        # Configure for reasoning model if available, otherwise use default
        available_reasoning_models = ["gpt-5", "o1", "o1-mini", "o3", "o3-mini", "o4-mini"]

        if reasoning_model in available_reasoning_models:
            self.generator = StructuredOutputGenerator(model_name=reasoning_model)
        else:
            # Fallback to default model with reasoning prompts
            self.generator = StructuredOutputGenerator()
            print(f"⚠️  Reasoning model '{reasoning_model}' not available, using default model with reasoning prompts")

        self.reasoning_model = reasoning_model

    def print_separator(self, title: str):
        """Print a formatted separator for demo sections."""
        print("\n" + "=" * 80)
        print(f" 🧠 {title}")
        print("=" * 80)

    def log_reasoning_metadata(self, reasoning_type: str, complexity: str, expected_duration: str):
        """Log metadata for reasoning operations when tracing is enabled."""
        if LANGSMITH_AVAILABLE and Config.is_langsmith_enabled():
            metadata = {
                "reasoning_type": reasoning_type,
                "complexity_level": complexity,
                "expected_duration": expected_duration,
                "model": self.reasoning_model,
                "timestamp": datetime.now().isoformat()
            }
            print(f"📊 Reasoning Metadata: {metadata}")
            return metadata
        return None

    def create_reasoning_trace(self, operation_name: str, inputs: dict):
        """Create a manual trace for complex reasoning operations."""
        if LANGSMITH_AVAILABLE and Config.is_langsmith_enabled():
            reasoning_trace = RunTree(
                name=f"UltraThink: {operation_name}",
                run_type="reasoning",
                inputs=inputs,
                project_name=Config.LANGSMITH_PROJECT
            )
            reasoning_trace.post()
            return reasoning_trace
        return None


@traceable(name="demo_complex_math_reasoning")
def demo_complex_math_reasoning():
    """Demonstrate complex mathematical reasoning with step-by-step analysis."""
    demo = UltraThinkDemonstrator()
    demo.print_separator("COMPLEX MATHEMATICAL REASONING")

    prompt = """
    Solve this advanced calculus problem with complete reasoning:

    Find the exact value of the definite integral:
    ∫[0 to π/2] (sin³x * cos⁵x) dx

    Provide a complete step-by-step solution explaining each technique used,
    why it's appropriate, and verify your answer using alternative methods.
    """

    system_message = """
    You are a mathematical reasoning expert. Show all work, explain each step,
    identify the techniques being used, and provide verification of your solution.
    """

    result = demo.generator.generate_ultrathink(
        prompt=prompt,
        schema=ReasoningAnalysis,
        system_message=system_message
    )

    print(f"Problem: {result.problem_statement}")
    print(f"\nConfidence Level: {result.confidence_level:.2f}")
    print(f"\nReasoning Steps ({len(result.reasoning_steps)}):")
    for i, step in enumerate(result.reasoning_steps, 1):
        print(f"  {i}. {step.description}")
        print(f"     Rationale: {step.rationale}")
        print(f"     Confidence: {step.confidence:.2f}")

    print(f"\nFinal Conclusion: {result.final_conclusion}")
    print(f"\nAlternative Approaches:")
    for approach in result.alternative_approaches:
        print(f"  • {approach}")

    return result


@traceable(name="demo_strategic_business_thinking")
def demo_strategic_business_thinking():
    """Demonstrate strategic business analysis with comprehensive reasoning."""
    demo = UltraThinkDemonstrator()
    demo.print_separator("STRATEGIC BUSINESS REASONING")

    prompt = """
    A mid-size software company (500 employees, $50M revenue) is facing a critical decision:

    1. Continue focusing on their successful legacy desktop application (70% of revenue)
    2. Pivot to a cloud-based SaaS model with mobile support
    3. Pursue acquisition by a larger tech company

    The market is shifting rapidly to cloud solutions, their main competitor just launched
    a superior SaaS product, and they have 18 months of runway at current burn rate.

    Key constraints:
    - Current tech stack is 15 years old
    - 60% of customers are enterprise with long contracts
    - Engineering team has limited cloud experience
    - Board is split between options 2 and 3

    Provide a comprehensive strategic analysis and recommendation.
    """

    system_message = """
    You are a strategic business consultant with expertise in technology transitions,
    market analysis, and corporate strategy. Consider all stakeholders and long-term implications.
    """

    result = demo.generator.generate_ultrathink(
        prompt=prompt,
        schema=StrategicThinking,
        system_message=system_message
    )

    print(f"Strategic Context: {result.strategic_context}")
    print(f"\nCurrent Situation: {result.current_situation}")

    print(f"\nStakeholders ({len(result.stakeholders)}):")
    for stakeholder in result.stakeholders:
        print(f"  • {stakeholder}")

    print(f"\nSWOT Analysis:")
    print("Strengths:")
    for strength in result.strengths:
        print(f"  + {strength}")
    print("Weaknesses:")
    for weakness in result.weaknesses:
        print(f"  - {weakness}")
    print("Opportunities:")
    for opportunity in result.opportunities:
        print(f"  → {opportunity}")
    print("Threats:")
    for threat in result.threats:
        print(f"  ⚠ {threat}")

    print(f"\nRecommended Strategy: {result.recommended_strategy}")

    print(f"\nContingency Plans:")
    for i, plan in enumerate(result.contingency_plans, 1):
        print(f"  {i}. {plan}")

    return result


@traceable(name="demo_ethical_dilemma_reasoning")
def demo_ethical_dilemma_reasoning():
    """Demonstrate complex ethical reasoning with multiple frameworks."""
    demo = UltraThinkDemonstrator()
    demo.print_separator("ETHICAL DILEMMA REASONING")

    prompt = """
    An AI company has developed a highly accurate facial recognition system that can:
    - Help find missing children and prevent human trafficking
    - Assist law enforcement in identifying criminals
    - Enable authoritarian governments to track political dissidents
    - Be used by corporations for invasive customer profiling

    The company has received orders from:
    1. FBI for anti-terrorism efforts
    2. A humanitarian organization for finding missing children
    3. A foreign government with poor human rights record
    4. Several retail companies for customer analytics

    The technology cannot be easily restricted to only "good" uses once deployed.

    Should the company:
    A) Release the technology with strict licensing terms
    B) Only work with verified humanitarian organizations
    C) Not release the technology at all
    D) Open-source it so everyone has equal access

    Analyze this dilemma using multiple ethical frameworks and provide a reasoned recommendation.
    """

    system_message = """
    You are an ethics expert familiar with deontological, consequentialist, and virtue ethics.
    Consider all stakeholders, cultural contexts, and long-term implications.
    """

    result = demo.generator.generate_ultrathink(
        prompt=prompt,
        schema=EthicalReasoning,
        system_message=system_message
    )

    print(f"Ethical Dilemma: {result.ethical_dilemma}")

    print(f"\nStakeholders Affected:")
    for stakeholder in result.stakeholders_affected:
        print(f"  • {stakeholder}")

    print(f"\nEthical Frameworks Applied:")
    for framework in result.ethical_frameworks:
        print(f"  • {framework}")

    print(f"\nConflicting Values:")
    for value in result.conflicting_values:
        print(f"  ⚖ {value}")

    print(f"\nAnalysis:")
    print(f"Utilitarian: {result.utilitarian_analysis}")
    print(f"Virtue Ethics: {result.virtue_ethics_analysis}")

    print(f"\nRecommended Action: {result.recommended_action}")
    print(f"\nJustification: {result.justification}")

    print(f"\nPotential Criticisms:")
    for criticism in result.potential_criticisms:
        print(f"  ⚠ {criticism}")

    return result


@traceable(name="demo_scientific_hypothesis_reasoning")
def demo_scientific_hypothesis_reasoning():
    """Demonstrate scientific method and hypothesis formation."""
    demo = UltraThinkDemonstrator()
    demo.print_separator("SCIENTIFIC REASONING & HYPOTHESIS FORMATION")

    prompt = """
    Recent observations show that people who drink 3+ cups of coffee daily have:
    - 20% lower rates of Parkinson's disease
    - 15% lower rates of liver disease
    - 10% higher anxiety levels
    - 12% better performance on memory tests
    - 8% higher rates of insomnia

    Design a comprehensive scientific study to investigate whether coffee consumption
    causes improved cognitive function, or if there are other explanations for these correlations.

    Consider confounding variables, ethical issues, practical constraints, and alternative hypotheses.
    """

    system_message = """
    You are a research scientist with expertise in epidemiology, neuroscience, and experimental design.
    Apply rigorous scientific methodology and consider all potential biases and confounders.
    """

    result = demo.generator.generate_ultrathink(
        prompt=prompt,
        schema=ScientificReasoning,
        system_message=system_message
    )

    print(f"Research Question: {result.research_question}")
    print(f"\nPrimary Hypothesis: {result.hypothesis}")
    print(f"Null Hypothesis: {result.null_hypothesis}")

    print(f"\nAlternative Hypotheses:")
    for alt_hyp in result.alternative_hypotheses:
        print(f"  • {alt_hyp}")

    print(f"\nExperimental Design: {result.experimental_design}")

    print(f"\nVariables:")
    for var_type, description in result.variables.items():
        print(f"  {var_type}: {description}")

    print(f"\nControl Measures:")
    for control in result.control_measures:
        print(f"  • {control}")

    print(f"\nPotential Biases:")
    for bias in result.potential_biases:
        print(f"  ⚠ {bias}")

    print(f"\nEthical Considerations:")
    for ethical in result.ethical_considerations:
        print(f"  • {ethical}")

    print(f"\nImplications: {result.implications}")

    return result


@traceable(name="demo_creative_problem_solving")
def demo_creative_problem_solving():
    """Demonstrate creative reasoning for innovation challenges."""
    demo = UltraThinkDemonstrator()
    demo.print_separator("CREATIVE REASONING & INNOVATION")

    prompt = """
    Design an innovative solution to reduce food waste in restaurants while:
    - Being profitable for restaurant owners
    - Reducing environmental impact
    - Helping food-insecure communities
    - Using existing technology where possible
    - Being scalable across different restaurant types

    The solution should address the fact that restaurants typically waste 20-40% of food
    due to over-ordering, prep waste, plate waste, and expired inventory.

    Think creatively about business models, technology integration, partnerships,
    and behavioral change strategies.
    """

    system_message = """
    You are an innovation consultant specializing in sustainable business solutions.
    Think outside the box while maintaining practical feasibility.
    """

    result = demo.generator.generate_ultrathink(
        prompt=prompt,
        schema=CreativeReasoning,
        system_message=system_message
    )

    print(f"Creative Challenge: {result.creative_challenge}")

    print(f"\nBrainstorming Ideas ({len(result.brainstorming_ideas)}):")
    for idea in result.brainstorming_ideas:
        print(f"  💡 {idea}")

    print(f"\nCreative Techniques Used:")
    for technique in result.creative_techniques_used:
        print(f"  • {technique}")

    print(f"\nAnalogies & Metaphors:")
    for analogy in result.analogies_and_metaphors:
        print(f"  🔗 {analogy}")

    print(f"\nInnovative Elements:")
    for element in result.innovative_elements:
        print(f"  ✨ {element}")

    print(f"\nFeasibility Assessment:")
    for solution, assessment in result.feasibility_assessment.items():
        print(f"  {solution}: {assessment}")

    print(f"\nSuccess Potential: {result.success_potential:.2f}")

    return result


@traceable(name="demo_comparative_analysis")
def demo_comparative_analysis():
    """Demonstrate comparison between regular and reasoning model responses."""
    demo = UltraThinkDemonstrator()
    demo.print_separator("COMPARATIVE ANALYSIS: REGULAR vs REASONING")

    prompt = """
    Should artificial general intelligence (AGI) development be paused until
    we have better alignment and safety measures in place?

    Consider technological, economic, geopolitical, and existential risk factors.
    """

    system_message = "Provide a balanced analysis of AGI development timing considering all major factors."

    result = demo.generator.generate_comparative(
        prompt=prompt,
        system_message=system_message
    )

    print("REGULAR MODEL RESPONSE:")
    print("-" * 40)
    regular_resp = result["regular_response"]
    print(f"Answer: {regular_resp.answer}")
    print(f"Confidence: {regular_resp.confidence:.2f}")
    print("Sources:")
    for source in regular_resp.sources:
        print(f"  • {source}")

    print("\nREASONING MODEL COMPARATIVE ANALYSIS:")
    print("-" * 40)
    reasoning_resp = result["reasoning_response"]
    print(f"Problem: {reasoning_resp.problem_analyzed}")
    print(f"\nDepth Comparison: {reasoning_resp.depth_comparison}")
    print(f"Accuracy Assessment: {reasoning_resp.accuracy_assessment}")
    print(f"Reasoning Quality: {reasoning_resp.reasoning_quality}")

    print(f"\nStrengths & Weaknesses:")
    for model_type, traits in reasoning_resp.strengths_weaknesses.items():
        print(f"  {model_type}:")
        for trait in traits:
            print(f"    • {trait}")

    print(f"\nOverall Winner: {reasoning_resp.overall_winner}")

    print(f"\nReasoning Value Added:")
    for value in reasoning_resp.reasoning_value_added:
        print(f"  + {value}")

    return result


@traceable(name="run_all_ultrathink_demos")
def run_all_ultrathink_demos():
    """Run all UltraThink demonstration examples."""
    print("🧠 ULTRATHINK REASONING CAPABILITIES DEMONSTRATION")
    print("=" * 80)
    print("Showcasing advanced AI reasoning with GPT-5, o1, o3, and other reasoning models")
    print("=" * 80)

    demos = [
        ("Complex Mathematical Reasoning", demo_complex_math_reasoning),
        ("Strategic Business Thinking", demo_strategic_business_thinking),
        ("Ethical Dilemma Analysis", demo_ethical_dilemma_reasoning),
        ("Scientific Hypothesis Formation", demo_scientific_hypothesis_reasoning),
        ("Creative Problem Solving", demo_creative_problem_solving),
        ("Comparative Analysis", demo_comparative_analysis),
    ]

    results = {}

    for demo_name, demo_func in demos:
        try:
            print(f"\n🚀 Running: {demo_name}")
            result = demo_func()
            results[demo_name] = result
            print(f"✅ Completed: {demo_name}")
        except Exception as e:
            print(f"❌ Error in {demo_name}: {e}")
            results[demo_name] = f"Error: {e}"

    print("\n" + "=" * 80)
    print(" 🎯 ULTRATHINK DEMONSTRATION COMPLETE")
    print("=" * 80)
    print(f"Completed {len([r for r in results.values() if not isinstance(r, str)])} successful demonstrations")

    return results


if __name__ == "__main__":
    """Run UltraThink reasoning demonstrations."""
    try:
        Config.validate_config()
        results = run_all_ultrathink_demos()

        print("\n📊 Summary of all demonstrations:")
        for demo_name, result in results.items():
            if isinstance(result, str):  # Error case
                print(f"  ❌ {demo_name}: {result}")
            else:
                print(f"  ✅ {demo_name}: Success")

    except Exception as e:
        print(f"❌ Demo execution error: {e}")
        print("Please check your configuration and API key.")