"""
Pydantic schemas for structured JSON output generation.

This module defines various Pydantic models that can be used with LangChain's
`with_structured_output()` method to generate structured JSON data from LLMs.
"""

from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class Priority(str, Enum):
    """Priority levels for tasks and content."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Sentiment(str, Enum):
    """Sentiment analysis results."""
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


class ProductAnalysis(BaseModel):
    """Schema for e-commerce product analysis."""

    product_name: str = Field(description="The name of the product")
    category: str = Field(description="Product category")
    price_range: str = Field(description="Estimated price range (e.g., '$10-20')")
    key_features: List[str] = Field(description="List of main product features")
    target_audience: str = Field(description="Primary target audience")
    sentiment: Sentiment = Field(description="Overall sentiment about the product")
    rating_estimate: float = Field(description="Estimated rating out of 5.0", ge=1.0, le=5.0)
    pros: List[str] = Field(description="List of product advantages")
    cons: List[str] = Field(description="List of product disadvantages")
    recommendation: str = Field(description="Brief recommendation summary")


class ContentSummary(BaseModel):
    """Schema for content summarization with key points."""

    title: str = Field(description="A concise title for the content")
    main_topic: str = Field(description="The primary topic or theme")
    summary: str = Field(description="Brief summary in 2-3 sentences")
    key_points: List[str] = Field(description="List of key points (3-5 items)")
    priority: Priority = Field(description="Content priority level")
    word_count_estimate: int = Field(description="Estimated word count of original content")
    reading_time_minutes: int = Field(description="Estimated reading time in minutes")
    tags: List[str] = Field(description="Relevant tags for categorization")
    takeaway: str = Field(description="Main takeaway or conclusion")


class DataExtraction(BaseModel):
    """Schema for extracting structured data from unstructured text."""

    extracted_entities: Dict[str, List[str]] = Field(
        description="Dictionary of entity types and their values (e.g., {'people': ['John', 'Jane'], 'companies': ['OpenAI']})"
    )
    dates: List[str] = Field(description="List of dates mentioned in the text")
    locations: List[str] = Field(description="List of locations mentioned")
    key_numbers: Dict[str, str] = Field(
        description="Important numbers with context (e.g., {'revenue': '$1M', 'employees': '50'})"
    )
    action_items: List[str] = Field(description="List of action items or tasks mentioned")
    confidence_score: float = Field(description="Confidence in extraction accuracy", ge=0.0, le=1.0)
    source_type: str = Field(description="Type of source document (e.g., 'email', 'article', 'report')")


class UserProfile(BaseModel):
    """Schema for user profile generation from text."""

    name: Optional[str] = Field(description="User's name if mentioned")
    age_group: str = Field(description="Estimated age group (e.g., '25-35', 'teenager', 'senior')")
    interests: List[str] = Field(description="List of user interests")
    profession: Optional[str] = Field(description="User's profession if mentioned")
    personality_traits: List[str] = Field(description="Identified personality traits")
    communication_style: str = Field(description="Communication style (e.g., 'formal', 'casual', 'technical')")
    expertise_level: str = Field(description="Expertise level in relevant domain")
    preferences: Dict[str, str] = Field(description="User preferences mentioned")
    goals: List[str] = Field(description="User goals or objectives")


class TaskResult(BaseModel):
    """Schema for task completion and analysis results."""

    task_name: str = Field(description="Name or description of the task")
    status: str = Field(description="Task status (e.g., 'completed', 'in_progress', 'failed')")
    success_rate: float = Field(description="Success rate percentage", ge=0.0, le=100.0)
    duration_estimate: str = Field(description="Estimated or actual duration")
    resources_used: List[str] = Field(description="List of resources utilized")
    challenges_encountered: List[str] = Field(description="List of challenges faced")
    solutions_applied: List[str] = Field(description="Solutions or approaches used")
    outcomes: List[str] = Field(description="Task outcomes and results")
    next_steps: List[str] = Field(description="Recommended next steps")
    lessons_learned: str = Field(description="Key lessons learned from the task")
    timestamp: str = Field(description="Timestamp of task completion", default_factory=lambda: datetime.now().isoformat())


class ResponseFormatter(BaseModel):
    """General purpose response formatter for Q&A scenarios."""

    answer: str = Field(description="The main answer to the user's question")
    confidence: float = Field(description="Confidence level in the answer", ge=0.0, le=1.0)
    sources: List[str] = Field(description="Sources or basis for the answer")
    followup_questions: List[str] = Field(description="Suggested follow-up questions")
    related_topics: List[str] = Field(description="Related topics the user might be interested in")
    explanation: Optional[str] = Field(description="Additional explanation if needed")


class CodeAnalysis(BaseModel):
    """Schema for code analysis and review."""

    language: str = Field(description="Programming language")
    complexity: str = Field(description="Code complexity level (low/medium/high)")
    issues_found: List[str] = Field(description="List of issues or potential problems")
    suggestions: List[str] = Field(description="Improvement suggestions")
    security_concerns: List[str] = Field(description="Security-related concerns")
    performance_notes: List[str] = Field(description="Performance considerations")
    best_practices: List[str] = Field(description="Best practices that could be applied")
    maintainability_score: float = Field(description="Maintainability score", ge=0.0, le=10.0)
    documentation_quality: str = Field(description="Documentation quality assessment")
    overall_rating: str = Field(description="Overall code quality rating")


# Reasoning-Specific Schemas for Complex Analysis and UltraThink Capabilities

class ReasoningStep(BaseModel):
    """Individual step in a reasoning process."""

    step_number: int = Field(description="Sequential step number")
    description: str = Field(description="Description of this reasoning step")
    rationale: str = Field(description="Why this step is necessary")
    assumptions: List[str] = Field(description="Assumptions made in this step")
    confidence: float = Field(description="Confidence in this step", ge=0.0, le=1.0)


class ReasoningAnalysis(BaseModel):
    """Schema for deep analytical thinking with step-by-step reasoning."""

    problem_statement: str = Field(description="Clear statement of the problem being analyzed")
    initial_observations: List[str] = Field(description="Initial observations about the problem")
    reasoning_steps: List[ReasoningStep] = Field(description="Detailed step-by-step reasoning process")
    alternative_approaches: List[str] = Field(description="Alternative ways to approach this problem")
    assumptions_made: List[str] = Field(description="Key assumptions underlying the analysis")
    evidence_considered: List[str] = Field(description="Evidence and data points considered")
    potential_biases: List[str] = Field(description="Potential biases that might affect the analysis")
    uncertainty_factors: List[str] = Field(description="Factors that introduce uncertainty")
    confidence_level: float = Field(description="Overall confidence in the analysis", ge=0.0, le=1.0)
    final_conclusion: str = Field(description="Final conclusion based on reasoning")
    implications: List[str] = Field(description="Implications and consequences of the conclusion")
    areas_for_further_investigation: List[str] = Field(description="Areas that need more research")


class ProblemSolving(BaseModel):
    """Schema for multi-step problem decomposition and solution."""

    original_problem: str = Field(description="The original problem as stated")
    problem_type: str = Field(description="Classification of problem type")
    complexity_assessment: str = Field(description="Assessment of problem complexity (low/medium/high/extreme)")
    subproblems: List[str] = Field(description="List of subproblems identified")
    solution_approaches: List[str] = Field(description="Different approaches to solve the problem")
    chosen_approach: str = Field(description="The chosen solution approach with justification")
    implementation_steps: List[str] = Field(description="Step-by-step implementation plan")
    resource_requirements: List[str] = Field(description="Resources needed for implementation")
    potential_obstacles: List[str] = Field(description="Anticipated obstacles and challenges")
    risk_mitigation: List[str] = Field(description="Risk mitigation strategies")
    success_criteria: List[str] = Field(description="Criteria for measuring success")
    alternative_solutions: List[str] = Field(description="Alternative solutions if primary fails")
    timeline_estimate: str = Field(description="Estimated timeline for solution implementation")


class StrategicThinking(BaseModel):
    """Schema for long-term planning and strategic analysis."""

    strategic_context: str = Field(description="Context and background for strategic thinking")
    current_situation: str = Field(description="Current state analysis")
    stakeholders: List[str] = Field(description="Key stakeholders and their interests")
    opportunities: List[str] = Field(description="Identified opportunities")
    threats: List[str] = Field(description="Potential threats and risks")
    strengths: List[str] = Field(description="Internal strengths to leverage")
    weaknesses: List[str] = Field(description="Internal weaknesses to address")
    strategic_options: List[str] = Field(description="Different strategic options available")
    recommended_strategy: str = Field(description="Recommended strategic approach")
    strategic_objectives: List[str] = Field(description="Key strategic objectives")
    success_metrics: List[str] = Field(description="Metrics to measure strategic success")
    resource_allocation: Dict[str, str] = Field(description="How resources should be allocated")
    timeline: str = Field(description="Strategic implementation timeline")
    contingency_plans: List[str] = Field(description="Contingency plans for different scenarios")


class EthicalReasoning(BaseModel):
    """Schema for complex ethical dilemma evaluation."""

    ethical_dilemma: str = Field(description="Clear statement of the ethical dilemma")
    stakeholders_affected: List[str] = Field(description="Who is affected by this dilemma")
    ethical_frameworks: List[str] = Field(description="Ethical frameworks relevant to this situation")
    moral_principles: List[str] = Field(description="Key moral principles involved")
    conflicting_values: List[str] = Field(description="Values that are in conflict")
    potential_actions: List[str] = Field(description="Possible courses of action")
    consequences_analysis: Dict[str, List[str]] = Field(description="Consequences of each action")
    rights_considerations: List[str] = Field(description="Rights that need to be considered")
    duty_based_analysis: List[str] = Field(description="Analysis based on duties and obligations")
    utilitarian_analysis: str = Field(description="Analysis based on greatest good for greatest number")
    virtue_ethics_analysis: str = Field(description="Analysis based on virtue ethics")
    cultural_considerations: List[str] = Field(description="Cultural and contextual factors")
    recommended_action: str = Field(description="Recommended ethical course of action")
    justification: str = Field(description="Detailed justification for the recommendation")
    potential_criticisms: List[str] = Field(description="Potential criticisms of the recommendation")


class ScientificReasoning(BaseModel):
    """Schema for hypothesis formation and scientific method application."""

    research_question: str = Field(description="The scientific question being investigated")
    background_knowledge: List[str] = Field(description="Relevant background knowledge and prior research")
    hypothesis: str = Field(description="Primary hypothesis to be tested")
    null_hypothesis: str = Field(description="Null hypothesis")
    alternative_hypotheses: List[str] = Field(description="Alternative hypotheses to consider")
    variables: Dict[str, str] = Field(description="Independent and dependent variables")
    experimental_design: str = Field(description="Proposed experimental design")
    control_measures: List[str] = Field(description="Controls to eliminate confounding factors")
    measurement_methods: List[str] = Field(description="How variables will be measured")
    sample_considerations: str = Field(description="Sample size and selection considerations")
    potential_biases: List[str] = Field(description="Potential sources of bias")
    data_analysis_plan: str = Field(description="Plan for analyzing collected data")
    statistical_tests: List[str] = Field(description="Statistical tests to be applied")
    expected_outcomes: List[str] = Field(description="Expected outcomes under different scenarios")
    limitations: List[str] = Field(description="Study limitations and constraints")
    ethical_considerations: List[str] = Field(description="Ethical considerations for the research")
    implications: str = Field(description="Potential implications of findings")


class CreativeReasoning(BaseModel):
    """Schema for creative problem solving with multiple approaches."""

    creative_challenge: str = Field(description="The creative problem or challenge")
    brainstorming_ideas: List[str] = Field(description="Initial brainstorming ideas")
    inspiration_sources: List[str] = Field(description="Sources of inspiration considered")
    creative_techniques_used: List[str] = Field(description="Creative thinking techniques applied")
    analogies_and_metaphors: List[str] = Field(description="Useful analogies and metaphors")
    constraint_analysis: List[str] = Field(description="Constraints and limitations to work within")
    innovative_elements: List[str] = Field(description="Most innovative aspects of solutions")
    feasibility_assessment: Dict[str, str] = Field(description="Feasibility of different creative solutions")
    prototype_concepts: List[str] = Field(description="Concepts that could be prototyped")
    user_experience_considerations: List[str] = Field(description="How users would interact with solutions")
    implementation_challenges: List[str] = Field(description="Challenges in implementing creative solutions")
    refinement_suggestions: List[str] = Field(description="How ideas could be refined and improved")
    success_potential: float = Field(description="Estimated potential for success", ge=0.0, le=1.0)
    next_creative_steps: List[str] = Field(description="Next steps in the creative process")


class ComparativeAnalysis(BaseModel):
    """Schema for comparing reasoning vs regular model outputs."""

    problem_analyzed: str = Field(description="The problem that was analyzed")
    regular_model_response: str = Field(description="Response from regular model")
    reasoning_model_response: str = Field(description="Response from reasoning model")
    depth_comparison: str = Field(description="Comparison of analysis depth")
    accuracy_assessment: str = Field(description="Assessment of accuracy differences")
    reasoning_quality: str = Field(description="Quality of reasoning demonstrated")
    completeness_comparison: str = Field(description="Completeness of responses compared")
    time_to_generate: Dict[str, str] = Field(description="Time taken by each model")
    token_usage: Dict[str, int] = Field(description="Token usage by each model")
    strengths_weaknesses: Dict[str, List[str]] = Field(description="Strengths and weaknesses of each approach")
    use_case_recommendations: List[str] = Field(description="When to use each model type")
    overall_winner: str = Field(description="Which approach performed better for this task")
    reasoning_value_added: List[str] = Field(description="Specific value added by reasoning model")