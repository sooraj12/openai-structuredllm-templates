"""
Configuration management for the LangChain OpenAI project.
Handles environment variables and application settings.
"""
import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Application configuration class."""

    # OpenAI Configuration
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OPENAI_API_BASE: Optional[str] = os.getenv("OPENAI_API_BASE")

    # Model Configuration
    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "gpt-4o")
    DEFAULT_TEMPERATURE: float = float(os.getenv("DEFAULT_TEMPERATURE", "0.0"))
    DEFAULT_MAX_TOKENS: int = int(os.getenv("DEFAULT_MAX_TOKENS", "1000"))

    # Azure OpenAI Configuration (optional)
    AZURE_OPENAI_API_KEY: Optional[str] = os.getenv("AZURE_OPENAI_API_KEY")
    AZURE_OPENAI_ENDPOINT: Optional[str] = os.getenv("AZURE_OPENAI_ENDPOINT")
    AZURE_OPENAI_API_VERSION: str = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")

    # Reasoning Model Configuration
    REASONING_MODEL: str = os.getenv("REASONING_MODEL", "gpt-5")
    REASONING_EFFORT: str = os.getenv("REASONING_EFFORT", "high")
    REASONING_VERBOSITY: str = os.getenv("REASONING_VERBOSITY", "medium")

    # LangSmith Configuration
    LANGSMITH_TRACING: bool = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    LANGSMITH_API_KEY: Optional[str] = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_ENDPOINT: str = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    LANGSMITH_PROJECT: str = os.getenv("LANGSMITH_PROJECT", "default")
    LANGSMITH_WORKSPACE_ID: Optional[str] = os.getenv("LANGSMITH_WORKSPACE_ID")

    # Reasoning Model Presets
    REASONING_MODELS = {
        "gpt-5": {
            "name": "gpt-5",
            "description": "GPT-5 with integrated reasoning capabilities",
            "supports_reasoning_effort": True,
            "supports_verbosity": True,
            "max_tokens": 8000,
            "best_for": ["general reasoning", "complex analysis", "strategic thinking"]
        },
        "o1": {
            "name": "o1",
            "description": "OpenAI o1 - Advanced reasoning model",
            "supports_reasoning_effort": True,
            "supports_verbosity": False,
            "max_tokens": 4000,
            "best_for": ["mathematical reasoning", "logical analysis", "problem solving"]
        },
        "o1-mini": {
            "name": "o1-mini",
            "description": "OpenAI o1-mini - Lightweight reasoning model",
            "supports_reasoning_effort": True,
            "supports_verbosity": False,
            "max_tokens": 2000,
            "best_for": ["quick analysis", "basic reasoning", "cost-effective solutions"]
        },
        "o3": {
            "name": "o3",
            "description": "OpenAI o3 - Enhanced reasoning model",
            "supports_reasoning_effort": True,
            "supports_verbosity": True,
            "max_tokens": 6000,
            "best_for": ["scientific reasoning", "research analysis", "hypothesis formation"]
        },
        "o3-mini": {
            "name": "o3-mini",
            "description": "OpenAI o3-mini - Compact reasoning model",
            "supports_reasoning_effort": True,
            "supports_verbosity": True,
            "max_tokens": 3000,
            "best_for": ["balanced reasoning", "moderate complexity", "efficient processing"]
        },
        "o4-mini": {
            "name": "o4-mini",
            "description": "OpenAI o4-mini - Next-gen compact reasoning",
            "supports_reasoning_effort": True,
            "supports_verbosity": True,
            "max_tokens": 4000,
            "best_for": ["creative reasoning", "innovation", "multi-perspective analysis"]
        }
    }

    # Reasoning Effort Levels
    REASONING_EFFORTS = {
        "minimal": {
            "description": "Quick reasoning with basic analysis",
            "use_case": "Simple questions, fast responses needed",
            "relative_cost": "1x",
            "relative_time": "1x"
        },
        "low": {
            "description": "Light reasoning for straightforward problems",
            "use_case": "Clear problems with obvious solutions",
            "relative_cost": "2x",
            "relative_time": "2x"
        },
        "medium": {
            "description": "Moderate reasoning for complex problems",
            "use_case": "Multi-faceted problems requiring analysis",
            "relative_cost": "4x",
            "relative_time": "3x"
        },
        "high": {
            "description": "Deep reasoning for complex challenges",
            "use_case": "Complex problems requiring thorough analysis",
            "relative_cost": "8x",
            "relative_time": "5x"
        }
    }

    # Verbosity Levels
    VERBOSITY_LEVELS = {
        "low": {
            "description": "Concise responses with key points only",
            "use_case": "Quick insights, executive summaries"
        },
        "medium": {
            "description": "Balanced detail with explanations",
            "use_case": "Standard analysis and reasoning"
        },
        "high": {
            "description": "Comprehensive responses with full reasoning",
            "use_case": "In-depth analysis, educational content"
        }
    }

    @classmethod
    def validate_config(cls) -> None:
        """Validate that required configuration is present."""
        if not cls.OPENAI_API_KEY and not cls.AZURE_OPENAI_API_KEY:
            raise ValueError(
                "Either OPENAI_API_KEY or AZURE_OPENAI_API_KEY must be set. "
                "Please check your .env file or environment variables."
            )

        # Validate LangSmith configuration if tracing is enabled
        if cls.LANGSMITH_TRACING:
            cls.validate_langsmith_config()

    @classmethod
    def get_model_config(cls) -> dict:
        """Get model configuration as a dictionary."""
        return {
            "model": cls.DEFAULT_MODEL,
            "temperature": cls.DEFAULT_TEMPERATURE,
            "max_tokens": cls.DEFAULT_MAX_TOKENS,
        }

    @classmethod
    def is_azure_configured(cls) -> bool:
        """Check if Azure OpenAI is configured."""
        return bool(cls.AZURE_OPENAI_API_KEY and cls.AZURE_OPENAI_ENDPOINT)

    @classmethod
    def get_reasoning_model_info(cls, model_name: str) -> dict:
        """Get information about a reasoning model."""
        return cls.REASONING_MODELS.get(model_name, {})

    @classmethod
    def is_reasoning_model(cls, model_name: str) -> bool:
        """Check if a model supports reasoning capabilities."""
        return model_name in cls.REASONING_MODELS

    @classmethod
    def get_available_reasoning_models(cls) -> list:
        """Get list of available reasoning models."""
        return list(cls.REASONING_MODELS.keys())

    @classmethod
    def get_reasoning_config(cls, model_name: str = None, effort: str = None) -> dict:
        """Get reasoning configuration for a specific model."""
        model_name = model_name or cls.REASONING_MODEL
        effort = effort or cls.REASONING_EFFORT

        config = {}

        if cls.is_reasoning_model(model_name):
            model_info = cls.REASONING_MODELS[model_name]
            config.update({
                "model": model_name,
                "max_tokens": model_info.get("max_tokens", cls.DEFAULT_MAX_TOKENS),
                "temperature": cls.DEFAULT_TEMPERATURE,
            })

            # Add reasoning effort if supported
            if model_info.get("supports_reasoning_effort") and effort:
                config["reasoning_effort"] = effort

            # Add verbosity if supported
            if model_info.get("supports_verbosity"):
                config["verbosity"] = cls.REASONING_VERBOSITY

        return config

    @classmethod
    def get_best_reasoning_model_for(cls, task_type: str) -> Optional[str]:
        """Get the best reasoning model for a specific task type."""
        for model_name, model_info in cls.REASONING_MODELS.items():
            if task_type in model_info.get("best_for", []):
                return model_name
        return None

    @classmethod
    def print_reasoning_models_info(cls):
        """Print information about available reasoning models."""
        print("Available Reasoning Models:")
        print("=" * 50)

        for model_name, info in cls.REASONING_MODELS.items():
            print(f"\n🧠 {model_name}")
            print(f"   Description: {info['description']}")
            print(f"   Max Tokens: {info['max_tokens']}")
            print(f"   Reasoning Effort: {'✓' if info['supports_reasoning_effort'] else '✗'}")
            print(f"   Verbosity Control: {'✓' if info['supports_verbosity'] else '✗'}")
            print(f"   Best For: {', '.join(info['best_for'])}")

        print(f"\nReasoning Effort Levels:")
        print("=" * 30)
        for effort, details in cls.REASONING_EFFORTS.items():
            print(f"• {effort}: {details['description']}")
            print(f"  Use Case: {details['use_case']}")
            print(f"  Cost: {details['relative_cost']}, Time: {details['relative_time']}")

    @classmethod
    def validate_reasoning_config(cls, model_name: str, effort: str) -> bool:
        """Validate reasoning configuration."""
        if not cls.is_reasoning_model(model_name):
            return False

        if effort not in cls.REASONING_EFFORTS:
            return False

        model_info = cls.REASONING_MODELS[model_name]
        if not model_info.get("supports_reasoning_effort") and effort != "medium":
            return False

        return True

    @classmethod
    def validate_langsmith_config(cls) -> None:
        """Validate LangSmith configuration when tracing is enabled."""
        if not cls.LANGSMITH_API_KEY:
            raise ValueError(
                "LANGSMITH_API_KEY must be set when LANGSMITH_TRACING is enabled. "
                "Please get your API key from https://smith.langchain.com/ and set it in your .env file."
            )

    @classmethod
    def is_langsmith_enabled(cls) -> bool:
        """Check if LangSmith tracing is enabled and properly configured."""
        return cls.LANGSMITH_TRACING and bool(cls.LANGSMITH_API_KEY)

    @classmethod
    def get_langsmith_config(cls) -> dict:
        """Get LangSmith configuration as a dictionary."""
        if not cls.is_langsmith_enabled():
            return {}

        config = {
            "tracing": cls.LANGSMITH_TRACING,
            "api_key": cls.LANGSMITH_API_KEY,
            "endpoint": cls.LANGSMITH_ENDPOINT,
            "project": cls.LANGSMITH_PROJECT,
        }

        if cls.LANGSMITH_WORKSPACE_ID:
            config["workspace_id"] = cls.LANGSMITH_WORKSPACE_ID

        return config

    @classmethod
    def setup_langsmith_env(cls) -> None:
        """Set up LangSmith environment variables for automatic tracing."""
        if cls.is_langsmith_enabled():
            os.environ["LANGSMITH_TRACING"] = str(cls.LANGSMITH_TRACING).lower()
            os.environ["LANGSMITH_API_KEY"] = cls.LANGSMITH_API_KEY
            os.environ["LANGSMITH_ENDPOINT"] = cls.LANGSMITH_ENDPOINT
            os.environ["LANGSMITH_PROJECT"] = cls.LANGSMITH_PROJECT

            if cls.LANGSMITH_WORKSPACE_ID:
                os.environ["LANGSMITH_WORKSPACE_ID"] = cls.LANGSMITH_WORKSPACE_ID

    @classmethod
    def print_langsmith_info(cls):
        """Print information about LangSmith configuration."""
        print("LangSmith Configuration:")
        print("=" * 30)

        if cls.is_langsmith_enabled():
            print("✅ LangSmith tracing is ENABLED")
            print(f"   Endpoint: {cls.LANGSMITH_ENDPOINT}")
            print(f"   Project: {cls.LANGSMITH_PROJECT}")
            print(f"   API Key: {'*' * (len(cls.LANGSMITH_API_KEY) - 4) + cls.LANGSMITH_API_KEY[-4:] if cls.LANGSMITH_API_KEY else 'Not set'}")
            if cls.LANGSMITH_WORKSPACE_ID:
                print(f"   Workspace ID: {cls.LANGSMITH_WORKSPACE_ID}")
            print("\n🔍 All OpenAI calls and custom functions will be traced")
            print("📊 View traces at: https://smith.langchain.com/")
        else:
            print("❌ LangSmith tracing is DISABLED")
            if not cls.LANGSMITH_TRACING:
                print("   To enable: Set LANGSMITH_TRACING=true")
            if not cls.LANGSMITH_API_KEY:
                print("   Missing: LANGSMITH_API_KEY")
            print("   Get your API key from: https://smith.langchain.com/")


# Validate configuration on import
Config.validate_config()