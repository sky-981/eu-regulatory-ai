from app.core.config import get_settings
from app.generation.llm_client import call_llm


def main() -> None:
    settings = get_settings()
    print(f"Gemini configured: {'yes' if settings.gemini_api_key else 'no'}")
    print(
        "Langfuse configured: "
        f"{'yes' if settings.langfuse_public_key and settings.langfuse_secret_key else 'no'}"
    )
    print("Calling Gemini...")
    response = call_llm("Reply with exactly: tracing works")
    print(response)


if __name__ == "__main__":
    main()
