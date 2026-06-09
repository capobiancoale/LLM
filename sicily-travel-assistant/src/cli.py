"""
Command-line chat interface for the Sicily Travel Assistant.

    python -m src.cli
"""

from langchain_core.messages import HumanMessage

from .agent import build_agent


def _extract_text(message) -> str:
    """Normalise Gemini's response content (str or list-of-parts) to plain text."""
    content = message.content
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and "text" in first:
            return first["text"]
        return str(first)
    return str(content)


def chat_loop() -> None:
    print("Building the agent (first run downloads + embeds the corpus)...")
    agent = build_agent()

    print("\n" + "=" * 60)
    print("  SICILY TRAVEL ASSISTANT")
    print("=" * 60)
    print("Ask about beaches, history, food, transport or things to do.")
    print("Type 'exit' or 'quit' to leave.")
    print("=" * 60 + "\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit", "bye"}:
            print("\nBuon viaggio!")
            break
        if not user_input:
            continue

        state = {"messages": [HumanMessage(content=user_input)]}
        try:
            result = agent.invoke(state)
            print(f"\nAssistant: {_extract_text(result['messages'][-1])}\n")
            print("-" * 60 + "\n")
        except Exception as exc:  # noqa: BLE001 - surface any runtime error to the user
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    chat_loop()
