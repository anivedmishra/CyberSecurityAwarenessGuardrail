"""
Main entry point — CyberGuard RAG Agent
Interactive CLI for cybersecurity awareness questions.
"""
import sys
from colorama import Fore, Style, init
from app.agent import CyberGuardAgent

init(autoreset=True)


def print_banner() -> None:
    print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}🛡️  CYBERGUARD — CYBERSECURITY AWARENESS ASSISTANT{Style.RESET_ALL}")
    print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}\n")
    print(f"{Fore.YELLOW}Ask questions about cybersecurity awareness, phishing,")
    print(f"password safety, incident response, and more.{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}Type 'exit' or 'quit' to stop.{Style.RESET_ALL}\n")


def format_sources(sources: list) -> str:
    if not sources:
        return ""
    unique: dict = {}
    for src in sources:
        key = src.get("source", "Unknown")
        if key not in unique:
            unique[key] = []
        unique[key].append(src.get("page", "N/A"))

    lines = []
    for source, pages in unique.items():
        pages_str = ", ".join(str(p) for p in sorted(set(pages), key=str))
        lines.append(f"📄 {source} (pages: {pages_str})")
    return "\n".join(lines)


def format_scores(scores: dict, label: str) -> str:
    if not scores:
        return ""
    lines = [f"{Fore.CYAN}{label}:{Style.RESET_ALL}"]
    for k, v in scores.items():
        lines.append(f"   {k:<16}: {v}")
    return "\n".join(lines)


def main() -> None:
    print_banner()

    print(f"{Fore.YELLOW}🔧 Loading CyberGuard agent...{Style.RESET_ALL}")
    try:
        agent = CyberGuardAgent()
        print(f"{Fore.GREEN}✅ Agent ready!\n{Style.RESET_ALL}")
    except FileNotFoundError as e:
        print(f"{Fore.RED}❌ Config error: {e}{Style.RESET_ALL}")
        sys.exit(1)
    except RuntimeError as e:
        print(f"{Fore.RED}❌ Initialisation error: {e}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}💡 Have you run: python app/ingest.py{Style.RESET_ALL}")
        sys.exit(1)

    while True:
        print(f"{Fore.CYAN}{'─'*60}{Style.RESET_ALL}")
        try:
            question = input(f"{Fore.GREEN}❓ Your question: {Style.RESET_ALL}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{Fore.CYAN}👋 Goodbye!{Style.RESET_ALL}\n")
            break

        if question.lower() in {"exit", "quit", "q"}:
            print(f"\n{Fore.CYAN}👋 Goodbye!{Style.RESET_ALL}\n")
            break

        if not question:
            continue

        print(f"\n{Fore.YELLOW}🤔 Thinking...{Style.RESET_ALL}\n")

        try:
            result = agent.query(question)

            print(f"{Fore.CYAN}💡 Answer:{Style.RESET_ALL}")
            print(f"{Fore.WHITE}{result['answer']}{Style.RESET_ALL}\n")

            if result["sources"]:
                print(f"{Fore.CYAN}📚 Sources:{Style.RESET_ALL}")
                print(f"{Fore.YELLOW}{format_sources(result['sources'])}{Style.RESET_ALL}\n")

            if result.get("search_scores"):
                print(format_scores(result["search_scores"], "🔍 Search Scores"))

            if result.get("answer_scores"):
                print(format_scores(result["answer_scores"], "📝 Answer Scores"))

            print()

        except ValueError as e:
            print(f"{Fore.RED}❌ Input error: {e}{Style.RESET_ALL}\n")
        except RuntimeError as e:
            print(f"{Fore.RED}❌ Agent error: {e}{Style.RESET_ALL}\n")


if __name__ == "__main__":
    main()
