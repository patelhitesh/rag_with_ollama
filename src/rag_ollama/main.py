from . import hello


def run():
    """Simple entrypoint for the package CLI."""
    print(hello("from rag_ollama"))


if __name__ == "__main__":
    run()
