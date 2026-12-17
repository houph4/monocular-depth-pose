"""Open the offline companion without starting a server."""
from pathlib import Path
import webbrowser


if __name__ == "__main__":
    page = Path(__file__).resolve().parents[1] / "docs/explorer/index.html"
    if not webbrowser.open(page.as_uri()):
        print("Open this file in your browser", page)
