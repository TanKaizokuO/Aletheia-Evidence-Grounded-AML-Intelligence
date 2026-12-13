"""Run a local Aletheia investigation interface."""

from __future__ import annotations

import argparse

import uvicorn

from g2t_aml.app.chat_api import create_chat_app
from g2t_aml.app.pipeline import resolve_paths
from g2t_aml.app.service import generator_url


def main() -> None:
    """Parse the server options and run the chat interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8503)
    parser.add_argument("--generator-url", default=generator_url())
    parser.add_argument(
        "--workspace", action="store_true", help="Serve the investigation workspace"
    )
    args = parser.parse_args()
    uvicorn.run(
        create_chat_app(resolve_paths(), url=args.generator_url, workspace=args.workspace),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
