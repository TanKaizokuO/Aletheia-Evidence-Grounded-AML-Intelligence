#!/usr/bin/env python
"""Serve the generators over HTTP for the Streamlit app (``GET /health``, ``POST /generate``).

Each requested system loads independently; one failure leaves the other systems available
and is listed on ``/health``. S1 and B7 are named LoRA adapters on one shared 4-bit base.
B6 uses the same base with adapters disabled.

Usage:
    # Contract test on a laptop: template text, no torch.
    uv run --extra serve python scripts/15_serve_generator.py --stub

    # GPU host (16 GB RTX A4000):
    python scripts/15_serve_generator.py \
        --base-model unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
        --s1-checkpoint <run dir or S1_final.pt> --encoder-checkpoint <gatv2_seed42.pt> \
        --b7-checkpoint <run dir or B7_final.pt> --enable-b6

The app points at it with the ``RemoteLLMGenerator`` base URL ``http://<host>:<port>``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from g2t_aml.utils.logging import configure_logging, get_logger

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description="Graph2Text AML inference server.")
    parser.add_argument("--stub", action="store_true", help="serve template text, no torch")
    parser.add_argument(
        "--base-model",
        default=None,
        help="shared model ID (default: checkpoint base model, or the ungated 4-bit mirror)",
    )
    parser.add_argument("--s1-checkpoint", type=Path, default=None, help="S1 file or run dir")
    parser.add_argument("--b7-checkpoint", type=Path, default=None, help="B7 file or run dir")
    parser.add_argument(
        "--encoder-checkpoint", type=Path, default=None, help="Phase 7 encoder (required for S1)"
    )
    parser.add_argument("--enable-b6", action="store_true", help="serve the untuned base model")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--api-key", default=None, help="require this bearer token on /generate")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser


def main() -> int:
    """Load the requested systems and serve them.

    Returns:
        0 after the server stops, 2 on a usage error or if every requested system fails,
        1 when a shared dependency is missing.
    """
    args = _parser().parse_args()
    configure_logging()
    log = get_logger("serve")
    if not args.stub and not (args.s1_checkpoint or args.b7_checkpoint or args.enable_b6):
        log.error("nothing to serve: pass --stub, --s1-checkpoint, --b7-checkpoint or --enable-b6")
        return 2

    try:
        import uvicorn

        from g2t_aml.app.server import StubBackend, TorchBackend, create_app

        if args.stub:
            backend = StubBackend()
        else:
            backend = TorchBackend(
                config_dir=CONFIG_DIR,
                base_model=args.base_model,
                s1_checkpoint=args.s1_checkpoint,
                b7_checkpoint=args.b7_checkpoint,
                encoder_checkpoint=args.encoder_checkpoint,
                enable_b6=args.enable_b6,
                attn_implementation=args.attn_implementation,
            )
        app = create_app(backend, api_key=args.api_key)
    except ImportError as exc:
        log.error("missing dependency: %s", exc)
        return 1
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    log.info("serving %s on http://%s:%d", list(backend.systems), args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
