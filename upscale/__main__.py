"""Deprecated: ``python -m upscale`` forwards to ``python -m tileupscale``."""

from tileupscale.cli import cli

if __name__ == "__main__":
    cli()
