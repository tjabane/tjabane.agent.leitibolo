"""Command-line entry point."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agent harness scaffold for GAIA evaluation."
    )
    parser.parse_args()
    parser.print_help()
