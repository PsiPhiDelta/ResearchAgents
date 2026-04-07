from __future__ import annotations

import argparse
from pathlib import Path
import sys

from profile_builder import build_profile_from_config
from paper_recommender import recommend_today_from_config


class ProfileBuilderCli:
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser(
            description="Build a structured research profile from an Inspire author page."
        )
        self.parser.add_argument(
            "--config",
            type=Path,
            default=Path("config.json"),
            help="Path to the local config.json file.",
        )
        self.parser.add_argument(
            "--verbose",
            action="store_true",
            help="Print stage timings and progress.",
        )
        self.parser.add_argument(
            "--debug",
            action="store_true",
            help="Persist intermediate AI artifacts in state/.",
        )
        self.parser.add_argument(
            "--recommend-today",
            action="store_true",
            help="Rank today's arXiv papers using the local RAG index.",
        )
        self.parser.add_argument(
            "--rebuild-rag",
            action="store_true",
            help="Rebuild the local RAG index from recent own papers before ranking.",
        )

    def run(self) -> int:
        args = self.parser.parse_args()
        if not args.config.exists():
            raise SystemExit(
                "Config file missing. Copy config.example.json to config.json and edit it."
            )

        if args.recommend_today:
            output_path = recommend_today_from_config(
                args.config,
                verbose=args.verbose,
                rebuild_rag=args.rebuild_rag,
            )
            if output_path is None:
                print("Today's recommendation run failed.")
                return 1
            print(f"Recommendations saved to: {output_path}")
            return 0

        output_path = build_profile_from_config(
            args.config,
            verbose=args.verbose,
            save_intermediate=args.debug,
        )
        if output_path is None:
            print("Profile build failed.")
            return 1

        print(f"Profile saved to: {output_path}")
        return 0


def main() -> int:
    return ProfileBuilderCli().run()


if __name__ == "__main__":
    sys.exit(main())

