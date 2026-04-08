from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.request import Request, urlopen


RESEND_API_URL = "https://api.resend.com/emails"


class DailyEmailSender:
    LINK_PATTERN = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
    ITEM_PATTERN = re.compile(r"^(\d+)\.\s+\[([^\]]+)\]\((https?://[^)]+)\)\s*$")

    def __init__(
        self,
        *,
        api_key: str,
        sender: str,
        recipients: list[str],
        subject_prefix: str,
    ) -> None:
        self.api_key = api_key.strip()
        self.sender = sender.strip()
        self.recipients = [item.strip() for item in recipients if item and item.strip()]
        self.subject_prefix = subject_prefix.strip()

    def send(
        self,
        *,
        summary_path: Path,
        metadata_path: Path | None = None,
    ) -> dict[str, Any]:
        summary_text = summary_path.read_text(encoding="utf-8").strip()
        metadata = self._load_metadata(metadata_path)
        subject = self._build_subject(metadata)
        text_body = self._build_text_body(summary_text, metadata)
        html_body = self._build_html_body(summary_text, metadata)
        payload = {
            "from": self.sender,
            "to": self.recipients,
            "subject": subject,
            "text": text_body,
            "html": html_body,
        }
        request = Request(
            RESEND_API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8", "ignore"))

    def _load_metadata(self, metadata_path: Path | None) -> dict[str, Any]:
        if metadata_path is None or not metadata_path.exists():
            return {}
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}

    def _build_subject(self, metadata: dict[str, Any]) -> str:
        count = int(metadata.get("returned_count", 0))
        date_text = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if count > 0:
            base = f"{count} daily paper recommendation"
            if count != 1:
                base += "s"
        else:
            base = "No daily paper recommendations"
        if self.subject_prefix:
            return f"{self.subject_prefix} {date_text}: {base}"
        return f"{date_text}: {base}"

    def _build_text_body(self, summary_text: str, metadata: dict[str, Any]) -> str:
        lines = [summary_text.strip()]
        count = int(metadata.get("returned_count", 0))
        if count <= 0:
            lines.append("")
            lines.append("This was still a successful automated run; nothing passed the current relevance thresholds today.")
        return "\n".join(line for line in lines if line is not None).strip() + "\n"

    def _build_html_body(self, summary_text: str, metadata: dict[str, Any]) -> str:
        parts = [
            "<html><body>",
            "<div style=\"font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; line-height: 1.5; color: #111827;\">",
        ]
        for raw_line in summary_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("# "):
                parts.append(f"<h1>{html.escape(line[2:].strip())}</h1>")
                continue
            item_match = self.ITEM_PATTERN.match(line)
            if item_match:
                index, title, url = item_match.groups()
                parts.append(
                    f"<p><strong>{html.escape(index)}. <a href=\"{html.escape(url, quote=True)}\">{html.escape(title)}</a></strong></p>"
                )
                continue
            parts.append(f"<p>{self._linkify_html(line)}</p>")

        if int(metadata.get("returned_count", 0)) <= 0:
            parts.append(
                "<p><em>This was still a successful automated run; nothing passed the current relevance thresholds today.</em></p>"
            )
        parts.append("</div></body></html>")
        return "".join(parts)

    def _linkify_html(self, text: str) -> str:
        cursor = 0
        out: list[str] = []
        for match in self.LINK_PATTERN.finditer(text):
            start, end = match.span()
            out.append(html.escape(text[cursor:start]))
            label, url = match.groups()
            out.append(f"<a href=\"{html.escape(url, quote=True)}\">{html.escape(label)}</a>")
            cursor = end
        out.append(html.escape(text[cursor:]))
        return "".join(out)


def _split_recipients(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Send the daily recommendations summary with the Resend email API."
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=Path("state/today_recommendations_summary.md"),
        help="Path to the generated markdown summary file.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=Path("state/today_recommendations.json"),
        help="Optional recommendation JSON file used for subject metadata.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("RESEND_API_KEY", ""),
        help="Resend API key. Defaults to RESEND_API_KEY.",
    )
    parser.add_argument(
        "--from",
        dest="sender",
        default=os.environ.get("EMAIL_FROM", ""),
        help="Sender email address. Defaults to EMAIL_FROM.",
    )
    parser.add_argument(
        "--to",
        default=os.environ.get("EMAIL_TO", ""),
        help="Comma-separated recipient addresses. Defaults to EMAIL_TO.",
    )
    parser.add_argument(
        "--subject-prefix",
        default=os.environ.get("EMAIL_SUBJECT_PREFIX", "[ResearchAgents]"),
        help="Optional subject prefix for outgoing mail.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the subject without sending mail.",
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if not args.summary_path.exists():
        raise SystemExit(f"Summary file missing: {args.summary_path}")
    recipients = _split_recipients(args.to)

    if args.dry_run:
        metadata_path = args.metadata_path if args.metadata_path.exists() else None
        metadata = DailyEmailSender(
            api_key=args.api_key or "dry-run",
            sender=args.sender or "dry-run@example.com",
            recipients=recipients or ["dry-run@example.com"],
            subject_prefix=args.subject_prefix,
        )._load_metadata(metadata_path)
        subject = DailyEmailSender(
            api_key=args.api_key or "dry-run",
            sender=args.sender or "dry-run@example.com",
            recipients=recipients or ["dry-run@example.com"],
            subject_prefix=args.subject_prefix,
        )._build_subject(metadata)
        print(subject)
        return 0

    if not args.api_key.strip():
        raise SystemExit("Missing Resend API key. Set RESEND_API_KEY or pass --api-key.")
    if not args.sender.strip():
        raise SystemExit("Missing sender address. Set EMAIL_FROM or pass --from.")
    if not recipients:
        raise SystemExit("Missing recipients. Set EMAIL_TO or pass --to.")

    sender = DailyEmailSender(
        api_key=args.api_key,
        sender=args.sender,
        recipients=recipients,
        subject_prefix=args.subject_prefix,
    )
    metadata_path = args.metadata_path if args.metadata_path.exists() else None

    response = sender.send(summary_path=args.summary_path, metadata_path=metadata_path)
    email_id = str(response.get("id", "")).strip()
    if email_id:
        print(f"Sent daily email: {email_id}")
    else:
        print("Sent daily email.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
