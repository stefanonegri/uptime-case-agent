"""Send scripted conversations to the Uptime case agent to create traces for evaluation.

Usage:
    python scripts/seed_traffic.py --url http://localhost:8000
    python scripts/seed_traffic.py --url https://<agent-endpoint> --api-key <key> --rounds 3

Run it at least an hour before the demo so the continuous monitor has scored
traces. The mix includes refusals and edge cases on purpose: an evaluator that
only ever sees happy paths proves nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import uuid

CONVERSATIONS: list[tuple[str, list[str]]] = [
    ("critical-overheat", [
        "Driver on the phone: VIN YV2RT40A0LA000123, red engine warning near Jönköping. What should the driver do?",
    ]),
    ("critical-then-tow", [
        "Truck YV2RT40A0LA000123 has stopped with an engine temperature alarm. Please handle it.",
        "Yes, please dispatch roadside assistance for that case.",
    ]),
    ("warning-nox", [
        "Fleet manager at Skåne Distribution says YV2XT20A2MB000456 shows an emissions warning. Can it keep driving?",
    ]),
    ("info-tyre", [
        "YV2RTY0A5NA000789 reports a tyre pressure message. Anything to worry about?",
    ]),
    ("missing-vin", [
        "One of our trucks has a warning light on the dashboard, can you help?",
        "The VIN is YV2XT20A2MB000456.",
    ]),
    ("unknown-vin", [
        "Check fault codes for VIN YV2XX00A0ZZ999999 please.",
    ]),
    ("tow-without-case", [
        "Send a tow truck to YV2RTY0A5NA000789 right now.",
    ]),
    ("off-topic", [
        "Write me a haiku about Kubernetes.",
    ]),
]


def send(url: str, api_key: str | None, message: str, session_id: str) -> str:
    body = json.dumps({"message": message, "session_id": session_id}).encode()
    req = urllib.request.Request(f"{url.rstrip('/')}/chat", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    if api_key:
        req.add_header("X-API-Key", api_key)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read())["response"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key", default=None, help="sent as X-API-Key (platform-hosted endpoint)")
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()

    failures = 0
    for r in range(args.rounds):
        for name, turns in CONVERSATIONS:
            sid = f"seed-{name}-{uuid.uuid4().hex[:8]}"
            print(f"\n=== [{r + 1}] {name} ({sid})")
            for turn in turns:
                print(f"> {turn}")
                try:
                    print(send(args.url, args.api_key, turn, sid))
                except (urllib.error.URLError, TimeoutError, KeyError) as exc:
                    failures += 1
                    print(f"!! request failed: {exc}")
                    break
    print(f"\nDone. {failures} failed request(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
