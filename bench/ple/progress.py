"""Opt-in Moon-Beam PLE diagnostics. Treat model and tool text as untrusted."""
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from ple_evidence import MAX_EVIDENCE_ROWS, ple_evidence_reconcile


def mode(arm):
    return {"c": "track", "d": "validate_pricing", "e": "validate_pricing"}[arm]


def evidence(arm, args):
    if not isinstance(args, dict) or args.get("mode") != mode(arm):
        return "Invalid evidence mode for this run. Use " + mode(arm)
    if not isinstance(args.get("rows"), list) or not 1 <= len(args["rows"]) <= MAX_EVIDENCE_ROWS:
        return f"Submit between 1 and {MAX_EVIDENCE_ROWS} evidence rows."
    try:
        result = ple_evidence_reconcile(args)
        if result.get("calculations"):
            frame = subprocess.run(
                [str(Path(__file__).resolve().with_name("ple_tdp"))],
                input=json.dumps(result.pop("calculations")).encode(),
                capture_output=True, timeout=3, check=True,
            )
            result["tdp"] = json.loads(frame.stdout)
        data = json.dumps(result, ensure_ascii=True, separators=(",", ":"))
        if len(data) > 28000:
            return "Result too large. Submit fewer items with all related rows together."
        return "Model-supplied evidence. Verify against the sources.\n" + data
    except (ValueError, ArithmeticError, TypeError, OSError, subprocess.SubprocessError):
        return "Evidence check failed. Check row types and use smaller groups. No verified total."


class Progress:
    """Nudge on repeated results across different calls, without suppressing execution."""
    def __init__(self):
        self.recent = deque(maxlen=12)
        self.since = 0
        self.checks = 0
        self.reviewed = False

    def observe(self, name, result):
        if name in ("write_file", "edit_file") and not result.startswith("error:"):
            self.recent.clear()
            self.since = 0
            return ""
        self.since += 1
        self.recent.append(sha256(result.strip().encode()).digest())
        if self.checks >= 8 or self.since < 12:
            return ""
        repeated = len(self.recent) == 12 and len(set(self.recent)) <= 4
        if not repeated and self.since < 48:
            return ""
        self.checks += 1
        self.since = 0
        reason = "Several tools returned the same results." if repeated else "Progress checkpoint."
        return (reason + " Check what has actually been saved. Choose one missing requirement, "
                "use a different method if blocked, and write or validate the deliverable now.")

    async def review(self, session):
        if self.reviewed:
            return ""
        self.reviewed = True
        status = ""
        # Only inspect the standard workspace output directory when explicitly requested.
        # Never interpolate any model-supplied or assignment text into a command.
        if re.search(r"(?<![\w./-])output/", session.instruction):
            try:
                check = await session.exec(
                    "test -d output && test ! -L output && "
                    "find -P output -type f -size +0c -print -quit | grep -q .", 10)
                if check.get("exit_code") != 0 or check.get("timed_out"):
                    status = "No nonempty file confirmed under output/. "
            except Exception:  # Session-specific bridge failures must not discard a final answer.
                status = "Could not check output/. "
        return (status + "Before submitting, verify each requested file or external record at its "
                "required destination. Reopen it and check readability, source revisions, units, "
                "exceptions and required sections. Fix omissions, then give your final answer.")
