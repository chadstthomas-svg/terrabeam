"""Extend a focused harness prepared by prepare.py. No changes to the input."""
import argparse
from pathlib import Path
import shutil


def prepare(src, dst, arm):
    if arm not in ("c", "d", "e"):
        raise ValueError("Unknown arm")
    code = (src / "serve.py").read_text()
    edits = [
        ("from ledger_observations import", f"""import progress
from ple_evidence import tool_schema
VARIANT = {arm!r}
from ledger_observations import"""),
        ("self.tools = list(TOOLS)", """self.tools = list(TOOLS) + [tool_schema(progress.mode(VARIANT))]
    self.progress = progress.Progress()"""),
        ("    await self.session.log(f\"{name} {json.dumps(args)[:400]}\")", """    if name == "ple_evidence_reconcile":
      result = progress.evidence(VARIANT, args)
      emitted = '\"tdp\":' in result
      await self.session.log(f"evidence arm={VARIANT} tdp={emitted}")
      return result
    await self.session.log(f"{name} {json.dumps(args)[:400]}")"""),
        ("- Read the whole task,", """- Use ple_evidence_reconcile for conflicting evidence or pricing. Supply source quotes and exact units. Check its results against original files.
- Read the whole task,"""),
        ("        self.messages.append(\n            {\"role\": \"tool\",", """        checkpoint = self.progress.observe(call["name"], result) if VARIANT == "e" else ""
        self.messages.append(
            {"role": "tool","""),
        ('self.observations.extend(observation_chunks(call["name"], args, result, call["id"]))',
         '''self.observations.extend(observation_chunks(call["name"], args, result, call["id"]))
        if checkpoint:
          self.messages[-1]["content"] += "\\n[Harness] " + checkpoint'''),
        ("          return text or self.session.final_message", '''          if VARIANT == "e" and text and not self.progress.reviewed:
            remaining = self.session.time_left()
            if remaining is None or remaining > self.finish_margin + 30:
              review = await self.progress.review(self.session)
              self.messages.append({"role": "user", "content": review})
              head, nudges = "", 0
              continue
          return text or self.session.final_message'''),
    ]
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError("Unexpected focused harness layout near " + old)
        code = code.replace(old, new)
    compile(code, "serve.py", "exec")
    dst.mkdir()
    (dst / "serve.py").write_text(code)
    for name in ("progress.py", "ple_evidence.py", "ledger_observations.py"):
        shutil.copy(Path(__file__).with_name(name), dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("arm", choices=list("cde"))
    args = parser.parse_args()
    prepare(args.src, args.dst, args.arm)
