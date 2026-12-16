"""Generate the opt-in F variant from the same focused input as C."""
from pathlib import Path
import shutil
from prepare_variants import prepare


def generate(src, dst):
    audit = Path(__file__).with_name("schedule_audit.py")
    if not audit.is_file():
        raise FileNotFoundError(
            f"schedule_audit.py is required to generate the schedule-review variant; "
            f"install the companion module at {audit} first"
        )
    prepare(src, dst, "c")
    path = dst / "serve.py"
    text = path.read_text()
    changes = [
        ("messages=wire_messages(marked(messages), self.session.instruction, self.observations),",
         """messages=wire_messages(marked(messages),
              messages[-1]["content"] if getattr(self, "schedule_extract", False)
              else self.session.instruction, self.observations),"""),
        ("import progress", "import progress\nimport schedule_review"),
        ("self.progress = progress.Progress()", """self.progress = progress.Progress()
    self.schedule_checked = False
    self.schedule_enabled = schedule_review.priced_task(session.instruction)"""),
        ("    # head: the text of an answer", """    if self.schedule_enabled:
      self.messages[0]["content"] += schedule_review.GUIDANCE
    # head: the text of an answer"""),
        ("          return text or self.session.final_message", """          if text:
            review = await schedule_review.check_before_submit(self, text, visible)
            if review:
              self.messages.append({"role": "user", "content": review})
              head, nudges = "", 0
              continue
          return text or self.session.final_message"""),
        ('f"evidence arm={VARIANT}', 'f"evidence arm=f'),
    ]
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("Unexpected harness layout: " + old)
        text = text.replace(old, new)
    compile(text, str(path), "exec")
    path.write_text(text)
    shutil.copy(Path(__file__).with_name("schedule_review.py"), dst)
    shutil.copy(audit, dst)


if __name__ == "__main__":
    import sys
    generate(*map(Path, sys.argv[1:]))
