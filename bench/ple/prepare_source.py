"""Build the opt-in source-first harness from a focused PLE entry."""
from pathlib import Path
import shutil
import sys
import prepare_schedule


def generate(src, dst, binary):
    helpers = [Path(__file__).with_name(n) for n in
               ("source_tables.py", "source_gate.py", "tdp_schedule.py")]
    for path in [*helpers, binary]:
        if not path.is_file():
            raise FileNotFoundError(path)
    prepare_schedule.generate(src,dst)
    path = dst/"serve.py"
    code = path.read_text()
    for old,new in [
        ("import schedule_review", "import schedule_review\nfrom source_gate import Gate, ReconciliationStopped, schema as source_schema"),
        ("    self.schedule_checked = False", "    self.source_gate = None\n    self.schedule_checked = False"),
        ("    mcp = await self.connect_mcp()", """    if self.schedule_enabled:
      self.source_gate = Gate(self.session)
      guide = await self.source_gate.load()
      if not self.source_gate.packet:
        return ""
      self.tools.append(source_schema())
    mcp = await self.connect_mcp()"""),
        ('self.messages[0]["content"] += schedule_review.GUIDANCE','self.messages[0]["content"] += guide'),
        ('if name == "ple_evidence_reconcile":','''if name == "schedule_reconcile" and self.source_gate:
      return await self.source_gate.submit(args)
    if name == "ple_evidence_reconcile":'''),
        ("          if text:\n            review = await schedule_review.check_before_submit(self, text, visible)",
         "          if self.source_gate:\n            review = await self.source_gate.before_final()"),
        ("  return await Agent(session).run()", """  agent = Agent(session)
  try:
    answer = await agent.run()
  except ReconciliationStopped:
    return await agent.source_gate.finish("") if agent.source_gate else "INCOMPLETE. Reconciliation stopped."
  return await agent.source_gate.finish(answer) if agent.source_gate else answer"""),
        ('f"evidence arm=f','f"evidence arm=source'),
    ]:
        if code.count(old)!=1:
            raise ValueError("Unexpected input layout: "+old)
        code=code.replace(old,new)
    compile(code, str(path), "exec")
    path.write_text(code)
    for helper in helpers:
        shutil.copy(helper,dst)
    shutil.copy(binary,dst/"ple_tdp")


if __name__=="__main__":
    generate(*map(Path,sys.argv[1:]))
