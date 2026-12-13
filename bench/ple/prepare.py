"""Create a separate candidate beside a baseline. Requires a proxy with ledger_tool_focus."""
import pathlib
import shutil
import sys

src, dst = map(pathlib.Path, sys.argv[1:])
s = (src / "serve.py").read_text()
for old, new in [
    ("import observation_chunks, wire_messages", "import observation_chunks, wire_messages, routing"),
    ('          extra_body={\n              "top_k": 20,', '''          extra_body={
              "ledger_tool_focus": routing(messages, self.session.instruction),
              "top_k": 20,'''),
    ("      async for chunk in stream:\n        reply.usage", '''      print("ledger-replay", self.ledger_session, stream.response.headers.get("x-terrabeam-ledger", "absent"), file=sys.stderr, flush=True)
      async for chunk in stream:
        reply.usage'''),
]:
    if s.count(old) != 1:
        raise ValueError(f"Unexpected harness layout near {old}")
    s = s.replace(old, new)
dst.mkdir()
(dst / "serve.py").write_text(s)
shutil.copy(pathlib.Path(__file__).with_name("ledger_observations.py"), dst)
