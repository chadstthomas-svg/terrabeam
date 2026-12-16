import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

import schedule_review as sr
import prepare_schedule as ps


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    def test_generator_explains_missing_companion_before_creating_output(self):
        with TemporaryDirectory() as tmp:
            module_path = Path(tmp) / "prepare_schedule.py"
            src = Path(tmp) / "source"
            dst = Path(tmp) / "output"
            src.mkdir()
            with patch.object(ps, "__file__", str(module_path)), patch.object(ps, "prepare") as prepare:
                with self.assertRaisesRegex(FileNotFoundError, "schedule_audit.py.*install the companion module"):
                    ps.generate(src, dst)
            prepare.assert_not_called()
            self.assertFalse(dst.exists())

    def test_generator_uses_private_query_as_wire_instruction_only_when_extracting(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            dst = root / "output"
            src.mkdir()
            harness = '''
import progress
VARIANT = "c"
def wire_messages(messages, instruction, observations): return messages
def marked(messages): return messages
class Agent:
  def __init__(self, session):
    self.session = session
    self.progress = progress.Progress()
    # head: the text of an answer
  async def stream(self, messages):
    messages=wire_messages(marked(messages), self.session.instruction, self.observations),
  async def complete(self):
    while True:
      if True:
          return text or self.session.final_message
    return f"evidence arm={VARIANT}"
'''

            def fake_prepare(_src, destination, arm):
                self.assertEqual(arm, "c")
                destination.mkdir()
                (destination / "serve.py").write_text(harness)

            with patch.object(ps, "prepare", side_effect=fake_prepare):
                ps.generate(src, dst)
            generated = (dst / "serve.py").read_text()
            self.assertIn('messages[-1]["content"] if getattr(self, "schedule_extract", False)', generated)
            self.assertIn("else self.session.instruction", generated)
            self.assertEqual(generated.count("getattr(self, \"schedule_extract\", False)"), 1)

    def test_routing(self):
        for text in ("Verify the unit prices against the quantities.",
                     "Reconcile this bill of quantities.", "Price the bid schedule."):
            self.assertTrue(sr.priced_task(text))
        for text in ("Check a structural design against its cost budget and quantities.",
                     "Analyze reaction rates", "No file scores if token budget exhausted",
                     "Review unit prices and quantities in EUR"):
            self.assertFalse(sr.priced_task(text))

    def test_decode(self):
        self.assertEqual(sr.decode('```json\n[1]\n```'), [1])
        evidence = [{"line_id": "A", "evidence": "See ``` in source\u2028and continue"}]
        fenced = "```json\n" + json.dumps(evidence, ensure_ascii=False) + "\n```"
        self.assertEqual(sr.decode(fenced), evidence)
        for invalid in ('NaN', '{"id":1,"id":2}', "x"*120001):
            with self.assertRaises(ValueError):
                sr.decode(invalid)

    async def test_review(self):
        agent = Mock(messages=[{"role":"system","content":"original"}], schedule_checked=False, schedule_enabled=True, finish_margin=180)
        agent.session.time_left.return_value = 3600
        agent.session.log = AsyncMock()
        inventory = [{"line_id":"X"}]
        agent.complete = AsyncMock(side_effect=[
            Mock(text=json.dumps(inventory), calls={}, finish="stop"),
            Mock(text='{"expected_lines":[]}', calls={}, finish="stop")])
        with patch("schedule_review.request", return_value="extract"), patch(
                "schedule_review.review", return_value={"computed_total":None}) as audit:
            feedback = await sr.check_before_submit(agent, "draft", str)
            audit.assert_called_once_with(inventory, {"expected_lines":[]})
            self.assertIn("draft", feedback)
        self.assertEqual(await sr.check_before_submit(agent, "done", str), "")
        self.assertEqual(agent.complete.await_count, 2)

    async def test_deadline_and_invalid(self):
        a = Mock(messages=[{"role":"system","content":"original"}], schedule_checked=False, schedule_enabled=True, finish_margin=180)
        a.session.log = AsyncMock()
        a.session.time_left.return_value = 60
        self.assertFalse(await sr.check_before_submit(a, "draft", str))
        a.complete.assert_not_called()
        a.schedule_checked = False
        a.session.time_left.return_value = 4000
        a.complete = AsyncMock(return_value=Mock(text="bad",calls={},finish="stop"))
        self.assertEqual("",await sr.check_before_submit(a,"draft",str))
        self.assertEqual(a.complete.await_count, 2)

    def test_one_explicit_block_only(self):
        block = 'intro\n```json\n[{"id":"x"}]\n```\nend'
        self.assertEqual(sr.decode(block), [{"id":"x"}])
        for bad in (block+block, '[]'+block, block+'{}', block.replace('json','python'),
                    block.replace('"x"', 'NaN'), block.replace('"x"', '1,"id":2')):
            with self.assertRaises(ValueError):
                sr.decode(bad)

    async def test_isolated_retry(self):
        original = [{"role":"system","content":"write memo"}]
        a = Mock(messages=original, schedule_checked=False, schedule_enabled=True, finish_margin=180)
        a.session.log = AsyncMock()
        a.session.time_left.return_value = 3600
        answers = iter(["private invalid text", '[{"line_id":"X"}]', '{}'])
        async def complete(**kw):
            self.assertTrue(a.schedule_extract)
            self.assertNotIn("write memo", a.messages[0]["content"])
            return Mock(text=next(answers), calls={}, finish="stop")
        a.complete = AsyncMock(side_effect=complete)
        with patch("schedule_review.review", return_value={"computed_total":"12"}):
            self.assertIn("12", await sr.check_before_submit(a,"draft",str))
        self.assertIs(a.messages, original)
        self.assertFalse(a.schedule_extract)
        self.assertEqual(a.complete.await_count,3)
        self.assertNotIn("private invalid text",str(a.session.log.await_args_list))

    async def test_private_extraction_uses_no_head_and_cleans_up_on_cancellation(self):
        original = [{"role": "system", "content": "original draft context"}]
        agent = Mock(messages=original, schedule_checked=False, schedule_enabled=True,
                     finish_margin=180, schedule_extract=False)
        agent.session.instruction = "Price this schedule"
        agent.session.final_message = "saved final draft"
        agent.session.log = AsyncMock()
        agent.session.time_left.return_value = 3600

        async def cancel(**kwargs):
            self.assertIsNone(kwargs["head"])
            self.assertEqual(kwargs["tool_choice"], "none")
            raise asyncio.CancelledError()

        agent.complete = AsyncMock(side_effect=cancel)
        with self.assertRaises(asyncio.CancelledError):
            await sr.check_before_submit(agent, "saved final draft", str)
        self.assertIs(agent.messages, original)
        self.assertFalse(agent.schedule_extract)
        self.assertEqual(agent.session.final_message, "saved final draft")

    async def test_private_extraction_timeout_preserves_final_draft(self):
        original = [{"role": "system", "content": "original draft context"}]
        agent = Mock(messages=original, schedule_checked=False, schedule_enabled=True,
                     finish_margin=180, schedule_extract=False)
        agent.session.instruction = "Price this schedule"
        agent.session.final_message = "saved final draft"
        agent.session.log = AsyncMock()
        agent.session.time_left.return_value = 3600

        async def timeout(**kwargs):
            self.assertIsNone(kwargs["head"])
            raise TimeoutError("private extraction timed out")

        agent.complete = AsyncMock(side_effect=timeout)
        self.assertEqual(await sr.check_before_submit(agent, "saved final draft", str), "")
        self.assertIs(agent.messages, original)
        self.assertFalse(agent.schedule_extract)
        self.assertEqual(agent.session.final_message, "saved final draft")
