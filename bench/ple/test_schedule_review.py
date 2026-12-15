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
