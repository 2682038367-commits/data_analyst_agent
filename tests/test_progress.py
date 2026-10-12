"""Live progress descriptions and callback contract."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from src import graph
from src.progress import summarize_progress


class ProgressTests(unittest.TestCase):
    def test_progress_only_exposes_meaningful_milestones(self) -> None:
        plan = {"workflow_plan": {"level": "L3", "task_type": "root_cause", "max_tool_calls": 6}}
        self.assertIn("原因归因", summarize_progress("plan_workflow", plan))
        self.assertIsNone(summarize_progress("policy", {"last_action": "generate_sql"}))
        self.assertIn("正在生成 SQL", summarize_progress("policy", {
            "last_action": "lookup_metric", "policy_trace": [{"next_action": "generate_sql"}],
        }))
        self.assertIn("语义审查", summarize_progress("assess_sql_risk", {
            "sql_risk": {"tier": "high", "score": 6, "requires_llm_review": True},
        }))
        self.assertIn("返回 0 行", summarize_progress("execute_sql", {"query_result": []}))
        self.assertIn("准备修正", summarize_progress("check_results", {"feedback": "异常比率"}))

    def test_policy_progress_distinguishes_drilldown_from_stop(self) -> None:
        state = {
            "last_action": "plan_analysis",
            "analysis_plan": {"followup_question": "按渠道拆解订单数"},
            "policy_trace": [{"next_action": "prepare_followup", "reason": "仍有信息增益"}],
        }
        self.assertIn("按渠道拆解订单数", summarize_progress("policy", state))
        state["policy_trace"] = [{"next_action": "attribute", "reason": "证据已充分"}]
        self.assertIn("停止下钻", summarize_progress("policy", state))

    def test_run_agent_callback_receives_each_completed_node(self) -> None:
        class FakeGraph:
            def stream(self, initial, *, stream_mode, config):
                self.asserted_question = initial["question"]
                yield {"plan_workflow": {"workflow_plan": {"level": "L1"}}}
                yield {"policy": {"next_action": "end"}}

        fake = FakeGraph()
        events = []

        def capture(node, state):
            events.append((node, state.get("workflow_plan"), state.get("next_action")))
            state["question"] = "callback must not mutate graph state"

        with patch.object(graph, "_graph", fake):
            result, steps = graph.run_agent("订单数", on_progress=capture)
        self.assertEqual(fake.asserted_question, "订单数")
        self.assertEqual(steps, ["plan_workflow", "policy"])
        self.assertEqual(events[0][1], {"level": "L1"})
        self.assertEqual(events[1][2], "end")
        self.assertEqual(result["question"], "订单数")


if __name__ == "__main__":
    unittest.main()
