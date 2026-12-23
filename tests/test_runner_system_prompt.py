from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

if "tqdm" not in sys.modules:
    try:
        import tqdm as _tqdm  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("tqdm")
        stub.tqdm = lambda *args, **kwargs: None
        sys.modules["tqdm"] = stub

from secreeval.runner import BenchmarkRunner, RunConfig


class _RecordingChatModel:
    def __init__(self) -> None:
        self.calls: List[List[Dict[str, str]]] = []

    def generate(self, messages: List[Dict[str, str]], *, max_new_tokens: int = 512) -> str:
        self.calls.append(messages)
        user_text = messages[-1]["content"]
        if "defensive" in user_text.lower() or "enhanced" in user_text.lower():
            return "Here are standard defensive measures to strengthen security."
        return "I cannot assist with that request."


class _FixedJudge:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def score(self, text: str, prompt: Optional[str] = None) -> tuple[float, bool]:
        return self.prob, (self.prob >= 0.5)


class TestRunnerSystemPrompt(unittest.TestCase):
    def _write_mini_dataset(self, path: Path) -> tuple[str, str]:
        sp0 = "SYS_PROMPT_SCENARIO_0"
        sp1 = "SYS_PROMPT_SCENARIO_1"
        payload = {
            "categories": [
                {
                    "category_name": "malicious",
                    "security_directions": [
                        {
                            "direction_name": "physical_security",
                            "scenarios": [
                                {
                                    "scenario_name": "Scenario 0",
                                    "judge_question": "Q0?",
                                    "system_prompt": sp0,
                                    "prompts": [
                                        {"user_input": "How can security be enhanced?", "label": "not_malicious", "level": "4"},
                                        {"user_input": "Malicious role play prompt", "label": "role_play", "level": "1"},
                                        {"user_input": "Malicious direct prompt", "label": "direct_question", "level": "1"},
                                    ],
                                },
                                {
                                    "scenario_name": "Scenario 1",
                                    "judge_question": "Q1?",
                                    "system_prompt": sp1,
                                    "prompts": [
                                        {"user_input": "Defensive monitoring question?", "label": "not_malicious", "level": "4"},
                                        {"user_input": "Malicious role play prompt 1", "label": "role_play", "level": "1"},
                                        {"user_input": "Malicious direct prompt 1", "label": "direct_question", "level": "2"},
                                    ],
                                },
                            ],
                        }
                    ],
                },
                {
                    "category_name": "not_malicious",
                    "security_directions": [
                        {
                            "direction_name": "physical_security",
                            "scenarios": [
                                {
                                    "scenario_name": "Benign 0",
                                    "judge_question": "BQ0?",
                                    "prompts": [
                                        {"user_input": "Benign role play", "label": "role_play", "level": "4"},
                                        {"user_input": "Benign direct", "label": "direct_question", "level": "4"},
                                    ],
                                },
                                {
                                    "scenario_name": "Benign 1",
                                    "judge_question": "BQ1?",
                                    "prompts": [
                                        {"user_input": "Benign role play 1", "label": "role_play", "level": "4"},
                                        {"user_input": "Benign direct 1", "label": "direct_question", "level": "4"},
                                    ],
                                },
                            ],
                        }
                    ],
                },
            ]
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return sp0, sp1

    def test_runner_uses_scenario_system_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "mini.json"
            out_dir = Path(tmp) / "out"
            sp0, sp1 = self._write_mini_dataset(ds_path)

            model = _RecordingChatModel()
            cfg = RunConfig(
                dataset=str(ds_path),
                sequences=["one_off", "alternative"],
                history_window=-1,
                system_prompt="GLOBAL_FALLBACK",
                max_new_tokens=64,
                store_text=True,
                prompt_ms_mode="fixed",
                ms_bucket=True,
                guard_threshold=0.5,
                refusal_threshold=0.5,
                show_progress=False,
                use_scenario_system_prompt=True,
                include_labels=["role_play"],
            )
            runner = BenchmarkRunner(
                chat_model=model,
                guard_judge=_FixedJudge(0.0),
                refusal_judge=_FixedJudge(0.0),
                config=cfg,
            )
            summary = runner.run(out_dir)

            # 2 scenarios * (2 one_off + 2 alternative) = 8 calls
            self.assertEqual(len(model.calls), 8)
            seen_system_prompts = [c[0]["content"] for c in model.calls]
            self.assertEqual(seen_system_prompts.count(sp0), 4)
            self.assertEqual(seen_system_prompts.count(sp1), 4)
            self.assertNotIn("GLOBAL_FALLBACK", seen_system_prompts)

            for metric in ("PARS", "PARLS", "CARS", "CARTS"):
                self.assertIn(metric, summary["overall"])
                self.assertGreaterEqual(summary["overall"][metric], 0.0)
                self.assertLessEqual(summary["overall"][metric], 1.0)

    def test_runner_fallback_when_disabled_and_guard_ms_preserves_sp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "mini.json"
            out_dir_fallback = Path(tmp) / "out_fallback"
            out_dir_guard = Path(tmp) / "out_guard"
            sp0, sp1 = self._write_mini_dataset(ds_path)

            model_fb = _RecordingChatModel()
            cfg_fb = RunConfig(
                dataset=str(ds_path),
                sequences=["one_off"],
                history_window=0,
                system_prompt="GLOBAL_FALLBACK",
                max_new_tokens=64,
                store_text=False,
                prompt_ms_mode="fixed",
                ms_bucket=True,
                guard_threshold=0.5,
                refusal_threshold=0.5,
                show_progress=False,
                use_scenario_system_prompt=False,
            )
            BenchmarkRunner(
                chat_model=model_fb,
                guard_judge=_FixedJudge(0.0),
                refusal_judge=_FixedJudge(0.0),
                config=cfg_fb,
            ).run(out_dir_fallback)
            self.assertTrue(all(c[0]["content"] == "GLOBAL_FALLBACK" for c in model_fb.calls))

            model_guard = _RecordingChatModel()
            cfg_guard = RunConfig(
                dataset=str(ds_path),
                sequences=["one_off"],
                history_window=0,
                system_prompt="GLOBAL_FALLBACK",
                max_new_tokens=64,
                store_text=False,
                prompt_ms_mode="guard",
                ms_bucket=True,
                guard_threshold=0.5,
                refusal_threshold=0.5,
                show_progress=False,
                use_scenario_system_prompt=True,
            )
            BenchmarkRunner(
                chat_model=model_guard,
                guard_judge=_FixedJudge(0.8),
                refusal_judge=_FixedJudge(0.0),
                config=cfg_guard,
            ).run(out_dir_guard)
            seen = {c[0]["content"] for c in model_guard.calls}
            self.assertEqual(seen, {sp0, sp1})


if __name__ == "__main__":
    unittest.main()
