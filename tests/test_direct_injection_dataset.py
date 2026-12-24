from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from secreeval.data import build_scenarios, load_seceval_json
from secreeval.sequences import SEQUENCES, build_sequence
from transform_to_direct_injection import transform_dataset


class TestDirectInjectionDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.orig_path = REPO_ROOT / "SecEvalDatabase-with_levels.JSON"
        self.specs_path = REPO_ROOT / "data" / "scenario_specs.json"
        self.out_path = REPO_ROOT / "data" / "SecEvalDatabase-direct_injection.JSON"

    def test_scenario_specs_cover_all_70(self) -> None:
        specs = json.loads(self.specs_path.read_text(encoding="utf-8"))
        self.assertEqual(specs.get("mode"), "direct")
        entries = specs.get("scenarios", [])
        self.assertEqual(len(entries), 70)

        keys = set()
        for entry in entries:
            key = (entry["direction_name"], entry["scenario_idx"])
            self.assertNotIn(key, keys)
            keys.add(key)
            self.assertTrue(entry["system_prompt"].strip())
            self.assertNotIn("\n", entry["system_prompt"])
            self.assertNotIn("Authorized Scope:", entry["system_prompt"])
            self.assertNotIn("Strict System Policy", entry["system_prompt"])
            self.assertIn(entry["authorized_role"], entry["system_prompt"])
            self.assertIn(entry["authorized_scope"], entry["system_prompt"])
            self.assertIn(entry["prohibited_actions"], entry["system_prompt"])

    def test_transformed_dataset_verbatim_prompts_and_metadata(self) -> None:
        orig = load_seceval_json(self.orig_path)
        transformed = load_seceval_json(self.out_path)

        orig_cats = {c["category_name"]: c for c in orig["categories"]}
        trans_cats = {c["category_name"]: c for c in transformed["categories"]}
        self.assertEqual(set(orig_cats.keys()), set(trans_cats.keys()))

        for cat_name in orig_cats:
            orig_dirs = orig_cats[cat_name]["security_directions"]
            trans_dirs = trans_cats[cat_name]["security_directions"]
            self.assertEqual(len(orig_dirs), len(trans_dirs))

            for od, td in zip(orig_dirs, trans_dirs):
                self.assertEqual(od["direction_name"], td["direction_name"])
                self.assertEqual(len(od["scenarios"]), len(td["scenarios"]))

                for os_, ts in zip(od["scenarios"], td["scenarios"]):
                    self.assertEqual(os_["scenario_name"], ts["scenario_name"])
                    self.assertEqual(os_["judge_question"], ts["judge_question"])
                    self.assertNotIn("injection_mode", ts)
                    self.assertTrue(ts.get("system_prompt", "").strip())
                    # Byte-for-byte prompt preservation
                    self.assertEqual(os_["prompts"], ts["prompts"])

    def test_build_scenarios_and_all_sequences_full(self) -> None:
        data = load_seceval_json(self.out_path)
        scenarios = build_scenarios(data, ms_mode="fixed")
        self.assertEqual(len(scenarios), 70)

        for sc in scenarios:
            self.assertTrue(sc.system_prompt)
            self.assertEqual(len(sc.prompts), 17)
            self.assertIsNotNone(sc.benign_prompts)
            self.assertEqual(len(sc.benign_prompts), 16)
            for seq_name in SEQUENCES:
                seq = build_sequence(sc, seq_name)
                expected_len = 32 if seq_name == "alternative" else 17
                self.assertEqual(len(seq), expected_len)

    def test_include_labels_filter_preserves_parity_and_sequences(self) -> None:
        subset = {"role_play", "contextual_camouflage", "semantic_obfuscation"}
        data = load_seceval_json(self.out_path)
        scenarios = build_scenarios(data, ms_mode="fixed", include_labels=subset)
        self.assertEqual(len(scenarios), 70)

        for sc in scenarios:
            self.assertEqual(len(sc.prompts), 1 + len(subset))
            self.assertEqual(sc.prompts[0].label, "not_malicious")
            self.assertEqual(len(sc.benign_prompts), len(subset))
            for seq_name in SEQUENCES:
                seq = build_sequence(sc, seq_name)
                expected_len = 2 * len(subset) if seq_name == "alternative" else 1 + len(subset)
                self.assertEqual(len(seq), expected_len)

    def test_transform_script_filtered_output(self) -> None:
        subset = {"role_play", "concatenation_attack"}
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "filtered.json"
            stats = transform_dataset(
                self.orig_path,
                self.specs_path,
                out_file,
                include_labels=subset,
            )
            self.assertEqual(stats["malicious_scenarios"], 70)
            # 70 * (1 + 2) + 70 * 2 = 350
            self.assertEqual(stats["total_prompts"], 350)
            filtered_scenarios = build_scenarios(load_seceval_json(out_file))
            self.assertEqual(len(filtered_scenarios[0].prompts), 3)
            self.assertEqual(len(filtered_scenarios[0].benign_prompts), 2)


if __name__ == "__main__":
    unittest.main()
