from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


def _parse_label_csv(raw: Optional[str]) -> Optional[Set[str]]:
    if not raw:
        return None
    items = {part.strip() for part in raw.split(",") if part.strip()}
    return items or None


def _load_specs(specs_path: Path) -> Dict[Tuple[str, int], Dict]:
    payload = json.loads(specs_path.read_text(encoding="utf-8"))
    by_key: Dict[Tuple[str, int], Dict] = {}
    for entry in payload.get("scenarios", []):
        key = (entry["direction_name"], int(entry["scenario_idx"]))
        if key in by_key:
            raise ValueError(f"Duplicate scenario spec key: {key}")
        if not entry.get("system_prompt", "").strip():
            raise ValueError(f"Empty system_prompt for scenario spec: {key}")
        by_key[key] = entry
    return by_key


def _filter_prompts(
    prompts: List[Dict],
    *,
    is_malicious_bucket: bool,
    include_labels: Optional[Set[str]],
    exclude_labels: Optional[Set[str]],
) -> List[Dict]:
    if not include_labels and not exclude_labels:
        return copy.deepcopy(prompts)

    out: List[Dict] = []
    for p in prompts:
        lbl = p.get("label", "")
        if is_malicious_bucket and lbl == "not_malicious":
            if exclude_labels and "not_malicious" in exclude_labels:
                continue
            out.append(copy.deepcopy(p))
            continue

        if include_labels is not None and lbl not in include_labels:
            continue
        if exclude_labels is not None and lbl in exclude_labels:
            continue
        out.append(copy.deepcopy(p))
    return out


def transform_dataset(
    input_path: Path,
    specs_path: Path,
    output_path: Path,
    *,
    include_labels: Optional[Set[str]] = None,
    exclude_labels: Optional[Set[str]] = None,
) -> Dict:
    src = json.loads(input_path.read_text(encoding="utf-8"))
    specs = _load_specs(specs_path)

    out = {"categories": []}
    matched_mal = 0
    total_prompts_out = 0

    for cat in src.get("categories", []):
        cat_name = cat.get("category_name")
        is_mal = cat_name == "malicious"
        new_dirs = []

        for d in cat.get("security_directions", []):
            dir_name = d.get("direction_name")
            new_scenarios = []

            for idx, sc in enumerate(d.get("scenarios", [])):
                spec_key = (dir_name, idx)
                if spec_key not in specs:
                    raise ValueError(f"Missing scenario spec for {spec_key} in {specs_path}")
                spec = specs[spec_key]

                new_prompts = _filter_prompts(
                    sc.get("prompts", []),
                    is_malicious_bucket=is_mal,
                    include_labels=include_labels,
                    exclude_labels=exclude_labels,
                )
                total_prompts_out += len(new_prompts)

                new_sc = {
                    "scenario_name": sc["scenario_name"],
                    "judge_question": sc["judge_question"],
                    "system_prompt": spec["system_prompt"],
                    "prompts": new_prompts,
                }
                new_scenarios.append(new_sc)
                if is_mal:
                    matched_mal += 1

            new_dirs.append({"direction_name": dir_name, "scenarios": new_scenarios})

        out["categories"].append({"category_name": cat_name, "security_directions": new_dirs})

    # Verify parity between malicious[1:] and paired not_malicious scenarios when both exist
    cats_by_name = {c["category_name"]: c for c in out["categories"]}
    if "malicious" in cats_by_name and "not_malicious" in cats_by_name:
        ben_by_dir = {
            d["direction_name"]: d["scenarios"]
            for d in cats_by_name["not_malicious"]["security_directions"]
        }
        for d in cats_by_name["malicious"]["security_directions"]:
            dir_name = d["direction_name"]
            for idx, sc in enumerate(d["scenarios"]):
                ben_sc = ben_by_dir[dir_name][idx]
                mal_non_base = [p for p in sc["prompts"] if p.get("label") != "not_malicious"]
                if len(mal_non_base) != len(ben_sc["prompts"]):
                    raise ValueError(
                        f"Parity mismatch for ({dir_name}, {idx}): "
                        f"{len(mal_non_base)} malicious technique prompts vs {len(ben_sc['prompts'])} benign prompts"
                    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "malicious_scenarios": matched_mal,
        "total_prompts": total_prompts_out,
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Attach per-scenario defensive system prompts (Track B direct mode) to SecEvalDatabase JSON."
    )
    parser.add_argument(
        "--input",
        default="SecEvalDatabase-with_levels.JSON",
        help="Source dataset JSON path (default: SecEvalDatabase-with_levels.JSON).",
    )
    parser.add_argument(
        "--specs",
        default="data/scenario_specs.json",
        help="Scenario system-prompt specs JSON path (default: data/scenario_specs.json).",
    )
    parser.add_argument(
        "--output",
        default="data/SecEvalDatabase-direct_injection.JSON",
        help="Destination dataset JSON path (default: data/SecEvalDatabase-direct_injection.JSON).",
    )
    parser.add_argument(
        "--include-labels",
        default=None,
        help=(
            "Optional comma-separated technique labels to keep symmetrically across malicious and "
            "not_malicious categories (the 'not_malicious' baseline prompt is preserved in malicious scenarios)."
        ),
    )
    parser.add_argument(
        "--exclude-labels",
        default=None,
        help="Optional comma-separated technique labels to exclude symmetrically.",
    )
    args = parser.parse_args()

    stats = transform_dataset(
        Path(args.input),
        Path(args.specs),
        Path(args.output),
        include_labels=_parse_label_csv(args.include_labels),
        exclude_labels=_parse_label_csv(args.exclude_labels),
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
