"""Publish a gated dynamic INT8 variant alongside an existing CTC ONNX bundle.

Run tools/quantize_ctc.py evaluate with --variants fp32 int8-dynamic, --gate,
--relative-to-fp32 and --report. This command defaults to a dry run. Pass --upload
with a Hub write credential to update the graph, manifest, report, and model card.
"""

import argparse
import json
import re
from pathlib import Path

from publish_hub import sha256
from quantize_ctc import GATES, efficiency_check, fleurs_eval, quality_failures

from fast_omniasr._onnx_deps import external_data_locations

REPORT_PATH = "parity/ctc_int8.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_report(report, config, graph):
    manifest = read_json(fleurs_eval.MANIFEST)
    gates = read_json(GATES)
    sample_size = read_json(fleurs_eval.THRESHOLDS)["models"]["ctc"]["per_language"]
    counts = dict.fromkeys(manifest["languages"], sample_size)
    if (report["device"] != "cpu" or report["quality_reference"] != "measured_fp32"
            or report["dataset"] != fleurs_eval.DATASET
            or report["dataset_revision"] != manifest["revision"]
            or report["per_language"] != counts or report["gates"] != gates):
        raise ValueError("Expected a CPU report for the complete pinned FLEURS sample and gates")
    fp32, int8 = (report["variants"][name] for name in ("fp32", "int8-dynamic"))
    files = config["files"]
    source_assets = fp32["assets"]
    if ("model.onnx" not in source_assets
            or report["tokenizer_sha256"] != files["tokenizer.model"]["sha256"]
            or any(files.get(name, {}).get("sha256") != digest
                   for name, digest in source_assets.items())):
        raise ValueError("The report's FP32 graph or tokenizer differs from the published bundle")
    paths = [graph, *(graph.parent / name for name in external_data_locations(graph))]
    entries = {path.relative_to(graph.parent).as_posix():
               {"sha256": sha256(path), "size": path.stat().st_size} for path in paths}
    if int8["assets"] != {name: entry["sha256"] for name, entry in entries.items()}:
        raise ValueError("The INT8 graph or external weights differ from the evaluated assets")
    baselines = {
        language: {f"baseline_{metric}": score[metric] for metric in ("wer", "cer")}
        for language, score in fp32["languages"].items()
    }
    if set(int8["languages"]) != set(counts) or set(baselines) != set(counts):
        raise ValueError("The report must score every pinned language for both variants")
    failures = quality_failures(int8["languages"], baselines, gates, manifest)
    efficient, reason = efficiency_check(int8, fp32, gates, "cpu")
    if failures or not efficient or not int8["deterministic"]:
        raise ValueError("INT8 must be deterministic and pass quality and efficiency gates: "
                         + "; ".join([*failures, reason]))
    return entries


def model_card(card, report):
    manifest = read_json(fleurs_eval.MANIFEST)
    results = report["variants"]
    fp32, int8 = (results[name]["languages"] for name in ("fp32", "int8-dynamic"))
    rules = report["gates"]["quality"]
    lines = [
        "## CPU INT8", "",
        'Load the dynamic INT8 graph with `OmniASR.from_pretrained(repo_id, precision="int8")`.',
        f"See the [CPU parity report]({REPORT_PATH}) for model hashes, quality and timing.", "",
    ]
    if results["int8-dynamic"].get("quantization_scope") == "encoder-ffn":
        lines.extend([
            "The feed-forward layers use INT8. Attention and the output projection use FP32.",
            "",
        ])
    if results["int8-dynamic"].get("quantization_scope") == "encoder-ffn-interior":
        lines.extend([
            ("The interior encoder feed-forward layers use INT8. The first and last "
             "tenth of encoder layers, attention, and the output projection use FP32."),
            "",
        ])
    lines.extend([
        "| Language | Metric | FP32 | INT8 | Limit | Headroom |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for language, entry in manifest["languages"].items():
        for metric in (("cer",) if entry["metric"] == "cer" else ("wer", "cer")):
            reference, measured = fp32[language][metric], int8[language][metric]
            rule = rules[metric]
            limit = reference + max(rule["absolute"], rule["relative"] * reference)
            lines.append(f"| {language} | {metric.upper()} | {reference:.2f} | {measured:.2f} | "
                         f"{limit:.2f} | {limit - measured:.2f} |")
    section = "\n".join(lines)
    pattern = r"(?ms)^## CPU INT8\n.*?(?=^## |\Z)"
    if re.search(pattern, card):
        return re.sub(pattern, lambda _: section + "\n\n", card)
    return card.rstrip() + "\n\n" + section + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id")
    parser.add_argument("graph", type=Path, help="evaluated int8-dynamic/model.onnx")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    if args.graph.name != "model.onnx":
        parser.error("the graph must be named model.onnx")

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi()
    base = api.model_info(args.repo_id).sha
    config = read_json(hf_hub_download(args.repo_id, "config.json", revision=base))
    card = Path(hf_hub_download(args.repo_id, "README.md", revision=base)).read_text(encoding="utf-8")
    report = read_json(args.report)
    entries = verify_report(report, config, args.graph)
    config["files"] = {name: entry for name, entry in config["files"].items()
                       if not name.startswith("int8/")}
    config["files"].update({f"int8/{name}": entry for name, entry in entries.items()})
    config["precisions"] = list(dict.fromkeys([*config.get("precisions", ["fp32"]), "int8"]))
    print(f"{args.repo_id}@{base}: validated {len(entries)} INT8 files and their CPU quality report")
    if not args.upload:
        return
    operations = [CommitOperationAdd(f"int8/{name}", args.graph.parent / name) for name in entries]
    operations.extend([
        CommitOperationAdd("config.json", (json.dumps(config, indent=2) + "\n").encode()),
        CommitOperationAdd("README.md", model_card(card, report).encode()),
        CommitOperationAdd(REPORT_PATH, args.report),
    ])
    commit = api.create_commit(args.repo_id, operations=operations, parent_commit=base,
                               commit_message="Publish CPU dynamic INT8 and FLEURS results")
    print(commit.commit_url)


if __name__ == "__main__":
    main()
