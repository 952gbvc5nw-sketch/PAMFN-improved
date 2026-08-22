"""Read-only local MTL-AQA availability and PAMFN compatibility audit."""

import argparse
import csv
import json
import os
from pathlib import Path


SEARCH_ROOTS = (".", "data", "datasets", "external", "downloads")
DATA_EXTENSIONS = {
    ".txt", ".csv", ".tsv", ".json", ".pkl", ".pickle", ".mat",
    ".h5", ".hdf5", ".npy", ".npz", ".zip", ".tar", ".gz",
}
SKIP_DIRS = {
    ".git", "results", "reports", "__pycache__", ".pytest_cache",
    "features", "pretrained_models", "work_dir", "checkpoints",
}


def discover(project_root):
    found = set()
    roots = []
    for relative in SEARCH_ROOTS:
        path = (project_root / relative).resolve()
        if path.exists() and path not in roots:
            roots.append(path)
    for root in roots:
        for current, directories, files in os.walk(str(root)):
            directories[:] = [
                name for name in directories
                if name not in SKIP_DIRS
            ]
            path = Path(current)
            lowered = path.name.lower().replace("-", "_")
            if "mtl_aqa" in lowered or ("mtl" in lowered and "aqa" in lowered):
                found.add(path.resolve())
                directories[:] = []
                continue
            for name in files:
                lowered_name = name.lower().replace("-", "_")
                if (
                        "mtl_aqa" in lowered_name
                        and Path(name).suffix.lower() in DATA_EXTENSIONS):
                    found.add((path / name).resolve())
    return sorted(found, key=str)


def _inspect_tabular(path):
    result = {"path": str(path), "format": path.suffix.lower()}
    try:
        if path.suffix.lower() == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            result["top_level_type"] = type(value).__name__
            result["record_count"] = len(value) if hasattr(value, "__len__") else "unknown"
            if isinstance(value, list) and value and isinstance(value[0], dict):
                result["columns"] = sorted(value[0])
        elif path.suffix.lower() in (".csv", ".tsv"):
            delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
            with path.open(encoding="utf-8", errors="replace", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter=delimiter))
            result["record_count"] = len(rows)
            result["columns"] = list(rows[0]) if rows else []
        elif path.suffix.lower() == ".txt":
            lines = [line for line in path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines() if line.strip()]
            result["record_count"] = len(lines)
            result["first_row_field_count"] = len(lines[0].split()) if lines else 0
    except (OSError, ValueError, json.JSONDecodeError) as error:
        result["inspection_error"] = str(error)
    return result


def audit(project_root):
    matches = discover(project_root)
    candidate_files = []
    for match in matches:
        if match.is_file():
            candidate_files.append(match)
        elif match.is_dir():
            candidate_files.extend([
                path for path in match.rglob("*")
                if path.is_file() and path.suffix.lower() in (
                    ".txt", ".csv", ".tsv", ".json"
                )
            ])
    inspected = [_inspect_tabular(path) for path in candidate_files[:100]]
    return matches, inspected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", default=".")
    parser.add_argument("--output", default="reports/mtl_aqa_feasibility.md")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    matches, inspected = audit(root)
    status = "MTL_AQA_DATA_FOUND" if matches else "MTL_AQA_DATA_NOT_FOUND"
    lines = [
        "# MTL-AQA 外部数据集准备审计",
        "",
        "状态：`{}`".format(status),
        "",
        "## 本地搜索",
        "",
        "搜索范围：项目根目录、`data/`、`datasets/`、`external/`、`downloads/`。",
        "",
    ]
    if matches:
        lines.extend(["发现候选路径：", ""])
        lines.extend(["- `{}`".format(path) for path in matches])
        lines.extend([
            "",
            "候选标注文件只做结构检查；在确认官方来源、许可与 split 前不得训练。",
            "",
            "```json",
            json.dumps(inspected, ensure_ascii=False, indent=2),
            "```",
        ])
    else:
        lines.extend([
            "未发现 MTL-AQA 数据或明确命名的标注文件。准备清单：",
            "",
            "- 从官方发布源获取数据、标注与官方 train/test split，并记录许可。",
            "- 保留原始 sample ID；核对重复、缺失、动作类别和视频可读性。",
            "- 审计连续总分的范围、单位及官方归一化方式。",
            "- 核对是否含 difficulty/execution 等辅助标签及缺失掩码。",
            "- 统计视频时长；确认 RGB/光流特征抽取和采样协议。",
            "- 若原数据没有音频，不得伪造全零音频；应显式实现无音频模态路径。",
        ])
    lines.extend([
        "",
        "## PAMFN 兼容性结论",
        "",
        "- 当前 PAMFN 读取预提取 RGB、flow、audio 特征，并假设三模态输入。",
        "- MTL-AQA 不能仅靠更换标签文件直接运行；至少需要新的 dataset adapter、官方 split 读取、分数归一化和特征索引映射。",
        "- 若数据含视频但无预提取特征，需要复用或重新实现与当前维度匹配的特征抽取流程。",
        "- Ordered Prototype 可连接到最终融合 stage3 pooled feature，但参数必须保持当前冻结配置，不能借外部数据重新搜索。",
        "- 外部数据若无音频，应做可审计的双模态模型/缺失模态处理，不得用假音频掩盖接口不兼容。",
        "",
        "## 预注册的未来实验（本轮不运行）",
        "",
        "只在数据审计通过后运行 seed 0：Base、CORAL、Unordered Prototype、Ordered Prototype。",
        "固定进入 seed 1/2 的门槛：",
        "",
        "- Ordered − Base 的 SRCC 至少 `+0.005`；",
        "- Ordered − Unordered 的 SRCC 至少 `+0.003`；",
        "- 不产生新的严重 score collapse；",
        "- 参数、epoch、split 与输入特征完全公平。",
        "",
        "本报告不下载数据、不生成伪标签，也不启动 MTL-AQA 训练。",
    ])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(status)


if __name__ == "__main__":
    main()
