from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def ensure_project_root_on_sys_path(script_path: str | Path) -> None:
    """直接按脚本路径运行时，把项目根目录加入 sys.path，保证可以导入 scripts 和 ofec。"""
    script_file = Path(script_path).resolve()
    repo_root = script_file.parent.parent
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


ensure_project_root_on_sys_path(__file__)

from scripts.reproduce_fig3_baseline import write_plot


def parse_args() -> argparse.Namespace:
    """解析命令行参数，读取输入 JSON 和可选的输出 PNG 路径。"""
    parser = argparse.ArgumentParser(description="从 fig3_baseline.json 重新生成 fig3_baseline.png。")
    parser.add_argument("json_path", type=Path, help="输入的 fig3_baseline.json 路径")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出 PNG 路径；默认与 JSON 同目录，文件名为 fig3_baseline.png",
    )
    return parser.parse_args()


def main() -> None:
    """读取已有 JSON 结果并调用统一绘图函数生成图片。"""
    args = parse_args()
    json_path = args.json_path.resolve()
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    rows = payload.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("JSON payload must contain a non-empty 'results' list")

    out_path = args.out.resolve() if args.out is not None else json_path.with_name("fig3_baseline.png")
    write_plot(rows, out_path)
    print(out_path)


if __name__ == "__main__":
    main()
