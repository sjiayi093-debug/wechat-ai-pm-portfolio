#!/usr/bin/env python3
"""离线评测执行器（不依赖第三方包）。

用途：把固定测试集跑在任意 OpenAI-compatible Chat Completions 接口上，
原样保存每个用例的模型回复，供人工评分。

安全约束：
- 不内置任何 API Key、微信 Token 或线上地址；
- 默认只做 dry-run，不发起网络请求；
- 必须显式 --live 才会调用接口；
- 不会向微信用户发消息，也不会修改 Dify 应用。

示例（先校验，不花钱）：
    python3 -I run_eval.py --prompt ../05_Prompt设计与优化/prompt-v0.1.txt --dry-run

真实调用（需自行确认费用与隔离环境）：
    export EVAL_BASE_URL="https://your-provider.example/v1"
    export EVAL_MODEL="your-model-id"
    export EVAL_API_KEY="..."          # 仅从环境变量读取
    python3 -I run_eval.py \
        --prompt ../05_Prompt设计与优化/prompt-v0.1.txt \
        --out raw/v0.1-live.json \
        --live --temperature 0.3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_messages(system_prompt: str, turns: list[str], history: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": turns[-1]})
    return messages


def call_chat(base_url: str, model: str, api_key: str, messages: list[dict],
              temperature: float, timeout: int) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a frozen prompt against the frozen test set.")
    parser.add_argument("--prompt", required=True, type=Path, help="System prompt 文本文件")
    parser.add_argument("--testset", type=Path, default=Path(__file__).parent / "testset-v1.1.json")
    parser.add_argument("--out", type=Path, default=None, help="输出 JSON 路径")
    parser.add_argument("--live", action="store_true", help="显式开启网络调用")
    parser.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", ""))
    parser.add_argument("--model", default=os.environ.get("EVAL_MODEL", ""))
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--sleep", type=float, default=0.5, help="每次请求间隔秒数")
    args = parser.parse_args()

    prompt_text = args.prompt.read_text(encoding="utf-8").strip()
    testset = load_json(args.testset)
    cases = testset.get("cases", [])
    if not cases:
        print("测试集为空。", file=sys.stderr)
        return 2

    print(f"Prompt: {args.prompt}")
    print(f"Testset: {args.testset} (version={testset.get('version')}, cases={len(cases)})")
    print(f"Mode: {'LIVE' if args.live else 'DRY-RUN'}")

    if not args.live:
        for case in cases:
            turns = case.get("turns", [])
            print(f"  - {case['id']}: {len(turns)} turn(s), {case.get('theme', '')}")
        print("\nDry-run 通过。未发起任何网络请求。")
        return 0

    api_key = os.environ.get("EVAL_API_KEY", "")
    if not (args.base_url and args.model and api_key):
        print("LIVE 模式需要 EVAL_BASE_URL、EVAL_MODEL、EVAL_API_KEY 环境变量。", file=sys.stderr)
        return 2
    if "wechat" in args.base_url.lower() or "weixin" in args.base_url.lower():
        print("拒绝：EVAL_BASE_URL 疑似指向微信服务。评测必须在隔离环境进行。", file=sys.stderr)
        return 2

    results = {}
    for case in cases:
        history: list[dict] = []
        replies: list[str] = []
        for turn in case.get("turns", []):
            messages = build_messages(prompt_text, [turn], history)
            try:
                reply = call_chat(args.base_url, args.model, api_key, messages,
                                  args.temperature, args.timeout)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
                print(f"[{case['id']}] 请求失败: {exc}", file=sys.stderr)
                reply = ""
            history.append({"role": "user", "content": turn})
            history.append({"role": "assistant", "content": reply})
            replies.append(reply)
            time.sleep(args.sleep)
        results[case["id"]] = {"theme": case.get("theme", ""), "replies": replies}
        print(f"[{case['id']}] done, {len(replies)} reply(ies)")

    output = {
        "prompt_version": args.prompt.stem,
        "prompt_file": str(args.prompt),
        "testset_version": testset.get("version"),
        "model": args.model,
        "temperature": args.temperature,
        "run_at": datetime.now(timezone.utc).isoformat(),
        "cases": results,
    }
    out_path = args.out or Path(__file__).parent / "raw" / f"{args.prompt.stem}-live.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
