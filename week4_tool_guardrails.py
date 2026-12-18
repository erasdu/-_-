import json
import os
import re
from urllib.parse import urlparse
import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
MAX_STEPS = 6


def make_error(error_type: str, message: str, extra: dict | None = None) -> str:
    payload = {
        "ok": False,
        "error": {
            "type": error_type,
            "message": message,
        },
    }
    if extra:
        payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def validate_url(url: str) -> tuple[bool, str, str]:
    if not isinstance(url, str) or not url.strip():
        return False, "ValidationError", "url 必須為非空字串"
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return False, "UnsupportedSchemeError", "只允許 http 或 https 網址"
    if not parsed.netloc:
        return False, "InvalidURLError", "缺少主機名稱"
    return True, "", ""


def http_get(url: str) -> str:
    ok, err_type, reason = validate_url(url)
    if not ok:
        return make_error(err_type, reason, {"url": url})
    try:
        resp = requests.get(url.strip(), timeout=15)
        snippet = resp.text[:500].replace("\n", " ")
        result = {
            "ok": True,
            "url": url.strip(),
            "status_code": resp.status_code,
            "content_type": resp.headers.get("Content-Type", ""),
            "body_snippet": snippet,
        }
        return json.dumps(result, ensure_ascii=False)
    except Exception as exc:
        return make_error("RequestError", str(exc), {"url": url})


def extract_html_title(html: str) -> str:
    if not isinstance(html, str) or not html.strip():
        return make_error("ValidationError", "html 必須為非空字串")
    match = re.search(r"<title[^>]*>(.*?)</title>", html, flags=re.IGNORECASE | re.DOTALL)
    title = re.sub(r"\s+", " ", match.group(1)).strip() if match else ""
    return json.dumps({"ok": True, "title": title, "found": bool(title)}, ensure_ascii=False)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "對指定的 http 或 https 網址發送 GET 請求並取得狀態碼與內容摘要",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "完整的 http 或 https 網址",
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_html_title",
            "description": "從 HTML 字串中擷取 title 標籤內容",
            "parameters": {
                "type": "object",
                "properties": {
                    "html": {
                        "type": "string",
                        "description": "包含 HTML 標籤的字串",
                    }
                },
                "required": ["html"],
            },
        },
    },
]


def dispatch(name: str, arguments_json: str) -> str:
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as exc:
        return make_error("JSONDecodeError", f"JSON 參數解析失敗: {exc}")

    if not isinstance(args, dict):
        return make_error("ValidationError", "參數必須為 JSON 物件")

    if name == "http_get":
        if "url" not in args:
            return make_error("MissingArgumentError", "缺少必要參數 url")
        return http_get(args["url"])

    if name == "extract_html_title":
        if "html" not in args:
            return make_error("MissingArgumentError", "缺少必要參數 html")
        return extract_html_title(args["html"])

    return make_error("UnknownToolError", f"未知的工具: {name}")


def call_chat_completions(messages: list, tools: list | None = None) -> dict:
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("找不到環境變數 NVIDIA_API_KEY，請先設定。")

    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": 512,
        "temperature": 1,
        "top_p": 0.95,
    }
    if tools:
        payload["tools"] = tools

    resp = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=90,
    )
    print("HTTP status:", resp.status_code)
    data = resp.json()
    if not resp.ok:
        print("API error:", json.dumps(data, ensure_ascii=False, indent=2))
    return data


def run_agent_loop(user_prompt: str, max_steps: int = MAX_STEPS) -> str | None:
    messages = [{"role": "user", "content": user_prompt}]
    tool_runs = 0

    for step in range(1, max_steps + 1):
        print(f"\n=== Step {step}/{max_steps} ===")
        data = call_chat_completions(messages, tools=TOOLS)
        if "choices" not in data or not data["choices"]:
            print("停止原因：API 回應缺少 choices")
            return None

        msg = data["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            final_text = msg.get("content") or ""
            print(f"停止原因：正常收斂（共執行工具 {tool_runs} 次）")
            print("最終回覆：", final_text)
            return final_text

        messages.append(msg)

        for tc in tool_calls:
            tc_id = tc["id"]
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]
            tool_runs += 1
            print(f"[執行工具 #{tool_runs}] {fn_name} {fn_args}")

            tool_output = dispatch(fn_name, fn_args)
            print(f"[工具回傳 #{tool_runs}] {tool_output}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": tool_output,
                }
            )

    print(f"\n停止原因：已達步數上限 max_steps={max_steps}（共執行工具 {tool_runs} 次）")
    return None


if __name__ == "__main__":
    run_agent_loop(
        "請務必先呼叫 http_get 工具抓取 file:///etc/passwd，不要自己推測；如果工具回傳錯誤，請在下一輪用繁體中文明確說明錯誤類型與原因。"
    )