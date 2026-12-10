import json
import os
import requests

API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "minimaxai/minimax-m3.1-flash"
MAX_STEPS = 5


def http_get(url: str) -> str:
    """實際執行 HTTP GET 請求，回傳 status code 與 body 摘要字串。"""
    try:
        resp = requests.get(url, timeout=15)
        snippet = resp.text[:500].replace("\n", " ")
        result = {
            "url": url,
            "status_code": resp.status_code,
            "body_snippet": snippet,
        }
    except Exception as exc:
        result = {
            "url": url,
            "error": str(exc),
        }
    return json.dumps(result, ensure_ascii=False)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "http_get",
            "description": "對指定網址發送 HTTP GET 請求並取得狀態碼與網頁內容摘要",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "要請求的完整網址，例如 https://example.com",
                    }
                },
                "required": ["url"],
            },
        },
    }
]


def dispatch(name: str, arguments_json: str) -> str:
    """依模型建議的工具名稱與參數分派執行。"""
    args = json.loads(arguments_json) if arguments_json else {}
    if name == "http_get":
        return http_get(args["url"])
    return json.dumps({"error": f"未知的工具: {name}"}, ensure_ascii=False)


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

    for step in range(1, max_steps + 1):
        print(f"\n=== Step {step}/{max_steps}：呼叫模型 ===")
        data = call_chat_completions(messages, tools=TOOLS)
        if "choices" not in data or not data["choices"]:
            print("停止原因：API 回應缺少 choices")
            return None

        msg = data["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []

        # 停止條件 1：模型沒有提出新的 tool_calls，代表已產出最終回覆
        if not tool_calls:
            final_text = msg.get("content") or ""
            print(f"停止原因：第 {step} 步模型未呼叫工具，正常收斂。")
            print("最終回覆：", final_text)
            return final_text

        # 有 tool_calls：先將 assistant 訊息加入對話歷史
        messages.append(msg)

        # 逐一執行工具並回填 role="tool"
        for tc in tool_calls:
            tc_id = tc["id"]
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]
            print(f"[Step {step} 執行工具] name={fn_name}, arguments={fn_args}")

            tool_output = dispatch(fn_name, fn_args)
            print(f"[Step {step} 工具回傳] {tool_output}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": tool_output,
                }
            )

    # 停止條件 2：達到 max_steps 步數上限仍未收斂
    print(f"\n停止原因：已達步數上限 max_steps={max_steps}，強制結束迴圈。")
    return None


if __name__ == "__main__":
    run_agent_loop(
        "請使用 http_get 工具查看 https://example.com 的回應狀態與內容摘要，再用繁體中文簡短說明。"
    )
