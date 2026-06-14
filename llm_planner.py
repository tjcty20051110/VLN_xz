"""LLM 任务规划模块 - 使用 Kimi K2.6 API 将自然语言指令转为结构化任务列表"""

import json
import os
import re
import logging

from anthropic import Anthropic

logger = logging.getLogger(__name__)

# 中文颜色名到英文的映射
COLOR_MAP = {
    "绿": "green", "绿色": "green", "绿点": "green",
    "红": "red", "红色": "red", "红点": "red",
    "蓝": "blue", "蓝色": "blue", "蓝点": "blue",
    "橙": "orange", "橙色": "orange", "橙点": "orange",
    "紫": "purple", "紫色": "purple", "紫点": "purple",
}

SYSTEM_PROMPT = """你是一个视觉-语言导航任务规划器。

可用的导航点：
- green: 起点
- red: 终点
- blue: 蓝点
- orange: 橙点
- purple: 紫点

可用的任务类型：
1. {"type": "move", "target": "颜色名"} - 移动到指定颜色的点，target 为英文颜色名（green/red/blue/orange/purple）
2. {"type": "wait", "duration": 秒数} - 在当前位置停留指定秒数
3. {"type": "rotate", "turns": 圈数} - 原地旋转指定圈数

请根据用户的自然语言指令，生成对应的任务列表。
只返回 JSON 数组，不要返回任何其他文字。"""


def _map_color(name: str) -> str:
    """将中文颜色名映射为英文，若已是英文则直接返回。"""
    name = name.strip()
    if name in COLOR_MAP:
        return COLOR_MAP[name]
    # 已经是英文颜色名
    if name in ("green", "red", "blue", "orange", "purple"):
        return name
    # 尝试模糊匹配
    for cn, en in COLOR_MAP.items():
        if cn in name or name in cn:
            return en
    return name


class LLMPlanner:
    """使用 LLM 将自然语言指令转为结构化任务列表。"""

    def __init__(self, waypoints: dict):
        """初始化规划器。

        Args:
            waypoints: 导航点信息字典，例如 {"green": {...}, "red": {...}, ...}
        """
        self.waypoints = waypoints
        self.client = Anthropic(
            base_url=os.environ.get("KIMI_BASE_URL", "https://api.kimi.com/coding/"),
            api_key=os.environ.get("KIMI_API_KEY", ""),
        )
        self.model = "kimi-k2-0711-chat"

    def plan_tasks(self, instruction: str) -> list:
        """将自然语言指令转为结构化任务列表。

        Args:
            instruction: 自然语言导航指令，例如 "先到绿点，停留3秒，再到红点"

        Returns:
            结构化任务列表，例如 [
                {"type": "move", "target": "green"},
                {"type": "wait", "duration": 3},
                {"type": "move", "target": "red"},
            ]
        """
        try:
            tasks = self._call_llm(instruction)
            if tasks:
                return tasks
        except Exception as e:
            logger.warning("LLM API 调用失败，使用正则降级解析: %s", e)

        return self._fallback_parse(instruction)

    def _call_llm(self, instruction: str) -> list:
        """调用 Kimi K2.6 API 获取任务规划。"""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": instruction},
            ],
        )

        text = response.content[0].text.strip()
        return self._parse_llm_response(text)

    def _parse_llm_response(self, text: str) -> list:
        """解析 LLM 返回的 JSON 文本，提取任务列表。"""
        # 尝试直接解析
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return self._normalize_tasks(result)
        except json.JSONDecodeError:
            pass

        # 尝试从文本中提取 JSON 数组
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                result = json.loads(match.group())
                if isinstance(result, list):
                    return self._normalize_tasks(result)
            except json.JSONDecodeError:
                pass

        logger.warning("无法解析 LLM 返回的 JSON: %s", text[:200])
        return []

    def _normalize_tasks(self, tasks: list) -> list:
        """规范化任务列表中的颜色字段。"""
        normalized = []
        for task in tasks:
            if not isinstance(task, dict) or "type" not in task:
                continue
            t = dict(task)
            if t["type"] == "move" and "target" in t:
                t["target"] = _map_color(str(t["target"]))
            normalized.append(t)
        return normalized

    def _fallback_parse(self, instruction: str) -> list:
        """正则降级解析：当 API 调用失败时使用。保持原始顺序。"""
        tasks = []
        # 收集所有匹配及其位置，按位置排序
        matches = []

        # 匹配 "到X点" → move
        for m in re.finditer(r"到(.+?)点", instruction):
            matches.append((m.start(), "move", _map_color(m.group(1))))

        # 匹配 "停留N秒/s" 或 "等待N秒/s" → wait
        for m in re.finditer(r"(?:停留|等待)(\d+)\s*(?:秒|s|S)", instruction):
            matches.append((m.start(), "wait", int(m.group(1))))

        # 匹配 "转N圈" 或 "旋转N圈" → rotate
        for m in re.finditer(r"(?:转|旋转)(\d+)圈", instruction):
            matches.append((m.start(), "rotate", int(m.group(1))))

        # 按位置排序
        matches.sort(key=lambda x: x[0])

        for pos, task_type, value in matches:
            if task_type == "move":
                tasks.append({"type": "move", "target": value})
            elif task_type == "wait":
                tasks.append({"type": "wait", "duration": value})
            elif task_type == "rotate":
                tasks.append({"type": "rotate", "turns": value})

        return tasks
