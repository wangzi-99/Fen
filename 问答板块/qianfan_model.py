import json
import os
import re
import time

import requests

from 问答板块.knowledge_base import search_knowledge, suggest_default_entry


LLM_SYSTEM_PROMPT = """你是分光计实验教学助手，面向正在完成大学物理分光计实验的学生。
优先依据本地知识库和用户给出的实验数据回答；知识库不足时，可以使用通用物理知识补充，但不要编造具体手册页码、仪器型号参数或不存在的数据。
遇到操作类问题，给出可执行步骤和判断标准；遇到读数或计算类问题，先说明公式、单位和角度跨零处理；遇到条件不足的问题，先指出缺少哪些数据。
当用户只说“这个怎么调”“怎么操作”等对象不明确的问题时，先询问具体对象，不要默认成载物台、望远镜或平行光管。
回答使用中文，结构清楚，语气直接。"""

LLM_VOICE_PROMPT = "当前是语音模式。回答控制在 120 字以内，避免表格、Markdown 和 LaTeX 符号，把公式改写成适合朗读的中文。"
LLM_DEFAULT_TIMEOUT_SECONDS = 45
LLM_DEFAULT_MAX_TOKENS = 1200
LLM_DEFAULT_TEMPERATURE = 0.2
LLM_MAX_CONTEXT_CHARS = 4200
LLM_MAX_HISTORY_ITEMS = 6


def _has_any(prompt, keywords):
    return any(keyword in prompt for keyword in keywords)


def _get_env_value(*names):
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _get_int_env(name, default_value):
    try:
        return int(os.environ.get(name, default_value))
    except (TypeError, ValueError):
        return default_value


def _get_float_env(name, default_value):
    try:
        return float(os.environ.get(name, default_value))
    except (TypeError, ValueError):
        return default_value


def _get_llm_config():
    base_url = _get_env_value("SPECTROMETER_LLM_BASE_URL", "OPENAI_BASE_URL").rstrip("/")
    api_key = _get_env_value("SPECTROMETER_LLM_API_KEY", "OPENAI_API_KEY")
    model = _get_env_value("SPECTROMETER_LLM_MODEL", "OPENAI_MODEL")

    if base_url and not base_url.endswith("/chat/completions"):
        base_url = f"{base_url}/chat/completions"

    return {
        "enabled": bool(base_url and api_key and model),
        "endpoint": base_url,
        "api_key": api_key,
        "model": model,
        "timeout": _get_float_env("SPECTROMETER_LLM_TIMEOUT", LLM_DEFAULT_TIMEOUT_SECONDS),
        "max_tokens": _get_int_env("SPECTROMETER_LLM_MAX_TOKENS", LLM_DEFAULT_MAX_TOKENS),
        "temperature": _get_float_env("SPECTROMETER_LLM_TEMPERATURE", LLM_DEFAULT_TEMPERATURE),
    }


def is_llm_configured():
    return _get_llm_config()["enabled"]


def get_llm_status():
    config = _get_llm_config()
    return {
        "enabled": config["enabled"],
        "model": config["model"] if config["enabled"] else "",
        "endpoint": config["endpoint"] if config["enabled"] else "",
    }


def _truncate_text(text, max_chars):
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _format_knowledge_context(matches):
    if not matches:
        return ""

    blocks = []
    remaining = LLM_MAX_CONTEXT_CHARS
    for index, match in enumerate(matches, start=1):
        answer = _truncate_text(match.get("answer", ""), min(1600, remaining))
        if not answer:
            continue
        block = (
            f"[资料 {index}]\n"
            f"标题：{match.get('title', '')}\n"
            f"分类：{match.get('category', '')}\n"
            f"来源：{match.get('source', '')}\n"
            f"内容：{answer}"
        )
        blocks.append(block)
        remaining -= len(block)
        if remaining <= 400:
            break

    return "\n\n".join(blocks)


def _history_to_messages(history):
    if not isinstance(history, list):
        return []

    messages = []
    for item in history[-LLM_MAX_HISTORY_ITEMS:]:
        if not isinstance(item, dict):
            continue

        question = _truncate_text(item.get("question") or item.get("user"), 700)
        answer = _truncate_text(item.get("answer") or item.get("assistant"), 1000)
        if question:
            messages.append({"role": "user", "content": question})
        if answer:
            messages.append({"role": "assistant", "content": answer})

    return messages


def _build_llm_messages(prompt, history=None, is_voice=False):
    matches = search_knowledge(prompt, limit=3, min_score=8)
    context = _format_knowledge_context(matches)

    system_prompt = LLM_SYSTEM_PROMPT
    if is_voice:
        system_prompt = f"{system_prompt}\n{LLM_VOICE_PROMPT}"

    messages = [{"role": "system", "content": system_prompt}]
    if context:
        messages.append({
            "role": "system",
            "content": "以下是本地知识库检索到的资料。优先使用这些资料；资料不足时再补充通用知识。\n\n" + context,
        })
    else:
        messages.append({
            "role": "system",
            "content": "本地知识库没有命中可用资料。请基于通用物理实验知识回答，并在涉及具体仪器参数时提醒用户核对实验手册。",
        })

    messages.extend(_history_to_messages(history))
    messages.append({"role": "user", "content": _truncate_text(prompt, 2000)})
    return messages


def _extract_chat_text(payload):
    choices = payload.get("choices") or []
    if not choices:
        return ""

    choice = choices[0] or {}
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )
    return choice.get("text", "")


def _stream_llm_response(prompt, history=None, is_voice=False):
    config = _get_llm_config()
    if not config["enabled"]:
        raise RuntimeError("未配置大模型接口")

    payload = {
        "model": config["model"],
        "messages": _build_llm_messages(prompt, history=history, is_voice=is_voice),
        "temperature": config["temperature"],
        "max_tokens": config["max_tokens"],
        "stream": True,
    }
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json",
    }

    with requests.post(
        config["endpoint"],
        headers=headers,
        json=payload,
        stream=True,
        timeout=(10, config["timeout"]),
    ) as response:
        if response.status_code >= 400:
            error_text = _truncate_text(response.text, 300)
            raise RuntimeError(f"大模型接口返回 {response.status_code}: {error_text}")

        content_type = response.headers.get("content-type", "")
        if "text/event-stream" not in content_type:
            text = _extract_chat_text(response.json())
            if text:
                yield text
            return

        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue

            if isinstance(raw_line, bytes):
                line = raw_line.decode("utf-8", errors="ignore").strip()
            else:
                line = raw_line.strip()
            if not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                break

            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue

            choices = event.get("choices") or []
            if not choices:
                continue

            delta = choices[0].get("delta") or {}
            text = delta.get("content") or delta.get("reasoning_content") or ""
            if text:
                yield text


def _strip_for_voice(text):
    text = re.sub(r"\$\$([\s\S]*?)\$\$", r"\1", text)
    text = re.sub(r"\$([^$\n]+?)\$", r"\1", text)
    lines = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("|"):
            continue
        stripped = stripped.replace("**", "")
        stripped = re.sub(r"^\d+\.\s*", "", stripped)
        stripped = re.sub(r"^-+\s*", "", stripped)
        lines.append(stripped)

    return " ".join(lines)


def _voice_answer(prompt):
    prompt = (prompt or "").strip()

    knowledge_answer = _knowledge_answer(prompt)
    if knowledge_answer:
        return knowledge_answer

    if _has_any(prompt, ["目的", "意义", "要求", "掌握什么", "学习目标"]):
        return "分光计实验的目的是掌握精密光学测角方法，学会调节目镜、望远镜、平行光管和载物台，正确读取左右游标，并通过测角完成棱镜折射率、光栅常数或波长等计算，同时分析视差、对准和读数误差。"
    if _has_any(prompt, ["步骤", "流程", "怎么做", "基本步骤", "操作"]):
        return "分光计实验先调水平，再调目镜和望远镜，使叉丝和狭缝像清晰；然后放置棱镜或光栅，精确对准目标像；最后读取左右游标并取平均。关键是先调清晰、再测角度。"
    if _has_any(prompt, ["读数", "游标", "主刻度", "角度"]):
        return "读数时先读游标零线左侧的主刻度，再读与主尺重合的游标格数。左右两个游标都要读，并取平均，这样可以减小偏心误差。"
    if _has_any(prompt, ["棱镜", "折射率", "最小偏向角", "顶角"]):
        return "棱镜折射率要先测顶角 A，再测最小偏向角。计算公式是 n 等于 sin 二分之一括号 A 加最小偏向角括号，再除以 sin 二分之一 A。找最小偏向角时要观察谱线反向移动的位置。"
    if _has_any(prompt, ["光栅", "光栅常数", "衍射", "波长", "谱线"]):
        return "光栅实验用公式 d sin theta 等于 k lambda。通常读同一级左右两侧谱线，用角度差的一半作为衍射角。已知光栅常数可求波长，已知波长可求光栅常数。"
    if _has_any(prompt, ["误差", "精度", "不确定度", "注意事项", "注意"]):
        return "主要误差来自仪器未调平、像不清晰、读数视差、回程间隙和谱线未对准。处理方法是左右游标取平均、统一逼近方向、多次测量取平均。"
    if _has_any(prompt, ["计算", "数据", "公式", "处理", "报告"]):
        return "数据处理时，先把每个位置的左右游标读数取平均，再求两个位置的角度差。棱镜用最小偏向角公式，光栅用 d sin theta 等于 k lambda。你可以把原始读数发给我。"
    if _has_any(prompt, ["分光计", "是什么", "用途", "作用", "介绍"]):
        return "分光计是用来精确测量光线方向和角度变化的光学仪器，常用于测棱镜折射率、光栅常数、光波波长和实验误差分析。"

    return "这个问题可以从分光计调节、读数、棱镜、光栅或误差分析几个方向回答。你可以再说具体一点，或者直接把实验数据读给我。"


def _basic_steps_answer():
    return """**分光计实验基本步骤**

**实验目标**

分光计实验的目标是通过精确测角来研究光线传播方向的变化。常见任务包括测棱镜顶角、测最小偏向角、计算棱镜折射率、测光栅衍射角以及求光栅常数或光波波长。

分光计实验的核心不是直接读数，而是先把光路调到可靠状态，再进行角度测量。推荐按下面顺序操作：

| 步骤 | 操作 | 判断标准 |
|---|---|---|
| 1 | 调节底座水平 | 圆水准泡居中，仪器转动时不明显偏移 |
| 2 | 调望远镜目镜 | 叉丝清晰，眼睛移动时叉丝无明显视差 |
| 3 | 调望远镜对无穷远 | 远处目标或反射像清晰 |
| 4 | 调平平行光管 | 狭缝像位于叉丝附近且清晰 |
| 5 | 放置待测元件 | 棱镜或光栅表面位置稳定，转台锁紧适当 |
| 6 | 读取左右游标 | 同一方向逼近读数，记录主尺和游标读数 |

**完整操作流程**

1. **粗调水平**：先调底座和载物台，使水准泡大致居中。水平状态不可靠时，后续转动望远镜会导致像的位置漂移。
2. **调节目镜**：眼睛观察叉丝，转节目镜直到叉丝最清楚。此时不要急着调物镜。
3. **调望远镜焦距**：让望远镜对准远处目标或平行光管狭缝像，调物镜直到像清晰，且眼睛轻微移动时像和叉丝无明显相对移动。
4. **调平行光管**：打开狭缝光源，调节狭缝宽度和位置，使望远镜中出现细而清晰的狭缝像。
5. **放置光学元件**：根据实验要求放置棱镜或光栅，调整载物台高度和方向。
6. **精确对准并读数**：用微动螺旋把谱线或反射像压到叉丝竖线处，再读取左右游标。

**关键判断**

1. 叉丝清晰，说明目镜已调好。
2. 狭缝像清晰，说明望远镜和平行光管焦距匹配。
3. 转动望远镜时，谱线能稳定落在叉丝竖线处，才适合读数。
4. 如果眼睛左右移动时像相对叉丝明显移动，说明存在视差，需要重新调焦。

**读数原则**

分光计通常有两个相差约 $180^\\circ$ 的游标，实际角度建议取平均：

$$
\\theta = \\frac{\\theta_1 + \\theta_2}{2}
$$

若测量左右两侧谱线，衍射角或偏向角常由角度差的一半得到：

$$
\\theta = \\frac{|R - L|}{2}
$$

**注意事项**

- 每次读数前先锁紧望远镜微动机构，再用微动螺旋精确对准。
- 尽量保持同一转动方向逼近刻线，减少回程间隙影响。
- 记录数据时写清楚左游标、右游标、平均值和对应谱线级次。
- 若谱线太宽，适当缩小狭缝；若谱线太暗，适当增大狭缝或调亮光源。

**实验记录建议**

| 记录项 | 应写内容 |
|---|---|
| 仪器状态 | 是否调平、像是否清晰、是否消除视差 |
| 测量对象 | 棱镜、光栅或其他光学元件 |
| 角度读数 | 左游标、右游标、平均角度 |
| 数据处理 | 角度差、平均值、代入公式过程 |
| 误差说明 | 读数误差、对准误差、仪器调节误差 |"""


def _purpose_answer():
    return """**分光计实验目的**

分光计实验的目的不是只认识仪器，而是通过精密测角训练完整的光学实验能力。

| 实验目标 | 具体内容 |
|---|---|
| 熟悉仪器结构 | 认识望远镜、平行光管、载物台、刻度盘和游标 |
| 掌握调节方法 | 会调目镜、望远镜、平行光管和载物台，能消除视差 |
| 掌握测角读数 | 能读取左右游标，并用平均值减小偏心误差 |
| 理解实验原理 | 知道通过角度关系计算折射率、波长或光栅常数 |
| 完成数据处理 | 会求角度差、平均值、不确定度或相对误差 |
| 分析误差来源 | 能说明调平、对准、视差、回程间隙和读数误差 |

**常见实验任务**

1. 调节分光计，使望远镜、平行光管和载物台达到测量状态。
2. 用自准直法测量棱镜顶角。
3. 测量最小偏向角并计算棱镜折射率。
4. 测量光栅衍射角，计算光波波长或光栅常数。
5. 对测量结果进行误差分析。

**一句话总结**

本实验通过“调节光路、精确测角、公式计算、误差分析”的流程，训练使用精密光学仪器进行定量测量的能力。"""


def _reading_answer():
    return """**分光计读数方法**

**读数目标**

分光计读数的目的是得到某一方向的角位置。由于刻度盘可能存在偏心，实验中通常同时读取左右两个游标，再取平均值作为该方向读数。

分光计读数由主刻度和游标刻度两部分组成。先看游标零线对应的主刻度，再找游标上与主尺刻线完全重合的刻线。

| 项目 | 读取方法 | 示例说明 |
|---|---|---|
| 主刻度 | 读游标零线左侧最近的主尺刻度 | 例如 $125^\\circ 30'$ |
| 游标刻度 | 找游标与主尺重合的格数 | 若第 6 格重合，且分度值为 $1'$，则加 $6'$ |
| 单游标结果 | 主刻度 + 游标刻度 | $125^\\circ 36'$ |
| 双游标结果 | 左右游标分别读数后取平均 | 可减小偏心误差 |

**计算公式**

若左右两个游标读数分别为 $\\theta_L$ 和 $\\theta_R$，单次方向读数可写为：

$$
\\bar{\\theta} = \\frac{\\theta_L + \\theta_R}{2}
$$

若要测两个方向之间的夹角，例如谱线左、右位置读数分别为 $\\bar{\\theta}_1$ 和 $\\bar{\\theta}_2$：

$$
\\Delta\\theta = |\\bar{\\theta}_2 - \\bar{\\theta}_1|
$$

**常见错误**

| 错误 | 后果 | 处理 |
|---|---|---|
| 只读一个游标 | 偏心误差较大 | 左右游标都读 |
| 主尺读过一格 | 角度整体偏大 | 只读游标零线左侧主尺刻度 |
| 不统一逼近方向 | 回程误差增大 | 每次从同一方向微调对准 |
| 谱线未压准叉丝 | 角度随机误差增大 | 用微动螺旋精确对准 |

**一句话总结**

先读主尺，再读游标；左右游标都读；涉及两位置夹角时先求每个位置的平均读数，再求差值。

**推荐记录格式**

| 测量位置 | 左游标 | 右游标 | 平均角度 | 备注 |
|---|---|---|---|---|
| 位置 1 |  |  | $\\bar{\\theta}_1$ | 例如中央明纹或反射像 |
| 位置 2 |  |  | $\\bar{\\theta}_2$ | 例如一级谱线或另一反射像 |
| 角度差 |  |  | $|\\bar{\\theta}_2-\\bar{\\theta}_1|$ | 用于后续计算 |

如果角度跨过 $0^\\circ$，不要直接相减，应先把角度统一到同一连续区间，例如把 $359^\\circ$ 附近的读数按跨零情况处理。"""


def _prism_answer():
    return """**棱镜折射率测量**

用分光计测棱镜折射率，一般需要先测棱镜顶角 $A$，再测最小偏向角 $\\delta_{\\min}$，最后代入折射率公式。

**1. 测棱镜顶角**

让棱镜两个反射面分别把光反射进望远镜，记录两个反射方向的读数 $\\theta_1$、$\\theta_2$。两个反射方向夹角为 $\\phi$，棱镜顶角为：

$$
A = \\frac{\\phi}{2}
$$

其中：

$$
\\phi = |\\theta_2 - \\theta_1|
$$

**2. 测最小偏向角**

转动棱镜和望远镜，观察出射谱线。当谱线随棱镜转动到某一位置后反向移动，此转折位置对应最小偏向角。记录入射方向和最小偏向方向，得到 $\\delta_{\\min}$。

**3. 计算折射率**

棱镜材料折射率：

$$
n = \\frac{\\sin\\left(\\frac{A + \\delta_{\\min}}{2}\\right)}{\\sin\\left(\\frac{A}{2}\\right)}
$$

| 物理量 | 含义 | 单位 |
|---|---|---|
| $A$ | 棱镜顶角 | 度或弧度 |
| $\\delta_{\\min}$ | 最小偏向角 | 度或弧度 |
| $n$ | 棱镜折射率 | 无量纲 |

**实验要点**

- 找最小偏向角时要缓慢转动棱镜，观察谱线移动方向是否发生反转。
- 公式计算时三角函数角度单位要一致，不能混用度和弧度。
- 若测不同颜色谱线，应分别记录 $\\delta_{\\min}$，因为折射率随波长变化。"""


def _grating_answer():
    return """**光栅常数或波长测量**

**实验目的**

光栅实验的目的通常有两个：一是已知光栅常数 $d$，通过衍射角求光波波长 $\\lambda$；二是已知标准波长，通过衍射角反求光栅常数。

光栅实验利用衍射方程处理数据。正入射情况下，核心公式为：

$$
d\\sin\\theta = k\\lambda
$$

其中 $d$ 是光栅常数，$\\theta$ 是第 $k$ 级谱线的衍射角，$\\lambda$ 是波长。

| 符号 | 含义 | 常用单位 |
|---|---|---|
| $d$ | 光栅常数，相邻刻线间距 | m 或 mm |
| $k$ | 衍射级次，取 1、2、3... | 无量纲 |
| $\\theta$ | 第 $k$ 级谱线衍射角 | 度 |
| $\\lambda$ | 光波波长 | m 或 nm |

**测量步骤**

1. 调好平行光管和望远镜，使狭缝像清晰。
2. 放置光栅，使光栅面尽量垂直入射光。
3. 读中央明纹位置 $\\theta_0$。
4. 分别读同一级左、右谱线位置 $L_k$、$R_k$。
5. 用左右谱线角差的一半求衍射角：

$$
\\theta_k = \\frac{|R_k - L_k|}{2}
$$

**计算方式**

若已知光栅常数 $d$，求波长：

$$
\\lambda = \\frac{d\\sin\\theta_k}{k}
$$

若已知波长 $\\lambda$，求光栅常数：

$$
d = \\frac{k\\lambda}{\\sin\\theta_k}
$$

**数据记录表**

| 级次 $k$ | 左侧读数 $L_k$ | 右侧读数 $R_k$ | $\\theta_k$ | 计算结果 |
|---|---|---|---|---|
| 1 |  |  | $\\frac{|R_1-L_1|}{2}$ |  |
| 2 |  |  | $\\frac{|R_2-L_2|}{2}$ |  |

**误差控制**

- 左右同级谱线都要读，不能只用中央明纹到单侧谱线的差。
- 高级次谱线角度更大，但谱线可能变暗，应选择清晰且容易对准的级次。
- 光栅没有垂直入射时会引入系统误差，需要先调正光栅。
- 狭缝过宽会使谱线变粗，影响对准；狭缝过窄会使亮度不足，需要折中调节。

**计算示例模板**

假设测得第 $k$ 级左、右谱线位置分别为 $L_k$、$R_k$，则先求：

$$
\\theta_k = \\frac{|R_k-L_k|}{2}
$$

再根据题目已知量选择：

1. 已知 $d$、$k$、$\\theta_k$，要求波长：

$$
\\lambda=\\frac{d\\sin\\theta_k}{k}
$$

2. 已知 $\\lambda$、$k$、$\\theta_k$，要求光栅常数：

$$
d=\\frac{k\\lambda}{\\sin\\theta_k}
$$

3. 如果测了多个级次，应分别代入计算，再对结果取平均。高级次角度较大，相对误差可能较小，但谱线变暗时对准误差也会增大。

**报告表述**

本实验通过读取同一级谱线左右两侧的角位置，利用对称性取角差的一半作为衍射角，从而减小中央零级位置判断和刻度偏心带来的影响。"""


def _error_answer():
    return """**分光计实验误差分析**

分光计误差通常分为仪器误差、调节误差、读数误差和数据处理误差。

| 误差来源 | 表现 | 减小方法 |
|---|---|---|
| 仪器未调平 | 转动后像的位置漂移 | 调水平后再调光路 |
| 目镜未调好 | 叉丝与像存在视差 | 先调叉丝清晰，再调像清晰 |
| 平行光管未准直 | 狭缝像不清楚或位置异常 | 调狭缝与物镜距离 |
| 游标读数误差 | 同一位置重复读数波动 | 左右游标读数并取平均 |
| 回程间隙 | 正反转逼近结果不同 | 统一从同一方向逼近 |
| 谱线过宽 | 对准叉丝不稳定 | 缩窄狭缝但保持亮度足够 |

**角度测量中的平均处理**

若某位置左右游标读数为 $\\theta_L$、$\\theta_R$，取：

$$
\\bar{\\theta}=\\frac{\\theta_L+\\theta_R}{2}
$$

多次测得结果 $x_1,x_2,...,x_n$ 时，平均值为：

$$
\\bar{x}=\\frac{1}{n}\\sum_{i=1}^{n}x_i
$$

标准不确定度可估算为：

$$
u=\\sqrt{\\frac{\\sum_{i=1}^{n}(x_i-\\bar{x})^2}{n(n-1)}}
$$

**报告中建议写法**

本实验通过双游标读数减小偏心误差，通过同方向逼近减小回程间隙影响，并对多次测量结果取平均，以降低随机误差。主要系统误差来自仪器调节不完全和谱线对准判断。"""


def _calculation_answer():
    return """**分光计数据处理通用流程**

如果你已经有实验读数，可以按下面流程处理。核心思想是：先把每个位置的左右游标合成一个平均角度，再用不同位置的角度差计算目标物理量。

**1. 单个方向的读数**

同一方向一般有左右两个游标读数，先取平均：

$$
\\bar{\\theta}=\\frac{\\theta_L+\\theta_R}{2}
$$

这里 $\\theta_L$ 是左游标读数，$\\theta_R$ 是右游标读数。

**2. 两个方向之间的夹角**

如果两个方向的平均角度分别为 $\\bar{\\theta}_1$ 和 $\\bar{\\theta}_2$，夹角为：

$$
\\Delta\\theta=\\left|\\bar{\\theta}_2-\\bar{\\theta}_1\\right|
$$

如果读数跨过 $0^\\circ$，要先把角度换算到同一连续区间，再求差。

**3. 左右同级谱线的衍射角**

光栅实验中，同一级左右谱线读数分别为 $L$ 和 $R$，衍射角通常取：

$$
\\theta=\\frac{\\left|R-L\\right|}{2}
$$

**4. 多次测量的平均值**

多次测量值为 $x_1,x_2,\\ldots,x_n$ 时，平均值为：

$$
\\bar{x}=\\frac{1}{n}\\sum_{i=1}^{n}x_i
$$

**常用实验公式**

棱镜折射率：

$$
n = \\frac{\\sin\\left(\\frac{A + \\delta_{\\min}}{2}\\right)}{\\sin\\left(\\frac{A}{2}\\right)}
$$

光栅方程：

$$
d\\sin\\theta = k\\lambda
$$

相对误差：

$$
E_r = \\frac{|x_{测量}-x_{标准}|}{x_{标准}}\\times 100\\%
$$

**你可以这样发数据**

棱镜实验可以发：反射面 1 的左右游标、反射面 2 的左右游标、最小偏向位置的左右游标。

光栅实验可以发：中央明纹位置、一级或二级左谱线位置、同级右谱线位置，以及已知的光栅常数或标准波长。

把你的原始读数贴出来后，我可以继续帮你逐步代入公式计算。"""


def _intro_answer():
    return """**分光计是什么**

分光计是一种用于精确测量光线方向变化的光学仪器。它可以测棱镜顶角、最小偏向角、折射率、光栅衍射角和光波波长等，是光学实验中的基础仪器。

**主要组成**

1. 平行光管：把狭缝光变成近似平行光。
2. 望远镜：观察狭缝像、谱线或反射像。
3. 载物台：放置棱镜、光栅等元件。
4. 刻度盘和游标：精确读取角度。
5. 调节螺钉：用于调水平、调同轴和细调方向。

**典型实验**

分光计可以完成棱镜顶角测量、棱镜折射率测量、光栅衍射实验等。实验中直接读到的是角度，最后再通过几何关系或光学公式计算折射率、波长或光栅常数。

**核心思想**

分光计不是直接测长度，而是精确测角。许多光学量都可以通过角度关系换算得到，例如：

$$
d\\sin\\theta = k\\lambda
$$

和

$$
n = \\frac{\\sin\\left(\\frac{A + \\delta_{\\min}}{2}\\right)}{\\sin\\left(\\frac{A}{2}\\right)}
$$"""


def _knowledge_answer(prompt):
    matches = search_knowledge(prompt, limit=2)
    if not matches:
        fallback = suggest_default_entry(prompt)
        if fallback:
            matches = [fallback]
    if not matches:
        return None

    primary = matches[0]
    answer = primary["answer"]
    related = [
        match["title"]
        for match in matches[1:]
        if match["score"] >= max(20, primary["score"] * 0.55)
    ]

    if related:
        answer += "\n\n**相关内容**\n" + "\n".join(f"- {title}" for title in related)

    answer += f"\n\n**资料来源**：{primary['source']}"
    return answer


def _select_answer(prompt):
    prompt = (prompt or "").strip()

    knowledge_answer = _knowledge_answer(prompt)
    if knowledge_answer:
        return knowledge_answer

    if _has_any(prompt, ["目的", "意义", "要求", "掌握什么", "学习目标"]):
        return _purpose_answer()
    if _has_any(prompt, ["步骤", "流程", "怎么做", "基本步骤", "操作"]):
        return _basic_steps_answer()
    if _has_any(prompt, ["读数", "游标", "主刻度", "角度"]):
        return _reading_answer()
    if _has_any(prompt, ["棱镜", "折射率", "最小偏向角", "顶角"]):
        return _prism_answer()
    if _has_any(prompt, ["光栅", "光栅常数", "衍射", "波长", "谱线"]):
        return _grating_answer()
    if _has_any(prompt, ["误差", "精度", "不确定度", "注意事项", "注意"]):
        return _error_answer()
    if _has_any(prompt, ["计算", "数据", "公式", "处理", "报告"]):
        return _calculation_answer()
    if _has_any(prompt, ["是什么", "用途", "作用", "介绍"]):
        return _intro_answer()

    return """**可以继续提问**

我可以围绕分光计实验回答这些内容：

1. 仪器调节：物座/载物台、望远镜、平行光管、如何调平。
2. 角度读数：主刻度和游标怎么读、双游标怎么取平均。
3. 棱镜实验：顶角、最小偏向角、折射率计算。
4. 光栅实验：衍射角、波长、光栅常数计算。
5. 误差分析：误差来源、不确定度、实验报告写法。

如果你有原始数据，也可以直接发读数，我会按表格和公式帮你计算。"""


def stream_qianfan_model(prompt, history=None, is_voice=False):
    if history is None:
        history = []

    try:
        if is_llm_configured():
            emitted_llm_text = False
            try:
                for chunk in _stream_llm_response(prompt, history=history, is_voice=is_voice):
                    if chunk:
                        emitted_llm_text = True
                        yield chunk
                if emitted_llm_text:
                    yield "[DONE]"
                    return
            except Exception:
                if emitted_llm_text:
                    yield "\n\n（大模型连接中断，以上回答可能不完整。）"
                    yield "[DONE]"
                    return

        response = _voice_answer(prompt) if is_voice else _select_answer(prompt)
        if is_voice:
            response = _strip_for_voice(response)
        elif is_llm_configured():
            response = "**大模型暂不可用，已使用本地知识库回答。**\n\n" + response

        for char in response:
            time.sleep(0.01)
            yield char
        yield "[DONE]"
    except Exception as exc:
        yield f"[ERROR]问答模型输出失败: {exc}"
