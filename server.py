# -*- coding: utf-8 -*-
"""
用户可控上下文 Agent 原型 · 后端
零依赖：仅使用 Python 标准库。
启动：python server.py   然后浏览器打开 http://127.0.0.1:8765
"""
import json
import os
import re
import uuid
import html as html_mod
import urllib.request
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")
MEM_FILE = os.path.join(DATA_DIR, "memories.json")
SESSION_FILE = os.path.join(DATA_DIR, "session.json")
MODEL_CACHE_FILE = os.path.join(DATA_DIR, "models_cache.json")

os.makedirs(DATA_DIR, exist_ok=True)

DEFAULT_CONFIG = {
    "base_url": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
    "api_key": "",
    "model": "glm-4.7-flash",
    "temperature": 0.7,
    "budget": 8000,
    "system_prompt": "参考下方资料（如有）回答问题。",
    "session_enabled": False,      # 多轮会话历史默认关闭，由用户显式开启
    "session_rounds": 3            # 带入最近几轮问答
}

SESSION_MAX_KEEP = 20              # 会话文件最多保留的轮数，实际带入按 session_rounds 截断

# 两种预设回答模式，供前端一键切换
ANSWER_MODES = {
    "normal": "参考下方资料（如有）回答问题。",
    "strict": "你是一个严谨的助手。请严格依据下面提供的【上下文资料】回答问题；如果资料中没有依据，就明确说明不知道，不要编造。"
}

# ============ 可选模型清单（真实接口优先，内置清单兜底） ============
MODEL_CATALOG = [
    # id, 中文说明, 上下文
    ("glm-5.4", "最新旗舰 · Loop Transformer 架构，原生图像/视频/文件多模态，泛 Coding 强", "1M 上下文 / 128K 输出"),
    ("glm-5.3-flashx-legal", "面向法律检索、合同审查与文书起草优化", "1M 上下文"),
    ("glm-5.3-flashx", "GLM-5.3-Flash 的加速版，推理速度更快", "1M 上下文"),
    ("glm-5.3-flash", "普惠前沿多模态模型，原生理解图片视频、快且省（本项目默认）", "1M 上下文 / 128K 输出"),
    ("glm-5.3", "编程与智能体能力强，长程任务、复杂环境表现更好", "1M 上下文 / 128K 输出"),
    ("glm-5.2", "编码、推理、智能体与长文写作", "1M 上下文"),
    ("glm-5.1", "GLM-5 系列进阶版", "32K 以上分段计费"),
    ("glm-5-turbo", "GLM-5 快速版", "32K 以上分段计费"),
    ("glm-5", "GLM-5 基础版，通用对话与低成本任务", "32K 以上分段计费"),
    ("glm-4.7", "上一代主力模型，稳定通用", "200K 上下文"),
    ("glm-4.6", "上一代通用模型", "200K 上下文"),
    ("glm-4.5", "早期 GLM-4.5", "128K 上下文"),
    ("glm-4.5-air", "GLM-4.5 轻量版", "128K 上下文"),
]
MODEL_NOTES = {mid: {"note": note, "ctx": ctx} for mid, note, ctx in MODEL_CATALOG}
MODEL_CACHE_TTL = 6 * 3600        # 实时清单缓存 6 小时，点「刷新列表」可强制拉取


# ============ 服务商（多模型厂商接入） ============
# 预设只提供端点与示例模型，API Key 由用户自己填
PROVIDER_PRESETS = [
    {"key": "zhipu", "name": "智谱 GLM", "base_url": "https://open.bigmodel.cn/api/paas/v4/chat/completions",
     "models_endpoint": "https://open.bigmodel.cn/api/paas/v4/models", "sample_model": "glm-5.3-flash",
     "note": "默认服务商，支持 Function Calling 与流式"},
    {"key": "deepseek", "name": "DeepSeek", "base_url": "https://api.deepseek.com/v1/chat/completions",
     "models_endpoint": "https://api.deepseek.com/models", "sample_model": "deepseek-v4-flash",
     "note": "OpenAI 兼容；GET /models 返回 deepseek-flash、deepseek-v4-pro 等"},
    {"key": "moonshot", "name": "Moonshot Kimi", "base_url": "https://api.moonshot.cn/v1/chat/completions",
     "models_endpoint": "https://api.moonshot.cn/v1/models", "sample_model": "kimi-k3",
     "note": "OpenAI 兼容；K3 系列支持 reasoning_effort"},
    {"key": "dashscope", "name": "阿里百炼（通义）", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
     "models_endpoint": "https://dashscope.aliyuncs.com/compatible-mode/v1/models", "sample_model": "qwen-plus",
     "note": "DashScope OpenAI 兼容模式；若无模型列表接口，手动填模型名即可"},
    {"key": "custom", "name": "自定义 OpenAI 兼容", "base_url": "", "models_endpoint": "",
     "sample_model": "", "note": "任何兼容 /chat/completions 的端点，自己填地址与模型名"},
]
PRESET_MAP = {p["key"]: p for p in PROVIDER_PRESETS}


def _preset_for_url(url):
    u = str(url or "")
    for p in PROVIDER_PRESETS:
        if p["base_url"] and p["key"] != "custom" and p["base_url"].split("/")[2] in u:
            return p["key"]
    return "custom"


# 环境变量里的 Key 优先级高于配置文件，且不落盘（避免明文 Key 进入 data/ 与 git）
ENV_KEY_NAMES = ("CONTEXT_AGENT_API_KEY", "ZHIPU_API_KEY", "OPENAI_API_KEY")


def as_bool(v):
    """前端偶尔会传字符串 "false"，bool("false") 会误判成 True。"""
    if isinstance(v, str):
        return v.strip().lower() not in ("", "false", "0", "no", "off", "null")
    return bool(v)


def _env_api_key():
    for name in ENV_KEY_NAMES:
        v = os.environ.get(name, "").strip()
        if v:
            return v
    return ""


def load_config():
    """读取配置；设置了环境变量时用环境变量覆盖当前生效的 api_key（不写文件）。"""
    cfg = load_json(CONFIG_FILE, DEFAULT_CONFIG)
    if not isinstance(cfg, dict):
        cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    env_key = _env_api_key()
    if env_key:
        cfg["api_key"] = env_key
        pid = cfg.get("active_provider_id")
        for p in (cfg.get("providers") or []):
            if isinstance(p, dict) and p.get("id") == pid:
                p["api_key"] = env_key
    return cfg


def save_config(cfg):
    """写回配置；密钥来自环境变量时，文件中的 Key 字段保持原值，不把环境变量落盘。"""
    out = dict(cfg)
    if _env_api_key():
        raw = load_json(CONFIG_FILE, DEFAULT_CONFIG)
        if not isinstance(raw, dict):
            raw = {}
        out["api_key"] = str(raw.get("api_key") or "")
        raw_keys = {p.get("id"): p.get("api_key", "")
                    for p in (raw.get("providers") or []) if isinstance(p, dict)}
        out["providers"] = [dict(p, api_key=str(raw_keys.get(p.get("id"), "") or ""))
                            if isinstance(p, dict) else p
                            for p in (out.get("providers") or [])]
    save_json(CONFIG_FILE, out)


def normalize_providers(cfg):
    """旧配置一次性迁移为服务商列表；返回更新后的配置（可能落盘）。"""
    providers = cfg.get("providers")
    if not isinstance(providers, list) or not providers:
        key = str(cfg.get("api_key") or "")
        preset = _preset_for_url(cfg.get("base_url"))
        p = dict(PRESET_MAP[preset])
        providers = [{"id": preset, "preset": preset, "name": p["name"],
                      "base_url": str(cfg.get("base_url") or p["base_url"]),
                      "api_key": key,
                      "models_endpoint": p["models_endpoint"],
                      "sample_model": p["sample_model"],
                      "last_model": str(cfg.get("model") or p["sample_model"]),
                      "note": p["note"]}]
        cfg["providers"] = providers
        cfg["active_provider_id"] = preset
        save_config(cfg)
    else:
        providers = [dict(p) for p in providers if isinstance(p, dict)]
        cfg["providers"] = providers
    return cfg, providers


def active_provider(cfg, providers=None):
    providers = providers if providers is not None else (cfg.get("providers") or [])
    pid = str(cfg.get("active_provider_id") or "")
    return next((p for p in providers if p.get("id") == pid), providers[0] if providers else {})


def apply_provider(cfg, pid, providers=None):
    """把某个服务商的端点/Key 写成当前生效配置（调用链无需改动）。"""
    providers = providers if providers is not None else (cfg.get("providers") or [])
    p = next((x for x in providers if x.get("id") == str(pid)), None)
    if p is None:
        return cfg, None
    cfg["base_url"] = str(p.get("base_url") or "")
    cfg["api_key"] = str(p.get("api_key") or "")
    cfg["active_provider_id"] = p["id"]
    model = str(p.get("last_model") or p.get("sample_model") or cfg.get("model") or "")
    if model:
        cfg["model"] = model
    cfg["providers"] = providers
    save_config(cfg)
    return cfg, p


def public_providers(cfg, providers=None):
    """给界面的服务商列表：Key 一律脱敏，不返回明文。"""
    providers = providers if providers is not None else (cfg.get("providers") or [])
    cur = active_provider(cfg, providers).get("id")
    out = []
    for p in providers:
        key = str(p.get("api_key") or "")
        masked = (key[:6] + "••••" + key[-4:]) if len(key) > 10 else ("已填写" if key else "")
        out.append({"id": p.get("id"), "preset": p.get("preset", "custom"),
                    "name": p.get("name") or p.get("id"),
                    "base_url": p.get("base_url", ""), "models_endpoint": p.get("models_endpoint", ""),
                    "sample_model": p.get("sample_model", ""), "last_model": p.get("last_model", ""),
                    "note": p.get("note", ""), "key_masked": masked, "has_key": bool(key),
                    "active": p.get("id") == cur})
    return out


def public_config(cfg, providers=None):
    """GET /api/config 返回的配置：不含任何明文 Key。"""
    out = dict(cfg)
    out["api_key"] = ""
    out["providers"] = public_providers(cfg, providers)
    return out


def _models_endpoint(base_url):
    base = str(base_url or "").strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base[:-len("/chat/completions")] + "/models"
    if base.endswith("/v1"):
        return base + "/models"
    if base:
        return base.rstrip("/") + "/v1/models" if "/v1/" not in base else base.split("/v1/")[0] + "/v1/models"
    return ""


def fetch_live_models(key, url):
    """GET /models 拉取真实可用模型；失败返回 (None, 错误文本)。"""
    key, url = str(key or "").strip(), str(url or "").strip()
    if not key:
        return None, "还没有填 API Key"
    if not url.startswith("http"):
        return None, "模型列表地址不是合法 http(s) 地址"
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
        ids, created = [], {}
        for x in (data.get("data") or []):
            if isinstance(x, dict) and x.get("id"):
                mid = str(x["id"])
                ids.append(mid)
                created[mid] = int(x.get("created") or 0)
        return ({"ids": ids, "created": created, "endpoint": url}, None) if ids else (None, "接口返回了空的模型列表")
    except urllib.error.HTTPError as e:
        return None, "HTTP %s（可能是 Key 无效或端点不对）" % e.code
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:120])


def model_list(config, refresh=False):
    """返回当前服务商的可选模型清单；缓存按服务商端点隔离。"""
    cfg, providers = normalize_providers(config)
    p = active_provider(cfg, providers)
    endpoint = str(p.get("models_endpoint") or _models_endpoint(cfg.get("base_url")) or "")
    all_cache = load_json(MODEL_CACHE_FILE, {})
    if not isinstance(all_cache, dict):
        all_cache = {}
    if all_cache.get("ids"):        # 兼容上一版单服务商缓存结构
        all_cache = {all_cache.get("endpoint") or endpoint: all_cache}
    cache = all_cache.get(endpoint) or {}
    age_ok = False
    try:
        age_ok = (datetime.now().timestamp() - float(cache.get("ts") or 0)) < MODEL_CACHE_TTL
    except (ValueError, TypeError):
        pass
    live, live_err = None, None
    if (refresh or not age_ok or not cache.get("ids")) and endpoint:
        live, live_err = fetch_live_models(cfg.get("api_key"), endpoint)
        if live:
            cache = {"ids": live["ids"], "created": live["created"], "endpoint": endpoint,
                     "ts": datetime.now().timestamp(),
                     "updated_at": datetime.now().isoformat(timespec="seconds")}
            all_cache[endpoint] = cache
            save_json(MODEL_CACHE_FILE, all_cache)
    source = "live" if live else ("cache" if cache.get("ids") else "catalog")
    # 兜底清单只给智谱预设；其他服务商用自己的示例模型，避免 GLM 串到别家下拉里
    fallback = [x[0] for x in MODEL_CATALOG] if p.get("preset") == "zhipu" else []
    for extra in ([p.get("sample_model")] if p.get("sample_model") else []) + \
                 list(cfg.get("custom_models") or []) + [cfg.get("model", "")]:
        extra = str(extra or "").strip()
        if extra and extra not in fallback:
            fallback.append(extra)
    ids = list(cache.get("ids") or fallback)
    created = cache.get("created") or {}
    ids.sort(key=lambda x: -int(created.get(x) or 0))
    current = str(cfg.get("model") or "")
    custom = set(str(x) for x in (cfg.get("custom_models") or []))
    models = []
    for mid in ids:
        info = MODEL_NOTES.get(mid, {})
        models.append({
            "id": mid,
            "note": info.get("note") or ("自定义模型" if mid in custom else "该服务商返回的模型，以官方文档为准"),
            "ctx": info.get("ctx") or "以接口文档为准",
            "current": mid == current, "custom": mid in custom,
            "created": int(created.get(mid) or 0)
        })
    return {"models": models, "model_source": source,
            "model_updated": cache.get("updated_at") or "",
            "model_endpoint": endpoint, "model_count": len(models),
            "model_error": live_err if (refresh and not live and endpoint) else "",
            "provider_id": p.get("id"), "provider_name": p.get("name"),
            "provider_preset": p.get("preset", "custom")}

# ============ 工具（Function Calling）============

# 暴露给模型的工具清单，OpenAI/智谱兼容格式
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "【专用工具·天气】查询某个城市未来几天的天气预报，返回结构化、准确的温度/天气/降雨概率。当用户询问天气、气温、冷热、下雨、穿衣建议等与天气相关的问题时，必须优先调用此工具，不要用 fetch_url 替代，也不要凭记忆编造。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名称，中文或英文均可，例如：北京、上海、Hangzhou。必填。"},
                    "days": {"type": "integer", "description": "想查询几天的预报，1到7，默认3。选填。"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "【专用工具·找网址】用关键词搜索网页，返回候选标题、网址、摘要，并标注是否为官方/政府来源。当需要实时或外部信息、但你不知道具体网址时，必须先调用本工具找候选，再用 fetch_url 抓其中一个正文；绝对不要凭记忆拼造网址。适用：开放时间、票价、预约方式、新闻、政策、某机构最新动态等易变事实。注意：稳定常识或介绍类问题（如「某地有什么好玩的」「解释某个概念」）不需要联网，直接回答即可。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词，尽量包含主体+要查的事实，例如「上海迪士尼 开放时间 预约」。必填。"},
                    "limit": {"type": "integer", "description": "返回几条候选，1到10，默认6。选填。"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "【通用工具·兜底】抓取指定网址并返回正文文本。用于两种情况：用户直接给出了网址；或已通过 search_web 拿到候选网址后，抓取其中一个。选择规则：天气类问题用 get_weather；不知道网址但需要实时信息时先用 search_web；其余再用本工具。优先选择官网、政府域名或官方公众号文章；百科类站点反爬严重，不要作为首选来源。若结果里 quality 不为 good（low/empty/blocked/error），说明该页反爬、需 JS 渲染或无法访问，请换一个不同域名的候选源，不要在同一个站点反复更换网址。连续 2-3 次抓取失败后立即停止，基于已有信息如实回答，并说明该实时信息无法通过工具获取、建议用户以官方渠道为准。不要凭记忆编造实时数据。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "要抓取的完整网址，必须以 http:// 或 https:// 开头。必填。"},
                    "max_chars": {"type": "integer", "description": "最多返回多少字符的正文，1到8000，默认4000。选填。"}
                },
                "required": ["url"]
            }
        }
    }
]

# WMO 天气代码 → 中文
WMO = {
    0: "晴", 1: "大部晴朗", 2: "局部多云", 3: "阴",
    45: "雾", 48: "雾凇", 51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 71: "小雪", 73: "中雪", 75: "大雪",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨", 95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "强雷阵雨伴冰雹"
}


def http_json(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "context-agent/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_weather(city, days=3):
    """调用 open-meteo 免费天气 API（无需 key）"""
    try:
        days = max(1, min(7, int(days)))
    except (ValueError, TypeError):
        days = 3
    geo_url = "https://geocoding-api.open-meteo.com/v1/search?name=%s&count=1&language=zh&format=json" % urllib.parse.quote(str(city))
    geo = http_json(geo_url)
    results = geo.get("results") or []
    if not results:
        return {"ok": False, "error": "找不到城市：%s" % city}
    loc = results[0]
    lat, lon = loc["latitude"], loc["longitude"]
    fc_url = ("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
              "&daily=temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max"
              "&timezone=auto&forecast_days=%d" % (lat, lon, days))
    fc = http_json(fc_url)
    daily = fc.get("daily", {})
    out = {
        "ok": True,
        "city": loc.get("name", city),
        "country": loc.get("country", ""),
        "timezone": fc.get("timezone", ""),
        "forecast": []
    }
    times = daily.get("time", [])
    for i, t in enumerate(times):
        code = (daily.get("weather_code") or [None] * len(times))[i] if i < len(daily.get("weather_code", [])) else None
        out["forecast"].append({
            "date": t,
            "weather": WMO.get(code, "未知(code %s)" % code),
            "max_c": (daily.get("temperature_2m_max") or [None] * len(times))[i],
            "min_c": (daily.get("temperature_2m_min") or [None] * len(times))[i],
            "rain_prob": (daily.get("precipitation_probability_max") or [None] * len(times))[i]
        })
    return out


class _HTMLText(HTMLParser):
    """极简 HTML 正文提取器：跳过 script/style，收集可见文本。"""
    SKIP = ("script", "style", "noscript", "svg", "head", "textarea")

    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip > 0:
            self._skip -= 1

    def handle_data(self, data):
        if self._skip == 0:
            s = re.sub(r"\s+", " ", data).strip()
            if s:
                self.parts.append(s)


def _guess_encoding(raw, header=None):
    """从 Content-Type 或 HTML meta 猜编码。"""
    m = re.search(r"charset=([\w-]+)", header or "", re.I)
    if m:
        return m.group(1)
    m = re.search(br'charset=["\']?([\w-]+)', raw[:2048], re.I)
    if m:
        return m.group(1).decode("ascii", errors="ignore")
    return "utf-8"


# 页面反爬 / 需 JS 渲染的典型特征
BLOCK_HINTS = ("验证码", "请开启javascript", "访问验证", "captcha", "access denied",
               "403 forbidden", "安全验证", "人机验证", "请登录后查看",
               "您需要启用", "just a moment", "enable javascript")


def _host_of(url):
    try:
        return (urlparse(url).hostname or "").lower()
    except Exception:
        return ""


def _source_rank(url, title):
    """候选来源可信度打分：官方/政府优先，百科类降权。"""
    host = _host_of(url)
    t = title or ""
    score, tags = 0, []
    if host.endswith(".gov.cn") or ".gov.cn" in host or host.endswith(".gov"):
        score += 6
        tags.append("政府")
    if "官方" in t or "官网" in t or "official" in host:
        score += 4
        tags.append("官方")
    if any(k in host for k in ("baike.baidu.com", "wikipedia.org", "baike.", "wiki.")):
        score -= 8
        tags.append("百科")
    if any(k in host for k in ("zhihu.com", "csdn.net", "sohu.com", "163.com",
                               "toutiao.com", "baijiahao")):
        score -= 2
        tags.append("聚合内容")
    path = urlparse(url).path.strip("/")
    if not path:
        score += 1
    return score, tags


def search_web(query, limit=6):
    """【专用工具·找网址】免费无 key 的网页搜索（Bing RSS），返回候选标题/网址/摘要。"""
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "error": "搜索关键词不能为空"}
    try:
        limit = max(1, min(10, int(limit)))
    except (ValueError, TypeError):
        limit = 6
    fail_hint = ("搜索不可用。若用户给了网址可直接用 fetch_url；否则基于已有信息如实回答，"
                 "说明该实时信息无法通过工具获取、建议用户以官方渠道为准，不要编造。")
    url = "https://www.bing.com/search?q=%s&format=rss" % urllib.parse.quote(q)
    req = urllib.request.Request(url, headers={
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"
    })
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(500_000)
    except Exception as e:
        return {"ok": False, "error": "搜索服务不可用：%s: %s" % (type(e).__name__, str(e)),
                "hint": fail_hint}
    try:
        root = ET.fromstring(raw.decode("utf-8", errors="replace"))
    except Exception as e:
        return {"ok": False, "error": "搜索结果解析失败：%s" % e, "hint": fail_hint}

    items = []
    for it in root.findall(".//item"):
        def txt(tag):
            e = it.find(tag)
            return (e.text or "").strip() if e is not None else ""
        u = txt("link")
        if not u.startswith(("http://", "https://")):
            continue
        title = re.sub(r"\s+", " ", txt("title"))
        snip = re.sub(r"\s+", " ", txt("description"))
        if len(snip) > 220:
            snip = snip[:220] + "…"
        rank, tags = _source_rank(u, title)
        items.append({"title": title, "url": u, "snippet": snip, "rank": rank,
                      "source_tags": tags, "official": rank >= 4})
    items.sort(key=lambda x: -x["rank"])   # 稳定排序：同分保持搜索原序
    items = items[:limit]
    if not items:
        return {"ok": False, "error": "没有搜到候选结果", "hint": fail_hint}
    return {
        "ok": True, "query": q, "engine": "bing-rss", "count": len(items), "items": items,
        "hint": ("优先选 official=true 或 source_tags 含「政府/官方」的候选，用 fetch_url 抓其中一个正文；"
                 "百科类仅作背景参考。不要凭记忆拼造网址。")
    }


def fetch_url(url, max_chars=4000):
    """通用工具：抓取任意网页并提取正文文本。"""
    url = str(url).strip()
    if not url.startswith(("http://", "https://")):
        return {"ok": False, "error": "只支持 http:// 或 https:// 开头的网址：%s" % url}
    try:
        max_chars = max(1, min(8000, int(max_chars)))
    except (ValueError, TypeError):
        max_chars = 4000
    req = urllib.request.Request(url, headers={
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"
    })
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = resp.read(3_000_000)  # 最多读 3MB
            ctype = resp.headers.get("Content-Type", "")
            final_url = resp.geturl()
    except urllib.error.HTTPError as e:
        return {"ok": False, "quality": "error", "url": url,
                "error": "HTTP %s（可能是反爬或需要登录）" % e.code,
                "hint": "该页反爬或需要登录。请换一个不同域名的候选来源，不要在同站反复换网址。"}
    except Exception as e:
        return {"ok": False, "quality": "error", "url": url,
                "error": "%s: %s" % (type(e).__name__, str(e)),
                "hint": "该网址无法访问。请换一个不同域名的候选来源，或基于已有信息如实回答。"}

    enc = _guess_encoding(raw, ctype)
    try:
        text = raw.decode(enc, errors="replace")
    except LookupError:
        text = raw.decode("utf-8", errors="replace")

    # JSON 原样返回；HTML 走正文提取
    if "json" in ctype.lower() or text.lstrip().startswith(("{", "[")):
        content = text
    else:
        # 先剥掉 script/style/head/注释，避免 CSS/JS 混进正文
        cleaned = re.sub(r"(?is)<(script|style|head|noscript|svg|textarea)\b[^>]*>.*?</\1\s*>", " ", text)
        cleaned = re.sub(r"(?s)<!--.*?-->", " ", cleaned)
        parser = _HTMLText()
        try:
            parser.feed(cleaned)
        except Exception:
            pass
        content = "\n".join(parser.parts)

    content = html_mod.unescape(content).strip()
    head = content[:600].lower()
    blocked = any(h in head for h in BLOCK_HINTS)
    if not content:
        quality, note = "empty", "页面没有可提取的正文，可能被反爬或需要 JS 渲染"
    elif blocked:
        quality, note = "blocked", "命中反爬/验证页特征，正文不可用"
    elif len(content) < 200:
        quality, note = "low", "正文过短，疑似反爬、验证码或需要 JS 渲染"
    else:
        quality, note = "good", ""
    truncated = len(content) > max_chars
    if truncated:
        content = content[:max_chars] + "\n…（内容过长已截断）"
    out = {
        "ok": quality == "good",
        "url": url,
        "final_url": final_url,
        "content_type": ctype,
        "chars": len(content),
        "truncated": truncated,
        "quality": quality,
        "content": content or "（页面没有可提取的正文，可能被反爬或需要 JS 渲染）"
    }
    if quality != "good":
        out["error"] = note
        out["hint"] = ("该页不适合作为来源。请换一个不同域名的候选网址（优先官网/政府源），"
                       "不要在同一个站点反复更换网址。若连续多次失败，直接基于已有信息如实回答，"
                       "并说明该实时信息无法通过工具获取、建议用户以官方渠道为准。")
    return out


TOOL_FUNCS = {"get_weather": get_weather, "search_web": search_web, "fetch_url": fetch_url}


def execute_tool(name, arguments):
    fn = TOOL_FUNCS.get(name)
    if not fn:
        return {"ok": False, "error": "未知工具：%s" % name}
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
        return fn(**args)
    except Exception as e:
        return {"ok": False, "error": "工具执行失败：%s: %s" % (type(e).__name__, str(e))}

DEFAULT_MEMORIES = [
    {
        "id": "seed-1",
        "title": "我的写作偏好",
        "content": "用户偏好简洁、条理清晰的中文回答，不喜欢空话套话。",
        "layer": "system",
        "include": True,
        "pin": True,
        "tokens": 0,
        "tags": ["偏好"],
        "lifetime": "permanent",
        "created": "2026-01-01T00:00:00"
    },
    {
        "id": "seed-2",
        "title": "项目背景",
        "content": "正在做一个「用户可控上下文」的 Agent 原型，用本地 Python + 网页界面，模型走智谱 GLM 的 OpenAI 兼容接口。",
        "layer": "knowledge",
        "include": True,
        "pin": False,
        "tokens": 0,
        "tags": ["项目"],
        "lifetime": "permanent",
        "created": "2026-01-01T00:00:01"
    },
    {
        "id": "seed-3",
        "title": "昨天的闲聊",
        "content": "昨天随便聊了聊天气和晚饭吃什么，与当前任务无关。",
        "layer": "history",
        "include": False,
        "pin": False,
        "tokens": 0,
        "tags": ["闲聊"],
        "lifetime": "temporary",
        "created": "2026-01-01T00:00:02"
    },
    {
        "id": "seed-4",
        "title": "一条过期信息",
        "content": "上周说要改用另一个模型，但后来决定不变。这条已过期。",
        "layer": "note",
        "include": False,
        "pin": False,
        "tokens": 0,
        "tags": ["决策"],
        "lifetime": "temporary",
        "created": "2026-01-01T00:00:03"
    }
]

LAYER_LABELS = {
    "system": "常驻指令",
    "knowledge": "项目知识",
    "history": "历史会话",
    "note": "临时笔记"
}


def load_json(path, default):
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(default, f, ensure_ascii=False, indent=2)
        return json.loads(json.dumps(default))
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return json.loads(json.dumps(default))


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def estimate_tokens(text):
    """粗略估算 token：中文约 1.5 token/字，英文约 0.3 token/字符。原型够用。"""
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text))
    other = len(text) - cjk
    return int(round(cjk * 1.5 + other * 0.3))


# ---------- 密钥脱敏 ----------
# 写回记忆前把敏感串打码，避免 key / token / 私钥被存进记忆池后喂给模型。
_SENSITIVE_PATTERNS = [
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("ZHIPU_KEY", re.compile(r"\b[0-9a-fA-F]{16,}\.[A-Za-z0-9]{16,}\b")),
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("BEARER", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{12,}")),
    ("AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
]


def sanitize_text(text, extra_secrets=None):
    """把文本里的敏感串替换为 [已脱敏:类型]；返回 (打码后文本, 命中类型列表)。"""
    if not text:
        return text, []
    out = text
    hits = []
    for label, pat in _SENSITIVE_PATTERNS:
        if pat.search(out):
            out = pat.sub("[已脱敏:%s]" % label, out)
            hits.append(label)
    # 额外精确匹配：把配置里真实的 api_key 直接抹掉（防止自定义格式漏网）
    for secret in (extra_secrets or []):
        if secret and len(secret) >= 8 and secret in out:
            out = out.replace(secret, "[已脱敏:API_KEY]")
            if "API_KEY" not in hits:
                hits.append("API_KEY")
    return out, hits


def _cfg_secrets():
    """从配置中取出需要精确脱敏的值（当前 Key + 所有服务商的 Key）。"""
    cfg = load_config()
    keys = [str(cfg.get("api_key") or "")]
    for p in (cfg.get("providers") or []):
        if isinstance(p, dict):
            keys.append(str(p.get("api_key") or ""))
    return [k for k in keys if k]


# ---------- 字段规范化（兼容旧数据） ----------
LIFETIME_DEFAULT = "permanent"   # 旧记忆没有该字段时，按永久处理
TEMP_TTL_DAYS = 30               # 暂时记忆超过这个天数标为“可清理”（不自动删）


def _parse_dt(s):
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def normalize_memory(m):
    """给旧记忆补齐 tags / lifetime / summary 等字段，并计算 expired 标记。"""
    m.setdefault("tags", [])
    if not isinstance(m.get("tags"), list):
        m["tags"] = []
    lt = m.get("lifetime")
    if lt not in ("permanent", "temporary"):
        m["lifetime"] = LIFETIME_DEFAULT
    if not m.get("created"):
        m["created"] = datetime.now().isoformat(timespec="seconds")
    # 旧版手动保存的标题是「问答 2026/12/17 20:12:36」这种时间戳，自动改成问题开头
    title = str(m.get("title") or "")
    if re.match(r"^问答\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}", title):
        qa = re.match(r"^问：([\s\S]*?)\n答：", str(m.get("content") or ""))
        if qa:
            m["title"] = "问答：" + _short_title(qa.group(1))
    # 旧记忆没有提要字段：自动补一份本地抽取式提要，让新旧条目的能力一致。
    # 注意只补提要、不改 use_summary，避免悄悄改变用户原本「用全文进上下文」的选择。
    m.setdefault("summary", "")
    if not isinstance(m.get("summary"), str):
        m["summary"] = ""
    if not m["summary"].strip() and str(m.get("content") or "").strip():
        raw = str(m["content"])
        qa = re.match(r"^问：([\s\S]*?)\n答：([\s\S]*)$", raw)
        m["summary"] = extract_summary(qa.group(1), qa.group(2)) if qa else extract_summary("", raw)
    m["use_summary"] = bool(m.get("use_summary")) and bool(m["summary"])
    m["archived"] = bool(m.get("archived", False))   # 归档：不进检索、不进上下文，可恢复
    # 过期只标记、不删除
    m["expired"] = False
    if m["lifetime"] == "temporary":
        dt = _parse_dt(m["created"])
        if dt and datetime.now() - dt > timedelta(days=TEMP_TTL_DAYS):
            m["expired"] = True
    return m


def memory_body(m):
    """实际进入上下文的文本：用户选了提要且提要非空时用提要，否则用全文。"""
    if m.get("use_summary") and m.get("summary"):
        return m["summary"]
    return m.get("content") or ""


def sanitize_tags(value):
    """把 tags 输入规范成字符串数组：接受数组或逗号分隔字符串。"""
    if isinstance(value, list):
        tags = [str(t).strip() for t in value]
    elif isinstance(value, str):
        tags = [t.strip() for t in re.split(r"[,，\s]+", value)]
    else:
        tags = []
    seen, out = set(), []
    for t in tags:
        t = t.lstrip("#").strip()[:24]
        if t and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:12]


# 内容提要以外的原文一律完整保留，不截断
SUMMARY_MAX_CHARS = 300          # 本地抽取式提要的目标长度
AI_SUMMARY_INPUT_MAX = 12000     # AI 生成提要时送进模型的原文上限（防止单次请求过大）


def _short_title(text, maxlen=24):
    """用问题开头做标题，方便在记忆池里辨认。"""
    s = re.sub(r"\s+", " ", str(text or "").strip())
    return s if len(s) <= maxlen else s[:maxlen] + "…"


def extract_summary(question, answer, limit=SUMMARY_MAX_CHARS):
    """本地抽取式提要：优先取标题/列表/引用的要点，否则按句提取。零额外模型调用。"""
    q = re.sub(r"\s+", " ", str(question or "").strip())
    if len(q) > 80:
        q = q[:80] + "…"
    a = str(answer or "")
    picks = []
    for line in a.splitlines():
        line = line.strip()
        if re.match(r"^(#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s?)", line):
            picks.append(re.sub(r"^(#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s?)", "", line).strip())
    if picks:
        body = "；".join(p for p in picks if p)
    else:
        sents = [s.strip() for s in re.split(r"(?<=[。！？!?；;])\s*|\n+", a) if s.strip()]
        body = " ".join(sents)
    parts = []
    if q:
        parts.append("问：" + q)
    if body:
        parts.append("要点：" + body)
    text = "\n".join(parts) if parts else a[:limit]
    return text if len(text) <= limit else text[:limit - 1] + "…"


# ---------- 检索、筛选与容量统计（本地，零模型调用） ----------
def _search_tokens(text):
    """中文按相邻二字切分，英文按单词切分，作为本地检索的词项。"""
    s = str(text or "").lower()
    out = set(re.findall(r"[a-z0-9]{2,}", s))
    for seg in re.findall(r"[\u4e00-\u9fff]+", s):
        if len(seg) == 1:
            out.add(seg)
        else:
            for i in range(len(seg) - 1):
                out.add(seg[i:i + 2])
    return out


def relevance_score(m, question, q_tokens=None):
    """标题/标签/提要/全文加权匹配，归一到 0~100。"""
    qt = q_tokens if q_tokens is not None else _search_tokens(question)
    if not qt:
        return 0
    fields = (
        (m.get("title", ""), 3.0),
        (" ".join(m.get("tags") or []), 2.0),
        (m.get("summary", ""), 1.5),
        (m.get("content", ""), 0.5),
    )
    score = 0.0
    for text, weight in fields:
        ft = _search_tokens(text)
        if ft:
            score += weight * len(qt & ft) / len(qt)
    return int(round(min(100.0, score / 7.0 * 100.0)))


def recommend_memories(mems, question, top_k=8):
    """按问题本地召回候选；归档项不参与。返回带相关度的精简条目。"""
    qt = _search_tokens(question)
    if not qt:
        return []
    scored = []
    for m in mems:
        if m.get("archived"):
            continue
        s = relevance_score(m, question, qt)
        if s > 0:
            scored.append((s, m))
    scored.sort(key=lambda x: (-x[0], not x[1].get("include", False), str(x[1].get("title", ""))))
    out = []
    for s, m in scored[:top_k]:
        out.append({
            "id": m["id"], "title": m.get("title", "未命名"), "score": s,
            "tokens": m.get("tokens", 0), "include": bool(m.get("include")),
            "layer": m.get("layer"), "layer_label": LAYER_LABELS.get(m.get("layer"), m.get("layer")),
            "expired": bool(m.get("expired")), "lifetime": m.get("lifetime")
        })
    return out


def pool_stats(mems):
    active = [m for m in mems if not m.get("archived")]
    included = [m for m in active if m.get("include")]
    return {
        "total": len(mems),
        "active": len(active),
        "archived": len(mems) - len(active),
        "included": len(included),
        "expired": len([m for m in active if m.get("expired")]),
        "total_tokens": sum(int(m.get("tokens") or 0) for m in active),
        "included_tokens": sum(int(m.get("tokens") or 0) for m in included),
        "by_layer": {k: len([m for m in active if m.get("layer") == k]) for k in LAYER_LABELS}
    }


def select_memories(mems, q="", view="all", sort="recent"):
    """按搜索词/视图筛选并排序。归档项默认从普通视图排除。"""
    out = [m for m in mems if not m.get("archived")] if view != "archived" else [m for m in mems if m.get("archived")]
    if view == "included":
        out = [m for m in out if m.get("include")]
    elif view == "excluded":
        out = [m for m in out if not m.get("include")]
    elif view == "expired":
        out = [m for m in out if m.get("expired")]
    q = str(q or "").strip().lower()
    if q:
        out = [m for m in out if q in " ".join(str(m.get(k) or "") for k in
               ("title", "content", "summary")).lower()
               or q in " ".join(m.get("tags") or []).lower()]
    if sort == "tokens":
        out.sort(key=lambda m: -int(m.get("tokens") or 0))
    elif sort == "title":
        out.sort(key=lambda m: str(m.get("title") or ""))
    else:  # recent：最近创建在前
        out.sort(key=lambda m: str(m.get("created") or ""), reverse=True)
    return out


def append_memory(data, default_lifetime="permanent"):
    """向记忆池追加一条记忆，写入前脱敏。返回 (item, 命中的敏感类型)。"""
    mems = load_json(MEM_FILE, DEFAULT_MEMORIES)
    secrets = _cfg_secrets()
    clean_title, _ = sanitize_text(str(data.get("title") or "未命名"), secrets)
    clean, hits = sanitize_text(str(data.get("content") or ""), secrets)
    clean_summary, summary_hits = sanitize_text(str(data.get("summary") or ""), secrets)
    for h in summary_hits:
        if h not in hits:
            hits.append(h)
    lt = data.get("lifetime", default_lifetime)
    if lt not in ("permanent", "temporary"):
        lt = default_lifetime
    item = {
        "id": uuid.uuid4().hex[:12],
        "title": clean_title or "未命名",
        "content": clean,               # 全文，永不截断
        "summary": clean_summary,       # 可编辑提要；为空则退回用全文
        "use_summary": bool(data.get("use_summary", False)),
        "layer": data.get("layer", "note"),
        "include": bool(data.get("include", True)),
        "pin": bool(data.get("pin", False)),
        "tokens": estimate_tokens(clean),
        "tags": sanitize_tags(data.get("tags", [])),
        "lifetime": lt,
        "created": datetime.now().isoformat(timespec="seconds"),
        "archived": bool(data.get("archived", False))
    }
    normalize_memory(item)
    mems.append(item)
    save_json(MEM_FILE, mems)
    return item, hits


def refresh_tokens(memories):
    for m in memories:
        normalize_memory(m)
        m["tokens"] = estimate_tokens(memory_body(m))       # 进入上下文的估算成本
        m["raw_tokens"] = estimate_tokens(m.get("content", ""))
    return memories


# ---------- 多轮会话：话题块（把相关几轮合并为一个） ----------
SESSION_MERGE_MAX = 10             # 一次最多合并多少轮
SUMMARY_GROUP_MAX = 600            # 话题块提要长度上限（全文永不截断，只是提要可截）


def _merged_rounds(item):
    """把一个条目展开成最原始的轮次列表（普通轮=1 轮，合并块=N 轮）。
    每轮都带上自己的 include，避免合并→拆开后逐条勾选被压平。"""
    if item.get("type") == "merged":
        return [{"question": str(r.get("question") or ""),
                 "answer": str(r.get("answer") or ""),
                 "ts": str(r.get("ts") or ""),
                 "include": bool(r.get("include", item.get("include", True)))}
                for r in (item.get("rounds") or []) if isinstance(r, dict)]
    return [{"question": str(item.get("question") or ""),
             "answer": str(item.get("answer") or ""),
             "ts": str(item.get("ts") or ""),
             "include": bool(item.get("include", True))}]


def _merged_pair(item):
    """合并块在 context 里只占一对 user/assistant 消息。

    用提要时：问题=话题说明，回答=提要；
    用全文时：问题=该话题下的多轮提问，回答=按顺序排列的多轮问答全文。
    """
    rounds = item.get("rounds") or []
    topic = str(item.get("topic") or "未命名话题")
    n = len(rounds)
    if item.get("use_summary") and str(item.get("summary") or "").strip():
        return ("【话题·%s】已合并同一话题下 %d 轮对话，以下是内容提要" % (topic, n),
                str(item["summary"]))
    q_lines = "\n".join("%d. %s" % (i + 1, r.get("question", "")) for i, r in enumerate(rounds))
    a_parts = ["【第 %d 轮】问：%s\n答：%s" % (i + 1, r.get("question", ""), r.get("answer", ""))
               for i, r in enumerate(rounds)]
    return ("【话题·%s】以下是同一话题下连续 %d 轮提问，请结合下方完整回答一并参考：\n%s"
            % (topic, n, q_lines), "\n\n".join(a_parts))


def normalize_session(items):
    """兼容旧数据：补 id、修正合并块字段。返回 (items, changed)。"""
    out, changed, seen = [], False, set()
    for it in items:
        if not isinstance(it, dict):
            changed = True
            continue
        n = dict(it)
        sid = str(n.get("id") or "")
        if not sid or sid in seen:
            sid = uuid.uuid4().hex[:12]
            changed = True
        seen.add(sid)
        n["id"] = sid
        if n.get("type") == "merged":
            if not isinstance(n.get("rounds"), list):
                n["rounds"] = []
                changed = True
            n["rounds"] = [r for r in n["rounds"] if isinstance(r, dict)]
            n["merged_count"] = len(n["rounds"])
            n["topic"] = str(n.get("topic") or "未命名话题")
            n["summary"] = str(n.get("summary") or "")
            n["use_summary"] = bool(n.get("use_summary"))
            n["question"], n["answer"] = _merged_pair(n)
        else:
            n["type"] = "round"
            n.setdefault("question", "")
            n.setdefault("answer", "")
            n.setdefault("ts", "")
        # 是否带入 context 由用户逐条勾选；旧数据缺字段一律视为「带入」
        n["include"] = bool(n.get("include", True))
        out.append(n)
    return out, changed


def load_session():
    """读取会话历史并做一次性结构迁移。"""
    items = load_json(SESSION_FILE, [])
    if not isinstance(items, list):
        items = []
    items, changed = normalize_session(items)
    if changed:
        save_json(SESSION_FILE, items)
    return items


def session_state(config):
    """返回多轮会话历史状态；items 按配置轮数截断，all 为全量条目供界面管理。"""
    cfg_rounds = config.get("session_rounds", 3)
    try:
        rounds = max(0, min(10, int(cfg_rounds)))
    except (ValueError, TypeError):
        rounds = 3
    items = load_session()
    active = items[-rounds:] if rounds else []
    # 窗口内还要再看用户逐条勾选，才真正进入 context
    selected = [x for x in active if x.get("include", True)]
    return {
        "enabled": bool(config.get("session_enabled", False)),
        "rounds": rounds,
        "items": active,
        "selected": selected,
        "selected_ids": [x["id"] for x in selected],
        "window_ids": [x["id"] for x in active],
        "all": items,
        "total": len(items),
        "merged_count": sum(1 for x in items if x.get("type") == "merged"),
        "excluded_count": sum(1 for x in items if not x.get("include", True))
    }


def session_history(config):
    """实际要带入 messages 的历史轮次；需开关开启 + 在轮数窗口内 + 用户逐条勾选。
    合并块按当前提要/全文设置展开。"""
    st = session_state(config)
    if not st["enabled"]:
        return []
    out = []
    for h in st["selected"]:
        if h.get("type") == "merged":
            q, a = _merged_pair(h)
            out.append({"question": q, "answer": a, "type": "merged", "topic": h.get("topic"),
                        "use_summary": bool(h.get("use_summary")),
                        "rounds": len(h.get("rounds") or [])})
        else:
            out.append({"question": h.get("question", ""), "answer": h.get("answer", ""), "type": "round"})
    return out


def budget_warning(stats, over):
    """把降级和超预算情况拼成人话。"""
    parts = []
    dg = stats.get("downgraded") or []
    if dg:
        saved = sum(int(x.get("saved_tokens") or 0) for x in dg)
        parts.append("已自动把 %d 条全文临时降级为提要，省下约 %d tok（未改变你的勾选）" % (len(dg), saved))
    if stats.get("history_rounds"):
        extra = ("，其中 %d 个话题块" % stats["history_groups"]) if stats.get("history_groups") else ""
        parts.append("带入 %d 轮会话历史（约 %d tok%s）" % (stats["history_rounds"], stats.get("history_tokens", 0), extra))
    if over:
        parts.append("仍超出 token 预算，建议取消勾选一些条目")
    return "；".join(parts)


def record_session(question, answer):
    """记录一轮成功问答，超出上限时淘汰最旧的。"""
    items = load_session()
    items.append({"id": uuid.uuid4().hex[:12], "type": "round",
                  "question": str(question or ""), "answer": str(answer or ""),
                  "include": True,
                  "ts": datetime.now().isoformat(timespec="seconds")})
    save_json(SESSION_FILE, items[-SESSION_MAX_KEEP:])
    return len(items[-SESSION_MAX_KEEP:])


def local_group_summary(rounds):
    """免费兜底：逐轮抽取要点（不做融合，零模型调用）。"""
    parts = ["【%d】%s" % (k + 1, extract_summary(r.get("question", ""), r.get("answer", ""), 160))
             for k, r in enumerate(rounds)]
    text = "\n".join(parts)
    return text if len(text) <= SUMMARY_GROUP_MAX else text[:SUMMARY_GROUP_MAX - 1] + "…"


def session_full_text(item):
    """话题块的全部轮次原文，供模型读。"""
    return "\n\n".join("【第 %d 轮】问：%s\n答：%s"
                       % (k + 1, r.get("question", ""), r.get("answer", ""))
                       for k, r in enumerate(item.get("rounds") or []))


def ai_integrate_summary(text, config):
    """把多轮问答融合成一段连贯提要（用用户自己的 key，显式点击才调用）。"""
    raw = str(text or "")[:AI_SUMMARY_INPUT_MAX]
    prompt = ("你是严谨的对话整理助手。下面是同一话题下连续多轮问答的全文。"
              "请把它们融合成一段连贯的内容提要：按主题归纳，合并重复信息，"
              "保留关键事实、数字、地名、推荐项与结论；不要按轮次逐条罗列，"
              "不要出现「第1轮/第2轮」这类字样，不要添加原文没有的信息。只输出提要正文。")
    resp = call_model([{"role": "system", "content": prompt},
                       {"role": "user", "content": raw}], config)
    if not resp.get("ok"):
        return None, resp.get("error", "生成整合提要失败"), {}
    summary = str(resp.get("content") or "").strip()[:SUMMARY_GROUP_MAX]
    clean, _hits = sanitize_text(summary, _cfg_secrets())
    return clean, None, resp.get("usage", {})


def merge_session(ids, topic=None, use_summary=True):
    """把选中的若干轮合并成一个话题块；已有话题块参与合并时自动展开。"""
    wanted = set(str(x) for x in (ids or []))
    items = load_session()
    idxs = [i for i, it in enumerate(items) if it["id"] in wanted]
    if len(idxs) < 2:
        return None, "请至少勾选 2 轮再合并"
    if len(idxs) > SESSION_MERGE_MAX:
        return None, "一次最多合并 %d 轮" % SESSION_MERGE_MAX
    rounds = []
    for i in idxs:
        rounds.extend(_merged_rounds(items[i]))
    name = str(topic or "").strip()[:40] or _short_title(rounds[0]["question"], 16) or "未命名话题"
    summary = local_group_summary(rounds)
    block = {
        "id": uuid.uuid4().hex[:12],
        "type": "merged",
        "topic": name,
        "summary": summary,
        "use_summary": bool(use_summary),
        # 只要被合并的轮里有任一带入，话题块就继续带入
        "include": any(items[i].get("include", True) for i in idxs),
        "rounds": rounds,
        "merged_count": len(rounds),
        "ts": max((r["ts"] for r in rounds if r["ts"]), default=datetime.now().isoformat(timespec="seconds"))
    }
    block["question"], block["answer"] = _merged_pair(block)
    pos = idxs[-1]
    kept = [it for i, it in enumerate(items) if i not in set(idxs)]
    # 位置按被删条目数量前移，保持大致时间顺序（合并块落在原组末尾处）
    pos -= sum(1 for i in idxs if i < pos)
    kept.insert(pos, block)
    save_json(SESSION_FILE, kept[-SESSION_MAX_KEEP:])
    return block, None


def unmerge_session(sid):
    """把话题块拆回原始轮次。"""
    items = load_session()
    pos = next((i for i, it in enumerate(items) if it["id"] == str(sid)), None)
    if pos is None:
        return False
    item = items[pos]
    if item.get("type") != "merged":
        return False
    restored = [{"id": uuid.uuid4().hex[:12], "type": "round",
                 "question": r["question"], "answer": r["answer"], "ts": r["ts"],
                 # 优先用每轮存下来的勾选；旧话题块没有该字段时回退到块级值
                 "include": bool(r.get("include", item.get("include", True)))}
                for r in item.get("rounds", [])]
    items[pos:pos + 1] = restored
    save_json(SESSION_FILE, items[-SESSION_MAX_KEEP:])
    return True


def update_session(sid, data):
    """编辑话题块：话题名、提要、全文/提要切换。"""
    items = load_session()
    item = next((it for it in items if it["id"] == str(sid) and it.get("type") == "merged"), None)
    if item is None:
        return False
    if "topic" in data:
        t = str(data["topic"] or "").strip()[:40]
        if t:
            item["topic"] = t
    if "summary" in data:
        item["summary"] = str(data["summary"] or "")[:4000]
    if "use_summary" in data:
        item["use_summary"] = bool(data["use_summary"])
    item["question"], item["answer"] = _merged_pair(item)
    save_json(SESSION_FILE, items)
    return True


def set_session_include(ids, include):
    """逐条设置会话历史「是否带入 context」；返回实际改动的条数。"""
    items = load_session()
    wanted = set(str(x) for x in (ids or []))
    n = 0
    for it in items:
        if it["id"] in wanted:
            it["include"] = bool(include)
            n += 1
    if n:
        save_json(SESSION_FILE, items)
    return n


def delete_session_round(sid):
    items = load_session()
    kept = [it for it in items if it["id"] != str(sid)]
    if len(kept) == len(items):
        return False
    save_json(SESSION_FILE, kept)
    return True


def assemble(memories, question, config, history=None):
    """按用户勾选组装 messages，返回预览与统计。

    超预算时自动把「用全文」的条目临时降级为提要（只影响本次发送，不改用户勾选），
    直到回到预算内；history 为显式开启的多轮会话历史。
    """
    included = [m for m in memories if m.get("include") and not m.get("archived")]
    pinned = [m for m in included if m.get("pin")]
    rest = [m for m in included if not m.get("pin")]
    history = list(history or [])

    def body(m, forced):
        """forced 里的条目本次用提要代替全文；没有提要则仍用全文。"""
        if m["id"] in forced and str(m.get("summary") or "").strip():
            return m["summary"]
        return memory_body(m)

    def build(forced):
        sys_parts = [config.get("system_prompt", "")]
        for m in pinned:
            sys_parts.append("【%s·%s】\n%s" % (LAYER_LABELS.get(m.get("layer"), m.get("layer")),
                                                m.get("title", ""), body(m, forced)))
        system_content = "\n\n".join([p for p in sys_parts if p.strip()])
        # 按 LAYER_LABELS 全量顺序遍历，未知 layer 归到 note：
        # 否则「已纳入」列表和计数 +1，内容却根本没进 prompt。
        def effective_layer(x):
            lay = x.get("layer")
            return lay if lay in LAYER_LABELS else "note"

        ctx_parts = []
        for layer in LAYER_LABELS:
            items = [m for m in rest if effective_layer(m) == layer]
            if items:
                block = "【%s】\n" % LAYER_LABELS[layer]
                block += "\n".join("- %s：%s" % (m.get("title", "未命名"), body(m, forced)) for m in items)
                ctx_parts.append(block)
        context_content = "\n\n".join(ctx_parts)
        full_system = (system_content + "\n\n" + "以下是用户允许你参考的资料：\n" + context_content) if context_content else system_content
        msgs = [{"role": "system", "content": full_system}]
        hist_tokens = 0
        for h in history:
            msgs.append({"role": "user", "content": str(h.get("question") or "")})
            msgs.append({"role": "assistant", "content": str(h.get("answer") or "")})
            hist_tokens += estimate_tokens(str(h.get("question") or "")) + estimate_tokens(str(h.get("answer") or ""))
        msgs.append({"role": "user", "content": question})
        st = {
            "system_tokens": estimate_tokens(full_system),
            "question_tokens": estimate_tokens(question),
            "history_tokens": hist_tokens,
            "history_rounds": len(history),
            "history_groups": sum(1 for h in history if h.get("type") == "merged"),
            "history_meta": [{"type": h.get("type"), "topic": h.get("topic"),
                              "use_summary": h.get("use_summary"), "rounds": h.get("rounds")}
                             for h in history],
            "total_tokens": estimate_tokens(full_system) + estimate_tokens(question) + hist_tokens,
            "budget": config.get("budget", 8000),
            "included_count": len(included),
            "excluded_count": len(memories) - len(included),
            "included_items": [
                {"id": m["id"], "title": m.get("title"), "layer": m.get("layer"),
                 "layer_label": LAYER_LABELS.get(m.get("layer"), m.get("layer")),
                 "pin": m.get("pin", False), "tokens": m.get("tokens", 0),
                 "use_summary": bool(m.get("use_summary")) or m["id"] in forced}
                for m in included
            ]
        }
        return msgs, st

    messages, stats = build(set())
    stats["original_tokens"] = stats["total_tokens"]
    downgraded = []
    budget = stats["budget"]
    if stats["total_tokens"] > budget:
        # 只挑「当前用全文且确实有提要、能省下 token」的条目，优先省得多的
        candidates = []
        for m in included:
            if m.get("use_summary") or not str(m.get("summary") or "").strip():
                continue
            gain = estimate_tokens(str(m.get("content") or "")) - estimate_tokens(m["summary"])
            if gain > 0:
                candidates.append((m, gain))
        candidates.sort(key=lambda x: -x[1])
        forced = set()
        for m, gain in candidates:
            forced.add(m["id"])
            messages, stats = build(forced)
            downgraded.append({"id": m["id"], "title": m.get("title", "未命名"), "saved_tokens": gain})
            if stats["total_tokens"] <= budget:
                break
        stats["original_tokens"] = build(set())[1]["total_tokens"]
    stats["downgraded"] = downgraded
    over = stats["total_tokens"] > budget
    return messages, stats, over


def call_model(messages, config, tools=None):
    """调用模型。传 tools 时返回完整 message（可能含 tool_calls）；否则返回纯文本。"""
    api_key = config.get("api_key", "").strip()
    if not api_key:
        return {"ok": False, "error": "还没有配置 API Key。请点右上角「设置」填入智谱 API Key。"}
    payload = {
        "model": config.get("model", "glm-4.7-flash"),
        "messages": messages,
        "temperature": config.get("temperature", 0.7),
        "stream": False
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        config.get("base_url", "https://open.bigmodel.cn/api/paas/v4/chat/completions"),
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        message = body["choices"][0]["message"]
        usage = body.get("usage", {})
        return {
            "ok": True,
            "message": message,
            "content": message.get("content") or "",
            "tool_calls": message.get("tool_calls") or [],
            "usage": usage
        }
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        return {"ok": False, "error": "HTTP %s：%s" % (e.code, detail[:500])}
    except Exception as e:
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e))}


def call_model_stream(messages, config, tools=None, on_delta=None):
    """流式调用模型：逐块把文本片段交给 on_delta，返回与 call_model 相同的结构。"""
    api_key = config.get("api_key", "").strip()
    if not api_key:
        return {"ok": False, "error": "还没有配置 API Key。请点右上角「设置」填入智谱 API Key。"}
    payload = {
        "model": config.get("model", "glm-4.7-flash"),
        "messages": messages,
        "temperature": config.get("temperature", 0.7),
        "stream": True
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        config.get("base_url", "https://open.bigmodel.cn/api/paas/v4/chat/completions"),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
        method="POST"
    )
    try:
        parts = []
        tool_map = {}
        usage = {}
        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except (ValueError, TypeError):
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    parts.append(piece)
                    if on_delta:
                        try:
                            on_delta(piece)
                        except Exception:
                            pass
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    cur = tool_map.setdefault(idx, {"id": "", "type": "function",
                                                    "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        cur["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name") and not cur["function"]["name"]:
                        cur["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        cur["function"]["arguments"] += fn["arguments"]
        tool_calls = [tool_map[k] for k in sorted(tool_map)]
        content = "".join(parts)
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"ok": True, "message": message, "content": content,
                "tool_calls": tool_calls, "usage": usage}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        return {"ok": False, "error": "HTTP %s：%s" % (e.code, detail[:500])}
    except Exception as e:
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e))}


def _result_usable(result):
    """判断一次工具结果是否算"拿到了有用数据"。"""
    if not isinstance(result, dict):
        return False
    if not result.get("ok"):
        return False
    # 抓到正文但几乎为空，也算无效
    if "chars" in result and isinstance(result["chars"], int) and result["chars"] < 20:
        return False
    return True


def agent_loop(messages, config, max_rounds=6, on_step=None, on_delta=None):
    """Function Calling 循环：模型决策 → 执行工具 → 结果回传 → 再决策，直到给出最终回答。

    熔断保护：连续 FAIL_LIMIT 次工具抓取失败后，停止提供工具并强制模型收尾。
    on_step(step_dict) 用于实时进度；on_delta(text) 用于最终回答的流式逐字输出。
    工具决策轮仍用非流式（用户不需要看决策过程），只有最终回答轮走流式。
    """
    FAIL_LIMIT = 3
    trace = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    rounds = 0
    fail_streak = 0
    forced_finish = False
    failed_hosts = set()
    last_host_hint = ()

    def emit(step):
        trace.append(step)
        if on_step:
            try:
                on_step(step)
            except Exception:
                pass

    for rnd in range(1, max_rounds + 1):
        rounds = rnd
        # 熔断或最后一轮：不再给工具，逼模型用已有信息给出文本回答
        no_tools = forced_finish or (rnd == max_rounds)
        if no_tools:
            resp = call_model_stream(messages, config, on_delta=on_delta)
        else:
            resp = call_model(messages, config, tools=TOOLS)
        if not resp.get("ok"):
            return {"ok": False, "error": resp.get("error", "调用模型失败"), "trace": trace,
                    "rounds": rounds, "usage": total_usage}
        for k in total_usage:
            total_usage[k] += (resp.get("usage") or {}).get(k, 0) or 0

        tool_calls = resp.get("tool_calls") or []
        if not tool_calls:
            emit({"round": rnd, "type": "answer", "content": resp.get("content", "")})
            return {"ok": True, "content": resp.get("content", ""), "trace": trace,
                    "rounds": rounds, "usage": total_usage, "messages": messages}

        emit({"round": rnd, "type": "decide",
              "content": resp.get("content", "") or "模型决定调用工具"})
        messages.append(resp["message"])

        for tc in tool_calls:
            fn = (tc.get("function") or {})
            name = fn.get("name", "")
            args_raw = fn.get("arguments", "")
            emit({"round": rnd, "type": "tool_call", "name": name, "args": args_raw})
            result = execute_tool(name, args_raw)
            emit({"round": rnd, "type": "tool_result", "name": name, "result": result})
            usable = _result_usable(result)
            fail_streak = 0 if usable else fail_streak + 1
            if not usable:
                try:
                    a = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
                    host = _host_of(str(a.get("url") or ""))
                    if host:
                        failed_hosts.add(host)
                except Exception:
                    pass
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id"),
                "content": json.dumps(result, ensure_ascii=False)
            })

        # 站点级失败降权：把已失败域名告诉模型，避免它换个网址继续撞同一个反爬站
        if failed_hosts and fail_streak and not forced_finish:
            sig = tuple(sorted(failed_hosts))
            if sig != last_host_hint:
                last_host_hint = sig
                messages.append({"role": "user",
                                 "content": "这些域名已抓取失败，不要再尝试（包括同站其它网址）："
                                            + "、".join(sig)
                                            + "。请换一个不同域名的来源，或基于已有信息如实回答。"})

        if fail_streak >= FAIL_LIMIT and not forced_finish:
            forced_finish = True
            emit({"round": rnd, "type": "decide",
                  "content": "连续 %d 次抓取失败，触发熔断，停止重试并收尾" % fail_streak})
            messages.append({"role": "user",
                             "content": "此前多次联网尝试都失败了（反爬或页面无法抓取）。"
                                        "请立即停止再尝试任何网址或搜索，基于你已经获取到的信息直接给出回答；"
                                        "对于查不到的实时信息（开放时间、票价、预约方式等），如实说明无法通过工具核实，"
                                        "并建议用户以官方公众号/官网为准，不要编造数据。现在请直接回答。"})
        # 回到循环顶部，带着工具结果再问模型

    # 跑满轮次仍未自然收尾：最后一次不给工具，拿已有信息强制总结
    last = call_model_stream(messages, config, on_delta=on_delta)
    if last.get("ok"):
        for k in total_usage:
            total_usage[k] += (last.get("usage") or {}).get(k, 0) or 0
        emit({"round": rounds + 1, "type": "answer", "content": last.get("content", "")})
        return {"ok": True, "content": last.get("content", ""), "trace": trace,
                "rounds": rounds, "usage": total_usage, "messages": messages, "forced": True}
    return {"ok": False, "error": last.get("error", "达到最大循环次数仍未得到回答"),
            "trace": trace, "rounds": rounds, "usage": total_usage}


def save_qa_memory(question, answer):
    """把一轮成功问答写回记忆池：全文保留、本地提要、暂时记忆、默认不纳入。
    同一问题重复提问时只把新答案合并进原条目的 content / summary，
    include、lifetime、archived 等用户选择一律保留，时间戳写到 updated。"""
    mems = refresh_tokens(load_json(MEM_FILE, DEFAULT_MEMORIES))
    qkey = re.sub(r"\s+", "", str(question or "")).lower()
    dup = None
    for m in mems:
        mm = re.match(r"^问：([\s\S]*?)\n答：", str(m.get("content") or ""))
        if mm and re.sub(r"\s+", "", mm.group(1)).lower() == qkey:
            dup = m
            break
    if dup:
        raw = load_json(MEM_FILE, DEFAULT_MEMORIES)
        target = next((x for x in raw if x.get("id") == dup["id"]), None)
        merged_text = str(target.get("content") or "") + "\n\n---\n\n答：" + answer
        clean, hits = sanitize_text(merged_text, _cfg_secrets())
        target["content"] = clean
        target["summary"] = extract_summary(question, answer)
        # 只更新内容与提要。include / lifetime / archived / use_summary / pin / tags
        # 都是用户的选择，重复提问不得覆盖；时间戳写 updated，保留 created。
        target["updated"] = datetime.now().isoformat(timespec="seconds")
        normalize_memory(target)
        refresh_tokens([target])
        save_json(MEM_FILE, raw)
        return {"item": target, "sanitized": hits, "merged": True}
    full_text = "问：" + str(question or "") + "\n答：" + str(answer or "")
    item, hits = append_memory({
        "title": "问答：" + _short_title(question),
        "content": full_text,
        "summary": extract_summary(question, answer),
        "use_summary": True,
        "layer": "history",
        "include": False,
        "pin": False,
        "tags": ["问答"],
        "lifetime": "temporary"
    }, default_lifetime="temporary")
    return {"item": item, "sanitized": hits, "merged": False}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # 静默，界面更干净

    def _send(self, status, obj, content_type="application/json; charset=utf-8"):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _sse(self, event, data):
        chunk = "event: %s\ndata: %s\n\n" % (event, json.dumps(data, ensure_ascii=False))
        self.wfile.write(chunk.encode("utf-8"))
        try:
            self.wfile.flush()
        except Exception:
            pass

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            with open(os.path.join(BASE_DIR, "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/config":
            cfg, providers = normalize_providers(load_config())
            key = cfg.get("api_key", "")
            masked = (key[:6] + "••••" + key[-4:]) if len(key) > 10 else ("已填写" if key else "")
            env_name = next((n for n in ENV_KEY_NAMES if os.environ.get(n, "").strip()), "")
            tool_list = []
            for t in TOOLS:
                fn = t["function"]
                desc = fn["description"]
                kind = "通用兜底" if "通用工具" in desc else ("专用" if "专用工具" in desc else "")
                tool_list.append({"name": fn["name"], "kind": kind, "description": desc})
            self._send(200, {"config": public_config(cfg, providers), "key_masked": masked,
                             "has_key": bool(key), "key_source": "env" if env_name else "file",
                             "key_env_name": env_name,
                             "modes": ANSWER_MODES, "tools": tool_list,
                             "presets": PROVIDER_PRESETS,
                             "active_provider_id": cfg.get("active_provider_id"),
                             **model_list(cfg)})
        elif path == "/api/models":
            cfg = load_config()
            self._send(200, {"ok": True, **model_list(cfg)})
        elif path == "/api/session":
            cfg = load_config()
            self._send(200, {"ok": True, **session_state(cfg)})
        elif path == "/api/memories":
            from urllib.parse import parse_qs
            qs = parse_qs(urlparse(self.path).query)
            q = (qs.get("q") or [""])[0]
            view = (qs.get("view") or ["all"])[0]
            sort = (qs.get("sort") or ["recent"])[0]
            mems = refresh_tokens(load_json(MEM_FILE, DEFAULT_MEMORIES))
            # 标签计数基于全部条目（含归档），供筛选栏展示
            tag_count = {}
            for m in mems:
                for t in m.get("tags", []):
                    tag_count[t] = tag_count.get(t, 0) + 1
            all_tags = [{"name": t, "count": c} for t, c in sorted(tag_count.items(), key=lambda x: (-x[1], x[0]))]
            save_json(MEM_FILE, mems)   # 把 normalize 补齐的字段写回，完成旧数据迁移
            shown = select_memories(mems, q, view, sort)
            self._send(200, {"memories": shown, "layers": LAYER_LABELS,
                             "all_tags": all_tags, "temp_ttl_days": TEMP_TTL_DAYS,
                             "stats": pool_stats(mems), "filter": {"q": q, "view": view, "sort": sort}})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        data = self._body()
        if path == "/api/config":
            cfg, providers = normalize_providers(load_config())
            env_name = next((n for n in ENV_KEY_NAMES if os.environ.get(n, "").strip()), "")
            key_ignored = bool(env_name and data.get("api_key"))
            for k in ("base_url", "api_key", "model", "temperature", "budget", "system_prompt",
                      "session_enabled", "session_rounds"):
                # 环境变量模式下忽略设置页提交的 Key，并明确回报，避免「改了却没生效」
                if k in data and not (k == "api_key" and env_name):
                    cfg[k] = data[k]
            # 手填的端点/Key、以及当前选中的模型，同步回当前服务商，避免切换后被覆盖
            p = active_provider(cfg, providers)
            if "base_url" in data:
                p["base_url"] = str(data["base_url"] or "")
            if "api_key" in data and not env_name:
                p["api_key"] = str(data["api_key"] or "")
            if "model" in data:
                p["last_model"] = str(data["model"] or "")
            if isinstance(data.get("custom_models"), list):
                seen, clean = set(), []
                for x in data["custom_models"]:
                    s = str(x or "").strip()[:80]
                    if s and s not in seen:
                        seen.add(s)
                        clean.append(s)
                cfg["custom_models"] = clean
            save_config(cfg)
            self._send(200, {"ok": True, "config": public_config(cfg, providers),
                             "key_source": "env" if env_name else "file",
                             "key_env_name": env_name, "key_ignored": key_ignored,
                             "presets": PROVIDER_PRESETS, "active_provider_id": cfg.get("active_provider_id"),
                             **model_list(cfg)})
        elif path == "/api/providers":
            cfg, providers = normalize_providers(load_config())
            action = str(data.get("action") or "")
            pid = str(data.get("id") or "")
            if action == "add":
                preset = str(data.get("preset") or "custom")
                pre = PRESET_MAP.get(preset, PRESET_MAP["custom"])
                base = str(data.get("base_url") or pre["base_url"] or "").strip()
                if not base.startswith("http"):
                    self._send(200, {"ok": False, "error": "Base URL 必须是 http(s) 开头的完整 chat/completions 地址"})
                    return
                new = {"id": uuid.uuid4().hex[:10], "preset": preset,
                       "name": str(data.get("name") or pre["name"]).strip()[:40],
                       "base_url": base, "api_key": str(data.get("api_key") or "").strip(),
                       "models_endpoint": str(data.get("models_endpoint") or pre["models_endpoint"] or "").strip(),
                       "sample_model": str(data.get("sample_model") or pre["sample_model"] or "").strip(),
                       "last_model": str(data.get("sample_model") or pre["sample_model"] or "").strip(),
                       "note": str(data.get("note") or pre["note"])}
                providers.append(new)
                cfg["providers"] = providers
                if data.get("activate"):
                    cfg, _p = apply_provider(cfg, new["id"], providers)
                else:
                    save_config(cfg)
                self._send(200, {"ok": True, "providers": public_providers(cfg, providers),
                                 "active_provider_id": cfg.get("active_provider_id"),
                                 **model_list(cfg, refresh=bool(data.get("activate")))})
            elif action == "update":
                p = next((x for x in providers if x.get("id") == pid), None)
                if not p:
                    self._send(200, {"ok": False, "error": "找不到这个服务商"})
                    return
                for k in ("name", "base_url", "models_endpoint", "sample_model", "note"):
                    if k in data:
                        p[k] = str(data[k] or "").strip()[:200]
                if data.get("api_key"):
                    p["api_key"] = str(data["api_key"]).strip()
                if active_provider(cfg, providers).get("id") == pid:
                    apply_provider(cfg, pid, providers)
                else:
                    save_config(cfg)
                self._send(200, {"ok": True, "providers": public_providers(cfg, providers),
                                 "active_provider_id": cfg.get("active_provider_id"),
                                 **model_list(cfg)})
            elif action == "remove":
                if len(providers) <= 1:
                    self._send(200, {"ok": False, "error": "至少保留一个服务商"})
                    return
                was_active = active_provider(cfg, providers).get("id") == pid
                providers = [x for x in providers if x.get("id") != pid]
                cfg["providers"] = providers
                if was_active:
                    cfg, _p = apply_provider(cfg, providers[0]["id"], providers)
                else:
                    save_config(cfg)
                self._send(200, {"ok": True, "providers": public_providers(cfg, providers),
                                 "active_provider_id": cfg.get("active_provider_id"),
                                 **model_list(cfg, refresh=was_active)})
            elif action == "activate":
                cfg, p = apply_provider(cfg, pid, providers)
                self._send(200, {"ok": bool(p), "providers": public_providers(cfg, providers),
                                 "active_provider_id": cfg.get("active_provider_id"),
                                 **model_list(cfg, refresh=True)})
            elif action == "test":
                p = next((x for x in providers if x.get("id") == pid), {})
                key = str(data.get("api_key") or p.get("api_key") or cfg.get("api_key") or "")
                url = str(data.get("models_endpoint") or p.get("models_endpoint") or
                          _models_endpoint(data.get("base_url") or p.get("base_url") or cfg.get("base_url")) or "")
                live, err = fetch_live_models(key, url)
                self._send(200, {"ok": bool(live), "error": err or "",
                                 "endpoint": url, "count": len(live["ids"]) if live else 0,
                                 "ids": live["ids"][:20] if live else []})
            else:
                self._send(200, {"ok": False, "error": "未知服务商操作"})
        elif path == "/api/models":
            cfg = load_config()
            self._send(200, {"ok": True, **model_list(cfg, refresh=True)})
        elif path == "/api/memories":
            item, hits = append_memory(data, default_lifetime="permanent")
            self._send(200, {"ok": True, "item": item, "sanitized": hits})
        elif path == "/api/recommend":
            # 本地检索候选：零模型调用，前端在用户输入时实时请求
            mems = refresh_tokens(load_json(MEM_FILE, DEFAULT_MEMORIES))
            question = str(data.get("question", ""))
            top_k = data.get("top_k", 8)
            try:
                top_k = max(1, min(20, int(top_k)))
            except (ValueError, TypeError):
                top_k = 8
            self._send(200, {"ok": True, "items": recommend_memories(mems, question, top_k),
                             "question": question})
        elif path == "/api/memories/batch":
            # 批量治理：归档 / 取消归档 / 删除（含清理已过期）
            mems = load_json(MEM_FILE, DEFAULT_MEMORIES)
            action = data.get("action", "")
            ids = set(str(x) for x in (data.get("ids") or []))
            if action == "archive_expired":
                refresh_tokens(mems)
                ids = set(m["id"] for m in mems if m.get("expired") and not m.get("archived"))
                action = "archive"
            elif action == "delete_expired":
                refresh_tokens(mems)
                ids = set(m["id"] for m in mems if m.get("expired"))
                action = "delete"
            removed = 0
            if action == "archive":
                for m in mems:
                    if m["id"] in ids and not m.get("archived"):
                        # 暂存归档前的勾选，恢复时原样还回，不静默抹掉用户选择
                        m["include_before_archive"] = bool(m.get("include"))
                        m["archived"] = True
                        m["include"] = False
                        removed += 1
            elif action == "unarchive":
                for m in mems:
                    if m["id"] in ids and m.get("archived"):
                        m["archived"] = False
                        if "include_before_archive" in m:
                            m["include"] = bool(m.pop("include_before_archive"))
                        removed += 1
            elif action == "delete":
                before = len(mems)
                mems = [m for m in mems if m["id"] not in ids]
                removed = before - len(mems)
            else:
                self._send(400, {"ok": False, "error": "未知批量操作"})
                return
            save_json(MEM_FILE, mems)
            self._send(200, {"ok": True, "action": action, "affected": removed, "stats": pool_stats(mems)})
        elif path == "/api/preview":
            cfg = load_config()
            mems = refresh_tokens(load_json(MEM_FILE, DEFAULT_MEMORIES))
            question = data.get("question", "")
            messages, stats, over = assemble(mems, question, cfg, session_history(cfg))
            self._send(200, {"ok": True, "messages": messages, "stats": stats, "over_budget": over,
                             "warning": budget_warning(stats, over)})
        elif path == "/api/chat":
            cfg = load_config()
            mems = refresh_tokens(load_json(MEM_FILE, DEFAULT_MEMORIES))
            question = data.get("question", "")
            messages, stats, over = assemble(mems, question, cfg, session_history(cfg))
            # 预览只展示「组装时」那份 messages。工具循环追加的 tool / tool_calls
            # 消息属于执行过程（只走 trace），不回灌预览，否则角色错标、字数与统计对不上。
            preview_messages = [dict(m) for m in messages]
            use_tools = as_bool(data.get("use_tools", True))
            if use_tools:
                result = agent_loop(messages, cfg)
                result["tools_enabled"] = True
            else:
                result = call_model(messages, cfg)
                result.setdefault("trace", [])
                result.setdefault("rounds", 1)
                result["tools_enabled"] = False
            result["messages"] = preview_messages
            result["stats"] = stats
            result["over_budget"] = over
            result["warning"] = budget_warning(stats, over)
            if use_tools:
                result["warning"] += "；工具调用过程中追加的内容不计入上述预算"
            # 每轮成功问答自动写回记忆池，默认「暂时」且默认不纳入上下文。
            # 只有回答成功且有内容时才写；失败不产生记忆垃圾。
            if result.get("ok") and str(result.get("content") or "").strip():
                answer = str(result["content"])
                result["saved"] = save_qa_memory(question, answer)
                record_session(question, answer)
            self._send(200, result)
        elif path == "/api/chat/stream":
            # SSE 流式回答：meta → step/delta* → done/error
            cfg = load_config()
            mems = refresh_tokens(load_json(MEM_FILE, DEFAULT_MEMORIES))
            question = str(data.get("question", "") or "")
            use_tools = as_bool(data.get("use_tools", True))
            messages, stats, over = assemble(mems, question, cfg, session_history(cfg))
            self._sse_start()
            warn = budget_warning(stats, over)
            if use_tools:
                warn += "；工具调用过程中追加的内容不计入上述预算"
            self._sse("meta", {"ok": True, "stats": stats, "over_budget": over,
                               "warning": warn, "tools_enabled": use_tools})

            def on_step(step):
                self._sse("step", step)

            def on_delta(piece):
                self._sse("delta", {"text": piece})

            try:
                if use_tools:
                    result = agent_loop(messages, cfg, on_step=on_step, on_delta=on_delta)
                else:
                    result = call_model_stream(messages, cfg, on_delta=on_delta)
                    result.setdefault("rounds", 1)
                done = {"ok": bool(result.get("ok")), "rounds": result.get("rounds", 1),
                        "usage": result.get("usage", {}), "forced": bool(result.get("forced")),
                        "error": result.get("error", ""), "content": result.get("content", "")}
                if result.get("ok") and str(result.get("content") or "").strip():
                    done["saved"] = save_qa_memory(question, str(result["content"]))
                    record_session(question, str(result["content"]))
                self._sse("done", done)
            except Exception as e:
                self._sse("error", {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e))})
            return
        elif path == "/api/export":
            cfg = load_config()
            mems = refresh_tokens(load_json(MEM_FILE, DEFAULT_MEMORIES))
            include_key = bool(data.get("include_key", False))
            out_cfg = dict(cfg)
            if not include_key:
                out_cfg["api_key"] = ""
                out_cfg["providers"] = [dict(p, api_key="") for p in (cfg.get("providers") or [])
                                        if isinstance(p, dict)]
            self._send(200, {"ok": True, "app": "context-agent", "version": 1,
                             "exported_at": datetime.now().isoformat(timespec="seconds"),
                             "key_included": include_key, "config": out_cfg,
                             "memories": mems, "session": load_session()})
        elif path == "/api/import":
            payload = data.get("payload") or {}
            mode = data.get("mode", "merge")
            if not isinstance(payload, dict) or not isinstance(payload.get("memories"), list):
                self._send(400, {"ok": False, "error": "备份文件格式不对：缺少 memories 数组"})
                return
            secrets = _cfg_secrets()
            incoming = []
            for m in payload["memories"]:
                if not isinstance(m, dict):
                    continue
                item = dict(m)
                item.setdefault("id", uuid.uuid4().hex[:12])
                item["content"], _ = sanitize_text(str(item.get("content") or ""), secrets)
                if item.get("summary"):
                    item["summary"], _ = sanitize_text(str(item["summary"]), secrets)
                normalize_memory(item)
                refresh_tokens([item])
                incoming.append(item)
            current = load_json(MEM_FILE, DEFAULT_MEMORIES)
            if mode == "replace":
                merged = incoming
            else:
                ids = {m["id"] for m in incoming}
                merged = [m for m in current if m["id"] not in ids] + incoming
            save_json(MEM_FILE, merged)
            cfg = load_config()
            pcfg = payload.get("config") or {}
            if isinstance(pcfg, dict):
                for k in ("base_url", "model", "temperature", "budget", "system_prompt",
                          "session_enabled", "session_rounds", "custom_models"):
                    if k in pcfg:
                        cfg[k] = pcfg[k]
                if isinstance(pcfg.get("providers"), list) and pcfg["providers"]:
                    old_keys = {p.get("id"): p.get("api_key") for p in (cfg.get("providers") or [])
                                if isinstance(p, dict)}
                    incoming_p = []
                    for p in pcfg["providers"]:
                        if not isinstance(p, dict):
                            continue
                        q = dict(p)
                        if not q.get("api_key"):       # 不含 Key 的备份不该清掉本机已存的 Key
                            q["api_key"] = old_keys.get(q.get("id"), "")
                        incoming_p.append(q)
                    cfg["providers"] = incoming_p
                    if pcfg.get("active_provider_id"):
                        cfg["active_provider_id"] = pcfg["active_provider_id"]
                if pcfg.get("api_key"):
                    cfg["api_key"] = pcfg["api_key"]
            save_config(cfg)
            if isinstance(payload.get("session"), list):
                save_json(SESSION_FILE, payload["session"][-SESSION_MAX_KEEP:])
            self._send(200, {"ok": True, "mode": mode, "imported": len(incoming),
                             "total": len(merged), "stats": pool_stats(merged)})
        elif path == "/api/session/summary":
            # 生成整合提要，不写文件：先填进编辑框，由用户保存时一并提交
            sid = str(data.get("id", ""))
            items = load_session()
            item = next((x for x in items if x["id"] == sid and x.get("type") == "merged"), None)
            if not item:
                self._send(200, {"ok": False, "error": "找不到这个话题块"})
            elif data.get("mode") == "ai":
                cfg = load_config()
                text, err, usage = ai_integrate_summary(session_full_text(item), cfg)
                if err:
                    self._send(200, {"ok": False, "error": err})
                else:
                    self._send(200, {"ok": True, "mode": "ai", "summary": text,
                                     "usage": usage, "chars": len(text)})
            else:
                s = local_group_summary(item.get("rounds") or [])
                self._send(200, {"ok": True, "mode": "local", "summary": s, "chars": len(s)})
        elif path == "/api/session/include":
            # 逐条勾选会话历史是否进入 context（与「合并选择」是两套独立选择）
            n = set_session_include(data.get("ids"), as_bool(data.get("include", True)))
            out = {"ok": n > 0, "affected": n, **session_state(load_config())}
            if not n:
                out["error"] = "没有找到这些会话条目"
            self._send(200, out)
        elif path == "/api/session/merge":
            cfg = load_config()
            use_summary = bool(data.get("use_summary", True))
            want_ai = bool(data.get("ai_summary"))
            block, err = merge_session(data.get("ids"), data.get("topic"), use_summary=use_summary or want_ai)
            if err:
                self._send(200, {"ok": False, "error": err})
            else:
                ai_usage, ai_err = {}, None
                if want_ai:
                    text, ai_err, ai_usage = ai_integrate_summary(session_full_text(block), cfg)
                    if not ai_err and text:
                        update_session(block["id"], {"summary": text, "use_summary": True})
                        block["summary"] = text
                self._send(200, {"ok": True,
                                 "block": {"id": block["id"], "topic": block["topic"],
                                           "merged_count": block["merged_count"],
                                           "use_summary": bool(block["use_summary"]),
                                           "ai_summary": want_ai and not ai_err,
                                           "ai_error": ai_err, "usage": ai_usage},
                                 **session_state(cfg)})
        elif path == "/api/session/unmerge":
            cfg = load_config()
            ok = unmerge_session(data.get("id"))
            self._send(200, {"ok": ok, **session_state(cfg)})
        elif path == "/api/session/update":
            cfg = load_config()
            ok = update_session(data.get("id"), data)
            self._send(200, {"ok": ok, **session_state(cfg)})
        elif path == "/api/session":
            cfg = load_config()
            if "enabled" in data:
                cfg["session_enabled"] = as_bool(data["enabled"])
            if "rounds" in data:
                try:
                    cfg["session_rounds"] = max(0, min(10, int(data["rounds"])))
                except (ValueError, TypeError):
                    pass
            if data.get("clear"):
                save_json(SESSION_FILE, [])
            save_config(cfg)
            self._send(200, {"ok": True, **session_state(cfg)})
        elif path == "/api/commit":
            # 兼容旧调用：把一轮问答写回记忆池（默认暂时）
            raw = str(data.get("content") or "")
            qa = re.match(r"^问：([\s\S]*?)\n答：([\s\S]*)$", raw)
            item, hits = append_memory({
                "title": ("问答：" + _short_title(qa.group(1))) if qa else data.get("title", "问答记录"),
                "content": raw,
                "summary": extract_summary(qa.group(1), qa.group(2)) if qa else extract_summary("", raw),
                "use_summary": True,
                "layer": "history",
                "include": False,
                "tags": data.get("tags", ["问答"]),
                "lifetime": data.get("lifetime", "temporary")
            }, default_lifetime="temporary")
            self._send(200, {"ok": True, "item": item, "sanitized": hits})
        elif path == "/api/local_summary":
            # 本地抽取式提要：不调用模型、不写文件，供编辑弹窗即时填充
            content = str(data.get("content") or "")
            qa = re.match(r"^问：([\s\S]*?)\n答：([\s\S]*)$", content)
            summary = extract_summary(qa.group(1), qa.group(2)) if qa else extract_summary("", content)
            self._send(200, {"ok": True, "summary": summary})
        elif path == "/api/summarize":
            # 可选：调用模型生成提要（用用户自己的 key，会额外消耗一次请求）
            mid = str(data.get("id", ""))
            mems = load_json(MEM_FILE, DEFAULT_MEMORIES)
            m = next((x for x in mems if x.get("id") == mid), None)
            if not m:
                self._send(404, {"ok": False, "error": "找不到这条记忆"})
                return
            cfg = load_config()
            raw = str(m.get("content") or "")[:AI_SUMMARY_INPUT_MAX]
            cut = len(str(m.get("content") or "")) > AI_SUMMARY_INPUT_MAX
            resp = call_model([
                {"role": "system", "content": "你是严谨的摘要助手。把用户给的问答压缩成一段内容提要，保留关键结论、数据、行动项；不要添加原文没有的信息；只输出提要正文，不要客套话。"},
                {"role": "user", "content": raw}
            ], cfg)
            if not resp.get("ok"):
                self._send(200, {"ok": False, "error": resp.get("error", "生成提要失败")})
                return
            summary = str(resp.get("content") or "").strip()[:SUMMARY_MAX_CHARS]
            clean, hits = sanitize_text(summary, _cfg_secrets())
            m["summary"] = clean
            m["use_summary"] = True
            normalize_memory(m)
            m["tokens"] = estimate_tokens(memory_body(m))
            m["raw_tokens"] = estimate_tokens(m.get("content", ""))
            save_json(MEM_FILE, mems)
            self._send(200, {"ok": True, "item": m, "sanitized": hits,
                             "usage": resp.get("usage", {}), "input_truncated": cut})
        else:
            self._send(404, {"error": "not found"})

    def do_PUT(self):
        path = urlparse(self.path).path
        data = self._body()
        if path.startswith("/api/memories/"):
            mid = path.rsplit("/", 1)[-1]
            mems = load_json(MEM_FILE, DEFAULT_MEMORIES)
            found = False
            hits = []
            for m in mems:
                if m["id"] == mid:
                    for k in ("title", "layer", "include", "pin", "archived"):
                        if k not in data:
                            continue
                        if k == "archived":
                            want = as_bool(data[k])
                            if want and not m.get("archived"):
                                m["include_before_archive"] = bool(m.get("include"))
                                m["include"] = False
                            elif not want and m.get("archived"):
                                if "include_before_archive" in m:
                                    m["include"] = bool(m.pop("include_before_archive"))
                            m["archived"] = want
                        else:
                            m[k] = as_bool(data[k]) if k in ("include", "pin") else data[k]
                    if "content" in data:
                        clean, hits = sanitize_text(data["content"], _cfg_secrets())
                        m["content"] = clean
                    if "summary" in data:
                        clean_sum, sum_hits = sanitize_text(str(data["summary"]), _cfg_secrets())
                        m["summary"] = clean_sum
                        for h in sum_hits:
                            if h not in hits:
                                hits.append(h)
                    if "use_summary" in data:
                        m["use_summary"] = as_bool(data["use_summary"])
                    if "tags" in data:
                        m["tags"] = sanitize_tags(data["tags"])
                    if "lifetime" in data and data["lifetime"] in ("permanent", "temporary"):
                        m["lifetime"] = data["lifetime"]
                    normalize_memory(m)
                    m["tokens"] = estimate_tokens(memory_body(m))
                    m["raw_tokens"] = estimate_tokens(m.get("content", ""))
                    found = True
                    break
            save_json(MEM_FILE, mems)
            self._send(200, {"ok": found, "sanitized": hits})
        else:
            self._send(404, {"error": "not found"})

    def do_DELETE(self):
        path = urlparse(self.path).path
        if path == "/api/session":
            save_json(SESSION_FILE, [])
            self._send(200, {"ok": True, "items": [], "total": 0})
        elif path.startswith("/api/session/"):
            sid = path.rsplit("/", 1)[-1]
            self._send(200, {"ok": delete_session_round(sid),
                             **session_state(load_config())})
        elif path.startswith("/api/memories/"):
            mid = path.rsplit("/", 1)[-1]
            mems = load_json(MEM_FILE, DEFAULT_MEMORIES)
            mems = [m for m in mems if m["id"] != mid]
            save_json(MEM_FILE, mems)
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})


if __name__ == "__main__":
    PORT = 8765
    load_config()
    load_json(MEM_FILE, DEFAULT_MEMORIES)
    print("=" * 50)
    print("用户可控上下文 Agent 原型已启动")
    print("打开浏览器访问: http://127.0.0.1:%d" % PORT)
    print("按 Ctrl+C 停止")
    print("=" * 50)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
        server.shutdown()
