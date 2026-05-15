"""Shared chart logic — used by Streamlit and Flask apps."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

CHART_TYPES = {"bar", "line", "pie", "scatter", "doughnut", "area", "histogram", "boxplot"}

# Shown in UI so users know which chart to pick
CHART_TYPE_GUIDE: dict[str, dict[str, str]] = {
    "auto": {
        "label": "Auto — let the app decide",
        "when": "Not sure which chart fits your data",
        "example": "Q1 120, Q2 150, Q3 180, Q4 200",
    },
    "bar": {
        "label": "Bar chart",
        "when": "Compare different categories (subjects, products, cities)",
        "example": "Math 85, Science 92, English 78, History 88",
    },
    "line": {
        "label": "Line chart",
        "when": "Show change over time (days, months, quarters)",
        "example": "Jan 50, Feb 80, Mar 65, Apr 90",
    },
    "pie": {
        "label": "Pie chart",
        "when": "Show parts of a whole (market share, percentages)",
        "example": "Apple 40%, Samsung 35%, Others 25%",
    },
    "doughnut": {
        "label": "Doughnut chart",
        "when": "Same as pie — shares of a total, with a hole in the middle",
        "example": "Chrome 65%, Safari 20%, Firefox 15%",
    },
    "scatter": {
        "label": "Scatter plot",
        "when": "Show relationship between two numeric variables (x vs y pairs)",
        "example": "1,2 | 3,5 | 4,4 | 6,8 | 7,10",
    },
    "histogram": {
        "label": "Histogram",
        "when": "Show distribution/frequency of a single numeric dataset",
        "example": "23, 45, 12, 67, 34, 89, 45, 23, 56, 78, 34, 45, 67, 23, 90",
    },
    "boxplot": {
        "label": "Box plot",
        "when": "Show statistical spread: min, Q1, median, Q3, max of a dataset",
        "example": "Group A: 10, 20, 35, 40, 55, 60, 75 | Group B: 5, 15, 25, 30, 45, 70, 80",
    },
}
AI_PROMPT = (
    'JSON only. Extract chart data from the text. '
    'For bar/line/pie/doughnut: {"chartable":true,"chart_type":"bar|line|pie|doughnut","title":"...","x_label":"...","y_label":"...","labels":["a","b"],"datasets":[{"label":"...","data":[1,2]}]} '
    'For scatter — create ONE dataset per color/group. If a reference/trend line is mentioned, add "trendlines":[{"label":"1%","slope":0.01,"intercept":0,"color":"red"}]: '
    '{"chartable":true,"chart_type":"scatter","title":"...","x_label":"...","y_label":"...","x_min":0,"x_max":80000,"y_min":0,"y_max":800,"labels":[],'
    '"datasets":[{"label":"Blue","data":[{"x":0,"y":0},{"x":10000,"y":200}]},{"label":"Orange","data":[{"x":10000,"y":200}]}],'
    '"trendlines":[{"label":"1%","slope":0.01,"intercept":0,"color":"red"}]} '
    'For histogram: {"chartable":true,"chart_type":"histogram","title":"...","x_label":"...","y_label":"Frequency","labels":[],"datasets":[{"label":"...","data":[23,45,12,67,34]}]} '
    'For boxplot: {"chartable":true,"chart_type":"boxplot","title":"...","x_label":"...","y_label":"...","labels":["Group A","Group B"],"datasets":[{"label":"...","data":[[10,20,35,40,55],[5,15,25,30,45]]}]} '
    'If no chart data: {"chartable":false,"message":"reason"}. '
    'IMPORTANT: extract ALL groups/colors as separate datasets. Include x_min,x_max,y_min,y_max for scatter. Use exact numeric values from the text.'
)

PROVIDERS: dict[str, dict] = {
    "gemini": {
        "label": "Google Gemini",
        "env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "model": "gemini-2.5-flash",
    },
    "openai": {
        "label": "OpenAI",
        "env": ("OPENAI_API_KEY",),
        "model": "gpt-4o-mini",
    },
    "groq": {
        "label": "Groq",
        "env": ("GROQ_API_KEY",),
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
    "openrouter": {
        "label": "OpenRouter",
        "env": ("OPENROUTER_API_KEY",),
        "base_url": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.0-flash-001",
    },
    "deepseek": {
        "label": "DeepSeek",
        "env": ("DEEPSEEK_API_KEY",),
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
    },
}

AUTO_PROVIDER_ORDER = ("groq", "gemini", "openai", "openrouter", "deepseek")

_TIME_WORDS = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|q[1-4]|quarter|month|year)\b",
    re.I,
)
_SKIP_LABELS = frozenset({"and", "with", "the", "of", "for", "in", "a", "is", "are", "was", "were"})


def _key_for_provider(provider_id: str) -> str | None:
    for name in PROVIDERS[provider_id]["env"]:
        val = os.getenv(name)
        if val and val.strip():
            return val.strip()
    return None


def list_available_providers() -> list[str]:
    have = {pid for pid in PROVIDERS if _key_for_provider(pid)}
    return [pid for pid in AUTO_PROVIDER_ORDER if pid in have]


def get_provider_options() -> list[dict[str, str]]:
    return [{"id": pid, "label": PROVIDERS[pid]["label"]} for pid in list_available_providers()]


def resolve_provider(preferred: str | None = None) -> str:
    available = list_available_providers()
    if not available:
        raise RuntimeError(
            "No API key found. Add one to .env — see .env.example"
        )
    forced = (preferred or os.getenv("AI_PROVIDER") or "auto").strip().lower()
    if forced == "auto":
        return available[0]
    if forced in available:
        return forced
    if forced in PROVIDERS:
        raise RuntimeError(f"AI_PROVIDER={forced} but its API key is missing.")
    raise RuntimeError(f"Unknown AI_PROVIDER '{forced}'.")


def _parse_json_response(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    return json.loads(raw)


def _parse_segment(segment: str) -> tuple[str, float] | None:
    segment = segment.strip()
    if not segment or not re.search(r"\d", segment):
        return None
    m = re.match(r"^(.+?)\s*[:=\-]?\s*(\d+(?:\.\d+)?)\s*%?\s*$", segment, re.I)
    if not m:
        return None
    label = m.group(1).strip(" .:-")
    for word in ("sales", "revenue", "units", "count", "value", "amount"):
        label = re.sub(rf"\b{word}\b", "", label, flags=re.I).strip()
    if not label or label.lower() in _SKIP_LABELS:
        return None
    return label, float(m.group(2))


def _is_descriptive_text(text: str) -> bool:
    """Return True if the text looks like a paragraph/analysis rather than raw data."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    # Many lines that are full sentences → descriptive
    sentence_lines = sum(1 for l in lines if len(l.split()) > 6)
    if len(lines) >= 4 and sentence_lines / max(len(lines), 1) > 0.5:
        return True
    # Long single-block text with typical analysis keywords
    analysis_keywords = re.compile(
        r"\b(chart|axis|label|title|legend|background|gridline|pattern|takeaway|series|highest|lowest|peak|drop|shows?|implies?|measures?|approximately|overall)\b",
        re.I,
    )
    if len(text) > 200 and len(analysis_keywords.findall(text)) >= 3:
        return True
    return False


# Short labels that are valid data labels (months, quarters, etc.)
_SHORT_LABEL = re.compile(
    r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|q[1-4]|[a-z]{1,12})$", re.I
)


def try_local_parse(text: str) -> dict | None:
    text = text.strip()
    if not re.search(r"\d", text):
        return None
    # Descriptive/analytical text should go to AI, not local parser
    if _is_descriptive_text(text):
        return None
    segments = re.split(r"[,;\n|]+", text)
    pairs: list[tuple[str, float]] = []
    seen: set[str] = set()
    for seg in segments:
        parsed = _parse_segment(seg)
        if parsed and parsed[0].lower() not in seen:
            seen.add(parsed[0].lower())
            pairs.append(parsed)
    if len(pairs) < 2:
        for m in re.finditer(r"([A-Za-z][A-Za-z0-9\s\-]{0,20}?)\s+(\d+(?:\.\d+)?)\s*%?", text):
            label = m.group(1).strip()
            if label.lower() in _SKIP_LABELS or label.lower() in seen:
                continue
            seen.add(label.lower())
            pairs.append((label, float(m.group(2))))
    if len(pairs) < 2:
        return None
    # Reject if any label looks like a long sentence fragment (more than 4 words)
    if any(len(lbl.split()) > 4 for lbl, _ in pairs):
        return None
    labels, values = zip(*pairs)
    labels, values = list(labels), list(values)
    total = sum(values)
    has_pct = "%" in text
    if has_pct or (len(values) <= 10 and 95 <= total <= 100.5):
        chart_type = "pie"
    elif _TIME_WORDS.search(text):
        chart_type = "line"
    else:
        chart_type = "bar"
    return {
        "chartable": True,
        "chart_type": chart_type,
        "title": "Chart",
        "labels": labels,
        "datasets": [{"label": "Values", "data": values}],
    }


def _looks_non_chart(text: str) -> str | None:
    t = text.strip().lower()
    if not t:
        return "Please enter some text with data."
    if not re.search(r"\d", t):
        return "No numbers found — cannot create a graph."
    if len(t) < 80 and re.match(
        r"^(hi|hello|hey|thanks|thank you|ok|okay|yes|no|help|what|how|why)\b", t
    ):
        return "This looks like a greeting, not chart data."
    return None


def _extract_gemini(text: str, provider_id: str) -> dict:
    import google.generativeai as genai

    cfg = PROVIDERS[provider_id]
    genai.configure(api_key=_key_for_provider(provider_id))
    model = genai.GenerativeModel(cfg["model"], system_instruction=AI_PROMPT)
    response = model.generate_content(
        text,
        generation_config=genai.types.GenerationConfig(
            temperature=0,
            max_output_tokens=600,
            response_mime_type="application/json",
        ),
    )
    return _parse_json_response(response.text)


def _extract_openai_compatible(text: str, provider_id: str) -> dict:
    from openai import OpenAI

    cfg = PROVIDERS[provider_id]
    kwargs: dict = {"api_key": _key_for_provider(provider_id)}
    if "base_url" in cfg:
        kwargs["base_url"] = cfg["base_url"]
    client = OpenAI(**kwargs)
    response = client.chat.completions.create(
        model=cfg["model"],
        messages=[
            {"role": "system", "content": AI_PROMPT},
            {"role": "user", "content": text},
        ],
        temperature=0,
        max_tokens=600,
        response_format={"type": "json_object"},
    )
    return _parse_json_response(response.choices[0].message.content or "{}")


@lru_cache(maxsize=64)
def _ai_extract_cached(text: str, provider_id: str) -> str:
    if provider_id == "gemini":
        payload = _extract_gemini(text, provider_id)
    else:
        payload = _extract_openai_compatible(text, provider_id)
    return json.dumps(payload)


def ai_extract(text: str, provider_id: str) -> dict:
    return json.loads(_ai_extract_cached(text, provider_id))


def recommend_chart_type(text: str) -> dict[str, str]:
    """Suggest a chart type and explain why (for UI hints)."""
    text = text.strip()
    if not text:
        g = CHART_TYPE_GUIDE["auto"]
        return {
            "type": "auto",
            "label": g["label"],
            "when": g["when"],
            "example": g["example"],
            "reason": "Paste your data above, then pick a chart type or use Auto.",
        }

    local = try_local_parse(text)
    if local:
        ct = local["chart_type"]
        g = CHART_TYPE_GUIDE.get(ct, CHART_TYPE_GUIDE["bar"])
        reasons = {
            "line": "Detected time-style labels (months, quarters, etc.) — a line chart fits trends.",
            "pie": "Detected percentages or shares that add up to a whole — a pie chart fits best.",
            "bar": "Detected categories to compare — a bar chart fits best.",
            "doughnut": "Detected shares of a total — a doughnut chart fits best.",
        }
        return {
            "type": ct,
            "label": g["label"],
            "when": g["when"],
            "example": g["example"],
            "reason": reasons.get(ct, "Auto-detected from your data."),
        }

    if "%" in text:
        g = CHART_TYPE_GUIDE["pie"]
        return {
            "type": "pie",
            "label": g["label"],
            "when": g["when"],
            "example": g["example"],
            "reason": "Your text includes percentages — try a pie or doughnut chart.",
        }
    if _TIME_WORDS.search(text):
        g = CHART_TYPE_GUIDE["line"]
        return {
            "type": "line",
            "label": g["label"],
            "when": g["when"],
            "example": g["example"],
            "reason": "Your text mentions time periods — try a line chart.",
        }
    g = CHART_TYPE_GUIDE["bar"]
    return {
        "type": "bar",
        "label": g["label"],
        "when": g["when"],
        "example": g["example"],
        "reason": "Comparing named items — try a bar chart, or use Auto.",
    }


def apply_chart_type(payload: dict, requested: str) -> dict:
    """Use the chart type the user asked for (unless Auto)."""
    if requested and requested != "auto" and requested in CHART_TYPES:
        payload["chart_type"] = requested
    return payload


def extract_chart_data(
    text: str, provider_id: str, chart_type: str = "auto"
) -> tuple[dict, str]:
    quick_err = _looks_non_chart(text)
    if quick_err:
        return {"chartable": False, "message": quick_err}, "local"
    local = try_local_parse(text)
    if local is not None:
        return apply_chart_type(local, chart_type), "local"

    ai_text = text
    if chart_type != "auto":
        ai_text = f"{text}\n\nUser requested chart_type: {chart_type}."
    payload = ai_extract(ai_text, provider_id)
    return apply_chart_type(payload, chart_type), PROVIDERS[provider_id]["label"]


def validate(payload: dict) -> tuple[bool, str]:
    if not payload.get("chartable"):
        return False, payload.get("message", "Cannot create a graph for this input.")
    labels = payload.get("labels") or []
    datasets = payload.get("datasets") or []
    if not datasets:
        return False, "No chart data found."
    ct = str(payload.get("chart_type", "bar")).lower()
    if ct not in CHART_TYPES:
        payload["chart_type"] = "bar"
        ct = "bar"
    # scatter: data is list of {x, y} objects — supports multiple datasets
    if ct == "scatter":
        for i, ds in enumerate(datasets):
            d = ds.get("data", [])
            if not d:
                return False, f"Dataset {i + 1} has no data."
            # normalise: if data is list of 2-element lists, convert to {x,y}
            normalised = []
            for pt in d:
                if isinstance(pt, dict):
                    normalised.append(pt)
                elif isinstance(pt, (list, tuple)) and len(pt) == 2:
                    normalised.append({"x": pt[0], "y": pt[1]})
                else:
                    return False, f"Dataset {i + 1} has invalid point format."
            ds["data"] = normalised
        return True, ""
    # histogram: raw values list — no labels needed
    if ct == "histogram":
        for i, ds in enumerate(datasets):
            d = ds.get("data", [])
            if not d:
                return False, f"Dataset {i + 1} has no data."
        return True, ""
    # boxplot: data is list of lists (one per group), labels must match
    if ct == "boxplot":
        if not labels:
            return False, "Box plot requires group labels."
        n = len(labels)
        for i, ds in enumerate(datasets):
            d = ds.get("data", [])
            if len(d) != n:
                return False, f"Dataset {i + 1} length does not match labels."
        return True, ""
    # bar / line / pie / doughnut
    if not labels:
        return False, "No chart data found."
    n = len(labels)
    for i, ds in enumerate(datasets):
        if len(ds.get("data", [])) != n:
            return False, f"Dataset {i + 1} length does not match labels."
    return True, ""
