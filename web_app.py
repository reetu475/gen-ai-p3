"""
Flask web app for Chart Bot (alternative to Streamlit).
Run: py -3.12 web_app.py
Open: http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import time

from flask import Flask, jsonify, render_template, request

import chart_core as core

app = Flask(__name__)


@app.get("/")
def index():
    providers = core.get_provider_options()
    default = core.resolve_provider() if providers else ""
    return render_template(
        "index.html",
        providers=providers,
        default_provider=default,
        chart_types=core.CHART_TYPE_GUIDE,
    )


@app.get("/api/providers")
def api_providers():
    return jsonify({"providers": core.get_provider_options(), "default": core.resolve_provider()})


@app.get("/api/chart-guide")
def api_chart_guide():
    return jsonify({"types": core.CHART_TYPE_GUIDE})


@app.post("/api/recommend")
def api_recommend():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    return jsonify(core.recommend_chart_type(text))


@app.post("/api/chart")
def api_chart():
    body = request.get_json(silent=True) or {}
    text = (body.get("text") or "").strip()
    provider_id = (body.get("provider") or core.resolve_provider()).strip().lower()
    chart_type = (body.get("chart_type") or "auto").strip().lower()

    if not text:
        return jsonify({"ok": False, "message": "Please enter some text with data."}), 400

    available = core.list_available_providers()
    if provider_id not in available:
        if not available:
            return jsonify({"ok": False, "message": "No API key in .env"}), 400
        provider_id = core.resolve_provider()

    t0 = time.perf_counter()
    try:
        payload, source = core.extract_chart_data(text, provider_id, chart_type)
    except json.JSONDecodeError:
        return jsonify({"ok": False, "message": "Could not read AI response."}), 502
    except Exception as exc:
        err = str(exc)
        if "429" in err or "quota" in err.lower():
            return jsonify({"ok": False, "message": "API quota exceeded. Try another provider."}), 429
        return jsonify({"ok": False, "message": err}), 500

    ok, msg = core.validate(payload)
    elapsed = round(time.perf_counter() - t0, 2)
    if not ok:
        return jsonify({"ok": False, "message": msg}), 422

    return jsonify({
        "ok": True,
        "payload": payload,
        "source": source,
        "seconds": elapsed,
        "title": payload.get("title", "Chart"),
        "chart_type": payload.get("chart_type", "bar"),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
