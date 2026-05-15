"""
Streamlit UI for Chart Bot (optional — use web_app.py for Flask instead).
Run: py -3.12 -m streamlit run chart_bot.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

import chart_core as core


def render_chart(payload: dict) -> None:
    chart_type = str(payload.get("chart_type", "bar")).lower()
    labels = [str(x) for x in payload["labels"]]
    values = [float(v) for v in payload["datasets"][0]["data"]]

    if chart_type in ("pie", "doughnut"):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
        if chart_type == "doughnut":
            ax.add_artist(plt.Circle((0, 0), 0.55, fc="white"))
        ax.axis("equal")
        st.pyplot(fig, clear_on_render=True)
        plt.close(fig)
        return

    df = {label: value for label, value in zip(labels, values, strict=True)}
    if chart_type == "line":
        st.line_chart(df)
    else:
        st.bar_chart(df)


def run_app() -> None:
    st.set_page_config(page_title="Chart Bot", page_icon="📊", layout="centered")
    st.title("Data Analyst Chart Bot")
    st.caption("Simple data = instant chart · complex text uses your chosen AI")

    available = core.list_available_providers()
    with st.sidebar:
        st.subheader("AI provider")
        if not available:
            st.error("No API key in `.env`. See `.env.example`.")
            provider_id = None
        else:
            labels = {pid: core.PROVIDERS[pid]["label"] for pid in available}
            default = core.resolve_provider()
            idx = available.index(default) if default in available else 0
            provider_id = st.selectbox(
                "Use API",
                available,
                index=idx,
                format_func=lambda x: labels[x],
            )
            st.caption("Or run Flask: `py -3.12 web_app.py` → http://127.0.0.1:5000")

    st.subheader("What type of chart do you need?")
    chart_options = list(core.CHART_TYPE_GUIDE.keys())
    chart_type = st.selectbox(
        "Chart type",
        chart_options,
        format_func=lambda x: core.CHART_TYPE_GUIDE[x]["label"],
        label_visibility="collapsed",
    )
    guide = core.CHART_TYPE_GUIDE[chart_type]
    st.info(f"**When to use:** {guide['when']}\n\n**Example:** `{guide['example']}`")

    with st.form("chart_form", clear_on_submit=False):
        text = st.text_area(
            "Enter your data as text",
            height=120,
            placeholder=guide["example"],
        )
        if text.strip():
            rec = core.recommend_chart_type(text.strip())
            if rec.get("reason"):
                st.caption(f"Tip: {rec['reason']}")
        c1, c2 = st.columns(2)
        with c1:
            submitted = st.form_submit_button("Generate chart", type="primary", use_container_width=True)
        with c2:
            cleared = st.form_submit_button("Clear", use_container_width=True)

    if cleared:
        for key in ("chart_payload", "chart_meta"):
            st.session_state.pop(key, None)
        st.rerun()

    if submitted:
        if not provider_id:
            st.error("Add at least one API key to `.env`.")
            st.stop()

        t0 = time.perf_counter()
        try:
            result, source = core.extract_chart_data(
                text.strip(), provider_id, chart_type
            )
        except json.JSONDecodeError:
            st.error("Could not read AI response.")
            st.stop()
        except Exception as exc:
            err = str(exc)
            if "429" in err or "quota" in err.lower():
                st.error("API quota exceeded. Try another provider.")
            else:
                st.error(f"Error: {exc}")
            st.stop()

        ok, msg = core.validate(result)
        elapsed = time.perf_counter() - t0
        if not ok:
            st.warning(msg)
            st.stop()

        st.session_state.chart_payload = result
        st.session_state.chart_meta = {
            "title": result.get("title", "Chart"),
            "type": result.get("chart_type", "bar"),
            "source": source,
            "seconds": round(elapsed, 2),
        }

    if st.session_state.get("chart_payload"):
        meta = st.session_state.chart_meta
        st.subheader(meta.get("title", "Chart"))
        src = meta.get("source", "local")
        sec = meta.get("seconds", 0)
        if src == "local":
            st.caption(f"**{meta.get('type', 'bar')}** chart · parsed locally in **{sec}s**")
        else:
            st.caption(f"**{meta.get('type', 'bar')}** chart · {src} · **{sec}s**")
        render_chart(st.session_state.chart_payload)

    st.divider()
    st.caption("Charts stay in this session only — nothing saved to disk.")


def launch_streamlit() -> None:
    import subprocess

    script = str(Path(__file__).resolve())
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                script,
                "--server.address",
                "127.0.0.1",
                "--server.port",
                "8501",
                "--browser.gatherUsageStats",
                "false",
            ]
        )
    )


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx() is None:
        launch_streamlit()
    else:
        run_app()
