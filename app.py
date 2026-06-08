"""
Youth Hockey Coach Portal — Streamlit application.

Environment variables:
    ANTHROPIC_API_KEY  Required. Anthropic API key for Claude 3.5 Sonnet.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import anthropic
import pandas as pd
import streamlit as st

from database import get_player_registry, init_db, save_game_log, upsert_player_stats

CLAUDE_MODEL = "claude-3-5-sonnet-20241022"

VEO_PARSE_SYSTEM_PROMPT = """You are a youth hockey analytics assistant for a U11A team.
A coach will paste a weekend Veo match log. Extract structured player statistics.

Return ONLY valid JSON (no markdown fences) with this exact schema:
{
  "match_summary": "One or two sentence summary of the game",
  "players": [
    {
      "player_name": "Full player name as written in the log",
      "goals": 0,
      "assists": 0,
      "puck_tracking_kpi": 0.0,
      "puck_protection_kpi": 0.0
    }
  ]
}

Rules:
- goals and assists must be non-negative integers inferred from the log events.
- puck_tracking_kpi and puck_protection_kpi are 0–100 scores estimating positional
  awareness / off-puck support (tracking) and puck retention under pressure (protection).
  Base these on described touches, turnovers, recoveries, and defensive plays when explicit
  metrics are absent.
- Include every player mentioned with meaningful ice time or notable events.
- If a player appears multiple times, aggregate their totals into one entry.
- Use 0 for unknown counting stats and reasonable KPI estimates from context.
- player_name must be a plain string, not an object."""

HOCKEY_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --ice: #7dd3fc;
        --ice-dim: #38bdf8;
        --rink: #0b1220;
        --boards: #111827;
        --accent: #f97316;
        --accent-soft: rgba(249, 115, 22, 0.15);
        --text: #f8fafc;
        --muted: #94a3b8;
        --card: #1e293b;
        --border: #334155;
        --success: #22c55e;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, var(--rink) 0%, #0f172a 45%, var(--boards) 100%);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: var(--boards);
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 720px;
    }

    .portal-header {
        text-align: center;
        padding: 1rem 0 0.5rem;
        margin-bottom: 0.25rem;
    }

    .portal-header h1 {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(135deg, var(--ice) 0%, #e2e8f0 55%, var(--accent) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .portal-header p {
        color: var(--muted);
        font-size: 0.9rem;
        margin: 0.35rem 0 0;
    }

    .stat-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        text-align: center;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }

    .stat-card .label {
        color: var(--muted);
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }

    .stat-card .value {
        color: var(--ice);
        font-size: 1.35rem;
        font-weight: 700;
        margin-top: 0.15rem;
    }

    div[data-testid="stTabs"] button {
        background: transparent;
        color: var(--muted);
        border-radius: 10px 10px 0 0;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0.55rem 1rem;
    }

    div[data-testid="stTabs"] button[aria-selected="true"] {
        background: var(--card);
        color: var(--ice);
        border-bottom: 2px solid var(--accent);
    }

    div[data-testid="stTextArea"] textarea,
    div[data-testid="stTextInput"] input {
        background: var(--card) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        font-size: 0.92rem !important;
    }

    div[data-testid="stTextArea"] label,
    div[data-testid="stTextInput"] label,
    .stMarkdown p,
    .stCaption,
    label {
        color: var(--muted) !important;
    }

    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, var(--accent) 0%, #ea580c 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1rem;
        font-weight: 600;
        font-size: 0.95rem;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        box-shadow: 0 4px 14px rgba(249, 115, 22, 0.35);
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 18px rgba(249, 115, 22, 0.45);
        color: white;
        border: none;
    }

    .stButton > button:disabled {
        opacity: 0.55;
        transform: none;
        box-shadow: none;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 14px;
        overflow: hidden;
        background: var(--card);
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
        border: 1px solid var(--border);
    }

    .upload-hint {
        background: var(--accent-soft);
        border: 1px solid rgba(249, 115, 22, 0.35);
        border-radius: 12px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        color: #fdba74;
        margin-bottom: 1rem;
        line-height: 1.45;
    }

    .empty-state {
        text-align: center;
        padding: 2rem 1rem;
        color: var(--muted);
        border: 1px dashed var(--border);
        border-radius: 14px;
        background: rgba(30, 41, 59, 0.5);
    }

    @media (max-width: 640px) {
        .block-container {
            padding-left: 0.85rem;
            padding-right: 0.85rem;
        }

        .portal-header h1 {
            font-size: 1.4rem;
        }

        .stat-card .value {
            font-size: 1.15rem;
        }

        div[data-testid="stTabs"] button {
            font-size: 0.8rem;
            padding: 0.45rem 0.65rem;
        }
    }
</style>
"""


def inject_styles() -> None:
    st.markdown(HOCKEY_CSS, unsafe_allow_html=True)


def get_api_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return key or None


def extract_json_payload(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Claude response did not contain valid JSON.")
        return json.loads(cleaned[start : end + 1])


def validate_parsed_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Parsed payload must be a JSON object.")

    players = payload.get("players")
    if not isinstance(players, list):
        raise ValueError("Parsed payload is missing a 'players' list.")

    normalized_players: list[dict[str, Any]] = []
    for entry in players:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("player_name", "")).strip()
        if not name:
            continue
        normalized_players.append(
            {
                "player_name": name,
                "goals": max(0, int(entry.get("goals", 0) or 0)),
                "assists": max(0, int(entry.get("assists", 0) or 0)),
                "puck_tracking_kpi": float(entry.get("puck_tracking_kpi", 0) or 0),
                "puck_protection_kpi": float(entry.get("puck_protection_kpi", 0) or 0),
            }
        )

    if not normalized_players:
        raise ValueError("No player records were extracted from the match log.")

    summary = str(payload.get("match_summary", "")).strip()
    return {"match_summary": summary, "players": normalized_players}


def process_veo_log_with_claude(log_text: str, api_key: str) -> dict[str, Any]:
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=4096,
        temperature=0.2,
        system=VEO_PARSE_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    "Parse this Veo weekend match log and return the required JSON schema.\n\n"
                    f"--- MATCH LOG START ---\n{log_text}\n--- MATCH LOG END ---"
                ),
            }
        ],
    )

    text_blocks = [block.text for block in message.content if block.type == "text"]
    if not text_blocks:
        raise ValueError("Claude returned an empty response.")

    raw_response = "\n".join(text_blocks)
    payload = extract_json_payload(raw_response)
    return validate_parsed_payload(payload)


def render_header() -> None:
    st.markdown(
        """
        <div class="portal-header">
            <h1>🏒 Tigers Coach Portal</h1>
            <p>U11A — Game logs &amp; player registry</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_registry_metrics(df: pd.DataFrame) -> None:
    total_players = len(df)
    total_goals = int(df["Goals"].sum()) if not df.empty else 0
    total_assists = int(df["Assists"].sum()) if not df.empty else 0
    avg_tracking = round(float(df["Puck Tracking KPI"].mean()), 1) if not df.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        (c1, "Players", total_players),
        (c2, "Goals", total_goals),
        (c3, "Assists", total_assists),
        (c4, "Avg Tracking", avg_tracking),
    ]
    for col, label, value in metrics:
        with col:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="label">{label}</div>
                    <div class="value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_player_registry() -> None:
    df = get_player_registry()
    render_registry_metrics(df)

    st.markdown("#### Player Registry")
    if df.empty:
        st.markdown(
            """
            <div class="empty-state">
                No players in the registry yet.<br>
                Upload a weekend Veo match log to populate stats.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    styled = df.style.format(
        {
            "Goals": "{:.0f}",
            "Assists": "{:.0f}",
            "Puck Tracking KPI": "{:.1f}",
            "Puck Protection KPI": "{:.1f}",
        }
    ).set_properties(
        **{
            "background-color": "#1e293b",
            "color": "#f8fafc",
            "border-color": "#334155",
            "font-size": "0.9rem",
        }
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=min(520, 56 + len(df) * 38),
    )


def render_game_log_upload() -> None:
    st.markdown(
        """
        <div class="upload-hint">
            Paste your weekend <strong>Veo match log</strong> below. Claude 3.5 Sonnet will
            extract goals, assists, and puck KPIs, then update the player registry.
        </div>
        """,
        unsafe_allow_html=True,
    )

    log_text = st.text_area(
        "Veo match log",
        height=280,
        placeholder=(
            "Paste the full Veo export here — events, timestamps, player tags, "
            "and notes from the weekend game(s)."
        ),
        label_visibility="collapsed",
    )

    api_key = get_api_key()
    if not api_key:
        st.error(
            "ANTHROPIC_API_KEY is not configured. Set it as an environment variable "
            "before starting the app."
        )

    submit_disabled = not log_text.strip() or not api_key
    if st.button("Process Match Log", type="primary", disabled=submit_disabled):
        with st.spinner("Analyzing match log with Claude 3.5 Sonnet…"):
            try:
                result = process_veo_log_with_claude(log_text.strip(), api_key)
                for player in result["players"]:
                    upsert_player_stats(player)
                save_game_log(log_text.strip(), result.get("match_summary", ""))

                st.success(
                    f"Processed {len(result['players'])} player(s) and updated the registry."
                )
                if result.get("match_summary"):
                    st.info(result["match_summary"])
            except anthropic.APIError as exc:
                st.error(f"Anthropic API error: {exc}")
            except (ValueError, json.JSONDecodeError) as exc:
                st.error(f"Could not parse Claude response: {exc}")
            except Exception as exc:
                st.error(f"Unexpected error while processing the log: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="Tigers Coach Portal",
        page_icon="🏒",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    init_db()
    inject_styles()
    render_header()

    tab_upload, tab_registry = st.tabs(["Game Log Upload", "Player Registry"])

    with tab_upload:
        render_game_log_upload()

    with tab_registry:
        render_player_registry()


if __name__ == "__main__":
    main()
