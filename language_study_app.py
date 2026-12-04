"""Local-first Streamlit language study app.

Run with: streamlit run language_study_app.py
Place the supplied dataset files in ./data, or edit CATALOGS below.
"""
from __future__ import annotations

import base64
import html
import json
import sqlite3
import unicodedata
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = ROOT / "study_progress.sqlite3"
AUDIO_DIR = ROOT / "audio" / "korean"

CATALOGS = {
    "Spanish": {
        "dataset": "Duolingo_Spanish_English_Study_Dataset_sorted.txt",
        "units": "Duolingo_Spanish_English_Unit_Index_2026-03-02.tsv",
        "confirmed_current_vocab": "Spanish_Confirmed_Current_Vocabulary_2026-12-03.tsv",
        "target_column": "spanish",
        "default_progress": (3, 11),
    },
    "Korean": {
        "dataset": "Duolingo_Korean_English_Study_Dataset_With_Audio.txt",
        "units": "Duolingo_Korean_English_Unit_Index_2026-11-09.tsv",
        "confirmed_current_vocab": "Korean_Confirmed_Current_Vocabulary_2026-12-03.tsv",
        "target_column": "korean",
        "default_progress": (1, 3),
    },
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def as_python_int(value: object) -> int:
    """Normalize SQLite integers, including old NumPy values stored as BLOBs."""
    if isinstance(value, (bytes, bytearray)):
        return int.from_bytes(value, byteorder="little", signed=True)
    return int(value)


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_database() -> None:
    with connect() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY,
                display_name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS profile_language_progress (
                profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                language TEXT NOT NULL,
                section_no INTEGER NOT NULL,
                unit_no INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (profile_id, language)
            );
            CREATE TABLE IF NOT EXISTS card_state (
                profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                language TEXT NOT NULL,
                vocab_id TEXT NOT NULL,
                direction TEXT NOT NULL,
                repetitions INTEGER NOT NULL DEFAULT 0,
                lapses INTEGER NOT NULL DEFAULT 0,
                due_at TEXT NOT NULL,
                last_reviewed_at TEXT,
                PRIMARY KEY (profile_id, language, vocab_id, direction)
            );
            CREATE TABLE IF NOT EXISTS review_events (
                id INTEGER PRIMARY KEY,
                profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                language TEXT NOT NULL,
                vocab_id TEXT NOT NULL,
                direction TEXT NOT NULL,
                rating TEXT NOT NULL,
                answered_at TEXT NOT NULL,
                was_new INTEGER NOT NULL DEFAULT 0,
                is_extra_practice INTEGER NOT NULL DEFAULT 0,
                response_time_seconds REAL
            );
            CREATE TABLE IF NOT EXISTS workload_settings (
                profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                language TEXT NOT NULL,
                new_cards_per_day INTEGER NOT NULL DEFAULT 10,
                answer_events_per_day INTEGER NOT NULL DEFAULT 60,
                PRIMARY KEY (profile_id, language)
            );
            """
        )
        # Lightweight migrations for databases created by earlier app versions.
        card_columns = {row[1] for row in con.execute("PRAGMA table_info(card_state)")}
        if "interval_days" not in card_columns:
            con.execute("ALTER TABLE card_state ADD COLUMN interval_days REAL NOT NULL DEFAULT 0")
        if "phase" not in card_columns:
            con.execute("ALTER TABLE card_state ADD COLUMN phase TEXT NOT NULL DEFAULT 'review'")
        event_columns = {row[1] for row in con.execute("PRAGMA table_info(review_events)")}
        if "was_new" not in event_columns:
            con.execute("ALTER TABLE review_events ADD COLUMN was_new INTEGER NOT NULL DEFAULT 0")
        if "is_extra_practice" not in event_columns:
            con.execute("ALTER TABLE review_events ADD COLUMN is_extra_practice INTEGER NOT NULL DEFAULT 0")


@st.cache_data(show_spinner=False)
def load_tsv(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    return pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)


def catalog_files(language: str) -> tuple[Path, Path]:
    spec = CATALOGS[language]
    return DATA_DIR / spec["dataset"], DATA_DIR / spec["units"]


def catalog_ready(language: str) -> bool:
    return all(path.exists() for path in catalog_files(language))


def normalize_vocab(value: object) -> str:
    """Make exact Korean-headword matching robust to harmless Unicode/space differences."""
    return " ".join(unicodedata.normalize("NFC", str(value)).casefold().split())


@st.cache_data(show_spinner=False)
def load_confirmed_current_vocab(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    return pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False)


def apply_progress_overlay(dataset: pd.DataFrame, language: str) -> pd.DataFrame:
    """Add, rather than replace, the learner's confirmed-current vocabulary.

    Exact deck matches retain their supplied examples and audio. Confirmed words that
    do not exist as deck headwords become clearly labelled text-only supplemental
    cards, so the current-vocabulary queue never silently loses learner-confirmed
    material.
    """
    spec = CATALOGS[language]
    overlay_filename = spec.get("confirmed_current_vocab")
    if not overlay_filename:
        return dataset
    target_column = spec["target_column"]
    overlay_path = DATA_DIR / overlay_filename
    if not overlay_path.exists():
        dataset = dataset.copy()
        dataset["manual_progress_order"] = pd.NA
        dataset["is_confirmed_available"] = False
        return dataset

    overlay = load_confirmed_current_vocab(str(overlay_path))
    sequence = {
        normalize_vocab(getattr(row, target_column)): int(row.manual_order)
        for row in overlay.itertuples(index=False)
    }
    dataset = dataset.copy()
    existing = {normalize_vocab(value) for value in dataset[target_column]}
    supplemental_rows: list[dict[str, object]] = []
    for row in overlay.itertuples(index=False):
        headword = normalize_vocab(getattr(row, target_column))
        if headword in existing:
            continue
        supplemental = {column: "" for column in dataset.columns}
        supplemental.update(
            {
                "id": f"manual_{language.lower()}_{int(row.manual_order):04d}",
                "type": "Manual confirmed vocabulary (text-only supplemental card)",
                target_column: getattr(row, target_column),
                "english": row.english_gloss,
                "descriptors": "Learner-confirmed current vocabulary; no matching Anki deck headword or audio.",
                "source_order": f"manual-{int(row.manual_order):03d}",
                "mapping_status": "manual_confirmed_current_vocab",
                "mapping_confidence": "learner_confirmed",
                "is_confirmed_available_at_user_progress": "true",
            }
        )
        supplemental_rows.append(supplemental)
    if supplemental_rows:
        dataset = pd.concat([dataset, pd.DataFrame(supplemental_rows)], ignore_index=True)
    dataset["manual_progress_order"] = dataset[target_column].map(
        lambda value: sequence.get(normalize_vocab(value), pd.NA)
    )
    dataset["is_confirmed_available"] = dataset["manual_progress_order"].notna()
    return dataset


def anchor_vocab_to_course_units(dataset: pd.DataFrame, units: pd.DataFrame, language: str) -> pd.DataFrame:
    """Create a transparent, provisional unit map from cumulative vocabulary order.

    The manually supplied lists run newest to oldest. Their oldest terms are mapped
    forward across the public course-unit sequence through the current anchor point.
    This makes the Section/Unit control operational without falsely claiming a
    verified Duolingo word-to-unit export.
    """
    if "is_confirmed_available" not in dataset:
        return dataset
    anchor_section, anchor_unit = CATALOGS[language]["default_progress"]
    anchor_rows = units[
        (units["curriculum_section"].astype(int) == anchor_section)
        & (units["curriculum_unit"].astype(int) == anchor_unit)
    ]
    if anchor_rows.empty:
        return dataset
    anchor_order = int(anchor_rows.iloc[0]["course_unit_order"])
    available_units = units[units["course_unit_order"].astype(int) <= anchor_order].sort_values("course_unit_order")
    unique_orders = sorted(dataset.loc[dataset["is_confirmed_available"], "manual_progress_order"].dropna().astype(int).unique())
    if available_units.empty or not unique_orders:
        return dataset

    # Manual order is newest -> oldest; invert it before spreading terms over units.
    total_words = len(unique_orders)
    total_units = len(available_units)
    order_to_course_order: dict[int, int] = {}
    for manual_order in unique_orders:
        learning_rank = total_words - manual_order
        unit_index = min((learning_rank * total_units) // total_words, total_units - 1)
        order_to_course_order[manual_order] = int(available_units.iloc[unit_index]["course_unit_order"])

    dataset = dataset.copy()
    dataset["provisional_course_unit_order"] = dataset["manual_progress_order"].map(order_to_course_order)
    dataset["unit_mapping_status"] = "provisional_sequence_anchor"
    return dataset


def profiles() -> list[sqlite3.Row]:
    with connect() as con:
        return con.execute("SELECT * FROM profiles ORDER BY display_name").fetchall()


def create_profile(display_name: str) -> int:
    name = display_name.strip()
    if not name:
        raise ValueError("Enter a profile name.")
    with connect() as con:
        con.execute("INSERT INTO profiles(display_name, created_at) VALUES (?, ?)", (name, now_iso()))
        return con.execute("SELECT id FROM profiles WHERE display_name = ?", (name,)).fetchone()[0]


def get_progress(profile_id: int, language: str) -> tuple[int, int]:
    default = CATALOGS[language]["default_progress"]
    with connect() as con:
        row = con.execute(
            "SELECT section_no, unit_no FROM profile_language_progress WHERE profile_id = ? AND language = ?",
            (profile_id, language),
        ).fetchone()
    return (as_python_int(row["section_no"]), as_python_int(row["unit_no"])) if row else default


def save_progress(profile_id: int, language: str, section_no: int, unit_no: int) -> None:
    # Streamlit selection values may be NumPy integers. sqlite3 stores those as
    # BLOBs unless they are converted explicitly to native Python integers.
    section_no, unit_no = int(section_no), int(unit_no)
    with connect() as con:
        con.execute(
            """INSERT INTO profile_language_progress(profile_id, language, section_no, unit_no, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(profile_id, language) DO UPDATE SET
                   section_no=excluded.section_no, unit_no=excluded.unit_no, updated_at=excluded.updated_at""",
            (profile_id, language, section_no, unit_no, now_iso()),
        )


def workload_settings(profile_id: int, language: str) -> tuple[int, int]:
    with connect() as con:
        row = con.execute(
            "SELECT new_cards_per_day, answer_events_per_day FROM workload_settings WHERE profile_id=? AND language=?",
            (profile_id, language),
        ).fetchone()
    return (int(row["new_cards_per_day"]), int(row["answer_events_per_day"])) if row else (10, 60)


def save_workload_settings(profile_id: int, language: str, new_cards_per_day: int, answer_events_per_day: int) -> None:
    with connect() as con:
        con.execute(
            """INSERT INTO workload_settings(profile_id, language, new_cards_per_day, answer_events_per_day)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(profile_id, language) DO UPDATE SET
                 new_cards_per_day=excluded.new_cards_per_day,
                 answer_events_per_day=excluded.answer_events_per_day""",
            (profile_id, language, int(new_cards_per_day), int(answer_events_per_day)),
        )


def today_workload(profile_id: int, language: str) -> tuple[int, int]:
    """Return (new cards introduced, answer events) for the current UTC study day."""
    today = datetime.now(timezone.utc).date().isoformat()
    with connect() as con:
        row = con.execute(
            """SELECT COUNT(DISTINCT CASE WHEN was_new=1 THEN vocab_id END) AS new_cards,
                      COUNT(*) AS answer_events
               FROM review_events
               WHERE profile_id=? AND language=? AND substr(answered_at, 1, 10)=?
                 AND is_extra_practice=0""",
            (profile_id, language, today),
        ).fetchone()
    return int(row["new_cards"]), int(row["answer_events"])


def estimated_daily_reviews(profile_id: int, language: str) -> float:
    """Anki-style future-load estimate: sum of 1 / interval across scheduled cards."""
    with connect() as con:
        rows = con.execute(
            "SELECT interval_days FROM card_state WHERE profile_id=? AND language=?",
            (profile_id, language),
        ).fetchall()
    return sum(1 / max(float(row["interval_days"]), 1.0) for row in rows)


def state_for(profile_id: int, language: str, vocab_id: str, direction: str) -> sqlite3.Row | None:
    with connect() as con:
        return con.execute(
            "SELECT * FROM card_state WHERE profile_id=? AND language=? AND vocab_id=? AND direction=?",
            (profile_id, language, vocab_id, direction),
        ).fetchone()


def due_ids(profile_id: int, language: str, direction: str) -> list[str]:
    query = """SELECT vocab_id FROM card_state
               WHERE profile_id=? AND language=? AND due_at <= ?"""
    params: list[object] = [profile_id, language, now_iso()]
    if direction != "Mixed":
        query += " AND direction=?"
        params.append(direction)
    query += " ORDER BY due_at"
    with connect() as con:
        return [str(r[0]) for r in con.execute(query, params).fetchall()]


def choose_direction(mode: str, vocab_id: str) -> str:
    if mode != "Mixed":
        return mode
    return "Target → English" if int(str(vocab_id)[-1]) % 2 else "English → Target"


def schedule_review(profile_id: int, language: str, vocab_id: str, direction: str, rating: str) -> None:
    old = state_for(profile_id, language, vocab_id, direction)
    repetitions = int(old["repetitions"]) if old else 0
    lapses = int(old["lapses"]) if old else 0
    previous_interval = float(old["interval_days"]) if old else 0.0
    previous_phase = str(old["phase"]) if old else "new"
    was_new = old is None

    # Anki-style learning/relearning steps, followed by expanding review intervals.
    # This is intentionally transparent rather than claiming to be a fitted FSRS model.
    if rating == "Again":
        lapses += 1
        repetitions = 0
        phase, days = "relearning", 10 / 1440  # ten-minute relearning step
        interval_days = 0.0
    elif previous_phase in {"new", "learning", "relearning"}:
        repetitions += 1
        if rating == "Hard":
            phase, days, interval_days = "learning", 1.0, 1.0
        elif rating == "Good":
            phase, days, interval_days = "review", 2.0, 2.0
        else:  # Easy
            phase, days, interval_days = "review", 4.0, 4.0
    else:
        repetitions += 1
        if rating == "Hard":
            interval_days = max(1.0, round(previous_interval * 1.2))
        elif rating == "Good":
            interval_days = max(previous_interval + 1.0, round(previous_interval * 2.2))
        else:  # Easy
            interval_days = max(previous_interval + 3.0, round(previous_interval * 3.0))
        phase, days = "review", interval_days
    due = (datetime.now(timezone.utc) + timedelta(days=days)).isoformat()
    with connect() as con:
        con.execute(
            """INSERT INTO card_state(profile_id, language, vocab_id, direction, repetitions, lapses, due_at, last_reviewed_at, interval_days, phase)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(profile_id, language, vocab_id, direction) DO UPDATE SET
                   repetitions=excluded.repetitions, lapses=excluded.lapses, due_at=excluded.due_at,
                   last_reviewed_at=excluded.last_reviewed_at, interval_days=excluded.interval_days,
                   phase=excluded.phase""",
            (profile_id, language, vocab_id, direction, repetitions, lapses, due, now_iso(), interval_days, phase),
        )
        con.execute(
            """INSERT INTO review_events(profile_id, language, vocab_id, direction, rating, answered_at, was_new, is_extra_practice)
               VALUES (?, ?, ?, ?, ?, ?, ?, 0)""",
            (profile_id, language, vocab_id, direction, rating, now_iso(), int(was_new)),
        )


def record_extra_practice(profile_id: int, language: str, vocab_id: str, direction: str, rating: str) -> None:
    """Log a cram-style repetition without changing the card's scheduled due date."""
    with connect() as con:
        con.execute(
            """INSERT INTO review_events(profile_id, language, vocab_id, direction, rating, answered_at, was_new, is_extra_practice)
               VALUES (?, ?, ?, ?, ?, ?, 0, 1)""",
            (profile_id, language, vocab_id, direction, rating, now_iso()),
        )


def ensure_korean_audio() -> str:
    """Extract original APKG media locally once; browser deployment should use cloud storage instead."""
    package = DATA_DIR / "Duolingo_Korean_Vocabulary_with_Audio.apkg"
    if not package.exists():
        return "Put the original Korean APKG in data/ to enable local audio extraction."
    if any(AUDIO_DIR.glob("*.mp3")):
        return "Korean audio is ready."
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(package) as archive:
        media = json.loads(archive.read("media").decode("utf-8"))
        for numeric_name, original_name in media.items():
            if original_name.endswith(".mp3"):
                (AUDIO_DIR / original_name).write_bytes(archive.read(numeric_name))
    return "Korean MP3 files extracted locally."


def unit_choices(units: pd.DataFrame, current_section: int) -> pd.DataFrame:
    return units[units["curriculum_section"].astype(int) == current_section].copy()


def row_for_id(dataset: pd.DataFrame, vocab_id: str) -> pd.Series | None:
    found = dataset[dataset["id"].astype(str) == str(vocab_id)]
    return found.iloc[0] if not found.empty else None


def study_candidates(dataset: pd.DataFrame, language: str, selected_course_order: int | None = None) -> pd.DataFrame:
    """Keep full datasets intact while limiting card queues to confirmed current vocabulary."""
    if "is_confirmed_available" in dataset:
        available = dataset[dataset["is_confirmed_available"]].sort_values(
            ["manual_progress_order", "id"]
        )
        if selected_course_order is not None and "provisional_course_unit_order" in available:
            available = available[available["provisional_course_unit_order"] <= selected_course_order]
        # Some supplied decks contain more than one card with the same headword.
        # Keep one canonical deck card per manually supplied vocabulary item; the
        # remaining source cards stay intact in the full dataset.
        return available.drop_duplicates("manual_progress_order", keep="first").copy()
    return dataset.copy()


def new_candidates(
    dataset: pd.DataFrame,
    profile_id: int,
    language: str,
    direction: str,
    selected_course_order: int | None = None,
) -> pd.DataFrame:
    """Choose unreviewed cards without treating an unverified source order as course order."""
    with connect() as con:
        reviewed = pd.read_sql_query(
            "SELECT DISTINCT vocab_id FROM card_state WHERE profile_id=? AND language=?",
            con,
            params=(profile_id, language),
        )
    available = study_candidates(dataset, language, selected_course_order)
    return available[~available["id"].astype(str).isin(set(reviewed.get("vocab_id", [])))].copy()


def next_study_card(
    dataset: pd.DataFrame,
    profile_id: int,
    language: str,
    direction: str,
    selected_course_order: int,
    new_cards_per_day: int,
    answer_events_per_day: int,
) -> tuple[pd.Series | None, str]:
    """Prioritize due/relearning cards, then introduce a capped number of new cards."""
    new_today, answers_today = today_workload(profile_id, language)
    available = study_candidates(dataset, language, selected_course_order)
    due = [row_for_id(available, vocab_id) for vocab_id in due_ids(profile_id, language, direction)]
    due = [row for row in due if row is not None]
    if answers_today >= answer_events_per_day:
        return None, "Daily answer limit reached. Come back tomorrow, or raise the limit in the sidebar."
    if due:
        return due[0], "due"
    if new_today >= new_cards_per_day:
        return None, "New-card limit reached for today. Your due reviews are complete."
    candidates = new_candidates(dataset, profile_id, language, direction, selected_course_order)
    return (candidates.iloc[0], "new") if not candidates.empty else (None, "No new cards are available at this course position.")


def extra_practice_candidates(
    dataset: pd.DataFrame, profile_id: int, language: str, selected_course_order: int
) -> list[pd.Series]:
    """Return previously studied cards, oldest review first, for non-scheduling extra practice."""
    available = study_candidates(dataset, language, selected_course_order)
    with connect() as con:
        states = con.execute(
            """SELECT vocab_id, MIN(last_reviewed_at) AS first_reviewed
               FROM card_state WHERE profile_id=? AND language=?
               GROUP BY vocab_id ORDER BY first_reviewed""",
            (profile_id, language),
        ).fetchall()
    cards = [row_for_id(available, state["vocab_id"]) for state in states]
    return [card for card in cards if card is not None]


def compact_audio_button(audio_file: Path, label: str = "Play pronunciation") -> None:
    """Render one large play button without Streamlit's duration/progress display."""
    audio_data = base64.b64encode(audio_file.read_bytes()).decode("ascii")
    safe_label = html.escape(label)
    st.iframe(
        f"""
        <style>
          html, body {{ margin: 0; padding: 0; background: transparent; }}
          button {{
            width: 100%; min-height: 44px; border: 1px solid #4f46e5;
            border-radius: 10px; background: #eef2ff; color: #312e81;
            font: 600 15px system-ui, sans-serif; cursor: pointer;
          }}
          button:active {{ background: #ddd6fe; }}
        </style>
        <audio id="flashcard-audio">
          <source src="data:audio/mpeg;base64,{audio_data}" type="audio/mpeg">
        </audio>
        <button type="button" onclick="const audio = document.getElementById('flashcard-audio'); audio.currentTime = 0; audio.play();">▶ {safe_label}</button>
        """,
        height=48,
    )


def show_card(row: pd.Series, language: str, direction: str, revealed: bool) -> None:
    target_col = CATALOGS[language]["target_column"]
    target = row[target_col]
    english = row["english"]
    prompt, answer = (target, english) if direction == "Target → English" else (english, target)
    st.markdown(f"## {prompt}")
    if language == "Korean" and "word_audio_filename" in row and row["word_audio_filename"]:
        audio_file = AUDIO_DIR / row["word_audio_filename"]
        if audio_file.is_file():
            compact_audio_button(audio_file)
    if revealed:
        st.divider()
        st.markdown(f"## {answer}")
        if language == "Korean":
            pronunciation = str(row.get("pronunciation", "")).strip()
            if pronunciation:
                st.caption(f"Pronunciation: {pronunciation}")


def study_page(profile_id: int, profile_name: str, language: str, dataset: pd.DataFrame, units: pd.DataFrame) -> None:
    current_section, current_unit = get_progress(profile_id, language)
    sections = sorted(units["curriculum_section"].astype(int).unique())
    saved_new_limit, saved_answer_limit = workload_settings(profile_id, language)
    with st.sidebar:
        st.divider()
        st.subheader("Study settings")
        section = st.selectbox(
            "Section", sections, index=sections.index(current_section), key=f"study_section::{language}"
        )
        visible_units = unit_choices(units, section)
        labels = {int(r.curriculum_unit): f"Unit {int(r.curriculum_unit)} — {r.unit_title}" for r in visible_units.itertuples()}
        unit_numbers = list(labels)
        default_index = unit_numbers.index(current_unit) if section == current_section and current_unit in unit_numbers else 0
        unit = st.selectbox(
            "Unit", unit_numbers, index=default_index, format_func=lambda n: labels[n], key=f"study_unit::{language}"
        )
        if st.button("Save course position", width="stretch"):
            save_progress(profile_id, language, section, unit)
            st.success(f"Saved S{section} U{unit}.")
        direction = st.selectbox(
            "Card direction", ["Mixed", "Target → English", "English → Target"], key=f"study_direction::{language}"
        )
        practice_mode = st.selectbox(
            "Study mode",
            ["Scheduled review", "Extra practice (no schedule changes)"],
            key=f"practice_mode::{language}",
        )
        selected_course_order = int(
            visible_units.loc[visible_units["curriculum_unit"].astype(int) == unit, "course_unit_order"].iloc[0]
        )
        if "provisional_course_unit_order" in dataset:
            accessible_count = len(study_candidates(dataset, language, selected_course_order))
            st.caption(f"Provisional unit map: {accessible_count} cards available through this unit.")
        st.divider()
        st.subheader("Daily workload")
        new_cards_per_day = st.slider("New cards/day", 0, 30, saved_new_limit, key=f"new_limit::{language}")
        answer_events_per_day = st.slider("Answer events/day", 10, 200, saved_answer_limit, step=5, key=f"answer_limit::{language}")
        if (new_cards_per_day, answer_events_per_day) != (saved_new_limit, saved_answer_limit):
            save_workload_settings(profile_id, language, new_cards_per_day, answer_events_per_day)
        new_today, answers_today = today_workload(profile_id, language)
        st.caption(f"Today: {new_today}/{new_cards_per_day} new · {answers_today}/{answer_events_per_day} answers")
        if practice_mode == "Scheduled review":
            st.caption("Queue order: due/relearning cards first, then new cards.")
        else:
            st.caption("Extra practice repeats studied cards and does not change due dates or daily limits.")
        if st.button("Start a new card", width="stretch"):
            reset_key = f"card::{profile_id}::{language}::{direction}::{selected_course_order}::{practice_mode}"
            st.session_state.pop(reset_key, None)
            st.session_state.pop(f"practice_seen::{reset_key}", None)

    key = f"card::{profile_id}::{language}::{direction}::{selected_course_order}::{practice_mode}"
    if key not in st.session_state:
        st.session_state[key] = None
        st.session_state[f"reveal::{key}"] = False

    if st.session_state[key] is None:
        if practice_mode == "Extra practice (no schedule changes)":
            seen_key = f"practice_seen::{key}"
            seen_ids = set(st.session_state.get(seen_key, []))
            candidates = extra_practice_candidates(dataset, profile_id, language, selected_course_order)
            remaining = [candidate for candidate in candidates if str(candidate["id"]) not in seen_ids]
            if not remaining and candidates:
                seen_ids = set()
                remaining = candidates
            candidate = remaining[0] if remaining else None
            if candidate is not None:
                st.session_state[seen_key] = [*seen_ids, str(candidate["id"])]
            queue_status = "extra" if candidate is not None else "Study one scheduled card first before using Extra practice."
        else:
            candidate, queue_status = next_study_card(
                dataset,
                profile_id,
                language,
                direction,
                selected_course_order,
                new_cards_per_day,
                answer_events_per_day,
            )
        st.session_state[key] = None if candidate is None else candidate.to_dict()
        st.session_state[f"queue_status::{key}"] = queue_status
        st.session_state[f"reveal::{key}"] = False

    card = st.session_state[key]
    if not card:
        st.info(st.session_state.get(f"queue_status::{key}") or "No cards are available in this queue.")
        return
    row = pd.Series(card)
    actual_direction = choose_direction(direction, row["id"])
    revealed = st.session_state[f"reveal::{key}"]
    st.title(f"Study · {language}")
    with st.container(border=True):
        show_card(row, language, actual_direction, revealed)
        if not revealed:
            if st.button("Reveal answer", type="primary", width="stretch"):
                st.session_state[f"reveal::{key}"] = True
                st.rerun()
        else:
            for left_rating, right_rating in [("Again", "Hard"), ("Good", "Easy")]:
                left, right = st.columns(2)
                for column, rating in ((left, left_rating), (right, right_rating)):
                    if column.button(rating, width="stretch"):
                        if practice_mode == "Extra practice (no schedule changes)":
                            record_extra_practice(profile_id, language, str(row["id"]), actual_direction, rating)
                        else:
                            schedule_review(profile_id, language, str(row["id"]), actual_direction, rating)
                        st.session_state[key] = None
                        st.session_state[f"reveal::{key}"] = False
                        st.rerun()


def progress_page(profile_id: int, language: str, units: pd.DataFrame) -> None:
    st.title("Progress and analytics")
    with connect() as con:
        summary = pd.read_sql_query(
            """SELECT direction, COUNT(*) AS reviews,
                      ROUND(100.0 * AVG(CASE WHEN rating != 'Again' THEN 1 ELSE 0 END), 1) AS success_pct
               FROM review_events WHERE profile_id=? AND language=? GROUP BY direction""",
            con,
            params=(profile_id, language),
        )
        due = con.execute("SELECT COUNT(*) FROM card_state WHERE profile_id=? AND language=? AND due_at <= ?", (profile_id, language, now_iso())).fetchone()[0]
    section, unit = get_progress(profile_id, language)
    new_limit, answer_limit = workload_settings(profile_id, language)
    new_today, answers_today = today_workload(profile_id, language)
    a, b = st.columns(2)
    a.metric("Current course position", f"S{section} U{unit}")
    b.metric("Cards due now", due)
    a, b = st.columns(2)
    a.metric("Today", f"{new_today}/{new_limit} new · {answers_today}/{answer_limit} answers")
    b.metric("Estimated daily reviews", f"{estimated_daily_reviews(profile_id, language):.1f}")
    if summary.empty:
        st.info("Answer a few cards to start generating retention statistics.")
    else:
        st.dataframe(summary, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Language Study",
        page_icon="🗂️",
        layout="centered",
        initial_sidebar_state="auto",
    )
    init_database()
    st.sidebar.title("Language Study")
    existing = profiles()
    if not existing:
        st.title("Create your first profile")
        with st.form("first_profile"):
            name = st.text_input("Profile name")
            if st.form_submit_button("Create profile"):
                try:
                    st.session_state["profile_id"] = create_profile(name)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
        return

    profile_names = [p["display_name"] for p in existing]
    selected_name = st.sidebar.selectbox("Profile", profile_names)
    profile = next(p for p in existing if p["display_name"] == selected_name)
    with st.sidebar.expander("Add profile"):
        new_name = st.text_input("New profile name")
        if st.button("Add profile"):
            try:
                create_profile(new_name)
                st.rerun()
            except sqlite3.IntegrityError:
                st.error("That profile name already exists.")
            except ValueError as exc:
                st.error(str(exc))

    languages = [lang for lang in CATALOGS if catalog_ready(lang)]
    if not languages:
        st.error("No catalog files found. Place the supplied study datasets and unit indexes in the data folder.")
        return
    language = st.sidebar.selectbox("Language", languages)
    if language == "Korean":
        if st.sidebar.button("Prepare Korean audio locally"):
            st.sidebar.success(ensure_korean_audio())
    dataset_path, units_path = catalog_files(language)
    dataset, units = load_tsv(str(dataset_path)), load_tsv(str(units_path))
    dataset = apply_progress_overlay(dataset, language)
    dataset = anchor_vocab_to_course_units(dataset, units, language)
    page = st.sidebar.radio("Page", ["Study", "Progress"])
    if page == "Study":
        study_page(profile["id"], profile["display_name"], language, dataset, units)
    else:
        progress_page(profile["id"], language, units)


if __name__ == "__main__":
    main()
