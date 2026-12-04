# Language Study Streamlit App

## Run locally

1. Install Python 3.10 or newer.
2. In this folder, run `pip install -r requirements.txt`.
3. Copy these files into `data/`:
   - `Duolingo_Spanish_English_Study_Dataset_sorted.txt`
   - `Duolingo_Spanish_English_Unit_Index_2026-03-02.tsv`
   - `Duolingo_Korean_English_Study_Dataset_With_Audio.txt`
   - `Duolingo_Korean_English_Unit_Index_2026-11-09.tsv`
   - Optional for local Korean audio: `Duolingo_Korean_Vocabulary_with_Audio.apkg`
4. Run `streamlit run language_study_app.py`.

The app creates `study_progress.sqlite3` beside the script. It stores profiles, per-language course position, card scheduling state, and review events locally.

## Included features

- Multiple local profiles.
- Independent saved Spanish and Korean progress per profile.
- A collapsible, mobile-friendly sidebar for profile, language, course position, card direction, and session settings.
- A focused bordered study card with one pronunciation play button—no audio duration/progress bar.
- Target-to-English, English-to-target, and mixed card directions.
- An Anki-inspired scheduler: due/relearning cards first, then a capped number of new cards.
- Per-profile daily limits for new cards and total answer events, plus an estimated daily review load.
- Learning/relearning steps (Again = 10-minute relearning; Good/Easy graduate to expanding review intervals).
- Extra-practice mode for additional same-day repetitions of previously studied cards, without changing due dates or consuming the scheduled daily workload limit.
- Separate card state by direction.
- Korean word and sentence audio after local extraction from the original APKG.
- Basic progress analytics.

## Important current limitation

The unit indexes are real public course paths, but the vocabulary datasets do not yet have verified word-to-unit assignments. The app therefore calls its new-card queue `source order`; it does not pretend those cards are verified new vocabulary for the selected Duolingo unit.

### Current-vocabulary overlays

`Korean_Confirmed_Current_Vocabulary_2026-12-03.tsv` and `Spanish_Confirmed_Current_Vocabulary_2026-12-03.tsv` are manually supplied, ordered lists of vocabulary introduced through the learner's current course point. For each language, the new-card queue draws from dataset cards whose headword matches the relevant overlay. Where the supplied Anki dataset has no corresponding headword, the app adds a clearly labelled text-only supplemental card using the manually supplied gloss; it does not invent audio. These overlays do **not** replace, truncate, or reorder the supplied Anki datasets or public course indexes; they remain in `data/` for later expansion and auditing. The course-position selector is retained as a progress note because the overlays do not make unverified word-to-unit claims.

The Section and Unit selectors now also control the new-card cutoff. The app reverses each cumulative manual list (oldest vocabulary first) and distributes it across the public course units through that language's current anchor position. This is an automatic **provisional** mapping, not a claim that Duolingo assigned those exact words to those exact units. A later cumulative vocabulary list from a newer course point can be used to refine the anchors without removing the original datasets.

### Scheduling model

The app uses the practical structure of Anki's study flow—short relearning after a lapse, expanding intervals after successful recall, daily limits, and workload monitoring—but it is not a fitted FSRS implementation. Start conservatively at 5–10 new cards/day and an answer-event limit around 40–60; raise the new-card limit only when the estimated daily review load remains comfortable.

## Multi-device deployment

SQLite is appropriate for the local prototype. To use the same profiles and progress from a phone and computer, move the four progress tables to a hosted PostgreSQL database and deploy the app from a private GitHub repository. Do not copy `study_progress.sqlite3` into GitHub.
