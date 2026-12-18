# GestureDeck

Touchless Windows PC controller built with OpenCV, MediaPipe hand landmarks, and Core Audio.

## v0.1 Scope
- **Pinch-and-slide volume control:** Pinch thumb tip (`4`) and index tip (`8`), then slide vertically to adjust Windows master volume relative to the anchor point.
- **Safety-first controls:** Starts in dry-run mode (`DRY_RUN = True`) so actions log to stdout before touching system audio, plus a pause/kill switch.

## Project Layout
```text
GestureDeck/
  config.py
  main.py
  src/
    camera.py
    tracker.py
    gestures.py
    actions.py
    hud.py

## Setup Windows 11

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt