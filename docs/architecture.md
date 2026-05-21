# Architecture

## Components
- CV pipeline (Python): capture -> detect -> track -> event detect -> stats
- Backend (Node.js): WebSocket + HTTP API, optional storage
- Overlay (HTML/CSS/JS): OBS browser source
- Storage (SQLite): match and stats history

## Data flow
1. Camera frames enter the CV pipeline.
2. Detector finds ball candidates.
3. Tracker assigns stable IDs and trajectories.
4. Event detector derives pockets, fouls, turn end.
5. Stats engine updates score and aggregates.
6. Backend broadcasts messages to overlay clients.

## Interfaces
- CV -> backend: WebSocket JSON messages
- Overlay -> backend: WebSocket for live updates, HTTP for health
