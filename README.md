# AIstream

AIstream is a thesis project to build a real-time computer vision system for billiards scoring and stats.
It processes a live camera feed, detects and tracks balls, derives events, and publishes data for an overlay.

## Goals
- Real-time ball detection and tracking
- Event detection (pockets, fouls, turn end)
- Live stats and scoreboard export
- OBS-ready browser overlay

## Repo layout
- docs: plans, requirements, architecture
- cv: Python vision pipeline
- backend: Node.js WebSocket + HTTP API
- frontend: browser overlay for OBS
- data: sample and processed videos
- models: trained weights and checkpoints

## Notes
Start with the docs folder, then implement the CV pipeline, then wire the backend and overlay.
