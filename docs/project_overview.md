# Project overview

## Problem
Live billiards broadcasts rely on manual scoring and manual overlays, which adds delay and errors.

## Goal
Build a real-time computer vision system that detects balls, tracks movement, recognizes events, and publishes stats for live overlays.

## Scope
- Video ingest from a fixed overhead camera
- Ball detection and tracking
- Event detection (pockets, fouls, turn end)
- Stats and score computation
- Live data export to an overlay

## Out of scope (initial)
- Multi-camera fusion
- Full referee rule engine for all pool variants
- Player identification by face or jersey
