# Requirements

## Functional
- Ingest a live camera stream or video file
- Detect all balls on the table
- Track balls across frames and assign IDs
- Detect pocket events and fouls
- Compute score and per-player stats
- Publish updates at a fixed rate
- Persist match metadata and stats

## Non-functional
- End-to-end latency < 500 ms at 30 FPS
- Detection accuracy > 95% in stable lighting
- Recover from temporary occlusions
- Run on a single GPU or CPU fallback
- Provide clear logs for debugging
