# Data flow

## Frame pipeline
1. Capture frame from camera or file
2. Preprocess (resize, color, mask table)
3. Detect balls (YOLO)
4. Track and smooth trajectories
5. Detect events (pocket, foul, turn end)
6. Update stats and score
7. Publish to backend

## Message cadence
- Raw detections: optional debug stream
- Tracks/events: 10-30 Hz
- Stats/score: 1-5 Hz
