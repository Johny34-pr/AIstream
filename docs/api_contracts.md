# API contracts

## WebSocket message envelope
Each message uses a common envelope:

```json
{
  "type": "stats_update",
  "ts": 1710000000000,
  "payload": {}
}
```

## Message types
- stats_update
- event_batch
- track_snapshot
- health_ping

## stats_update payload
```json
{
  "score": { "p1": 3, "p2": 2 },
  "breaks": { "p1": 1, "p2": 0 },
  "accuracy": { "p1": 0.75, "p2": 0.6 }
}
```

## event_batch payload
```json
{
  "events": [
    { "type": "ball_pocketed", "ts": 1710000001234, "ball_id": 5, "pocket_id": "br" }
  ]
}
```
