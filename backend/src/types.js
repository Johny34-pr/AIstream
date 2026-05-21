export const MessageType = {
  STATS_UPDATE: "stats_update",
  EVENT_BATCH: "event_batch",
  TRACK_SNAPSHOT: "track_snapshot",
  HEALTH_PING: "health_ping",
};

export function wrapMessage(type, payload) {
  return {
    type,
    ts: Date.now(),
    payload,
  };
}
