export function createDefaultState() {
  return {
    match_id: "hun_120_match",
    game_type: "5pin",
    target_score: 120,
    frame_id: 0,
    current_player: 1,
    striker_player: null,
    cue_ball_color: "",
    shot_active: false,
    score: { p1: 0, p2: 0 },
    pin_points: { p1: 0, p2: 0 },
    carom_points: { p1: 0, p2: 0 },
    pins_knocked: { p1: 0, p2: 0 },
    red_ball_hits: { p1: 0, p2: 0 },
    fouls: { p1: 0, p2: 0 },
    shots_taken: 0,
    total_collisions: 0,
    standing_pins: 5,
    standing_points: 15,
    pins_status: {
      pin_1: { state: "standing", value: 2, color: "white" },
      pin_2: { state: "standing", value: 3, color: "white" },
      pin_3: { state: "standing", value: 5, color: "red" },
      pin_4: { state: "standing", value: 3, color: "white" },
      pin_5: { state: "standing", value: 2, color: "white" },
    },
    recent_events: [],
  };
}

function readPlayerStat(dict, playerNum, fallback = 0) {
  if (!dict || typeof dict !== "object") return fallback;
  return dict[playerNum] ?? dict[String(playerNum)] ?? dict[`p${playerNum}`] ?? fallback;
}

export function normalizeCvPayload(raw, prevState) {
  const state = structuredClone(prevState || createDefaultState());

  // Handle wrapped envelope { type, ts, payload } or raw Exporter message { timestamp, frame_id, events, stats }
  const data = raw?.payload && raw?.type ? raw.payload : raw;
  const stats = data?.stats || data || {};
  const incomingEvents = Array.isArray(data?.events)
    ? data.events
    : Array.isArray(raw?.events)
      ? raw.events
      : [];

  if (data?.frame_id !== undefined && data?.frame_id !== null) {
    state.frame_id = data.frame_id;
  } else if (raw?.frame_id !== undefined && raw?.frame_id !== null) {
    state.frame_id = raw.frame_id;
  }

  if (stats.match_id) state.match_id = stats.match_id;
  if (stats.current_player) state.current_player = stats.current_player;
  if (stats.striker_player !== undefined) state.striker_player = stats.striker_player;
  if (stats.cue_ball_color !== undefined) state.cue_ball_color = stats.cue_ball_color;
  if (stats.shot_active !== undefined) state.shot_active = Boolean(stats.shot_active);

  if (stats.score && typeof stats.score === "object") {
    state.score = {
      p1: Number(stats.score.p1 ?? stats.score[1] ?? state.score.p1),
      p2: Number(stats.score.p2 ?? stats.score[2] ?? state.score.p2),
    };
  } else if (stats.pockets && typeof stats.pockets === "object") {
    state.score = {
      p1: Number(readPlayerStat(stats.pockets, 1, state.score.p1)),
      p2: Number(readPlayerStat(stats.pockets, 2, state.score.p2)),
    };
  }

  if (stats.pin_points) {
    state.pin_points = {
      p1: Number(readPlayerStat(stats.pin_points, 1, state.pin_points.p1)),
      p2: Number(readPlayerStat(stats.pin_points, 2, state.pin_points.p2)),
    };
  }

  if (stats.carom_points) {
    state.carom_points = {
      p1: Number(readPlayerStat(stats.carom_points, 1, state.carom_points.p1)),
      p2: Number(readPlayerStat(stats.carom_points, 2, state.carom_points.p2)),
    };
  }

  if (stats.pins_knocked) {
    state.pins_knocked = {
      p1: Number(readPlayerStat(stats.pins_knocked, 1, state.pins_knocked.p1)),
      p2: Number(readPlayerStat(stats.pins_knocked, 2, state.pins_knocked.p2)),
    };
  }

  if (stats.red_ball_hits) {
    state.red_ball_hits = {
      p1: Number(readPlayerStat(stats.red_ball_hits, 1, state.red_ball_hits.p1)),
      p2: Number(readPlayerStat(stats.red_ball_hits, 2, state.red_ball_hits.p2)),
    };
  }

  if (stats.fouls) {
    state.fouls = {
      p1: Number(readPlayerStat(stats.fouls, 1, state.fouls?.p1 ?? 0)),
      p2: Number(readPlayerStat(stats.fouls, 2, state.fouls?.p2 ?? 0)),
    };
  }

  if (stats.shots_taken !== undefined) state.shots_taken = Number(stats.shots_taken);
  if (stats.total_collisions !== undefined) state.total_collisions = Number(stats.total_collisions);

  if (stats.pins_status && typeof stats.pins_status === "object") {
    state.pins_status = { ...state.pins_status, ...stats.pins_status };
  }
  if (stats.standing_pins !== undefined) state.standing_pins = Number(stats.standing_pins);
  if (stats.standing_points !== undefined) state.standing_points = Number(stats.standing_points);

  // Also update pin status from pin_knockdown / pin_reset events if pins_status was not explicitly provided
  const scoredEvents = [];
  for (const ev of incomingEvents) {
    if (!ev || typeof ev !== "object") continue;
    const evType = ev.event_type || ev.type || "";
    if (evType === "pin_knockdown" && ev.pin_name && state.pins_status[ev.pin_name] && !stats.pins_status) {
      state.pins_status[ev.pin_name].state = "knocked_down";
    } else if (evType === "pin_reset" && ev.pin_name && state.pins_status[ev.pin_name] && !stats.pins_status) {
      state.pins_status[ev.pin_name].state = "standing";
    }
    if (
      evType === "pin_knockdown" ||
      evType === "foul" ||
      (evType === "collision" && (ev.is_red_ball_hit || ev.points > 0 || ev.is_foul))
    ) {
      scoredEvents.push(ev);
    }
  }

  if (!stats.pins_status) {
    const pinsList = Object.values(state.pins_status);
    state.standing_pins = pinsList.filter((p) => p.state === "standing").length;
    state.standing_points = pinsList
      .filter((p) => p.state === "standing")
      .reduce((acc, p) => acc + Number(p.value || 0), 0);
  }

  if (scoredEvents.length > 0) {
    state.recent_events = [...scoredEvents, ...(state.recent_events || [])].slice(0, 8);
  }

  return { state, incomingEvents, scoredEvents };
}

export function registerRoutes(app, { getState, updateState, resetState } = {}) {
  app.get("/health", (req, res) => {
    res.json({ status: "ok" });
  });

  app.get("/api/state", (req, res) => {
    res.json(getState ? getState() : createDefaultState());
  });

  app.post("/api/cv-update", (req, res) => {
    if (updateState) {
      const updated = updateState(req.body || {});
      res.json({ status: "ok", state: updated });
    } else {
      res.json({ status: "ok" });
    }
  });

  app.post("/api/reset", (req, res) => {
    if (resetState) {
      const state = resetState();
      res.json({ status: "ok", state });
    } else {
      res.json({ status: "ok" });
    }
  });
}
