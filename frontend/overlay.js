const statusEl = document.getElementById("status");
const wsDot = document.getElementById("ws-dot");
const scoreP1 = document.getElementById("score-p1");
const scoreP2 = document.getElementById("score-p2");
const progressP1 = document.getElementById("progress-p1");
const progressP2 = document.getElementById("progress-p2");
const pinPtsP1 = document.getElementById("pin-pts-p1");
const pinPtsP2 = document.getElementById("pin-pts-p2");
const pinCntP1 = document.getElementById("pin-cnt-p1");
const pinCntP2 = document.getElementById("pin-cnt-p2");
const caromPtsP1 = document.getElementById("carom-pts-p1");
const caromPtsP2 = document.getElementById("carom-pts-p2");
const caromCntP1 = document.getElementById("carom-cnt-p1");
const caromCntP2 = document.getElementById("carom-cnt-p2");
const playerCard1 = document.getElementById("player-card-1");
const playerCard2 = document.getElementById("player-card-2");
const standingSummary = document.getElementById("standing-summary");
const shotsInfo = document.getElementById("shots-info");
const frameInfo = document.getElementById("frame-info");
const eventToast = document.getElementById("event-toast");
const toastBadge = document.getElementById("toast-badge");
const toastTitle = document.getElementById("toast-title");
const toastDesc = document.getElementById("toast-desc");
const frontendPanel = document.getElementById("frontend-panel");
const eventLogList = document.getElementById("event-log-list");
const btnReset = document.getElementById("btn-reset");
const obsUrlHint = document.getElementById("obs-url-hint");

const params = new URLSearchParams(window.location.search);
const isObsMode = params.get("obs") === "1" || Boolean(window.obsstudio);
const isPreviewMode = params.get("preview") === "1" || (!isObsMode && window.location.protocol.startsWith("http"));

if (isPreviewMode && frontendPanel) {
  document.body.classList.add("preview-mode");
  frontendPanel.classList.remove("hidden");
  if (obsUrlHint) {
    obsUrlHint.textContent = `${window.location.origin}/?obs=1`;
  }
}

const defaultHost = window.location.host || "localhost:8080";
const wsUrl = params.get("ws") || `ws://${defaultHost}`;

let toastTimer = null;
let socket = null;

function readPlayerValue(obj, playerNum, fallback = 0) {
  if (!obj || typeof obj !== "object") return fallback;
  return Number(obj[playerNum] ?? obj[String(playerNum)] ?? obj[`p${playerNum}`] ?? fallback);
}

function showEventToast(badgeText, titleText, descText) {
  if (!eventToast) return;
  toastBadge.textContent = badgeText;
  toastTitle.textContent = titleText;
  toastDesc.textContent = descText;
  eventToast.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    eventToast.classList.add("hidden");
  }, 3500);
}

function appendEventLog(text, isCarom = false) {
  if (!eventLogList) return;
  const emptyItem = eventLogList.querySelector(".empty-log");
  if (emptyItem) emptyItem.remove();

  const li = document.createElement("li");
  if (isCarom) li.classList.add("carom-item");
  li.textContent = text;
  eventLogList.prepend(li);

  while (eventLogList.children.length > 10) {
    eventLogList.removeChild(eventLogList.lastChild);
  }
}

function handleEventsBatch(events, currentPlayerFallback = 1) {
  if (!Array.isArray(events)) return;
  for (const ev of events) {
    if (!ev || typeof ev !== "object") continue;
    const evType = ev.event_type || ev.type || "";
    const player = ev.player || currentPlayerFallback || 1;
    const playerLabel = player === 2 ? "P2 (Sárga)" : "P1 (Fehér)";

    if (ev.is_foul || evType === "foul") {
      const reason = ev.foul_reason || "Érvénytelen lökés (0 pont)";
      showEventToast("SZABÁLYTALAN", "HIBA (FOUL)!", `${playerLabel} · ${reason}`);
      appendEventLog(`[F${ev.frame_id ?? "–"}] SZABÁLYTALANSÁG → ${playerLabel}`, true);
    } else if (evType === "collision" && (ev.is_red_ball_hit || Number(ev.points) > 0)) {
      const pts = Number(ev.points || 4);
      showEventToast(`+${pts} PONT`, "KARAMBOL!", `${playerLabel} · Piros golyó találat`);
      appendEventLog(`[F${ev.frame_id ?? "–"}] KARAMBOL +${pts}p → ${playerLabel}`, true);
    } else if (evType === "pin_knockdown") {
      const pts = Number(ev.pin_value || 2);
      const pinColor = ev.pin_color === "red" ? "Piros bábu" : "Fehér bábu";
      showEventToast(`+${pts} PONT`, "BÁBU BORÍTÁS!", `${playerLabel} · ${pinColor} (${ev.pin_name || "bábu"})`);
      appendEventLog(`[F${ev.frame_id ?? "–"}] ${pinColor} (${ev.pin_name}) +${pts}p → ${playerLabel}`, false);
    }
  }
}

function updateOverlayUI(rawPayload) {
  if (!rawPayload || typeof rawPayload !== "object") return;
  const stats = rawPayload.stats || rawPayload;

  // Scores (support both { score: { p1, p2 } } and { pockets: { 1: x, 2: y } })
  const p1Score = stats.score
    ? readPlayerValue(stats.score, 1, 0)
    : readPlayerValue(stats.pockets, 1, 0);
  const p2Score = stats.score
    ? readPlayerValue(stats.score, 2, 0)
    : readPlayerValue(stats.pockets, 2, 0);

  scoreP1.textContent = p1Score;
  scoreP2.textContent = p2Score;

  const targetScore = Number(stats.target_score || 120);
  if (progressP1) progressP1.style.width = `${Math.min(100, (p1Score / targetScore) * 100)}%`;
  if (progressP2) progressP2.style.width = `${Math.min(100, (p2Score / targetScore) * 100)}%`;

  // Sub-stats: Pin points & Carom points
  if (stats.pin_points) {
    if (pinPtsP1) pinPtsP1.textContent = readPlayerValue(stats.pin_points, 1, 0);
    if (pinPtsP2) pinPtsP2.textContent = readPlayerValue(stats.pin_points, 2, 0);
  }
  if (stats.pins_knocked) {
    if (pinCntP1) pinCntP1.textContent = readPlayerValue(stats.pins_knocked, 1, 0);
    if (pinCntP2) pinCntP2.textContent = readPlayerValue(stats.pins_knocked, 2, 0);
  }
  if (stats.carom_points) {
    if (caromPtsP1) caromPtsP1.textContent = readPlayerValue(stats.carom_points, 1, 0);
    if (caromPtsP2) caromPtsP2.textContent = readPlayerValue(stats.carom_points, 2, 0);
  }
  if (stats.red_ball_hits) {
    if (caromCntP1) caromCntP1.textContent = readPlayerValue(stats.red_ball_hits, 1, 0);
    if (caromCntP2) caromCntP2.textContent = readPlayerValue(stats.red_ball_hits, 2, 0);
  }

  // Active striker highlight (based on cue stick hit: white = P1, yellow = P2)
  const activePlayer = Number(stats.striker_player || stats.current_player || 1);
  if (playerCard1 && playerCard2) {
    playerCard1.classList.toggle("active-striker", activePlayer === 1);
    playerCard2.classList.toggle("active-striker", activePlayer === 2);
  }

  // 5-Pin visual indicator (2 - 3 - 5 - 3 - 2)
  if (stats.pins_status && typeof stats.pins_status === "object") {
    let standingCount = 0;
    let standingPts = 0;
    for (const [pinName, pinInfo] of Object.entries(stats.pins_status)) {
      const el = document.getElementById(`pin-el-${pinName}`);
      const isStanding = pinInfo.state === "standing";
      if (isStanding) {
        standingCount += 1;
        standingPts += Number(pinInfo.value || 0);
      }
      if (el) {
        el.classList.toggle("standing", isStanding);
        el.classList.toggle("knocked_down", !isStanding);
      }
    }
    if (standingSummary) {
      standingSummary.textContent = `${standingCount}/5 áll · ${standingPts}/15p`;
    }
  }

  if (shotsInfo && stats.shots_taken !== undefined) {
    shotsInfo.textContent = `Lökések: ${stats.shots_taken}`;
  }
  const frameId = rawPayload.frame_id ?? stats.frame_id;
  if (frameInfo && frameId !== undefined && frameId !== null) {
    frameInfo.textContent = `Frame: ${frameId}`;
  }
}

function connectWebSocket() {
  statusEl.textContent = `Connecting to ${wsUrl}...`;

  socket = new WebSocket(wsUrl);

  socket.addEventListener("open", () => {
    statusEl.textContent = "Connected (Élő)";
    if (wsDot) {
      wsDot.classList.add("connected");
      wsDot.classList.remove("disconnected");
    }
  });

  socket.addEventListener("close", () => {
    statusEl.textContent = "Disconnected – reconnecting...";
    if (wsDot) {
      wsDot.classList.remove("connected");
      wsDot.classList.add("disconnected");
    }
    setTimeout(connectWebSocket, 2000);
  });

  socket.addEventListener("message", (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "stats_update" && msg.payload) {
        updateOverlayUI(msg.payload);
      } else if (msg.type === "event_batch" && msg.payload) {
        handleEventsBatch(msg.payload.events);
      } else if (msg.stats || msg.events) {
        // Direct message from Python CV Exporter
        updateOverlayUI(msg);
        if (msg.events) {
          handleEventsBatch(msg.events, msg.stats?.striker_player || msg.stats?.current_player);
        }
      }
    } catch (err) {
      statusEl.textContent = "Bad data";
    }
  });
}

if (btnReset) {
  btnReset.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/reset", { method: "POST" });
      if (res.ok) {
        const data = await res.json();
        if (data.state) updateOverlayUI(data.state);
      }
    } catch (_) {
      // Ignore if backend HTTP is not reachable
    }
  });
}

// Fetch initial state if served via backend HTTP
if (window.location.protocol.startsWith("http")) {
  fetch("/api/state")
    .then((r) => (r.ok ? r.json() : null))
    .then((state) => {
      if (state) updateOverlayUI(state);
    })
    .catch(() => {});
}

connectWebSocket();
