const statusEl = document.getElementById("status");
const scoreP1 = document.getElementById("score-p1");
const scoreP2 = document.getElementById("score-p2");

const params = new URLSearchParams(window.location.search);
const wsUrl = params.get("ws") || "ws://localhost:8080";

statusEl.textContent = `Connecting to ${wsUrl}...`;

const socket = new WebSocket(wsUrl);

socket.addEventListener("open", () => {
  statusEl.textContent = "Connected";
});

socket.addEventListener("close", () => {
  statusEl.textContent = "Disconnected";
});

socket.addEventListener("message", (event) => {
  try {
    const msg = JSON.parse(event.data);
    if (msg.type === "stats_update" && msg.payload && msg.payload.score) {
      const score = msg.payload.score;
      scoreP1.textContent = score.p1 ?? 0;
      scoreP2.textContent = score.p2 ?? 0;
    }
  } catch (err) {
    statusEl.textContent = "Bad data";
  }
});
