import http from "http";
import path from "path";
import { fileURLToPath } from "url";
import express from "express";
import { WebSocketServer } from "ws";
import { createDefaultState, normalizeCvPayload, registerRoutes } from "./routes.js";
import { MessageType, wrapMessage } from "./types.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendDir = path.resolve(__dirname, "../../frontend");

const PORT = process.env.PORT || 8080;

let latestState = createDefaultState();

const app = express();
app.use(express.json());

// Serve the OBS Overlay & Frontend static files at http://localhost:8080/
app.use(express.static(frontendDir));
app.get("/overlay", (req, res) => {
  res.sendFile(path.join(frontendDir, "index.html"));
});

const server = http.createServer(app);
const wss = new WebSocketServer({ server });

function broadcast(messageObj, excludeSocket = null) {
  const serialized = JSON.stringify(messageObj);
  for (const client of wss.clients) {
    if (client !== excludeSocket && client.readyState === 1) {
      client.send(serialized);
    }
  }
}

function handleIncomingCvData(raw, senderSocket = null) {
  const { state, incomingEvents } = normalizeCvPayload(raw, latestState);
  latestState = state;

  const statsMsg = wrapMessage(MessageType.STATS_UPDATE, latestState);
  broadcast(statsMsg, senderSocket);

  if (incomingEvents.length > 0) {
    const eventsMsg = wrapMessage(MessageType.EVENT_BATCH, {
      frame_id: latestState.frame_id,
      events: incomingEvents,
    });
    broadcast(eventsMsg, senderSocket);
  }

  return latestState;
}

registerRoutes(app, {
  getState: () => latestState,
  updateState: (body) => handleIncomingCvData(body, null),
  resetState: () => {
    latestState = createDefaultState();
    broadcast(wrapMessage(MessageType.STATS_UPDATE, latestState));
    return latestState;
  },
});

wss.on("connection", (socket) => {
  const hello = wrapMessage(MessageType.HEALTH_PING, { status: "ok" });
  socket.send(JSON.stringify(hello));

  // Send current match state immediately to newly connected overlay / frontend clients
  const initialStats = wrapMessage(MessageType.STATS_UPDATE, latestState);
  socket.send(JSON.stringify(initialStats));

  socket.on("message", (data) => {
    try {
      const parsed = JSON.parse(data.toString());
      if (parsed && parsed.type === MessageType.HEALTH_PING) {
        socket.send(JSON.stringify(wrapMessage(MessageType.HEALTH_PING, { status: "ok" })));
        return;
      }
      handleIncomingCvData(parsed, socket);
    } catch (err) {
      console.error("Failed to process WebSocket message:", err.message);
    }
  });
});

server.listen(PORT, () => {
  console.log(`AIstream Backend & OBS Overlay listening on http://localhost:${PORT}`);
  console.log(`OBS Browser Source URL: http://localhost:${PORT}/?obs=1`);
  console.log(`Frontend Dashboard URL: http://localhost:${PORT}/?preview=1`);
});
