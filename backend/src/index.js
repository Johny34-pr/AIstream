import http from "http";
import express from "express";
import { WebSocketServer } from "ws";
import { registerRoutes } from "./routes.js";
import { MessageType, wrapMessage } from "./types.js";

const PORT = process.env.PORT || 8080;

const app = express();
registerRoutes(app);

const server = http.createServer(app);
const wss = new WebSocketServer({ server });

wss.on("connection", (socket) => {
  const hello = wrapMessage(MessageType.HEALTH_PING, { status: "ok" });
  socket.send(JSON.stringify(hello));
});

server.listen(PORT, () => {
  console.log(`Backend listening on :${PORT}`);
});
