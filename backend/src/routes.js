export function registerRoutes(app) {
  app.get("/health", (req, res) => {
    res.json({ status: "ok" });
  });
}
