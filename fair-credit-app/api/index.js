import express from "express";
import cors from "cors";
import cookieParser from "cookie-parser";
import authRoutes from "./routes/auth.js";
import predictionRoutes from "./routes/predictions.js";
import extractRoutes from "./routes/extract.js";

const app = express();

app.use(cors({ origin: true, credentials: true }));
app.use(express.json({ limit: "1mb" }));
app.use(cookieParser());

app.get("/api/health", (_req, res) => {
  res.json({ status: "ok", service: "Fair Credit-Scoring System" });
});

app.use("/api/auth", authRoutes);
app.use("/api", predictionRoutes);
app.use("/api", extractRoutes);

export default app;
