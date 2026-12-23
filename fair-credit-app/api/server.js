import app from "./index.js";

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`Fair Credit-Scoring System API running on http://localhost:${PORT}`);
});
