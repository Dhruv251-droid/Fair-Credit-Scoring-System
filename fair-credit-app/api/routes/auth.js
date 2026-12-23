import express from "express";
import bcrypt from "bcryptjs";
import User from "../models/User.js";
import {
  clearAuthCookie,
  readOptionalUser,
  setAuthCookie,
  signToken,
} from "../middleware/auth.js";

const router = express.Router();

router.post("/signup", async (req, res) => {
  try {
    const fullName = String(req.body.fullName ?? "").trim();
    const email = String(req.body.email ?? "").trim().toLowerCase();
    const password = String(req.body.password ?? "");

    if (fullName.length < 2) {
      return res.status(400).json({ error: "Please enter your full name." });
    }
    if (!email.includes("@") || email.length < 5) {
      return res.status(400).json({ error: "Please enter a valid email address." });
    }
    if (password.length < 6) {
      return res.status(400).json({ error: "Password must be at least 6 characters." });
    }

    const existing = await User.findOne({ email });
    if (existing) {
      return res.status(409).json({ error: "An account with this email already exists." });
    }

    const passwordHash = await bcrypt.hash(password, 10);
    const created = await User.create({ fullName, email, passwordHash });

    const user = {
      userId: Number(created.id),
      email: String(created.email),
      fullName: String(created.full_name),
    };
    setAuthCookie(res, signToken(user));
    res.json({ user });
  } catch (err) {
    console.error("Signup error:", err);
    res.status(500).json({ error: "Unable to create account right now." });
  }
});

router.post("/login", async (req, res) => {
  try {
    const email = String(req.body.email ?? "").trim().toLowerCase();
    const password = String(req.body.password ?? "");

    if (!email || !password) {
      return res.status(400).json({ error: "Email and password are required." });
    }

    const found = await User.findOne({ email });
    if (!found) {
      return res.status(401).json({ error: "Invalid email or password." });
    }

    const valid = await bcrypt.compare(password, String(found.password_hash));
    if (!valid) {
      return res.status(401).json({ error: "Invalid email or password." });
    }

    const user = {
      userId: Number(found.id),
      email: String(found.email),
      fullName: String(found.full_name),
    };
    setAuthCookie(res, signToken(user));
    res.json({ user });
  } catch (err) {
    console.error("Login error:", err);
    res.status(500).json({ error: "Unable to sign in right now." });
  }
});

router.post("/logout", (_req, res) => {
  clearAuthCookie(res);
  res.json({ ok: true });
});

router.get("/me", (req, res) => {
  const user = readOptionalUser(req);
  res.json({ user });
});

export default router;
