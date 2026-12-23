import jwt from "jsonwebtoken";

const COOKIE_NAME = "fair_credit_token";

function getJwtSecret() {
  return (
    process.env.AUTH_SECRET ||
    process.env.NEON_BRANCH_ID ||
    "fair-credit-scoring-local-jwt-secret"
  );
}

export function signToken(user) {
  return jwt.sign(
    {
      userId: user.userId,
      email: user.email,
      fullName: user.fullName,
    },
    getJwtSecret(),
    { expiresIn: "7d" }
  );
}

export function verifyToken(token) {
  try {
    return jwt.verify(token, getJwtSecret());
  } catch {
    return null;
  }
}

export function setAuthCookie(res, token) {
  res.cookie(COOKIE_NAME, token, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: 7 * 24 * 60 * 60 * 1000,
  });
}

export function clearAuthCookie(res) {
  res.clearCookie(COOKIE_NAME, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
  });
}

export function requireAuth(req, res, next) {
  const token = req.cookies?.[COOKIE_NAME];
  if (!token) {
    return res.status(401).json({ error: "Please sign in to continue." });
  }
  const decoded = verifyToken(token);
  if (!decoded) {
    return res.status(401).json({ error: "Session expired. Please sign in again." });
  }
  req.user = decoded;
  next();
}

export function readOptionalUser(req) {
  const token = req.cookies?.[COOKIE_NAME];
  if (!token) return null;
  return verifyToken(token);
}
