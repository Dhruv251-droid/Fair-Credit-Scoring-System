import { NextResponse } from "next/server";
import bcrypt from "bcryptjs";
import { ensureSchema, getSql } from "@/lib/db";
import { sessionCookieOptions, signSessionToken } from "@/lib/auth";

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const email = String(body.email ?? "").trim().toLowerCase();
    const password = String(body.password ?? "");

    if (!email || !password) {
      return NextResponse.json({ error: "Email and password are required." }, { status: 400 });
    }

    await ensureSchema();
    const sql = getSql();

    const rows = await sql`
      SELECT id, full_name, email, password_hash
      FROM app_users
      WHERE email = ${email}
      LIMIT 1;
    `;
    if (rows.length === 0) {
      return NextResponse.json({ error: "Invalid email or password." }, { status: 401 });
    }

    const userRow = rows[0];
    const ok = await bcrypt.compare(password, String(userRow.password_hash));
    if (!ok) {
      return NextResponse.json({ error: "Invalid email or password." }, { status: 401 });
    }

    const token = await signSessionToken({
      userId: Number(userRow.id),
      email: String(userRow.email),
      fullName: String(userRow.full_name),
    });

    const res = NextResponse.json({
      user: {
        userId: Number(userRow.id),
        email: String(userRow.email),
        fullName: String(userRow.full_name),
      },
    });
    res.cookies.set(sessionCookieOptions(token));
    return res;
  } catch (err) {
    console.error("Login error:", err);
    return NextResponse.json({ error: "Unable to sign in right now." }, { status: 500 });
  }
}
