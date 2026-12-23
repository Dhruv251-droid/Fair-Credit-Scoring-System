import { NextResponse } from "next/server";
import bcrypt from "bcryptjs";
import { ensureSchema, getSql } from "@/lib/db";
import { sessionCookieOptions, signSessionToken } from "@/lib/auth";

export async function POST(req: Request) {
  try {
    const body = await req.json();
    const fullName = String(body.fullName ?? "").trim();
    const email = String(body.email ?? "").trim().toLowerCase();
    const password = String(body.password ?? "");

    if (fullName.length < 2) {
      return NextResponse.json({ error: "Please enter your full name." }, { status: 400 });
    }
    if (!email.includes("@") || email.length < 5) {
      return NextResponse.json({ error: "Please enter a valid email address." }, { status: 400 });
    }
    if (password.length < 6) {
      return NextResponse.json({ error: "Password must be at least 6 characters." }, { status: 400 });
    }

    await ensureSchema();
    const sql = getSql();

    const existing = await sql`SELECT id FROM app_users WHERE email = ${email} LIMIT 1;`;
    if (existing.length > 0) {
      return NextResponse.json({ error: "An account with this email already exists." }, { status: 409 });
    }

    const passwordHash = await bcrypt.hash(password, 10);
    const inserted = await sql`
      INSERT INTO app_users (full_name, email, password_hash)
      VALUES (${fullName}, ${email}, ${passwordHash})
      RETURNING id, full_name, email;
    `;
    const userRow = inserted[0];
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
    console.error("Signup error:", err);
    return NextResponse.json({ error: "Unable to create account right now." }, { status: 500 });
  }
}
