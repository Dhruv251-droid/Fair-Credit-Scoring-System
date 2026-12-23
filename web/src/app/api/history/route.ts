import { NextResponse } from "next/server";
import { getSessionUser } from "@/lib/auth";
import { ensureSchema, getSql } from "@/lib/db";

export async function GET() {
  try {
    const user = await getSessionUser();
    if (!user) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
    await ensureSchema();
    const sql = getSql();
    const rows = await sql`
      SELECT id, applicant_label, selected_model, threshold,
             default_probability, gig_credit_score, decision,
             all_model_probs, top_drivers, input_summary, created_at
      FROM credit_predictions
      WHERE user_id = ${user.userId}
      ORDER BY created_at DESC
      LIMIT 25;
    `;
    return NextResponse.json({ history: rows });
  } catch (err) {
    console.error("History GET error:", err);
    return NextResponse.json({ error: "Unable to load prediction history." }, { status: 500 });
  }
}

export async function DELETE(req: Request) {
  try {
    const user = await getSessionUser();
    if (!user) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
    const { searchParams } = new URL(req.url);
    const id = Number(searchParams.get("id"));
    if (!Number.isFinite(id)) {
      return NextResponse.json({ error: "Invalid record id" }, { status: 400 });
    }
    await ensureSchema();
    const sql = getSql();
    await sql`DELETE FROM credit_predictions WHERE id = ${id} AND user_id = ${user.userId};`;
    return NextResponse.json({ ok: true });
  } catch (err) {
    console.error("History DELETE error:", err);
    return NextResponse.json({ error: "Unable to delete history entry." }, { status: 500 });
  }
}
