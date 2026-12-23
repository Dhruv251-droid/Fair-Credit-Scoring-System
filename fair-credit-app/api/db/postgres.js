import { neon } from "@neondatabase/serverless";

let schemaPromise = null;

export function getSql() {
  const url = process.env.DATABASE_URL;
  if (!url) {
    throw new Error("DATABASE_URL is missing from environment variables.");
  }
  return neon(url);
}

export async function connectPostgres() {
  if (!schemaPromise) {
    schemaPromise = (async () => {
      const sql = getSql();
      await sql`
        CREATE TABLE IF NOT EXISTS app_users (
          id SERIAL PRIMARY KEY,
          full_name TEXT NOT NULL,
          email TEXT UNIQUE NOT NULL,
          password_hash TEXT NOT NULL,
          created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
      `;
      await sql`
        CREATE TABLE IF NOT EXISTS credit_predictions (
          id SERIAL PRIMARY KEY,
          user_id INTEGER NOT NULL REFERENCES app_users(id) ON DELETE CASCADE,
          applicant_label TEXT NOT NULL DEFAULT 'Gig Worker Evaluation',
          selected_model TEXT NOT NULL,
          threshold REAL NOT NULL,
          default_probability REAL NOT NULL,
          gig_credit_score INTEGER NOT NULL,
          decision TEXT NOT NULL,
          all_model_probs JSONB NOT NULL,
          top_drivers JSONB NOT NULL,
          input_summary JSONB NOT NULL,
          created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
      `;
    })().catch((err) => {
      schemaPromise = null;
      throw err;
    });
  }
  return schemaPromise;
}
