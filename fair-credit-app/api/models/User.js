import { connectPostgres, getSql } from "../db/postgres.js";

/**
 * Mongoose-style User model backed by Neon PostgreSQL.
 * (Mongoose ODM supports MongoDB only, so this model provides the same
 * findOne / create interface on top of PostgreSQL.)
 */
const User = {
  async findOne({ email }) {
    await connectPostgres();
    const sql = getSql();
    const rows = await sql`
      SELECT id, full_name, email, password_hash, created_at
      FROM app_users
      WHERE email = ${email}
      LIMIT 1;
    `;
    return rows[0] || null;
  },

  async create({ fullName, email, passwordHash }) {
    await connectPostgres();
    const sql = getSql();
    const rows = await sql`
      INSERT INTO app_users (full_name, email, password_hash)
      VALUES (${fullName}, ${email}, ${passwordHash})
      RETURNING id, full_name, email, created_at;
    `;
    return rows[0];
  },
};

export default User;
