import { connectPostgres, getSql } from "../db/postgres.js";

/**
 * Mongoose-style Prediction model backed by Neon PostgreSQL.
 * Exposes familiar create / find / findOneAndDelete methods.
 */
const Prediction = {
  async create({
    userId,
    applicantLabel,
    selectedModel,
    threshold,
    defaultProbability,
    gigCreditScore,
    decision,
    allModelProbabilities,
    topDrivers,
    inputSummary,
  }) {
    await connectPostgres();
    const sql = getSql();
    const rows = await sql`
      INSERT INTO credit_predictions (
        user_id, applicant_label, selected_model, threshold,
        default_probability, gig_credit_score, decision,
        all_model_probs, top_drivers, input_summary
      )
      VALUES (
        ${userId},
        ${applicantLabel},
        ${selectedModel},
        ${threshold},
        ${defaultProbability},
        ${gigCreditScore},
        ${decision},
        ${JSON.stringify(allModelProbabilities)}::jsonb,
        ${JSON.stringify(topDrivers)}::jsonb,
        ${JSON.stringify(inputSummary)}::jsonb
      )
      RETURNING id, created_at;
    `;
    return rows[0];
  },

  async find({ userId, limit = 25 }) {
    await connectPostgres();
    const sql = getSql();
    return sql`
      SELECT id, applicant_label, selected_model, threshold,
             default_probability, gig_credit_score, decision,
             all_model_probs, top_drivers, input_summary, created_at
      FROM credit_predictions
      WHERE user_id = ${userId}
      ORDER BY created_at DESC
      LIMIT ${limit};
    `;
  },

  async findOneAndDelete({ id, userId }) {
    await connectPostgres();
    const sql = getSql();
    const rows = await sql`
      DELETE FROM credit_predictions
      WHERE id = ${id} AND user_id = ${userId}
      RETURNING id;
    `;
    return rows[0] || null;
  },
};

export default Prediction;
