import React, { useState } from "react";
import { Database, Lock, ShieldCheck, Sparkles } from "lucide-react";

export default function AuthPage({ onAuthSuccess }) {
  const [authMode, setAuthMode] = useState("login");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      const endpoint = authMode === "signup" ? "/api/auth/signup" : "/api/auth/login";
      const payload = authMode === "signup" ? { fullName, email, password } : { email, password };
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || "Authentication failed.");
        return;
      }
      onAuthSuccess(data.user);
    } catch {
      setError("Network error while authenticating.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleDemoLogin() {
    setError("");
    setSubmitting(true);
    const demoEmail = "recruiter@gigcredit.ai";
    const demoPass = "Demo@2026";
    try {
      let res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ email: demoEmail, password: demoPass }),
      });
      if (res.status === 401) {
        res = await fetch("/api/auth/signup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "include",
          body: JSON.stringify({ fullName: "Demo User", email: demoEmail, password: demoPass }),
        });
      }
      const data = await res.json();
      if (!res.ok) {
        setError(data.error || "Unable to start demo session.");
        return;
      }
      onAuthSuccess(data.user);
    } catch {
      setError("Unable to start demo session.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col justify-center px-4 py-10">
      <div className="max-w-5xl w-full mx-auto grid md:grid-cols-2 gap-8 items-center">
        <div className="space-y-5">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-300 text-xs font-medium">
            <ShieldCheck className="h-3.5 w-3.5" />
            Explainable &amp; Fairness-Aware Credit Risk Platform
          </div>
          <h1 className="text-3xl md:text-4xl font-bold tracking-tight text-white">
            Fair Credit-Scoring System
          </h1>
          <p className="text-slate-400 text-sm leading-relaxed">
            Alternative credit underwriting platform built for gig-economy workers. Evaluates{" "}
            <span className="text-slate-200 font-medium">75 behavioral predictors</span> across
            delivery consistency, UPI cash-flows, telecom regularity, and demographic fairness
            using 5 production ML models.
          </p>
          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-3.5">
              <div className="text-xs text-slate-400">Primary Model</div>
              <div className="text-lg font-semibold text-emerald-400 mt-0.5">0.9206 ROC-AUC</div>
              <div className="text-[11px] text-slate-500">Standardized Logistic Regression</div>
            </div>
            <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-3.5">
              <div className="text-xs text-slate-400">Multi-Model Engine</div>
              <div className="text-lg font-semibold text-indigo-400 mt-0.5">5 Live Models</div>
              <div className="text-[11px] text-slate-500">LR, HGB, LGBM, GB &amp; XGB</div>
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <Database className="h-4 w-4 text-emerald-400" />
            <span>Persistent accounts &amp; prediction history powered by PostgreSQL</span>
          </div>
        </div>

        <div className="rounded-2xl bg-slate-900 border border-slate-800 p-6 shadow-2xl">
          <div className="flex rounded-lg bg-slate-950 p-1 mb-6 border border-slate-800">
            <button
              type="button"
              onClick={() => {
                setAuthMode("login");
                setError("");
              }}
              className={`flex-1 py-2 text-sm font-medium rounded-md transition ${
                authMode === "login"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => {
                setAuthMode("signup");
                setError("");
              }}
              className={`flex-1 py-2 text-sm font-medium rounded-md transition ${
                authMode === "signup"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white"
              }`}
            >
              Create Account
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            {authMode === "signup" && (
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  Full Name
                </label>
                <input
                  type="text"
                  required
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Enter your name"
                  className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
                />
              </div>
            )}
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                Email Address
              </label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
              />
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                Password
              </label>
              <input
                type="password"
                required
                minLength={6}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Minimum 6 characters"
                className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-indigo-500"
              />
            </div>

            {error && (
              <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-300">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="w-full py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 text-white font-medium text-sm transition flex items-center justify-center gap-2"
            >
              <Lock className="h-4 w-4" />
              {submitting
                ? "Authenticating..."
                : authMode === "signup"
                ? "Sign Up & Enter System"
                : "Sign In to System"}
            </button>
          </form>

          <div className="mt-5 pt-4 border-t border-slate-800">
            <button
              type="button"
              onClick={handleDemoLogin}
              disabled={submitting}
              className="w-full py-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium transition flex items-center justify-center gap-2"
            >
              <Sparkles className="h-3.5 w-3.5 text-amber-400" />
              1-Click Instant Demo Access
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
