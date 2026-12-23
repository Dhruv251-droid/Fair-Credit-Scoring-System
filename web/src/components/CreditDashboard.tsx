"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  History,
  Lock,
  LogOut,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  UserCheck,
} from "lucide-react";
import featureSchemaRaw from "@/data/feature_schema.json";

type ModelKey = "LR" | "HGB" | "LGBM" | "GB" | "XGB";

interface FeatureDef {
  name: string;
  label: string;
  group: string;
  kind: "numeric" | "categorical";
  is_int?: boolean;
  min?: number;
  max?: number;
  median?: number;
  step?: number;
  options?: string[];
  default?: string;
}

interface PresetDef {
  label: string;
  description: string;
  values: Record<string, string | number>;
}

interface SessionUser {
  userId: number;
  email: string;
  fullName: string;
}

interface DriverItem {
  feature: string;
  label: string;
  contribution: number;
  direction: "increases_risk" | "reduces_risk";
  value: string | number;
}

interface PredictionResult {
  selectedModel: ModelKey;
  threshold: number;
  defaultProbability: number;
  repaymentProbability: number;
  gigCreditScore: number;
  riskBand: string;
  decision: string;
  allModelProbabilities: Record<ModelKey, number>;
  modelMeta: Record<ModelKey, { name: string; mcda_rank: number; badge: string }>;
  topDrivers: DriverItem[];
}

interface HistoryRow {
  id: number;
  applicant_label: string;
  selected_model: ModelKey;
  threshold: number;
  default_probability: number;
  gig_credit_score: number;
  decision: string;
  all_model_probs: Record<ModelKey, number>;
  created_at: string;
}

const schema = featureSchemaRaw as {
  features: FeatureDef[];
  groups: string[];
  threshold: number;
  presets: Record<string, PresetDef>;
};

const MODEL_OPTIONS: { key: ModelKey; label: string; subtitle: string }[] = [
  { key: "LR", label: "Logistic Regression (LR)", subtitle: "#1 Balanced MCDA • ROC-AUC 0.9206 • Default" },
  { key: "HGB", label: "HistGradientBoosting (HGB)", subtitle: "#2 Balanced MCDA • ROC-AUC 0.9126" },
  { key: "LGBM", label: "LightGBM (LGBM)", subtitle: "#3 Balanced / #1 Monte Carlo (36.7%) • ROC-AUC 0.9134" },
  { key: "GB", label: "Gradient Boosting (GB)", subtitle: "#4 Balanced / #1 Compact SHAP (K90=17) • ROC-AUC 0.9066" },
  { key: "XGB", label: "XGBoost (XGB)", subtitle: "Credit Benchmark • ROC-AUC 0.9011" },
];

const THRESHOLD_OPTIONS = [0.3, 0.4, 0.5, 0.6, 0.7];

function buildDefaultInputs(): Record<string, string | number> {
  const init: Record<string, string | number> = {};
  for (const f of schema.features) {
    init[f.name] = f.kind === "categorical" ? (f.default ?? f.options?.[0] ?? "") : (f.median ?? 0);
  }
  return init;
}

export default function CreditDashboard() {
  const [user, setUser] = useState<SessionUser | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [authMode, setAuthMode] = useState<"login" | "signup">("login");
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authError, setAuthError] = useState("");
  const [authSubmitting, setAuthSubmitting] = useState(false);

  const [inputs, setInputs] = useState<Record<string, string | number>>(() => buildDefaultInputs());
  const [activeGroup, setActiveGroup] = useState<string>(schema.groups[0]);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedModel, setSelectedModel] = useState<ModelKey>("LR");
  const [threshold, setThreshold] = useState<number>(0.5);
  const [applicantLabel, setApplicantLabel] = useState("Gig Worker Applicant");

  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState("");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [history, setHistory] = useState<HistoryRow[]>([]);

  useEffect(() => {
    (async () => {
      try {
        const res = await fetch("/api/auth/me");
        const data = await res.json();
        if (data.user) {
          setUser(data.user);
          await loadHistory();
        }
      } catch {
        // ignore initial check errors
      } finally {
        setAuthLoading(false);
      }
    })();
  }, []);

  async function loadHistory() {
    try {
      const res = await fetch("/api/history");
      if (res.ok) {
        const data = await res.json();
        setHistory(data.history ?? []);
      }
    } catch {
      // ignore
    }
  }

  async function handleAuthSubmit(e: React.FormEvent) {
    e.preventDefault();
    setAuthError("");
    setAuthSubmitting(true);
    try {
      const endpoint = authMode === "signup" ? "/api/auth/signup" : "/api/auth/login";
      const payload = authMode === "signup" ? { fullName, email, password } : { email, password };
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        setAuthError(data.error || "Authentication failed.");
        return;
      }
      setUser(data.user);
      await loadHistory();
    } catch {
      setAuthError("Network error while authenticating.");
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handleDemoAccess() {
    setAuthError("");
    setAuthSubmitting(true);
    const demoEmail = "recruiter@gigcredit.ai";
    const demoPass = "Demo@2026";
    try {
      let res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: demoEmail, password: demoPass }),
      });
      if (res.status === 401) {
        res = await fetch("/api/auth/signup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ fullName: "Recruiter Demo", email: demoEmail, password: demoPass }),
        });
      }
      const data = await res.json();
      if (!res.ok) {
        setAuthError(data.error || "Unable to start demo session.");
        return;
      }
      setUser(data.user);
      await loadHistory();
    } catch {
      setAuthError("Unable to start demo session.");
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handleLogout() {
    await fetch("/api/auth/logout", { method: "POST" });
    setUser(null);
    setResult(null);
    setHistory([]);
  }

  function applyPreset(presetKey: string) {
    const preset = schema.presets[presetKey];
    if (!preset) return;
    setInputs({ ...preset.values });
    setApplicantLabel(preset.label);
  }

  async function handlePredict(e: React.FormEvent) {
    e.preventDefault();
    setPredictError("");
    setPredicting(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          inputs,
          selectedModel,
          threshold,
          applicantLabel,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setPredictError(data.error || "Prediction failed.");
        return;
      }
      setResult(data.prediction);
      await loadHistory();
    } catch {
      setPredictError("Network error while scoring applicant.");
    } finally {
      setPredicting(false);
    }
  }

  async function handleDeleteHistory(id: number) {
    await fetch(`/api/history?id=${id}`, { method: "DELETE" });
    setHistory((prev) => prev.filter((item) => item.id !== id));
  }

  const groupCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const g of schema.groups) counts[g] = 0;
    for (const f of schema.features) counts[f.group] = (counts[f.group] || 0) + 1;
    return counts;
  }, []);

  const visibleFeatures = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (q) {
      return schema.features.filter(
        (f) => f.label.toLowerCase().includes(q) || f.name.toLowerCase().includes(q)
      );
    }
    return schema.features.filter((f) => f.group === activeGroup);
  }, [activeGroup, searchQuery]);

  if (authLoading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-950 text-slate-300">
        <div className="flex items-center gap-3 text-sm">
          <Activity className="h-5 w-5 animate-spin text-indigo-400" />
          <span>Initializing FairGig CreditScore...</span>
        </div>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col justify-center px-4 py-10">
        <div className="max-w-5xl w-full mx-auto grid md:grid-cols-2 gap-8 items-center">
          {/* Left Hero */}
          <div className="space-y-5">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/30 text-indigo-300 text-xs font-medium">
              <ShieldCheck className="h-3.5 w-3.5" />
              DTU ECE Project • IEEE Access 2026 MCDA Framework
            </div>
            <h1 className="text-3xl md:text-4xl font-bold tracking-tight text-white">
              FairGig CreditScore
            </h1>
            <p className="text-slate-400 text-sm leading-relaxed">
              Explainable and fairness-aware alternative credit scoring for India&apos;s gig-economy
              workforce. Trained on <span className="text-slate-200 font-medium">30,000 workers</span>{" "}
              across <span className="text-slate-200 font-medium">75 behavioral predictors</span>{" "}
              (gig delivery consistency, UPI cash-flows, telecom discipline, and social signals).
            </p>
            <div className="grid grid-cols-2 gap-3 pt-2">
              <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-3.5">
                <div className="text-xs text-slate-400">#1 Balanced MCDA</div>
                <div className="text-lg font-semibold text-emerald-400 mt-0.5">0.9206 ROC-AUC</div>
                <div className="text-[11px] text-slate-500">Standardized Logistic Regression</div>
              </div>
              <div className="rounded-xl bg-slate-900/80 border border-slate-800 p-3.5">
                <div className="text-xs text-slate-400">Multi-Model Engine</div>
                <div className="text-lg font-semibold text-indigo-400 mt-0.5">5 Live Models</div>
                <div className="text-[11px] text-slate-500">LR, HGB, LGBM, GB & XGB</div>
              </div>
            </div>
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <Database className="h-4 w-4 text-emerald-400" />
              <span>Persistent accounts &amp; prediction audit logs powered by Neon Postgres</span>
            </div>
          </div>

          {/* Right Auth Card */}
          <div className="rounded-2xl bg-slate-900 border border-slate-800 p-6 shadow-2xl">
            <div className="flex rounded-lg bg-slate-950 p-1 mb-6 border border-slate-800">
              <button
                type="button"
                onClick={() => {
                  setAuthMode("login");
                  setAuthError("");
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
                  setAuthError("");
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

            <form onSubmit={handleAuthSubmit} className="space-y-4">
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
                    placeholder="e.g. Dhruv Rai"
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

              {authError && (
                <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-300">
                  {authError}
                </div>
              )}

              <button
                type="submit"
                disabled={authSubmitting}
                className="w-full py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 text-white font-medium text-sm transition flex items-center justify-center gap-2"
              >
                <Lock className="h-4 w-4" />
                {authSubmitting
                  ? "Authenticating..."
                  : authMode === "signup"
                  ? "Sign Up & Enter Dashboard"
                  : "Sign In to Dashboard"}
              </button>
            </form>

            <div className="mt-5 pt-4 border-t border-slate-800">
              <button
                type="button"
                onClick={handleDemoAccess}
                disabled={authSubmitting}
                className="w-full py-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium transition flex items-center justify-center gap-2"
              >
                <Sparkles className="h-3.5 w-3.5 text-amber-400" />
                1-Click Instant Recruiter Demo Account
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-slate-800 bg-slate-950/90 backdrop-blur">
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-indigo-600/20 border border-indigo-500/40 flex items-center justify-center">
              <ShieldCheck className="h-5 w-5 text-indigo-400" />
            </div>
            <div>
              <div className="font-semibold text-sm text-white flex items-center gap-2">
                FairGig CreditScore
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
                  Neon Postgres Connected
                </span>
              </div>
              <div className="text-xs text-slate-400">
                75-Feature Alternative Credit Scoring • Top 5 MCDA Models
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="hidden sm:flex items-center gap-2 text-xs text-slate-300 bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg">
              <UserCheck className="h-3.5 w-3.5 text-indigo-400" />
              <span>{user.fullName}</span>
            </div>
            <button
              type="button"
              onClick={handleLogout}
              className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign Out
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-6 grid lg:grid-cols-12 gap-6">
        {/* Left: Form + Model Config */}
        <form onSubmit={handlePredict} className="lg:col-span-7 space-y-5">
          {/* Model & Threshold Control Card */}
          <div className="rounded-2xl bg-slate-900 border border-slate-800 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <BarChart3 className="h-4 w-4 text-indigo-400" />
                1. Model &amp; Policy Configuration
              </h2>
              <span className="text-xs text-slate-400">All 5 models run simultaneously</span>
            </div>

            <div className="grid sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Primary Scoring Model</label>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value as ModelKey)}
                  className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white focus:outline-none focus:border-indigo-500"
                >
                  {MODEL_OPTIONS.map((m) => (
                    <option key={m.key} value={m.key}>
                      {m.label} — {m.subtitle}
                    </option>
                  ))}
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-xs text-slate-400 mb-1">Threshold (tau)</label>
                  <select
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white focus:outline-none focus:border-indigo-500"
                  >
                    {THRESHOLD_OPTIONS.map((t) => (
                      <option key={t} value={t}>
                        {t.toFixed(2)} {t === 0.5 ? "(Balanced)" : t === 0.3 ? "(Inclusive)" : t === 0.7 ? "(Strict)" : ""}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs text-slate-400 mb-1">Applicant Tag</label>
                  <input
                    type="text"
                    value={applicantLabel}
                    onChange={(e) => setApplicantLabel(e.target.value)}
                    className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-white focus:outline-none focus:border-indigo-500"
                  />
                </div>
              </div>
            </div>

            {/* 1-Click Sample Presets */}
            <div className="pt-1">
              <div className="text-xs text-slate-400 mb-2">Quick-Fill Real Test Applicant Presets:</div>
              <div className="flex flex-wrap gap-2">
                {Object.entries(schema.presets).map(([key, p]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => applyPreset(key)}
                    className="px-3 py-1.5 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-800 text-xs text-slate-200 transition"
                    title={p.description}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* 4-Tab 75-Feature Form */}
          <div className="rounded-2xl bg-slate-900 border border-slate-800 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-sm font-semibold text-white">
                2. Gig Worker Behavioral &amp; Financial Profile (75 Features)
              </h2>
              <div className="relative w-full sm:w-56">
                <Search className="h-3.5 w-3.5 text-slate-500 absolute left-3 top-2.5" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search 75 features..."
                  className="w-full rounded-lg bg-slate-950 border border-slate-800 pl-8 pr-3 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-500"
                />
              </div>
            </div>

            {!searchQuery && (
              <div className="flex flex-wrap gap-1.5 border-b border-slate-800 pb-3">
                {schema.groups.map((grp) => (
                  <button
                    key={grp}
                    type="button"
                    onClick={() => setActiveGroup(grp)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium transition ${
                      activeGroup === grp
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-950 text-slate-400 hover:text-white border border-slate-800"
                    }`}
                  >
                    {grp} ({groupCounts[grp] || 0})
                  </button>
                ))}
              </div>
            )}

            <div className="grid sm:grid-cols-2 gap-3 max-h-[520px] overflow-y-auto pr-1">
              {visibleFeatures.map((f) => (
                <div
                  key={f.name}
                  className="rounded-xl bg-slate-950/70 border border-slate-800/80 p-3 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <label className="text-xs font-medium text-slate-200 truncate" title={f.name}>
                      {f.label}
                    </label>
                    <span className="text-[10px] text-slate-500 font-mono">{f.kind === "numeric" ? `${f.min}–${f.max}` : "cat"}</span>
                  </div>
                  {f.kind === "categorical" ? (
                    <select
                      value={String(inputs[f.name] ?? f.default ?? "")}
                      onChange={(e) =>
                        setInputs((prev) => ({ ...prev, [f.name]: e.target.value }))
                      }
                      className="w-full rounded-lg bg-slate-900 border border-slate-800 px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-500"
                    >
                      {(f.options ?? []).map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="number"
                      step={f.is_int ? 1 : "any"}
                      value={inputs[f.name] ?? f.median ?? 0}
                      onChange={(e) =>
                        setInputs((prev) => ({
                          ...prev,
                          [f.name]: e.target.value === "" ? 0 : Number(e.target.value),
                        }))
                      }
                      className="w-full rounded-lg bg-slate-900 border border-slate-800 px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-indigo-500"
                    />
                  )}
                </div>
              ))}
            </div>

            {predictError && (
              <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-300">
                {predictError}
              </div>
            )}

            <button
              type="submit"
              disabled={predicting}
              className="w-full py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-60 text-white font-semibold text-sm transition flex items-center justify-center gap-2 shadow-lg shadow-indigo-950/50"
            >
              <Activity className="h-4 w-4" />
              {predicting ? "Running 5-Model Inference & Saving to Neon..." : "Run Credit Risk Prediction"}
            </button>
          </div>
        </form>

        {/* Right: Prediction Results + History */}
        <div className="lg:col-span-5 space-y-5">
          {/* Score Card */}
          <div className="rounded-2xl bg-slate-900 border border-slate-800 p-5">
            {!result ? (
              <div className="py-10 text-center space-y-2">
                <ShieldCheck className="h-10 w-10 text-indigo-400/70 mx-auto" />
                <div className="text-sm font-medium text-slate-200">
                  Ready to Score Gig Worker Profile
                </div>
                <p className="text-xs text-slate-400 max-w-xs mx-auto">
                  Choose a preset or enter all 75 behavioral fields on the left, then click{" "}
                  <span className="text-indigo-300">Run Credit Risk Prediction</span>.
                </p>
              </div>
            ) : (
              <div className="space-y-5">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="text-xs text-slate-400">
                      {result.modelMeta[result.selectedModel].name} • tau = {result.threshold.toFixed(2)}
                    </div>
                    <div className="text-3xl font-bold text-white mt-1">
                      {result.gigCreditScore}{" "}
                      <span className="text-xs font-normal text-slate-400">/ 900 Score</span>
                    </div>
                  </div>
                  <div
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold border ${
                      result.decision.startsWith("Approved")
                        ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/30"
                        : "bg-rose-500/10 text-rose-300 border-rose-500/30"
                    }`}
                  >
                    {result.decision.startsWith("Approved") ? (
                      <CheckCircle2 className="h-3.5 w-3.5" />
                    ) : (
                      <AlertTriangle className="h-3.5 w-3.5" />
                    )}
                    {result.decision}
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-2.5 text-center">
                  <div className="rounded-xl bg-slate-950 border border-slate-800 p-2.5">
                    <div className="text-[11px] text-slate-400">Default Prob</div>
                    <div className="text-base font-semibold text-rose-300">
                      {(result.defaultProbability * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-950 border border-slate-800 p-2.5">
                    <div className="text-[11px] text-slate-400">Repayment Prob</div>
                    <div className="text-base font-semibold text-emerald-300">
                      {(result.repaymentProbability * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-xl bg-slate-950 border border-slate-800 p-2.5">
                    <div className="text-[11px] text-slate-400">Risk Band</div>
                    <div className="text-sm font-semibold text-amber-300 mt-0.5">
                      {result.riskBand}
                    </div>
                  </div>
                </div>

                {/* All 5 Models Consensus */}
                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-300">
                    Multi-Model Default Probability Consensus
                  </div>
                  {(Object.keys(result.allModelProbabilities) as ModelKey[]).map((mKey) => {
                    const p = result.allModelProbabilities[mKey];
                    const isSelected = mKey === result.selectedModel;
                    return (
                      <div key={mKey} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className={isSelected ? "text-indigo-300 font-semibold" : "text-slate-400"}>
                            {mKey} {isSelected ? "(Active)" : ""}
                          </span>
                          <span className="font-mono text-slate-200">{(p * 100).toFixed(2)}%</span>
                        </div>
                        <div className="h-2 rounded-full bg-slate-950 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              p >= result.threshold ? "bg-rose-500" : "bg-emerald-500"
                            }`}
                            style={{ width: `${Math.min(100, Math.max(2, p * 100))}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Top Explainable Drivers */}
                <div className="space-y-2 pt-2 border-t border-slate-800">
                  <div className="text-xs font-semibold text-slate-300">
                    Top Behavioral Drivers (Standardized Log-Odds Attribution)
                  </div>
                  <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
                    {result.topDrivers.slice(0, 8).map((d) => (
                      <div
                        key={d.feature}
                        className="flex items-center justify-between text-xs rounded-lg bg-slate-950 px-2.5 py-1.5 border border-slate-800/70"
                      >
                        <div className="truncate pr-2">
                          <span className="text-slate-200">{d.label}</span>
                          <span className="text-slate-500 ml-1.5 font-mono text-[10px]">
                            ({d.value})
                          </span>
                        </div>
                        <span
                          className={`font-mono text-[11px] font-medium ${
                            d.direction === "increases_risk" ? "text-rose-400" : "text-emerald-400"
                          }`}
                        >
                          {d.contribution >= 0 ? `+${d.contribution.toFixed(3)}` : d.contribution.toFixed(3)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Saved Neon History */}
          <div className="rounded-2xl bg-slate-900 border border-slate-800 p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <History className="h-4 w-4 text-indigo-400" />
                Saved Evaluation History (Neon Postgres)
              </h3>
              <span className="text-xs text-slate-500">{history.length} saved</span>
            </div>

            {history.length === 0 ? (
              <p className="text-xs text-slate-500 py-4 text-center">
                No evaluations saved yet. Run a prediction above to persist it to Neon.
              </p>
            ) : (
              <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
                {history.map((h) => (
                  <div
                    key={h.id}
                    className="rounded-xl bg-slate-950 border border-slate-800 p-3 flex items-center justify-between gap-2"
                  >
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-white truncate">
                        {h.applicant_label}
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5">
                        {h.selected_model} • Score {h.gig_credit_score} •{" "}
                        {(Number(h.default_probability) * 100).toFixed(1)}% default
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <span
                        className={`text-[10px] px-2 py-0.5 rounded-full font-medium ${
                          h.decision.startsWith("Approved")
                            ? "bg-emerald-500/10 text-emerald-300"
                            : "bg-rose-500/10 text-rose-300"
                        }`}
                      >
                        {h.decision.startsWith("Approved") ? "Approved" : "Flagged"}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleDeleteHistory(h.id)}
                        className="text-slate-500 hover:text-rose-400 p-1"
                        title="Delete record"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
