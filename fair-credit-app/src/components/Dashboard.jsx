import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  AtSign,
  BarChart3,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  History,
  Image as ImageIcon,
  Link2,
  LogOut,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  UserCheck,
  Wand2,
} from "lucide-react";
import featureSchema from "../data/feature_schema.json";
import { extractUpiFromFile } from "../utils/upiParser.js";

const MODEL_OPTIONS = [
  { key: "LR", label: "Logistic Regression (LR)", subtitle: "Primary Top Ranked • ROC-AUC 0.9206" },
  { key: "HGB", label: "HistGradientBoosting (HGB)", subtitle: "Rank #2 • ROC-AUC 0.9126" },
  { key: "LGBM", label: "LightGBM (LGBM)", subtitle: "Rank #3 • ROC-AUC 0.9134" },
  { key: "GB", label: "Gradient Boosting (GB)", subtitle: "Rank #4 • ROC-AUC 0.9066" },
  { key: "XGB", label: "XGBoost (XGB)", subtitle: "Gradient Benchmark • ROC-AUC 0.9011" },
];

const THRESHOLD_OPTIONS = [0.3, 0.4, 0.5, 0.6, 0.7];

function buildDefaultInputs() {
  const init = {};
  for (const f of featureSchema.features) {
    init[f.name] = f.kind === "categorical" ? (f.default ?? f.options?.[0] ?? "") : (f.median ?? 0);
  }
  return init;
}

function ScoreGauge({ score, decision }) {
  const pct = Math.min(1, Math.max(0, (score - 300) / 600));
  const radius = 54;
  const circumference = Math.PI * radius;
  const dashOffset = circumference * (1 - pct);
  const isApproved = decision.startsWith("Approved");
  const strokeColor = score >= 700 ? "#10b981" : score >= 550 ? "#f59e0b" : "#f43f5e";

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 140 82" className="w-44 h-24 overflow-visible">
        <path
          d="M 16 70 A 54 54 0 0 1 124 70"
          fill="none"
          stroke="#1e293b"
          strokeWidth="12"
          strokeLinecap="round"
        />
        <path
          d="M 16 70 A 54 54 0 0 1 124 70"
          fill="none"
          stroke={strokeColor}
          strokeWidth="12"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: "stroke-dashoffset 0.6s ease" }}
        />
        <text x="70" y="57" textAnchor="middle" className="fill-white text-2xl font-bold">
          {score}
        </text>
        <text x="70" y="73" textAnchor="middle" className="fill-slate-400 text-[9px]">
          300 – 900 CREDIT SCALE
        </text>
      </svg>
      <div
        className={`mt-1 inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold border ${
          isApproved
            ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/30"
            : "bg-rose-500/10 text-rose-300 border-rose-500/30"
        }`}
      >
        {isApproved ? <CheckCircle2 className="h-3.5 w-3.5" /> : <AlertTriangle className="h-3.5 w-3.5" />}
        {decision}
      </div>
    </div>
  );
}

export default function Dashboard({ user, onLogout }) {
  const [inputs, setInputs] = useState(() => buildDefaultInputs());
  const [autoFilledFields, setAutoFilledFields] = useState({});
  const [entryMode, setEntryMode] = useState("smart"); // 'smart' | 'manual'
  const [activeGroup, setActiveGroup] = useState(featureSchema.groups[0]);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedModel, setSelectedModel] = useState("LR");
  const [threshold, setThreshold] = useState(0.5);
  const [applicantLabel, setApplicantLabel] = useState("Gig Worker Applicant");

  // Social handle extraction state
  const [instaInput, setInstaInput] = useState("");
  const [fbInput, setFbInput] = useState("");
  const [hasMultipleInsta, setHasMultipleInsta] = useState(false);
  const [socialLoading, setSocialLoading] = useState(false);
  const [socialStatus, setSocialStatus] = useState(null);

  // UPI image/CSV OCR state
  const [upiLoading, setUpiLoading] = useState(false);
  const [ocrProgress, setOcrProgress] = useState(0);
  const [upiStatus, setUpiStatus] = useState(null);

  // Prediction & history state
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);

  async function loadHistory() {
    try {
      const res = await fetch("/api/history", { credentials: "include" });
      if (res.ok) {
        const data = await res.json();
        setHistory(data.history ?? []);
      }
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    loadHistory();
  }, []);

  function applyPreset(presetKey) {
    const preset = featureSchema.presets[presetKey];
    if (!preset) return;
    setInputs({ ...preset.values });
    setAutoFilledFields({});
    setApplicantLabel(preset.label);
  }

  async function handleExtractSocial() {
    setSocialLoading(true);
    setSocialStatus(null);
    try {
      const res = await fetch("/api/extract/social", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({
          instagramInput: instaInput,
          facebookInput: fbInput,
          hasMultipleInsta,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setSocialStatus({ ok: false, message: data.error || "Extraction failed." });
        return;
      }
      setInputs((prev) => ({ ...prev, ...data.fields }));
      const marks = {};
      for (const k of Object.keys(data.fields)) marks[k] = "Social Handle";
      setAutoFilledFields((prev) => ({ ...prev, ...marks }));
      setSocialStatus({
        ok: true,
        message: `Auto-filled ${Object.keys(data.fields).length} social features (${data.source.replaceAll("_", " ")}). ${data.note}`,
      });
      setActiveGroup("Social & Demographics");
    } catch {
      setSocialStatus({ ok: false, message: "Network error extracting social handles." });
    } finally {
      setSocialLoading(false);
    }
  }

  async function handleUpiFileUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUpiLoading(true);
    setOcrProgress(0);
    setUpiStatus(null);
    try {
      const parsed = await extractUpiFromFile(file, (pct) => setOcrProgress(pct));
      if (!parsed.ok) {
        setUpiStatus({ ok: false, message: parsed.message });
        return;
      }
      setInputs((prev) => ({ ...prev, ...parsed.fields }));
      const marks = {};
      for (const k of Object.keys(parsed.fields)) marks[k] = "UPI Upload";
      setAutoFilledFields((prev) => ({ ...prev, ...marks }));
      setUpiStatus({
        ok: true,
        message: `Parsed ${parsed.detectedTransactions} UPI transactions from "${file.name}" and auto-filled ${Object.keys(parsed.fields).length} financial fields.`,
      });
      setActiveGroup("UPI & Financial");
    } catch {
      setUpiStatus({ ok: false, message: "Failed to read UPI file. Try a clearer image or CSV." });
    } finally {
      setUpiLoading(false);
    }
  }

  async function handlePredict(e) {
    e.preventDefault();
    setPredictError("");
    setPredicting(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({ inputs, selectedModel, threshold, applicantLabel }),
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

  async function handleDeleteHistory(id) {
    await fetch(`/api/history?id=${id}`, { method: "DELETE", credentials: "include" });
    setHistory((prev) => prev.filter((item) => item.id !== id));
  }

  const groupCounts = useMemo(() => {
    const counts = {};
    for (const g of featureSchema.groups) counts[g] = 0;
    for (const f of featureSchema.features) counts[f.group] = (counts[f.group] || 0) + 1;
    return counts;
  }, []);

  const visibleFeatures = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (q) {
      return featureSchema.features.filter(
        (f) => f.label.toLowerCase().includes(q) || f.name.toLowerCase().includes(q)
      );
    }
    return featureSchema.features.filter((f) => f.group === activeGroup);
  }, [activeGroup, searchQuery]);

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-950 via-slate-950 to-slate-900 text-slate-100">
      {/* Top Navbar */}
      <header className="sticky top-0 z-20 border-b border-slate-800/90 bg-slate-950/90 backdrop-blur-md">
        <div className="max-w-7xl mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-indigo-500/25 to-emerald-500/20 border border-indigo-500/40 flex items-center justify-center shadow-inner">
              <ShieldCheck className="h-5 w-5 text-indigo-400" />
            </div>
            <div>
              <div className="font-bold text-base text-white flex items-center gap-2 tracking-tight">
                Fair Credit-Scoring System
                <span className="text-[11px] px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/30 font-medium">
                  Live Production
                </span>
              </div>
              <div className="text-xs text-slate-400">
                Alternative Credit Underwriting • 75 Behavioral Features • 5 ML Models
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="hidden sm:flex items-center gap-2 text-xs text-slate-300 bg-slate-900/90 border border-slate-800 px-3 py-1.5 rounded-lg">
              <UserCheck className="h-3.5 w-3.5 text-indigo-400" />
              <span>{user.fullName}</span>
            </div>
            <button
              type="button"
              onClick={onLogout}
              className="inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 transition"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign Out
            </button>
          </div>
        </div>
      </header>

      {/* KPI Strip */}
      <div className="max-w-7xl mx-auto px-4 pt-5">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="rounded-xl bg-slate-900/80 border border-slate-800/80 px-4 py-3 flex items-center justify-between">
            <div>
              <div className="text-[11px] text-slate-400">Primary Model</div>
              <div className="text-sm font-semibold text-white">LR (0.9206 AUC)</div>
            </div>
            <BarChart3 className="h-5 w-5 text-indigo-400/80" />
          </div>
          <div className="rounded-xl bg-slate-900/80 border border-slate-800/80 px-4 py-3 flex items-center justify-between">
            <div>
              <div className="text-[11px] text-slate-400">Data Ingestion</div>
              <div className="text-sm font-semibold text-emerald-300">Auto-Extract + Manual</div>
            </div>
            <Wand2 className="h-5 w-5 text-emerald-400/80" />
          </div>
          <div className="rounded-xl bg-slate-900/80 border border-slate-800/80 px-4 py-3 flex items-center justify-between">
            <div>
              <div className="text-[11px] text-slate-400">Multi-Model Consensus</div>
              <div className="text-sm font-semibold text-white">5 Trained Models</div>
            </div>
            <Sparkles className="h-5 w-5 text-amber-400/80" />
          </div>
          <div className="rounded-xl bg-slate-900/80 border border-slate-800/80 px-4 py-3 flex items-center justify-between">
            <div>
              <div className="text-[11px] text-slate-400">Audit Storage</div>
              <div className="text-sm font-semibold text-white">PostgreSQL Active</div>
            </div>
            <Database className="h-5 w-5 text-sky-400/80" />
          </div>
        </div>
      </div>

      <main className="max-w-7xl mx-auto px-4 py-5 grid lg:grid-cols-12 gap-6">
        {/* Left Column */}
        <form onSubmit={handlePredict} className="lg:col-span-7 space-y-5">
          {/* Smart Intake Hub: Auto-Extract vs Manual Entry */}
          <div className="rounded-2xl bg-slate-900/90 border border-slate-800 p-5 space-y-4 shadow-xl">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                  <Wand2 className="h-4 w-4 text-indigo-400" />
                  1. Applicant Data Intake Mode
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Auto-fill from social links &amp; UPI screenshots, or switch to manual entry anytime.
                </p>
              </div>
              <div className="flex rounded-lg bg-slate-950 p-1 border border-slate-800">
                <button
                  type="button"
                  onClick={() => setEntryMode("smart")}
                  className={`px-3 py-1.5 rounded-md text-xs font-medium transition ${
                    entryMode === "smart"
                      ? "bg-indigo-600 text-white"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  Smart Auto-Fill
                </button>
                <button
                  type="button"
                  onClick={() => setEntryMode("manual")}
                  className={`px-3 py-1.5 rounded-md text-xs font-medium transition flex items-center gap-1.5 ${
                    entryMode === "manual"
                      ? "bg-indigo-600 text-white"
                      : "text-slate-400 hover:text-white"
                  }`}
                >
                  <SlidersHorizontal className="h-3 w-3" />
                  Manual Entry
                </button>
              </div>
            </div>

            {entryMode === "smart" && (
              <div className="grid md:grid-cols-2 gap-4 pt-1">
                {/* Social Handle Extractor Card */}
                <div className="rounded-xl bg-slate-950/90 border border-slate-800 p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="text-xs font-semibold text-white flex items-center gap-1.5">
                      <AtSign className="h-4 w-4 text-pink-400" />
                      Social Handles / Links
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setEntryMode("manual");
                        setActiveGroup("Social & Demographics");
                      }}
                      className="text-[11px] text-indigo-400 hover:underline"
                    >
                      Enter manually →
                    </button>
                  </div>
                  <div className="space-y-2">
                    <div className="relative">
                      <Link2 className="h-3.5 w-3.5 text-slate-500 absolute left-2.5 top-2.5" />
                      <input
                        type="text"
                        value={instaInput}
                        onChange={(e) => setInstaInput(e.target.value)}
                        placeholder="Instagram @handle or profile URL"
                        className="w-full rounded-lg bg-slate-900 border border-slate-800 pl-8 pr-3 py-2 text-xs text-white focus:outline-none focus:border-indigo-500"
                      />
                    </div>
                    <div className="relative">
                      <Link2 className="h-3.5 w-3.5 text-slate-500 absolute left-2.5 top-2.5" />
                      <input
                        type="text"
                        value={fbInput}
                        onChange={(e) => setFbInput(e.target.value)}
                        placeholder="Facebook @handle or profile URL"
                        className="w-full rounded-lg bg-slate-900 border border-slate-800 pl-8 pr-3 py-2 text-xs text-white focus:outline-none focus:border-indigo-500"
                      />
                    </div>
                    <label className="flex items-center gap-2 text-[11px] text-slate-400 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={hasMultipleInsta}
                        onChange={(e) => setHasMultipleInsta(e.target.checked)}
                        className="rounded border-slate-700 bg-slate-900"
                      />
                      Applicant maintains multiple Instagram profiles
                    </label>
                  </div>
                  <button
                    type="button"
                    onClick={handleExtractSocial}
                    disabled={socialLoading}
                    className="w-full py-2 rounded-lg bg-pink-600/20 hover:bg-pink-600/30 border border-pink-500/40 text-pink-200 text-xs font-medium transition"
                  >
                    {socialLoading ? "Extracting Handle Signals..." : "Auto-Fill from Social Handles"}
                  </button>
                  {socialStatus && (
                    <div
                      className={`text-[11px] rounded-lg px-2.5 py-2 border ${
                        socialStatus.ok
                          ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                          : "bg-rose-500/10 border-rose-500/30 text-rose-300"
                      }`}
                    >
                      {socialStatus.message}
                    </div>
                  )}
                </div>

                {/* UPI Screenshot / Statement OCR Card */}
                <div className="rounded-xl bg-slate-950/90 border border-slate-800 p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="text-xs font-semibold text-white flex items-center gap-1.5">
                      <ImageIcon className="h-4 w-4 text-emerald-400" />
                      UPI Screenshot / Statement
                    </div>
                    <button
                      type="button"
                      onClick={() => {
                        setEntryMode("manual");
                        setActiveGroup("UPI & Financial");
                      }}
                      className="text-[11px] text-indigo-400 hover:underline"
                    >
                      Enter manually →
                    </button>
                  </div>
                  <label className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 hover:border-emerald-500/60 bg-slate-900/50 px-3 py-5 cursor-pointer transition text-center">
                    <Upload className="h-6 w-6 text-emerald-400 mb-1.5" />
                    <span className="text-xs font-medium text-slate-200">
                      Upload UPI Screenshot or CSV
                    </span>
                    <span className="text-[11px] text-slate-500 mt-0.5">
                      PNG, JPG, WEBP (Browser OCR) or .CSV / .TXT
                    </span>
                    <input
                      type="file"
                      accept="image/*,.csv,.txt"
                      onChange={handleUpiFileUpload}
                      className="hidden"
                    />
                  </label>
                  {upiLoading && (
                    <div className="space-y-1">
                      <div className="flex justify-between text-[11px] text-emerald-300">
                        <span>Running OCR &amp; Parsing UPI Transactions...</span>
                        <span>{ocrProgress}%</span>
                      </div>
                      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className="h-full bg-emerald-500 transition-all"
                          style={{ width: `${ocrProgress}%` }}
                        />
                      </div>
                    </div>
                  )}
                  {upiStatus && (
                    <div
                      className={`text-[11px] rounded-lg px-2.5 py-2 border ${
                        upiStatus.ok
                          ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                          : "bg-rose-500/10 border-rose-500/30 text-rose-300"
                      }`}
                    >
                      {upiStatus.message}
                    </div>
                  )}
                  <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
                    <FileSpreadsheet className="h-3.5 w-3.5" />
                    <span>Extracts txn count, INR total, success/failure &amp; essential ratios</span>
                  </div>
                </div>
              </div>
            )}

            {/* Quick Presets */}
            <div className="pt-2 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs text-slate-400">Or load a sample applicant profile:</span>
              <div className="flex flex-wrap gap-2">
                {Object.entries(featureSchema.presets).map(([key, p]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => applyPreset(key)}
                    className="px-2.5 py-1 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-800 text-[11px] text-slate-200 transition"
                    title={p.description}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Model & Policy Configuration */}
          <div className="rounded-2xl bg-slate-900/90 border border-slate-800 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <BarChart3 className="h-4 w-4 text-indigo-400" />
                2. Scoring Model &amp; Decision Threshold
              </h2>
              <span className="text-xs text-slate-400">All 5 models run simultaneously</span>
            </div>

            <div className="grid sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Primary Scoring Model</label>
                <select
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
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
                  <label className="block text-xs text-slate-400 mb-1">Threshold</label>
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
          </div>

          {/* 4-Tab Full 75-Feature Manual Editor / Reviewer */}
          <div className="rounded-2xl bg-slate-900/90 border border-slate-800 p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-sm font-semibold text-white">
                3. Review &amp; Edit All 75 Features (Manual Control)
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
                {featureSchema.groups.map((grp) => (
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

            <div className="grid sm:grid-cols-2 gap-3 max-h-[480px] overflow-y-auto pr-1">
              {visibleFeatures.map((f) => {
                const badge = autoFilledFields[f.name];
                return (
                  <div
                    key={f.name}
                    className={`rounded-xl bg-slate-950/70 border p-3 space-y-1.5 transition ${
                      badge ? "border-emerald-500/50" : "border-slate-800/80"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <label className="text-xs font-medium text-slate-200 truncate" title={f.name}>
                        {f.label}
                      </label>
                      {badge ? (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 shrink-0">
                          {badge}
                        </span>
                      ) : (
                        <span className="text-[10px] text-slate-500 font-mono shrink-0">
                          {f.kind === "numeric" ? `${f.min}–${f.max}` : "cat"}
                        </span>
                      )}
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
                );
              })}
            </div>

            {predictError && (
              <div className="rounded-lg bg-rose-500/10 border border-rose-500/30 px-3 py-2 text-xs text-rose-300">
                {predictError}
              </div>
            )}

            <button
              type="submit"
              disabled={predicting}
              className="w-full py-3.5 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 disabled:opacity-60 text-white font-semibold text-sm transition flex items-center justify-center gap-2 shadow-lg shadow-indigo-950/50"
            >
              <Activity className="h-4 w-4" />
              {predicting ? "Running 5-Model Inference & Saving..." : "Run Credit Risk Prediction"}
            </button>
          </div>
        </form>

        {/* Right Sticky Panel */}
        <div className="lg:col-span-5 space-y-5">
          <div className="rounded-2xl bg-slate-900/90 border border-slate-800 p-5 shadow-xl">
            {!result ? (
              <div className="py-12 text-center space-y-2.5">
                <ShieldCheck className="h-12 w-12 text-indigo-400/70 mx-auto" />
                <div className="text-sm font-semibold text-slate-200">
                  Ready to Score Applicant Profile
                </div>
                <p className="text-xs text-slate-400 max-w-xs mx-auto leading-relaxed">
                  Paste social handles, upload a UPI transaction screenshot, or enter fields manually,
                  then click <span className="text-indigo-300 font-medium">Run Credit Risk Prediction</span>.
                </p>
              </div>
            ) : (
              <div className="space-y-5">
                <div className="flex items-center justify-between text-xs text-slate-400 border-b border-slate-800 pb-2.5">
                  <span>Active Model: <strong className="text-white">{result.selectedModel}</strong></span>
                  <span>Threshold: <strong className="text-white">{result.threshold.toFixed(2)}</strong></span>
                </div>

                <ScoreGauge score={result.gigCreditScore} decision={result.decision} />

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

                <div className="space-y-2">
                  <div className="text-xs font-semibold text-slate-300">
                    Multi-Model Default Probability Consensus
                  </div>
                  {Object.keys(result.allModelProbabilities).map((mKey) => {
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

                <div className="space-y-2 pt-2 border-t border-slate-800">
                  <div className="text-xs font-semibold text-slate-300">
                    Top Behavioral Risk Drivers
                  </div>
                  <div className="space-y-1.5 max-h-52 overflow-y-auto pr-1">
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

          <div className="rounded-2xl bg-slate-900/90 border border-slate-800 p-5 space-y-3 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <History className="h-4 w-4 text-indigo-400" />
                Saved Evaluation History (PostgreSQL)
              </h3>
              <span className="text-xs text-slate-500">{history.length} saved</span>
            </div>

            {history.length === 0 ? (
              <p className="text-xs text-slate-500 py-4 text-center">
                No evaluations saved yet. Run a prediction above to save it.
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
