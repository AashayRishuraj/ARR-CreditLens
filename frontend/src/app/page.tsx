
"use client";

import { useState, type FormEvent } from "react";
import {
  Activity,
  ArrowUpRight,
  Bell,
  BrainCircuit,
  ChartColumnIncreasing,
  ChevronDown,
  CircleHelp,
  Database,
  FileChartColumn,
  Gauge,
  LayoutDashboard,
  Menu,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Users,
  X,
} from "lucide-react";
import {
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  BarChart,
  Bar,
} from "recharts";
import { motion } from "framer-motion";

const distributionData = [
  { name: "Non-default", value: 23364, color: "#d6ad62" },
  { name: "Default", value: 6636, color: "#f08b8b" },
];

const FEATURE_DISPLAY_NAMES: Record<string, string> = {
  LIMIT_BAL: "Credit limit",
  SEX: "Sex code",
  EDUCATION: "Education code",
  MARRIAGE: "Marital status code",
  AGE: "Customer age",
  MAX_REPAYMENT_DELAY: "Maximum repayment delay",
  DELAYED_PAYMENT_MONTHS: "Delayed payment periods",
  AVG_REPAYMENT_DELAY: "Average repayment delay",
  LATEST_CREDIT_UTILIZATION: "Latest credit utilization",
  AVERAGE_CREDIT_UTILIZATION: "Average credit utilization",
  PAYMENT_TO_BILL_RATIO: "Payment-to-bill ratio",
  TOTAL_PAYMENT_AMOUNT: "Total payment amount",
  AVERAGE_PAYMENT_AMOUNT: "Average payment amount",
  MIN_PAYMENT_AMOUNT: "Minimum payment amount",
  BILL_AMOUNT_CHANGE: "Bill amount change",
};

function formatFeatureLabel(featureName: string): string {
  const knownLabel = FEATURE_DISPLAY_NAMES[featureName];
  if (knownLabel) return knownLabel;

  const repaymentMatch = featureName.match(/^PAY_(\d+)$/);
  if (repaymentMatch) {
    const period = Number(repaymentMatch[1]);
    if (period === 0) return "Most recent repayment status";
    if (period === 2) return "Previous repayment status";
    return `Repayment status · historical period ${period}`;
  }

  const billMatch = featureName.match(/^BILL_AMT(\d+)$/);
  if (billMatch) {
    return Number(billMatch[1]) === 1
      ? "Latest bill statement amount"
      : `Bill statement amount · historical period ${billMatch[1]}`;
  }

  const paymentMatch = featureName.match(/^PAY_AMT(\d+)$/);
  if (paymentMatch) {
    return Number(paymentMatch[1]) === 1
      ? "Latest payment amount"
      : `Payment amount · historical period ${paymentMatch[1]}`;
  }

  return featureName
    .replace(/_/g, " ")
    .toLowerCase()
    .replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}

const performanceData = [
  { metric: "ROC-AUC", value: 79.36 },
  { metric: "PR-AUC", value: 56.57 },
  { metric: "Recall", value: 61.42 },
  { metric: "Precision", value: 50.53 },
];

const confusionData = [
  { name: "Actual non-default", nonDefault: 3875, default: 798 },
  { name: "Actual default", nonDefault: 512, default: 815 },
];

const activities = [
  {
    title: "Final XGBoost model evaluated",
    description: "Test evaluation completed successfully",
    time: "Model evaluation",
    icon: BrainCircuit,
    color: "text-amber-300",
  },
  {
    title: "Probability calibration completed",
    description: "Platt Scaling applied to model predictions",
    time: "Calibration",
    icon: Gauge,
    color: "text-amber-300",
  },
  {
    title: "SHAP analysis generated",
    description: "Global and individual explanations available",
    time: "Explainability",
    icon: Sparkles,
    color: "text-amber-300",
  },
];

const navigation = [
  { label: "Overview", icon: LayoutDashboard },
  { label: "Risk Assessment", icon: ShieldCheck },
  { label: "Customer Analytics", icon: Users },
  { label: "Model Performance", icon: ChartColumnIncreasing },
  { label: "Explainability", icon: BrainCircuit },
  { label: "Dataset Explorer", icon: Database },
];

function Sidebar({
  active,
  setActive,
  mobileOpen,
  setMobileOpen,
}: {
  active: string;
  setActive: (value: string) => void;
  mobileOpen: boolean;
  setMobileOpen: (value: boolean) => void;
}) {
  return (
    <>
      {mobileOpen && (
        <button
          aria-label="Close navigation"
          className="fixed inset-0 z-40 bg-black/60 lg:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-[255px] flex-col overflow-y-auto border-r border-white/[0.07] bg-[#0c121c] transition-transform duration-300 lg:translate-x-0 ${
          mobileOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-[82px] items-center justify-between border-b border-white/[0.07] px-6">
          <div className="flex items-center gap-3">
            <div
              role="img"
              aria-label="AR monogram"
              className="h-10 w-10 shrink-0 rounded-xl border border-amber-300/20 bg-[#071116] bg-contain bg-center bg-no-repeat shadow-[0_0_22px_rgba(215,164,106,0.10)]"
              style={{ backgroundImage: "url('/creditlens-ar-logo.png')" }}
            />
            <div>
              <h1 className="text-[19px] font-bold tracking-tight text-white">
                Credit<span className="text-amber-300">Lens</span>
              </h1>
              <p className="text-[9px] uppercase tracking-[2px] text-slate-500">
                Risk intelligence
              </p>
            </div>
          </div>

          <button
            onClick={() => setMobileOpen(false)}
            className="text-slate-400 lg:hidden"
            aria-label="Close menu"
          >
            <X size={20} />
          </button>
        </div>

        <div className="px-5 pt-7">
          <p className="mb-3 px-2 text-[10px] font-semibold uppercase tracking-[1.8px] text-slate-500">
            Workspace
          </p>

          <nav className="space-y-1">
            {navigation.map((item) => {
              const Icon = item.icon;
              const selected = active === item.label;

              return (
                <button
                  key={item.label}
                  onClick={() => {
                    setActive(item.label);
                    setMobileOpen(false);
                  }}
                  className={`flex w-full items-center gap-3 rounded-lg px-3 py-3 text-left text-[12px] transition ${
                    selected
                      ? "border border-amber-400/10 bg-amber-400/10 font-semibold text-amber-300"
                      : "text-slate-400 hover:bg-white/[0.04] hover:text-white"
                  }`}
                >
                  <Icon size={17} />
                  {item.label}
                  {selected && (
                    <span className="ml-auto h-1.5 w-1.5 rounded-full bg-amber-300" />
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="mt-auto p-5">
          <div className="rounded-xl border border-amber-300/10 bg-amber-300/[0.045] p-4">
            <div className="mb-3 flex items-center gap-2 text-amber-300">
              <Activity size={16} />
              <span className="text-[11px] font-semibold">
                Model status
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-amber-400" />
              <span className="text-[12px] text-slate-200">
                Evaluation available
              </span>
            </div>
            <p className="mt-2 text-[10px] leading-5 text-slate-500">
              Final calibrated XGBoost model
            </p>
          </div>

          <div className="mt-4 rounded-xl border border-amber-300/15 bg-gradient-to-br from-amber-300/[0.07] via-white/[0.02] to-amber-300/[0.04] p-3.5 shadow-[0_10px_35px_rgba(0,0,0,0.18)]">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-amber-200/25 bg-[#111923] font-semibold tracking-[-2px] text-transparent bg-clip-text bg-gradient-to-br from-slate-100 via-amber-200 to-amber-500 shadow-[0_0_18px_rgba(251,191,36,0.08)]">
                <span className="text-[17px]">AR</span>
              </div>
              <div className="min-w-0">
                <p className="text-[9px] uppercase tracking-[1.6px] text-slate-500">Built by</p>
                <p className="mt-0.5 truncate text-[11px] font-semibold text-white">Aashay Rishuraj</p>
                <p className="mt-0.5 text-[9px] text-slate-500">Data Science &amp; Analytics</p>
              </div>
            </div>
            <div className="mt-3 flex items-center gap-2">
              <a
                href="https://github.com/AashayRishuraj"
                target="_blank"
                rel="noopener noreferrer"
                aria-label="Open Aashay Rishuraj on GitHub"
                title="GitHub"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/[0.09] bg-white/[0.035] text-slate-400 transition duration-200 hover:-translate-y-0.5 hover:border-slate-300/30 hover:bg-white/[0.09] hover:text-white focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300/60"
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  viewBox="0 0 24 24"
                  width="15"
                  height="15"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <path d="M12 .9a11.1 11.1 0 0 0-3.51 21.63c.55.1.76-.24.76-.54v-2.1c-3.1.68-3.76-1.32-3.76-1.32-.5-1.3-1.24-1.65-1.24-1.65-1.01-.69.08-.68.08-.68 1.12.08 1.71 1.15 1.71 1.15 1 1.7 2.63 1.21 3.27.93.1-.72.39-1.21.71-1.49-2.47-.28-5.07-1.24-5.07-5.5 0-1.21.43-2.2 1.15-2.98-.12-.28-.5-1.41.11-2.94 0 0 .94-.3 3.05 1.14a10.6 10.6 0 0 1 5.55 0c2.12-1.44 3.05-1.14 3.05-1.14.61 1.53.23 2.66.11 2.94.72.78 1.15 1.77 1.15 2.98 0 4.27-2.6 5.21-5.08 5.49.4.35.76 1.02.76 2.06v3.06c0 .3.2.65.77.54A11.1 11.1 0 0 0 12 .9Z" />
                </svg>
              </a>
              <a
                href="https://www.linkedin.com/in/aashay-rishuraj/"
                target="_blank"
                rel="noopener noreferrer"
                aria-label="Open Aashay Rishuraj on LinkedIn"
                title="LinkedIn"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/[0.09] bg-white/[0.035] text-slate-400 transition duration-200 hover:-translate-y-0.5 hover:border-amber-300/30 hover:bg-amber-300/[0.08] hover:text-amber-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300/60"
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  viewBox="0 0 24 24"
                  width="15"
                  height="15"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <path d="M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.13 1.45-2.13 2.94v5.67H9.35V9h3.42v1.56h.05c.48-.9 1.64-1.85 3.38-1.85 3.61 0 4.28 2.38 4.28 5.48v6.26ZM5.34 7.43a2.06 2.06 0 1 1 0-4.12 2.06 2.06 0 0 1 0 4.12ZM7.12 20.45H3.56V9h3.56v11.45ZM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0Z" />
                </svg>
              </a>
              <a
                href="https://www.instagram.com/ig_aashay.arr/"
                target="_blank"
                rel="noopener noreferrer"
                aria-label="Open Aashay Rishuraj on Instagram"
                title="Instagram"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-white/[0.09] bg-white/[0.035] text-slate-400 transition duration-200 hover:-translate-y-0.5 hover:border-pink-300/30 hover:bg-pink-300/[0.08] hover:text-pink-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300/60"
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  viewBox="0 0 24 24"
                  width="15"
                  height="15"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  aria-hidden="true"
                >
                  <rect x="3" y="3" width="18" height="18" rx="5" />
                  <circle cx="12" cy="12" r="4" />
                  <circle cx="17.5" cy="6.5" r="1" fill="currentColor" stroke="none" />
                </svg>
              </a>
              <span className="ml-auto text-[8px] uppercase tracking-[1.2px] text-slate-600">Connect</span>
            </div>
          </div>

          <div className="mt-4 space-y-3 px-2">
            <button className="flex items-center gap-3 text-[11px] text-slate-500 hover:text-white">
              <Settings size={15} /> Settings
            </button>
            <button className="flex items-center gap-3 text-[11px] text-slate-500 hover:text-white">
              <CircleHelp size={15} /> Documentation
            </button>
          </div>

          <div className="mt-5 border-t border-white/[0.07] pt-4">
            <p className="text-[10px] text-slate-600">
              CREDITLENS · VERSION 1.0
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}

function MetricCard({
  title,
  value,
  subtitle,
  icon: Icon,
  trend,
  color,
}: {
  title: string;
  value: string;
  subtitle: string;
  icon: typeof Gauge;
  trend?: string;
  color: string;
}) {
  return (
    <div className="glass-panel rounded-xl p-5">
      <div className="flex items-start justify-between">
        <p className="text-[11px] font-medium text-slate-400">{title}</p>
        <div className={`rounded-lg bg-white/[0.04] p-2 ${color}`}>
          <Icon size={17} />
        </div>
      </div>

      <div className="mt-5 flex items-end justify-between gap-2">
        <h3 className="text-[27px] font-semibold tracking-tight text-white">
          {value}
        </h3>
        {trend && (
          <span className="mb-1 flex items-center gap-1 text-[10px] text-amber-300">
            <ArrowUpRight size={13} />
            {trend}
          </span>
        )}
      </div>

      <p className="mt-2 text-[10px] text-slate-500">{subtitle}</p>
    </div>
  );
}

function SectionHeading({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: string;
}) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h2 className="text-[14px] font-semibold text-white">{title}</h2>
        <p className="mt-1 text-[10px] text-slate-500">{description}</p>
      </div>
      {action && (
        <span className="text-[10px] text-amber-300">{action}</span>
      )}
    </div>
  );
}


const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

const inputGroups = [
  {
    title: "Customer profile",
    description: "Basic customer and credit account information.",
    fields: [
      { name: "LIMIT_BAL", label: "Credit limit (NT$)", hint: "Total assigned credit limit", min: 0 },
      { name: "SEX", label: "Sex code", hint: "1 or 2", min: 1, max: 2, step: 1 },
      { name: "EDUCATION", label: "Education code", hint: "Dataset code: 1–6", min: 0, max: 6, step: 1 },
      { name: "MARRIAGE", label: "Marital status code", hint: "Dataset code: 0–3", min: 0, max: 3, step: 1 },
      { name: "AGE", label: "Age (years)", hint: "Customer age", min: 18, max: 100, step: 1 },
    ],
  },
  {
    title: "Repayment status",
    description: "Repayment status for the six historical billing periods. Use the dataset's numeric codes (−2 to 8).",
    fields: [
      { name: "PAY_0", label: "Most recent repayment status", hint: "Enter the most recent status code", min: -2, max: 8, step: 1 },
      { name: "PAY_2", label: "Previous repayment status", hint: "Enter the previous status code", min: -2, max: 8, step: 1 },
      { name: "PAY_3", label: "Repayment status · period 3", hint: "Enter repayment status code", min: -2, max: 8, step: 1 },
      { name: "PAY_4", label: "Repayment status · period 4", hint: "Enter repayment status code", min: -2, max: 8, step: 1 },
      { name: "PAY_5", label: "Repayment status · period 5", hint: "Enter repayment status code", min: -2, max: 8, step: 1 },
      { name: "PAY_6", label: "Repayment status · period 6", hint: "Enter repayment status code", min: -2, max: 8, step: 1 },
    ],
  },
  {
    title: "Bill statement amounts",
    description: "Statement balances for each historical period, in NT$.",
    fields: [1, 2, 3, 4, 5, 6].map((n) => ({ name: `BILL_AMT${n}`, label: `Bill statement amount ${n}`, hint: `Enter bill amount ${n} · NT$` })),
  },
  {
    title: "Previous payment amounts",
    description: "Amounts paid in each historical period, in NT$.",
    fields: [1, 2, 3, 4, 5, 6].map((n) => ({ name: `PAY_AMT${n}`, label: `Payment amount ${n}`, hint: `Enter payment amount ${n} · NT$`, min: 0 })),
  },
];

type PredictionResult = {
  prediction: number;
  prediction_label: string;
  default_probability: number;
  default_probability_percentage: number;
  threshold: number;
  threshold_percentage: number;
  raw_model_probability: number;
  calibration_method: string;
  model_type: string;
};

function RiskAssessment() {
  const [values, setValues] = useState<Record<string, string>>({});
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setResult(null);

    const allFields = inputGroups.flatMap((group) => group.fields);
    const missing = allFields.filter((field) => values[field.name] === undefined || values[field.name].trim() === "");
    if (missing.length) {
      setError(`Please complete all 23 fields. Missing: ${missing.map((field) => formatFeatureLabel(field.name)).join(", ")}`);
      return;
    }

    const payload = Object.fromEntries(allFields.map((field) => [field.name, Number(values[field.name])]));
    if (Object.values(payload).some((value) => !Number.isFinite(value))) {
      setError("All fields must contain valid finite numbers.");
      return;
    }

    setLoading(true);
    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const body = await response.json();
      if (!response.ok) {
        throw new Error(body.detail || `Prediction request failed (${response.status}).`);
      }
      if (!body.success || !body.data) {
        throw new Error("The API returned an unexpected response.");
      }
      setResult(body.data as PredictionResult);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to connect to the prediction API.");
    } finally {
      setLoading(false);
    }
  }

  function updateValue(name: string, value: string) {
    setValues((current) => ({ ...current, [name]: value }));
  }

  return (
    <div className="mx-auto max-w-[1450px]">
      <div className="mb-8">
        <div className="mb-2 flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
          <span className="text-[12px] font-semibold uppercase tracking-[1.7px] text-amber-300">Predictive analytics</span>
        </div>
        <h1 className="text-[25px] font-semibold tracking-tight text-white md:text-[30px]">Credit Risk Assessment</h1>
        <p className="mt-2 max-w-2xl text-[13px] leading-5 text-slate-500">Enter the customer attributes below to generate a calibrated default-risk estimate using the trained XGBoost model.</p>
      </div>

      <div className="mb-6 flex items-start gap-3 rounded-xl border border-amber-300/10 bg-amber-300/[0.04] p-4">
        <Database size={17} className="mt-0.5 shrink-0 text-amber-300" />
        <div>
          <p className="text-[13px] font-medium text-slate-200">Dataset-compatible inputs</p>
          <p className="mt-1 text-[12px] leading-5 text-slate-500">This model was trained on historical Taiwan credit-card data. Monetary values must be entered in NT$. Use the original dataset&apos;s category and repayment-status codes.</p>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="space-y-5">
        {inputGroups.map((group) => (
          <section key={group.title} className="glass-panel rounded-xl p-5 md:p-6">
            <div className="mb-5">
              <h2 className="text-[15px] font-semibold text-white">{group.title}</h2>
              <p className="mt-1 text-[12px] text-slate-500">{group.description}</p>
            </div>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
              {group.fields.map((field) => (
                <label key={field.name} className="block">
                  <span className="mb-2 block text-[12px] font-medium text-slate-300">{field.label}</span>
                  <input
                    type="number"
                    name={field.name}
                    required
                    step={"step" in field ? field.step : "any"}
                    min={"min" in field ? field.min : undefined}
                    max={"max" in field ? field.max : undefined}
                    value={values[field.name] ?? ""}
                    onChange={(event) => updateValue(field.name, event.target.value)}
                    placeholder={field.hint}
                    className="w-full rounded-lg border border-white/[0.08] bg-[#0b111b] px-3 py-3 text-[13px] text-white outline-none transition placeholder:text-slate-600 focus:border-amber-300/50 focus:ring-2 focus:ring-amber-300/10"
                  />
                  <span className="mt-1.5 block text-[11px] text-slate-600">{field.hint}</span>
                </label>
              ))}
            </div>
          </section>
        ))}

        {error && <div role="alert" className="rounded-lg border border-rose-300/20 bg-rose-300/[0.06] px-4 py-3 text-[12px] leading-5 text-rose-200">{error}</div>}

        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/[0.07] bg-[#101621] p-4">
          <p className="max-w-xl text-[12px] leading-5 text-slate-500">All 23 original model inputs are required. The API applies the same feature engineering and probability calibration used by the saved model.</p>
          <div className="flex gap-2">
            <button type="button" onClick={() => { setValues({}); setResult(null); setError(""); }} className="rounded-lg border border-white/[0.1] px-4 py-2.5 text-[12px] text-slate-300 transition hover:bg-white/[0.05]">Clear form</button>
            <button type="submit" disabled={loading} className="rounded-lg bg-amber-300 px-5 py-2.5 text-[12px] font-semibold text-[#07120f] transition hover:bg-amber-200 disabled:cursor-not-allowed disabled:opacity-60">{loading ? "Generating prediction…" : "Generate risk assessment"}</button>
          </div>
        </div>
      </form>

      {result && (
        <section aria-live="polite" className="mt-6 glass-panel rounded-xl p-5 md:p-6">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-[12px] font-semibold uppercase tracking-[1.5px] text-amber-300">Prediction generated</p>
              <h2 className="mt-1 text-[16px] font-semibold text-white">Risk assessment result</h2>
            </div>
            <span className="rounded-full border border-amber-300/15 bg-amber-300/[0.08] px-3 py-1.5 text-[11px] text-amber-200">{result.model_type} · {result.calibration_method}</span>
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-4">
              <p className="text-[12px] text-slate-500">Calibrated default probability</p>
              <p className="mt-2 text-[28px] font-semibold text-white">{result.default_probability_percentage.toFixed(2)}%</p>
            </div>
            <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-4">
              <p className="text-[12px] text-slate-500">Model classification</p>
              <p className={`mt-2 text-[22px] font-semibold ${result.prediction === 1 ? "text-rose-300" : "text-amber-300"}`}>{result.prediction_label}</p>
            </div>
            <div className="rounded-lg border border-white/[0.07] bg-white/[0.02] p-4">
              <p className="text-[12px] text-slate-500">Classification threshold</p>
              <p className="mt-2 text-[28px] font-semibold text-white">{result.threshold_percentage.toFixed(0)}%</p>
            </div>
          </div>
          <div className="mt-5">
            <div className="mb-2 flex justify-between text-[11px] text-slate-500"><span>0% default probability</span><span>100%</span></div>
            <div className="relative h-3 overflow-hidden rounded-full bg-white/[0.07]">
              <div className="h-full rounded-full bg-gradient-to-r from-amber-300 to-rose-300" style={{ width: `${Math.min(100, Math.max(0, result.default_probability_percentage))}%` }} />
              <div className="absolute bottom-0 top-0 w-px bg-white" style={{ left: `${result.threshold_percentage}%` }} />
            </div>
            <p className="mt-2 text-[11px] text-slate-500">The vertical marker indicates the model&apos;s {result.threshold_percentage.toFixed(0)}% classification threshold. Raw model probability: {(result.raw_model_probability * 100).toFixed(2)}%.</p>
          </div>
          <p className="mt-5 rounded-lg border border-amber-300/10 bg-amber-300/[0.04] p-3 text-[12px] leading-5 text-amber-100/70">This is an analytical prediction from a historical research dataset. It is not a credit approval or rejection decision and should not be used as the sole basis for lending decisions.</p>
        </section>
      )}
    </div>
  );
}


const globalShapData = [
  { feature: "PAY_0", value: 0.3448, percentage: 16.71 },
  { feature: "MAX_REPAYMENT_DELAY", value: 0.1586, percentage: 7.68 },
  { feature: "DELAYED_PAYMENT_MONTHS", value: 0.1279, percentage: 6.20 },
  { feature: "BILL_AMT1", value: 0.1243, percentage: 6.02 },
  { feature: "LATEST_CREDIT_UTILIZATION", value: 0.1198, percentage: 5.81 },
  { feature: "LIMIT_BAL", value: 0.0926, percentage: 4.49 },
  { feature: "AVG_REPAYMENT_DELAY", value: 0.0840, percentage: 4.07 },
  { feature: "MIN_PAYMENT_AMOUNT", value: 0.0788, percentage: 3.82 },
  { feature: "AVERAGE_CREDIT_UTILIZATION", value: 0.0713, percentage: 3.46 },
  { feature: "BILL_AMOUNT_CHANGE", value: 0.0687, percentage: 3.33 },
];

const interactionData = [
  { first: "PAY_0", second: "PAYMENT_TO_BILL_RATIO", value: 0.02357 },
  { first: "BILL_AMT1", second: "AVERAGE_CREDIT_UTILIZATION", value: 0.01351 },
  { first: "PAY_0", second: "BILL_AMT1", value: 0.01247 },
  { first: "MAX_REPAYMENT_DELAY", second: "AVG_REPAYMENT_DELAY", value: 0.01202 },
  { first: "BILL_AMT1", second: "LATEST_CREDIT_UTILIZATION", value: 0.01165 },
];

const individualPositive = [
  { feature: "LIMIT_BAL", value: 0.1308 },
  { feature: "TOTAL_PAYMENT_AMOUNT", value: 0.0820 },
  { feature: "PAY_AMT2", value: 0.0751 },
  { feature: "MIN_PAYMENT_AMOUNT", value: 0.0721 },
  { feature: "AVERAGE_PAYMENT_AMOUNT", value: 0.0409 },
];

const individualNegative = [
  { feature: "PAY_0", value: -0.3153 },
  { feature: "MAX_REPAYMENT_DELAY", value: -0.1162 },
  { feature: "DELAYED_PAYMENT_MONTHS", value: -0.0987 },
  { feature: "LATEST_CREDIT_UTILIZATION", value: -0.0916 },
  { feature: "BILL_AMOUNT_CHANGE", value: -0.0774 },
];

function Explainability() {
  const maxImportance = globalShapData[0].value;
  const maxInteraction = interactionData[0].value;

  return (
    <div className="mx-auto max-w-[1450px]">
      <div className="mb-8">
        <div className="mb-2 flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
          <span className="text-[12px] font-semibold uppercase tracking-[1.7px] text-amber-300">
            Model transparency
          </span>
        </div>
        <h1 className="text-[25px] font-semibold tracking-tight text-white md:text-[30px]">
          Model Explainability
        </h1>
        <p className="mt-2 max-w-3xl text-[13px] leading-5 text-slate-500">
          Understand which features influence the model, how feature combinations interact,
          and how an illustrative held-out prediction is explained using SHAP.
        </p>
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          ["Explained records", "2,000", "Global SHAP sample"],
          ["Top feature", "Most recent repayment status", "Mean absolute SHAP value: 0.3448"],
          ["Top interaction", "0.0236", "Most recent repayment status × Payment-to-bill ratio"],
          ["SHAP output scale", "Raw margin", "XGBoost log-odds"],
        ].map(([label, value, note]) => (
          <div key={label} className="glass-panel rounded-xl p-5">
            <p className="text-[12px] text-slate-500">{label}</p>
            <p className="mt-3 text-[19px] font-semibold text-white">{value}</p>
            <p className="mt-2 text-[11px] text-slate-500">{note}</p>
          </div>
        ))}
      </div>

      <div className="mb-6 grid grid-cols-1 gap-5 xl:grid-cols-2">
        <section className="glass-panel rounded-xl p-5">
          <div className="mb-5">
            <h2 className="text-[16px] font-semibold text-white">Global feature importance</h2>
            <p className="mt-1 text-[12px] text-slate-500">
              Top 10 features ranked by mean absolute SHAP value.
            </p>
          </div>
          <div className="space-y-4">
            {globalShapData.map((item, index) => (
              <div key={formatFeatureLabel(item.feature)}>
                <div className="mb-1.5 flex items-center justify-between gap-3">
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="w-4 text-[11px] text-slate-600">{index + 1}</span>
                    <span className="truncate text-[12px] text-slate-300">{formatFeatureLabel(item.feature)}</span>
                  </div>
                  <span className="shrink-0 text-[12px] tabular-nums text-slate-400">
                    {item.percentage.toFixed(2)}%
                  </span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                  <div
                    className="h-full rounded-full bg-amber-300"
                    style={{ width: `${(item.value / maxImportance) * 100}%` }}
                  />
                </div>
                <p className="mt-1 text-[11px] text-slate-600">
                  Mean |SHAP|: {item.value.toFixed(4)}
                </p>
              </div>
            ))}
          </div>
        </section>

        <section className="glass-panel rounded-xl p-5">
          <div className="mb-5">
            <h2 className="text-[16px] font-semibold text-white">SHAP interaction analysis</h2>
            <p className="mt-1 text-[12px] text-slate-500">
              Strongest feature pairs by mean absolute interaction value.
            </p>
          </div>
          <div className="space-y-4">
            {interactionData.map((item, index) => (
              <div key={`${item.first}-${item.second}`} className="rounded-lg border border-white/[0.06] bg-white/[0.015] p-3">
                <div className="mb-2 flex items-center justify-between gap-3">
                  <span className="text-[11px] text-slate-500">#{index + 1} interaction</span>
                  <span className="text-[12px] font-medium tabular-nums text-amber-300">
                    {item.value.toFixed(5)}
                  </span>
                </div>
                <p className="text-[12px] leading-5 text-slate-200">
                  {formatFeatureLabel(item.first)} <span className="text-slate-500">×</span> {formatFeatureLabel(item.second)}
                </p>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                  <div
                    className="h-full rounded-full bg-amber-300"
                    style={{ width: `${(item.value / maxInteraction) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
          <p className="mt-4 text-[11px] leading-5 text-slate-500">
            Interaction values describe fitted model behaviour; they are not causal effects.
            This analysis used 500 records and 52 transformed features.
          </p>
        </section>
      </div>

      <section className="glass-panel mb-6 rounded-xl p-5">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="text-[16px] font-semibold text-white">Individual prediction explanation</h2>
            <p className="mt-1 text-[12px] text-slate-500">
              Illustrative held-out test record · original test-row index 8
            </p>
          </div>
          <span className="rounded-md border border-amber-300/10 bg-amber-300/[0.06] px-2.5 py-1.5 text-[11px] text-amber-300">
            Predicted: Non-default
          </span>
        </div>
        <div className="mb-5 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
            <p className="text-[11px] text-slate-500">Raw model probability</p>
            <p className="mt-2 text-[21px] font-semibold text-white">23.94%</p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
            <p className="text-[11px] text-slate-500">Calibrated default probability</p>
            <p className="mt-2 text-[21px] font-semibold text-amber-300">13.81%</p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
            <p className="text-[11px] text-slate-500">Classification threshold</p>
            <p className="mt-2 text-[21px] font-semibold text-white">25%</p>
          </div>
        </div>
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          <div>
            <h3 className="mb-3 text-[13px] font-semibold text-rose-300">
              Pushed raw output toward default
            </h3>
            <div className="space-y-3">
              {individualPositive.map((item) => (
                <div key={formatFeatureLabel(item.feature)}>
                  <div className="mb-1 flex justify-between gap-2 text-[11px]">
                    <span className="text-slate-300">{formatFeatureLabel(item.feature)}</span>
                    <span className="tabular-nums text-rose-300">+{item.value.toFixed(4)}</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                    <div className="h-full rounded-full bg-rose-300" style={{ width: `${(item.value / 0.3153) * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
          <div>
            <h3 className="mb-3 text-[13px] font-semibold text-amber-300">
              Pushed raw output toward non-default
            </h3>
            <div className="space-y-3">
              {individualNegative.map((item) => (
                <div key={formatFeatureLabel(item.feature)}>
                  <div className="mb-1 flex justify-between gap-2 text-[11px]">
                    <span className="text-slate-300">{formatFeatureLabel(item.feature)}</span>
                    <span className="tabular-nums text-amber-300">{item.value.toFixed(4)}</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                    <div className="h-full rounded-full bg-amber-300" style={{ width: `${(Math.abs(item.value) / 0.3153) * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
        <p className="mt-5 rounded-lg border border-amber-300/10 bg-amber-300/[0.04] p-3 text-[11px] leading-5 text-slate-400">
          Positive SHAP values push the raw XGBoost margin toward default; negative values push it
          toward non-default. SHAP explains raw log-odds, not the final Platt-calibrated probability.
          This is a separate illustrative test record, not the live prediction generated in Risk Assessment.
        </p>
      </section>

      <section className="glass-panel mb-6 rounded-xl p-5">
        <div className="mb-4">
          <h2 className="text-[16px] font-semibold text-white">Fairness audit overview</h2>
          <p className="mt-1 text-[12px] text-slate-500">
            Descriptive group-level comparisons on the held-out test set at threshold 0.25.
          </p>
        </div>
        <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
            <p className="text-[11px] text-slate-500">SEX · positive prediction rate gap</p>
            <p className="mt-2 text-[21px] font-semibold text-amber-300">8.38 pp</p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
            <p className="text-[11px] text-slate-500">SEX · true positive rate gap</p>
            <p className="mt-2 text-[21px] font-semibold text-white">6.70 pp</p>
          </div>
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
            <p className="text-[11px] text-slate-500">SEX · false positive rate gap</p>
            <p className="mt-2 text-[21px] font-semibold text-white">7.04 pp</p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[620px] text-left text-[12px]">
            <thead className="border-b border-white/[0.08] text-slate-500">
              <tr>
                <th className="py-3 pr-4 font-medium">Group</th>
                <th className="py-3 pr-4 font-medium">N</th>
                <th className="py-3 pr-4 font-medium">Observed default</th>
                <th className="py-3 pr-4 font-medium">Positive predictions</th>
                <th className="py-3 pr-4 font-medium">Precision</th>
                <th className="py-3 font-medium">Recall / TPR</th>
              </tr>
            </thead>
            <tbody className="text-slate-300">
              {[
                ["SEX = 1", "2,355", "24.08%", "31.97%", "49.14%", "65.26%"],
                ["SEX = 2", "3,645", "20.85%", "23.59%", "51.74%", "58.55%"],
                ["MARRIAGE = 1", "2,718", "23.44%", "29.18%", "50.82%", "63.27%"],
                ["MARRIAGE = 2", "3,213", "20.98%", "24.87%", "50.31%", "59.64%"],
              ].map((row) => (
                <tr key={row[0]} className="border-b border-white/[0.04] last:border-0">
                  {row.map((value) => <td key={value} className="py-3 pr-4 tabular-nums">{value}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 text-[11px] leading-5 text-slate-500">
          Three intersectional groups were excluded for insufficient support (minimum support: 30).
          Group codes are shown without assigning demographic labels. These descriptive gaps do not
          independently prove discrimination, causality, or legal non-compliance.
        </p>
      </section>

      <div className="rounded-xl border border-amber-300/10 bg-amber-300/[0.04] p-4">
        <p className="text-[12px] font-semibold text-amber-200">Interpretation and responsible use</p>
        <p className="mt-2 text-[11px] leading-5 text-slate-400">
          Mean absolute SHAP values describe average contribution magnitude, not a universal positive
          or negative effect. SHAP and interaction values are not causal explanations. The model uses
          historical Taiwan credit-card data and requires external validation, governance review and
          human oversight before any real-world use. This portfolio demonstration is not a credit
          decision system or legal fairness assessment.
        </p>
      </div>
    </div>
  );
}


const customerClassData = [
  { name: "Non-default", count: 23364, percentage: 77.88, color: "#d6ad62" },
  { name: "Default", count: 6636, percentage: 22.12, color: "#f08b8b" },
];

const customerMedianData = [
  { group: "Non-default", value: 150000, fill: "#d6ad62" },
  { group: "Default", value: 90000, fill: "#f08b8b" },
];

const billMedianData = [
  { group: "Non-default", value: 23119.5, fill: "#d6ad62" },
  { group: "Default", value: 20185, fill: "#f08b8b" },
];

const paymentMedianData = [
  { group: "Non-default", value: 2459.5, fill: "#d6ad62" },
  { group: "Default", value: 1636, fill: "#f08b8b" },
];

const defaultAssociationData = [
  { feature: "PAY_0", value: 0.2922 },
  { feature: "PAY_2", value: 0.2169 },
  { feature: "PAY_3", value: 0.1948 },
  { feature: "PAY_4", value: 0.1737 },
  { feature: "LIMIT_BAL", value: -0.1696 },
  { feature: "PAY_AMT1", value: -0.1605 },
];

function CustomerAnalytics() {
  const comparisonCharts = [
    {
      title: "Median credit limit",
      subtitle: "By observed repayment outcome · NT$",
      data: customerMedianData,
      formatter: (value: number) => `NT$ ${value.toLocaleString("en-US")}`,
    },
    {
      title: "Median latest bill amount",
      subtitle: "Latest bill statement · By observed repayment outcome · NT$",
      data: billMedianData,
      formatter: (value: number) => `NT$ ${value.toLocaleString("en-US")}`,
    },
    {
      title: "Median latest payment amount",
      subtitle: "Latest payment amount · By observed repayment outcome · NT$",
      data: paymentMedianData,
      formatter: (value: number) => `NT$ ${value.toLocaleString("en-US")}`,
    },
  ];

  return (
    <div className="mx-auto max-w-[1450px]">
      <div className="mb-8">
        <div className="mb-2 flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
          <span className="text-[12px] font-semibold uppercase tracking-[1.7px] text-amber-300">
            Portfolio intelligence
          </span>
        </div>
        <h1 className="text-[25px] font-semibold tracking-tight text-white md:text-[30px]">
          Customer Analytics
        </h1>
        <p className="mt-2 max-w-3xl text-[13px] leading-5 text-slate-500">
          Explore the historical customer portfolio, compare financial profiles across observed
          repayment outcomes, and inspect the strongest rank-based associations with default.
        </p>
      </div>

      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-400/10 bg-amber-400/[0.035] px-4 py-3">
        <div className="flex items-center gap-3">
          <Database size={16} className="text-amber-300" />
          <div>
            <p className="text-[13px] font-medium text-slate-200">UCI Default of Credit Card Clients</p>
            <p className="mt-1 text-[12px] text-slate-500">
              Taiwan · 30,000 records · 23 original predictors · 0 missing values
            </p>
          </div>
        </div>
        <span className="rounded-md border border-amber-300/10 bg-amber-300/[0.06] px-2.5 py-1.5 text-[11px] text-amber-300">
          Historical research data
        </span>
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          { label: "Total customers", value: "30,000", note: "Complete dataset records", icon: Users, color: "text-amber-300" },
          { label: "Observed default rate", value: "22.12%", note: "6,636 records with default = 1", icon: Activity, color: "text-rose-300" },
          { label: "Non-default records", value: "23,364", note: "77.88% of the dataset", icon: ShieldCheck, color: "text-amber-300" },
          { label: "Median customer age", value: "34 years", note: "Same median in both target groups", icon: Gauge, color: "text-amber-300" },
        ].map((item, index) => {
          const Icon = item.icon;
          return (
            <motion.div
              key={item.label}
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35, delay: index * 0.05 }}
              className="glass-panel rounded-xl p-5"
            >
              <div className="flex items-start justify-between">
                <p className="text-[12px] font-medium text-slate-400">{item.label}</p>
                <Icon size={17} className={item.color} />
              </div>
              <p className="mt-4 text-[25px] font-semibold tracking-tight text-white">{item.value}</p>
              <p className="mt-2 text-[11px] text-slate-500">{item.note}</p>
            </motion.div>
          );
        })}
      </div>

      <div className="mb-6 grid grid-cols-1 gap-5 xl:grid-cols-3">
        <section className="glass-panel rounded-xl p-5 xl:col-span-1">
          <SectionHeading
            title="Portfolio outcome mix"
            description="Observed target distribution across all records"
            action="30,000 records"
          />
          <div className="relative h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={customerClassData}
                  dataKey="count"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={61}
                  outerRadius={86}
                  paddingAngle={4}
                  stroke="none"
                >
                  {customerClassData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{ background: "#172131", border: "1px solid #29374b", borderRadius: 10, fontSize: 12 }}
                  formatter={(value) => [Number(value).toLocaleString("en-US"), "Records"]}
                />
              </PieChart>
            </ResponsiveContainer>
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
              <span className="text-[25px] font-semibold text-white">30K</span>
              <span className="text-[11px] text-slate-500">Customers</span>
            </div>
          </div>
          <div className="space-y-3">
            {customerClassData.map((item) => (
              <div key={item.name} className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-full" style={{ background: item.color }} />
                  <span className="text-[12px] text-slate-400">{item.name}</span>
                </div>
                <span className="text-[12px] tabular-nums text-slate-200">
                  {item.count.toLocaleString("en-US")} · {item.percentage.toFixed(2)}%
                </span>
              </div>
            ))}
          </div>
        </section>

        <section className="glass-panel rounded-xl p-5 xl:col-span-2">
          <SectionHeading
            title="Financial profile by repayment outcome"
            description="Class-wise medians from the exploratory analysis · monetary values in NT$"
            action="Observed group medians"
          />
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {comparisonCharts.map((chart) => (
              <div key={chart.title} className="rounded-lg border border-white/[0.06] bg-white/[0.015] p-3">
                <p className="text-[12px] font-semibold text-slate-200">{chart.title}</p>
                <p className="mt-1 min-h-8 text-[11px] leading-4 text-slate-500">{chart.subtitle}</p>
                <div className="mt-3 h-[185px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chart.data} layout="vertical" margin={{ top: 5, right: 8, left: 2, bottom: 5 }}>
                      <CartesianGrid stroke="rgba(148,163,184,0.08)" horizontal={false} />
                      <XAxis
                        type="number"
                        tick={{ fill: "#8491a5", fontSize: 10 }}
                        axisLine={false}
                        tickLine={false}
                        tickFormatter={(value) => `${Math.round(Number(value) / 1000)}k`}
                      />
                      <YAxis
                        type="category"
                        dataKey="group"
                        width={76}
                        tick={{ fill: "#a5b1c2", fontSize: 10 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip
                        contentStyle={{ background: "#172131", border: "1px solid #29374b", borderRadius: 10, fontSize: 12 }}
                        formatter={(value) => [chart.formatter(Number(value)), "Median"]}
                      />
                      <Bar dataKey="value" radius={[0, 4, 4, 0]} maxBarSize={24}>
                        {chart.data.map((entry) => <Cell key={entry.group} fill={entry.fill} />)}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-1 space-y-2">
                  {chart.data.map((entry) => (
                    <div key={entry.group} className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="text-slate-500">{entry.group}</span>
                      <span className="tabular-nums text-slate-300">{chart.formatter(entry.value)}</span>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      <div className="mb-6 grid grid-cols-1 gap-5 xl:grid-cols-2">
        <section className="glass-panel rounded-xl p-5">
          <SectionHeading
            title="Features most associated with default"
            description="Spearman rank correlation with the binary default target"
            action="Exploratory association"
          />
          <div className="space-y-4">
            {defaultAssociationData.map((item) => {
              const positive = item.value >= 0;
              return (
                <div key={formatFeatureLabel(item.feature)}>
                  <div className="mb-1.5 flex items-center justify-between gap-3">
                    <span className="text-[12px] text-slate-300">{formatFeatureLabel(item.feature)}</span>
                    <span className={`text-[12px] font-medium tabular-nums ${positive ? "text-rose-300" : "text-amber-300"}`}>
                      {item.value > 0 ? "+" : ""}{item.value.toFixed(4)}
                    </span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                    <div
                      className={`h-full rounded-full ${positive ? "bg-rose-300" : "bg-amber-300"}`}
                      style={{ width: `${(Math.abs(item.value) / 0.30) * 100}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
          <div className="mt-5 rounded-lg border border-white/[0.06] bg-white/[0.02] p-3 text-[11px] leading-5 text-slate-500">
            Positive coefficients indicate a positive rank association with the default target;
            negative coefficients indicate an inverse association. Correlation does not establish causation.
          </div>
        </section>

        <section className="glass-panel rounded-xl p-5">
          <SectionHeading
            title="Exploratory data quality signals"
            description="Selected checks documented during EDA"
            action="IQR outlier screening"
          />
          <div className="space-y-4">
            {[
              { label: "Latest bill statement amount", value: 8.00, note: "IQR outlier rate" },
              { label: "AGE", value: 0.91, note: "IQR outlier rate" },
              { label: "Credit limit", value: 0.56, note: "IQR outlier rate" },
            ].map((item) => (
              <div key={item.label} className="rounded-lg border border-white/[0.06] bg-white/[0.015] p-3">
                <div className="flex items-center justify-between gap-3">
                  <span className="text-[12px] font-medium text-slate-200">{item.label}</span>
                  <span className="text-[14px] font-semibold tabular-nums text-amber-300">{item.value.toFixed(2)}%</span>
                </div>
                <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
                  <div className="h-full rounded-full bg-amber-300" style={{ width: `${item.value}%` }} />
                </div>
                <p className="mt-1.5 text-[11px] text-slate-600">{item.note}</p>
              </div>
            ))}
          </div>
          <div className="mt-4 rounded-lg border border-amber-300/10 bg-amber-300/[0.035] p-3">
            <p className="text-[12px] font-medium text-amber-200">Dataset completeness</p>
            <p className="mt-1 text-[11px] leading-5 text-slate-500">
              The selected UCI dataset contains 30,000 records and the EDA found no missing values.
              Outlier flags are descriptive screening results; they were not used to delete observations.
            </p>
          </div>
        </section>
      </div>

      <div className="rounded-xl border border-amber-300/10 bg-amber-300/[0.04] p-4">
        <p className="text-[12px] font-semibold text-amber-200">Interpretation and dataset limitations</p>
        <p className="mt-2 text-[11px] leading-5 text-slate-400">
          These summaries describe a historical Taiwan credit-card dataset, not a current or globally
          representative customer portfolio. Class-wise medians and correlations are descriptive,
          do not imply causality, and should not be interpreted as lending rules. Monetary values are
          reported in NT$. The original target records observed default status, not a live customer risk score.
        </p>
      </div>
    </div>
  );
}


const modelMetricGroups = [
  { label: "ROC-AUC", value: 79.36, display: "0.7936", note: "Ranking discrimination", color: "bg-amber-300" },
  { label: "PR-AUC", value: 56.57, display: "0.5657", note: "Precision-recall area", color: "bg-amber-300" },
  { label: "Accuracy", value: 78.17, display: "78.17%", note: "Overall correct classifications", color: "bg-amber-300" },
  { label: "Balanced accuracy", value: 72.17, display: "72.17%", note: "Mean class-wise recall", color: "bg-amber-300" },
  { label: "Precision", value: 50.53, display: "50.53%", note: "Positive prediction precision", color: "bg-rose-300" },
  { label: "Recall", value: 61.42, display: "61.42%", note: "Default cases identified", color: "bg-amber-300" },
  { label: "F1 score", value: 55.44, display: "0.5544", note: "Precision-recall harmonic mean", color: "bg-amber-300" },
];

function ModelPerformance() {
  const confusionRows = [
    { label: "Actual non-default", nonDefault: 3875, default: 798 },
    { label: "Actual default", nonDefault: 512, default: 815 },
  ];

  return (
    <div className="mx-auto max-w-[1450px]">
      <div className="mb-8">
        <div className="mb-2 flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
          <span className="text-[12px] font-semibold uppercase tracking-[1.7px] text-amber-300">Evaluation intelligence</span>
        </div>
        <h1 className="text-[25px] font-semibold tracking-tight text-white md:text-[30px]">Model Performance</h1>
        <p className="mt-2 max-w-3xl text-[13px] leading-5 text-slate-500">
          Evaluate the final calibrated XGBoost model on the untouched, group-aware held-out test set.
          Metrics below reflect the saved evaluation results, not live or illustrative predictions.
        </p>
      </div>

      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          ["Final model", "XGBoost", "Tuned classifier"],
          ["Calibration", "Platt Scaling", "Out-of-fold training predictions"],
          ["Decision threshold", "0.25", "Selected on training validation"],
          ["Held-out test set", "6,000", "No fitting or threshold selection"],
        ].map(([label, value, note]) => (
          <div key={label} className="glass-panel rounded-xl p-5">
            <p className="text-[12px] text-slate-500">{label}</p>
            <p className="mt-3 text-[19px] font-semibold text-white">{value}</p>
            <p className="mt-2 text-[11px] text-slate-500">{note}</p>
          </div>
        ))}
      </div>

      <section className="glass-panel mb-6 rounded-xl p-5">
        <SectionHeading title="Held-out test performance" description="Final model metrics · percentage values unless otherwise indicated" action="6,000 test records" />
        <div className="grid grid-cols-1 gap-x-8 gap-y-5 md:grid-cols-2">
          {modelMetricGroups.map((metric) => (
            <div key={metric.label}>
              <div className="mb-1.5 flex items-center justify-between gap-3">
                <span className="text-[12px] font-medium text-slate-300">{metric.label}</span>
                <span className="text-[13px] font-semibold tabular-nums text-white">{metric.display}</span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                <div className={`h-full rounded-full ${metric.color}`} style={{ width: `${metric.value}%` }} />
              </div>
              <p className="mt-1 text-[11px] text-slate-600">{metric.note}</p>
            </div>
          ))}
        </div>
      </section>

      <div className="mb-6 grid grid-cols-1 gap-5 xl:grid-cols-2">
        <section className="glass-panel rounded-xl p-5">
          <SectionHeading title="Confusion matrix" description="Actual classes in rows · predicted classes in columns" action="Threshold 0.25" />
          <div className="grid grid-cols-[1.1fr_1fr_1fr] gap-2 text-center">
            <div />
            <p className="text-[11px] text-slate-500">Predicted non-default</p>
            <p className="text-[11px] text-slate-500">Predicted default</p>
            {confusionRows.map((row) => (
              <div key={row.label} className="contents">
                <div className="flex items-center text-left text-[11px] text-slate-500">{row.label}</div>
                <div className="rounded-lg border border-amber-300/10 bg-amber-300/[0.08] py-5">
                  <p className="text-[22px] font-semibold text-amber-300">{row.nonDefault.toLocaleString("en-US")}</p>
                  <p className="mt-1 text-[11px] text-slate-500">{row.label === "Actual non-default" ? "True negative" : "False negative"}</p>
                </div>
                <div className="rounded-lg border border-rose-300/10 bg-rose-300/[0.07] py-5">
                  <p className="text-[22px] font-semibold text-rose-300">{row.default.toLocaleString("en-US")}</p>
                  <p className="mt-1 text-[11px] text-slate-500">{row.label === "Actual non-default" ? "False positive" : "True positive"}</p>
                </div>
              </div>
            ))}
          </div>
          <div className="mt-4 grid grid-cols-2 gap-3">
            <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
              <p className="text-[11px] text-slate-500">Specificity</p>
              <p className="mt-1 text-[18px] font-semibold text-white">82.93%</p>
            </div>
            <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-3">
              <p className="text-[11px] text-slate-500">False positive rate</p>
              <p className="mt-1 text-[18px] font-semibold text-white">17.07%</p>
            </div>
          </div>
        </section>

        <section className="glass-panel rounded-xl p-5">
          <SectionHeading title="Probability calibration" description="Calibration improved the quality of probability estimates on the held-out test set" action="Platt Scaling" />
          <div className="space-y-5">
            {[
              { label: "Brier score", before: 0.1442, after: 0.1327, better: "Lower is better" },
              { label: "Log loss", before: 0.4549, after: 0.4220, better: "Lower is better" },
            ].map((item) => (
              <div key={item.label} className="rounded-lg border border-white/[0.06] bg-white/[0.015] p-4">
                <div className="mb-3 flex items-center justify-between">
                  <p className="text-[13px] font-semibold text-slate-200">{item.label}</p>
                  <span className="text-[11px] text-slate-500">{item.better}</span>
                </div>
                <div className="space-y-3">
                  <div>
                    <div className="mb-1 flex justify-between text-[11px]"><span className="text-slate-500">Uncalibrated</span><span className="tabular-nums text-slate-300">{item.before.toFixed(4)}</span></div>
                    <div className="h-2 rounded-full bg-white/[0.06]"><div className="h-full rounded-full bg-slate-500" style={{ width: `${(item.before / (item.label === "Brier score" ? 0.16 : 0.5)) * 100}%` }} /></div>
                  </div>
                  <div>
                    <div className="mb-1 flex justify-between text-[11px]"><span className="text-amber-300">Platt calibrated</span><span className="tabular-nums text-amber-300">{item.after.toFixed(4)}</span></div>
                    <div className="h-2 rounded-full bg-white/[0.06]"><div className="h-full rounded-full bg-amber-300" style={{ width: `${(item.after / (item.label === "Brier score" ? 0.16 : 0.5)) * 100}%` }} /></div>
                  </div>
                </div>
                <p className="mt-3 text-[11px] text-slate-500">Relative reduction: {(((item.before - item.after) / item.before) * 100).toFixed(2)}%</p>
              </div>
            ))}
          </div>
          <p className="mt-4 text-[11px] leading-5 text-slate-500">Both Brier score and log loss decreased after calibration. These metrics assess probabilistic accuracy, not classification ranking.</p>
        </section>
      </div>

      <div className="mb-6 grid grid-cols-1 gap-5 xl:grid-cols-2">
        <section className="glass-panel rounded-xl p-5">
          <SectionHeading title="Threshold and decision policy" description="Final classification threshold applied to calibrated default probabilities" action="0.25 threshold" />
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
            <div className="mb-3 flex items-center justify-between text-[11px] text-slate-500"><span>0% probability</span><span>100% probability</span></div>
            <div className="relative h-3 rounded-full bg-gradient-to-r from-amber-300/80 via-amber-300/70 to-rose-300/80">
              <div className="absolute -top-2 h-7 w-px bg-white" style={{ left: "25%" }} />
            </div>
            <div className="mt-3 flex justify-between text-[11px]"><span className="text-amber-300">Predicted non-default</span><span className="text-rose-300">Predicted default</span></div>
            <p className="mt-4 text-[13px] leading-5 text-slate-300">A calibrated probability at or above 25% is classified as default; values below the threshold are classified as non-default.</p>
          </div>
          <p className="mt-4 text-[11px] leading-5 text-slate-500">The threshold was selected using training-side validation, not the held-out test labels. Changing a threshold trades off precision and recall.</p>
        </section>

        <section className="glass-panel rounded-xl p-5">
          <SectionHeading title="Training and validation design" description="Leakage-aware evaluation protocol" action="Group-aware split" />
          <div className="space-y-0">
            {[
              ["Training partition", "24,000 records"],
              ["Held-out test partition", "6,000 records"],
              ["Predictor count", "42 engineered features"],
              ["Validation", "5-fold Stratified Group K-Fold"],
              ["Hyperparameter search", "20-iteration randomized search"],
              ["Calibration", "Platt Scaling on out-of-fold predictions"],
              ["Duplicate-profile handling", "Groups kept within one partition"],
            ].map(([label, value]) => (
              <div key={label} className="flex items-start justify-between gap-4 border-b border-white/[0.05] py-3 last:border-0">
                <span className="text-[11px] text-slate-500">{label}</span>
                <span className="max-w-[58%] text-right text-[11px] font-medium text-slate-200">{value}</span>
              </div>
            ))}
          </div>
        </section>
      </div>

      <div className="rounded-xl border border-amber-300/10 bg-amber-300/[0.04] p-4">
        <p className="text-[12px] font-semibold text-amber-200">Evaluation interpretation and limitations</p>
        <p className="mt-2 text-[11px] leading-5 text-slate-400">
          Metrics are from one held-out test set drawn from a historical Taiwan credit-card dataset. Precision and recall depend on the selected threshold and class prevalence. Results do not establish performance on other populations or future periods. This portfolio model is not a lending decision system and requires external validation and human oversight before any real-world use.
        </p>
      </div>
    </div>
  );
}


const datasetFeatures = [
  { name: "LIMIT_BAL", group: "Customer profile", type: "Numeric", description: "Amount of the given credit limit (NT$)." },
  { name: "SEX", group: "Customer profile", type: "Categorical code", description: "Recorded sex code in the source dataset (1 or 2)." },
  { name: "EDUCATION", group: "Customer profile", type: "Categorical code", description: "Education code recorded in the source dataset (codes 1–6, including unknown/other codes)." },
  { name: "MARRIAGE", group: "Customer profile", type: "Categorical code", description: "Marital-status code recorded in the source dataset (codes 0–3)." },
  { name: "AGE", group: "Customer profile", type: "Numeric", description: "Age in years." },
  { name: "PAY_0", group: "Repayment status", type: "Ordinal code", description: "Repayment status for the most recent recorded month." },
  { name: "PAY_2", group: "Repayment status", type: "Ordinal code", description: "Repayment status for the second most recent recorded month." },
  { name: "PAY_3", group: "Repayment status", type: "Ordinal code", description: "Repayment status for the third most recent recorded month." },
  { name: "PAY_4", group: "Repayment status", type: "Ordinal code", description: "Repayment status for the fourth most recent recorded month." },
  { name: "PAY_5", group: "Repayment status", type: "Ordinal code", description: "Repayment status for the fifth most recent recorded month." },
  { name: "PAY_6", group: "Repayment status", type: "Ordinal code", description: "Repayment status for the sixth most recent recorded month." },
  { name: "BILL_AMT1", group: "Bill statements", type: "Numeric · NT$", description: "Bill statement amount for the most recent recorded month." },
  { name: "BILL_AMT2", group: "Bill statements", type: "Numeric · NT$", description: "Bill statement amount for the second most recent recorded month." },
  { name: "BILL_AMT3", group: "Bill statements", type: "Numeric · NT$", description: "Bill statement amount for the third most recent recorded month." },
  { name: "BILL_AMT4", group: "Bill statements", type: "Numeric · NT$", description: "Bill statement amount for the fourth most recent recorded month." },
  { name: "BILL_AMT5", group: "Bill statements", type: "Numeric · NT$", description: "Bill statement amount for the fifth most recent recorded month." },
  { name: "BILL_AMT6", group: "Bill statements", type: "Numeric · NT$", description: "Bill statement amount for the sixth most recent recorded month." },
  { name: "PAY_AMT1", group: "Previous payments", type: "Numeric · NT$", description: "Amount paid in the most recent recorded month." },
  { name: "PAY_AMT2", group: "Previous payments", type: "Numeric · NT$", description: "Amount paid in the second most recent recorded month." },
  { name: "PAY_AMT3", group: "Previous payments", type: "Numeric · NT$", description: "Amount paid in the third most recent recorded month." },
  { name: "PAY_AMT4", group: "Previous payments", type: "Numeric · NT$", description: "Amount paid in the fourth most recent recorded month." },
  { name: "PAY_AMT5", group: "Previous payments", type: "Numeric · NT$", description: "Amount paid in the fifth most recent recorded month." },
  { name: "PAY_AMT6", group: "Previous payments", type: "Numeric · NT$", description: "Amount paid in the sixth most recent month." },
];

const derivedFeatureExamples = [
  { name: "MAX_REPAYMENT_DELAY", description: "Maximum recorded repayment-delay status across the historical periods." },
  { name: "DELAYED_PAYMENT_MONTHS", description: "Count of periods with a positive repayment-delay status." },
  { name: "AVG_REPAYMENT_DELAY", description: "Average repayment-delay status across the recorded periods." },
  { name: "LATEST_CREDIT_UTILIZATION", description: "Latest bill amount relative to the available credit limit." },
  { name: "AVERAGE_CREDIT_UTILIZATION", description: "Average utilization measure across the available bill history." },
  { name: "PAYMENT_TO_BILL_RATIO", description: "Payment amount relative to bill amount; zero denominators can produce missing ratios handled by preprocessing." },
  { name: "TOTAL_PAYMENT_AMOUNT", description: "Aggregate of the six historical payment amounts." },
  { name: "AVERAGE_PAYMENT_AMOUNT", description: "Average of the six historical payment amounts." },
  { name: "MIN_PAYMENT_AMOUNT", description: "Minimum of the six historical payment amounts." },
  { name: "BILL_AMOUNT_CHANGE", description: "Change in bill amount across the historical periods." },
];

function DatasetExplorer() {
  const [query, setQuery] = useState("");
  const [group, setGroup] = useState("All");
  const groups = ["All", "Customer profile", "Repayment status", "Bill statements", "Previous payments"];
  const filteredFeatures = datasetFeatures.filter((feature) => {
    const matchesGroup = group === "All" || feature.group === group;
    const searchText = `${feature.name} ${formatFeatureLabel(feature.name)} ${feature.group} ${feature.type} ${feature.description}`.toLowerCase();
    return matchesGroup && searchText.includes(query.toLowerCase().trim());
  });

  return (
    <div className="mx-auto max-w-[1450px]">
      <div className="mb-8">
        <div className="mb-2 flex items-center gap-2">
          <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
          <span className="text-[12px] font-semibold uppercase tracking-[1.7px] text-amber-300">Data intelligence</span>
        </div>
        <h1 className="text-[25px] font-semibold tracking-tight text-white md:text-[30px]">Dataset Explorer</h1>
        <p className="mt-2 max-w-3xl text-[13px] leading-5 text-slate-500">
          Inspect the source dataset, its original predictors, target definition, data-quality findings,
          and the engineered feature layer used by the final model.
        </p>
      </div>

      <section className="mb-6 rounded-xl border border-amber-300/10 bg-amber-300/[0.035] p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="rounded-lg bg-amber-300/10 p-2 text-amber-300"><Database size={19} /></div>
            <div>
              <h2 className="text-[15px] font-semibold text-white">Default of Credit Card Clients</h2>
              <p className="mt-1 text-[12px] text-slate-400">UCI Machine Learning Repository · Dataset ID 350 · Taiwan</p>
              <p className="mt-2 max-w-2xl text-[12px] leading-5 text-slate-500">
                Historical credit-card client data containing 30,000 observations, 23 original predictors,
                and one binary outcome variable.
              </p>
            </div>
          </div>
          <a href="https://doi.org/10.24432/C55S3H" target="_blank" rel="noreferrer"
            className="rounded-lg border border-amber-300/15 bg-amber-300/[0.06] px-3 py-2 text-[12px] font-medium text-amber-200 transition hover:bg-amber-300/10">
            View UCI dataset ↗
          </a>
        </div>
        <div className="mt-4 flex flex-wrap gap-2 text-[11px] text-slate-400">
          <span className="rounded-md bg-white/[0.04] px-2.5 py-1.5">DOI: 10.24432/C55S3H</span>
          <span className="rounded-md bg-white/[0.04] px-2.5 py-1.5">CC BY 4.0</span>
          <span className="rounded-md bg-white/[0.04] px-2.5 py-1.5">Currency: NT$</span>
          <span className="rounded-md bg-white/[0.04] px-2.5 py-1.5">30,000 records</span>
        </div>
      </section>

      <div className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {[
          { label: "Observations", value: "30,000", note: "Full source dataset", icon: Users, color: "text-amber-300" },
          { label: "Original predictors", value: "23", note: "Customer and account variables", icon: FileChartColumn, color: "text-amber-300" },
          { label: "Target variable", value: "1", note: "Binary default outcome", icon: ShieldCheck, color: "text-amber-300" },
          { label: "Engineered predictors", value: "42", note: "Final model input features", icon: BrainCircuit, color: "text-amber-300" },
        ].map((item) => {
          const Icon = item.icon;
          return (
            <div key={item.label} className="glass-panel rounded-xl p-5">
              <div className="flex items-start justify-between">
                <p className="text-[12px] text-slate-400">{item.label}</p>
                <Icon size={17} className={item.color} />
              </div>
              <p className="mt-4 text-[25px] font-semibold text-white">{item.value}</p>
              <p className="mt-2 text-[11px] text-slate-500">{item.note}</p>
            </div>
          );
        })}
      </div>

      <div className="mb-6 grid grid-cols-1 gap-5 xl:grid-cols-3">
        <section className="glass-panel rounded-xl p-5 xl:col-span-2">
          <SectionHeading title="Target variable" description="The outcome the classification model is trained to predict" action="Binary classification" />
          <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4">
            <p className="text-[13px] font-semibold text-white">Default payment status next month</p>
            <p className="mt-1 text-[11px] text-slate-500">Observed default payment status in the following month</p>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-lg border border-amber-300/10 bg-amber-300/[0.05] p-4">
                <p className="text-[11px] text-amber-200">Class 0 · Non-default</p>
                <p className="mt-2 text-[23px] font-semibold text-white">23,364</p>
                <p className="mt-1 text-[12px] text-slate-400">77.88% of records</p>
              </div>
              <div className="rounded-lg border border-rose-300/10 bg-rose-300/[0.05] p-4">
                <p className="text-[11px] text-rose-200">Class 1 · Default</p>
                <p className="mt-2 text-[23px] font-semibold text-white">6,636</p>
                <p className="mt-1 text-[12px] text-slate-400">22.12% of records</p>
              </div>
            </div>
          </div>
        </section>
        <section className="glass-panel rounded-xl p-5">
          <SectionHeading title="Dataset quality" description="Documented preparation checks" />
          <div className="space-y-3">
            {[
              ["Missing values", "0 detected", "text-amber-300"],
              ["Exact duplicate rows", "35", "text-amber-300"],
              ["Duplicate feature profiles", "56 beyond first", "text-amber-300"],
              ["Conflicting-label groups", "21", "text-rose-300"],
            ].map(([label, value, color]) => (
              <div key={label} className="flex items-center justify-between gap-3 border-b border-white/[0.05] pb-3 last:border-0 last:pb-0">
                <span className="text-[11px] text-slate-400">{label}</span>
                <span className={`text-[12px] font-semibold ${color}`}>{value}</span>
              </div>
            ))}
          </div>
          <p className="mt-3 text-[11px] leading-5 text-slate-500">
            Duplicate observations were retained. Feature-identical profiles with conflicting target labels
            were kept together during splitting to reduce leakage.
          </p>
        </section>
      </div>

      <section className="glass-panel mb-6 rounded-xl p-5">
        <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="text-[16px] font-semibold text-white">Original feature dictionary</h2>
            <p className="mt-1 text-[12px] text-slate-500">All 23 predictors supplied by the UCI dataset. PAY 1 is not included in the source data.</p>
          </div>
          <span className="text-[12px] text-amber-300">{filteredFeatures.length} of 23 fields</span>
        </div>
        <div className="mb-4 flex flex-col gap-3 lg:flex-row">
          <div className="flex flex-1 items-center gap-2 rounded-lg border border-white/[0.08] bg-[#0b111b] px-3">
            <Search size={14} className="shrink-0 text-slate-500" />
            <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search feature name or description..."
              className="w-full bg-transparent py-3 text-[12px] text-white outline-none placeholder:text-slate-600" />
          </div>
          <div className="flex flex-wrap gap-2">
            {groups.map((item) => (
              <button key={item} onClick={() => setGroup(item)}
                className={`rounded-lg border px-3 py-2 text-[11px] transition ${group === item ? "border-amber-300/20 bg-amber-300/10 text-amber-200" : "border-white/[0.07] text-slate-400 hover:bg-white/[0.04]"}`}>
                {item}
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-[12px]">
            <thead className="border-b border-white/[0.08] text-slate-500">
              <tr>
                <th className="py-3 pr-4 font-medium">Feature</th>
                <th className="py-3 pr-4 font-medium">Category</th>
                <th className="py-3 pr-4 font-medium">Data type</th>
                <th className="py-3 font-medium">Description</th>
              </tr>
            </thead>
            <tbody>
              {filteredFeatures.map((feature) => (
                <tr key={feature.name} className="border-b border-white/[0.045] last:border-0">
                  <td className="py-3 pr-4 font-semibold text-amber-200">{formatFeatureLabel(feature.name)}</td>
                  <td className="py-3 pr-4 text-slate-400">{feature.group}</td>
                  <td className="py-3 pr-4 text-slate-400">{feature.type}</td>
                  <td className="py-3 text-slate-300">{feature.description}</td>
                </tr>
              ))}
              {filteredFeatures.length === 0 && (
                <tr><td colSpan={4} className="py-8 text-center text-slate-500">No matching features. Try another search or category.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <div className="mb-6 grid grid-cols-1 gap-5 xl:grid-cols-2">
        <section className="glass-panel rounded-xl p-5">
          <SectionHeading title="Feature engineering layer" description="Derived variables created from the original 23 predictors" action="42 total model inputs" />
          <p className="mb-4 text-[12px] leading-5 text-slate-400">
            The modelling pipeline expands the original input set to 42 predictors. Examples of derived
            variables documented in the analysis are listed below; this is not the complete transformation code.
          </p>
          <div className="space-y-3">
            {derivedFeatureExamples.map((item) => (
              <div key={item.name} className="rounded-lg border border-white/[0.055] bg-white/[0.015] p-3">
                <p className="text-[12px] font-semibold text-amber-200">{formatFeatureLabel(item.name)}</p>
                <p className="mt-1 text-[11px] leading-5 text-slate-500">{item.description}</p>
              </div>
            ))}
          </div>
          <p className="mt-4 text-[11px] leading-5 text-slate-500">
            The payment-to-bill ratio can be undefined when its denominator is zero; the fitted preprocessing
            pipeline handles missing derived values.
          </p>
        </section>
        <section className="glass-panel rounded-xl p-5">
          <SectionHeading title="Model-ready data split" description="Leakage-aware evaluation design" action="Group-aware partition" />
          <div className="space-y-4">
            <div>
              <div className="mb-2 flex justify-between text-[12px]"><span className="text-slate-400">Training partition</span><span className="font-medium text-white">24,000 · 80%</span></div>
              <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]"><div className="h-full w-[80%] rounded-full bg-amber-300" /></div>
            </div>
            <div>
              <div className="mb-2 flex justify-between text-[12px]"><span className="text-slate-400">Held-out test partition</span><span className="font-medium text-white">6,000 · 20%</span></div>
              <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]"><div className="h-full w-[20%] rounded-full bg-amber-300" /></div>
            </div>
            <div className="space-y-0 pt-2">
              {[
                ["Validation", "5-fold Stratified Group K-Fold"],
                ["Hyperparameter search", "20-iteration randomized search"],
                ["Calibration", "Platt Scaling on out-of-fold predictions"],
                ["Threshold", "0.25 · training-side validation"],
                ["Feature count", "42 engineered predictors"],
              ].map(([label, value]) => (
                <div key={label} className="flex items-start justify-between gap-3 border-b border-white/[0.05] py-3 last:border-0">
                  <span className="text-[11px] text-slate-500">{label}</span>
                  <span className="max-w-[60%] text-right text-[11px] text-slate-200">{value}</span>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      <div className="rounded-xl border border-amber-300/10 bg-amber-300/[0.04] p-4">
        <p className="text-[12px] font-semibold text-amber-200">Interpretation, provenance and limitations</p>
        <p className="mt-2 text-[11px] leading-5 text-slate-400">
          This is a historical Taiwan credit-card dataset, not a current or globally representative customer
          portfolio. The target is observed default status, not a live credit score. Monetary fields are in NT$.
          Negative bill values and source category codes are retained as recorded. The dataset is licensed
          under CC BY 4.0; attribution to the UCI Machine Learning Repository is required.
        </p>
      </div>
    </div>
  );
}


function ComingSoon({ section }: { section: string }) {
  return (
    <div className="mx-auto max-w-[1450px]">
      <div className="glass-panel rounded-xl p-8">
        <p className="text-[10px] font-semibold uppercase tracking-[1.5px] text-amber-300">CreditLens workspace</p>
        <h1 className="mt-2 text-xl font-semibold text-white">{section}</h1>
        <p className="mt-2 text-[11px] text-slate-500">This workspace section is planned for a later development phase.</p>
      </div>
    </div>
  );
}

export default function Home() {
  const [active, setActive] = useState("Overview");
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="min-h-screen bg-[#080b12] text-slate-200">
      <Sidebar
        active={active}
        setActive={setActive}
        mobileOpen={mobileOpen}
        setMobileOpen={setMobileOpen}
      />

      <main className="min-h-screen lg:ml-[255px]">
        <header className="sticky top-0 z-30 flex h-[72px] items-center justify-between border-b border-white/[0.07] bg-[#0b111b]/95 px-5 backdrop-blur-xl md:px-8">
          <div className="flex items-center gap-4">
            <button
              className="text-slate-400 lg:hidden"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={21} />
            </button>
            <div>
              <p className="text-[10px] text-slate-500">
                Workspace / Analytics
              </p>
              <h2 className="mt-1 text-[13px] font-semibold text-white">
                {active}
              </h2>
            </div>
          </div>

          <div className="flex items-center gap-3 md:gap-5">
            <div className="hidden items-center gap-2 rounded-lg border border-white/[0.08] bg-white/[0.025] px-3 py-2 sm:flex">
              <Search size={14} className="text-slate-500" />
              <span className="text-[10px] text-slate-500">
                Search workspace...
              </span>
              <span className="ml-5 rounded bg-white/[0.06] px-1.5 py-0.5 text-[9px] text-slate-500">
                /
              </span>
            </div>

            <button
              aria-label="Notifications"
              className="relative text-slate-400 hover:text-white"
            >
              <Bell size={18} />
              <span className="absolute -right-1 -top-1 h-1.5 w-1.5 rounded-full bg-amber-300" />
            </button>

            <div className="flex items-center gap-2 border-l border-white/[0.08] pl-3 md:pl-5">
              <div className="flex h-8 w-8 items-center justify-center rounded-full border border-amber-300/20 bg-amber-300/10 text-[11px] font-semibold text-amber-300">
                CL
              </div>
              <div className="hidden sm:block">
                <p className="text-[10px] font-medium text-white">
                  Analyst
                </p>
                <p className="text-[9px] text-slate-500">
                  CreditLens workspace
                </p>
              </div>
              <ChevronDown size={13} className="text-slate-500" />
            </div>
          </div>
        </header>

        <div className="dashboard-grid min-h-[calc(100vh-72px)] px-5 py-8 md:px-8">
          {active === "Overview" ? (
          <div className="mx-auto max-w-[1450px]">
            <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
              <div>
                <div className="mb-2 flex items-center gap-2">
                  <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
                  <span className="text-[10px] font-semibold uppercase tracking-[1.7px] text-amber-300">
                    Intelligence overview
                  </span>
                </div>
                <h1 className="text-[25px] font-semibold tracking-tight text-white md:text-[30px]">
                  Credit Risk Dashboard
                </h1>
                <p className="mt-2 max-w-xl text-[11px] leading-5 text-slate-500">
                  Monitor model performance, understand default patterns,
                  and explore credit risk intelligence.
                </p>
              </div>

              <div className="flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#101621] px-3 py-2">
                <FileChartColumn size={14} className="text-amber-300" />
                <span className="text-[10px] text-slate-300">
                  Final model evaluation
                </span>
              </div>
            </div>

            <section
              aria-label="CreditLens cinematic brand banner"
              className="relative mb-7 aspect-[5.65/1] min-h-[150px] overflow-hidden rounded-2xl border border-white/10 bg-[#050d12] shadow-[0_24px_80px_rgba(0,0,0,0.35)]"
            >
              <div
                role="img"
                aria-label="AR CreditLens Risk Intelligence banner with gold and teal flowing waves and creator branding"
                className="absolute inset-0 bg-cover bg-center"
                style={{ backgroundImage: "url('/creditlens-hero.png')" }}
              />
            </section>

            <div className="mb-7 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-400/10 bg-amber-400/[0.035] px-4 py-3">
              <div className="flex items-center gap-3">
                <Database size={16} className="text-amber-300" />
                <div>
                  <p className="text-[11px] font-medium text-slate-200">
                    UCI Default of Credit Card Clients
                  </p>
                  <p className="mt-1 text-[10px] text-slate-500">
                    Historical Taiwan dataset · 30,000 records · 23 original predictors
                  </p>
                </div>
              </div>
              <span className="rounded-md border border-amber-300/10 bg-amber-300/[0.06] px-2.5 py-1.5 text-[9px] text-amber-300">
                Research dataset
              </span>
            </div>

            <div className="mb-7 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <MetricCard
                title="ROC-AUC"
                value="79.36%"
                subtitle="Discrimination performance"
                icon={ChartColumnIncreasing}
                color="text-amber-300"
              />
              <MetricCard
                title="PR-AUC"
                value="56.57%"
                subtitle="Precision-recall performance"
                icon={Activity}
                color="text-amber-300"
              />
              <MetricCard
                title="Precision"
                value="50.53%"
                subtitle="Positive prediction precision"
                icon={Gauge}
                color="text-amber-300"
              />
              <MetricCard
                title="Recall"
                value="61.42%"
                subtitle="Default cases identified"
                icon={ShieldCheck}
                color="text-amber-300"
              />
            </div>

            <div className="mb-7 grid grid-cols-1 gap-5 xl:grid-cols-3">
              <div className="glass-panel rounded-xl p-5 xl:col-span-2">
                <SectionHeading
                  title="Model performance"
                  description="Final held-out test evaluation · 6,000 records"
                  action="XGBoost + Platt Scaling"
                />

                <div className="h-[260px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={performanceData}
                      margin={{ top: 15, right: 10, left: -20, bottom: 5 }}
                    >
                      <CartesianGrid
                        stroke="rgba(148,163,184,0.08)"
                        vertical={false}
                      />
                      <XAxis
                        dataKey="metric"
                        tick={{ fill: "#8491a5", fontSize: 10 }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis
                        domain={[0, 100]}
                        tick={{ fill: "#8491a5", fontSize: 10 }}
                        axisLine={false}
                        tickLine={false}
                        tickFormatter={(v) => `${v}%`}
                      />
                      <Tooltip
                        contentStyle={{
                          background: "#172131",
                          border: "1px solid #29374b",
                          borderRadius: 10,
                          fontSize: 11,
                        }}
                        formatter={(value) => [
                          `${Number(value).toFixed(2)}%`,
                          "Score",
                        ]}
                      />
                      <Bar
                        isAnimationActive={false}
                        dataKey="value"
                        fill="#d6ad62"
                        radius={[5, 5, 0, 0]}
                        maxBarSize={48}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-2 flex items-center gap-2 text-[9px] text-slate-500">
                  <span className="h-2 w-2 rounded-sm bg-amber-300" />
                  Final model metrics, percentage scale
                </div>
              </div>

              <div className="glass-panel rounded-xl p-5">
                <SectionHeading
                  title="Dataset composition"
                  description="Original target distribution"
                />

                <div className="relative h-[190px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        isAnimationActive={false}
                        data={distributionData}
                        dataKey="value"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={57}
                        outerRadius={79}
                        paddingAngle={4}
                        stroke="none"
                      >
                        {distributionData.map((entry) => (
                          <Cell
                            key={entry.name}
                            fill={entry.color}
                          />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{
                          background: "#172131",
                          border: "1px solid #29374b",
                          borderRadius: 10,
                          fontSize: 11,
                        }}
                      />
                    </PieChart>
                  </ResponsiveContainer>

                  <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
                    <span className="text-[23px] font-semibold text-white">
                      30K
                    </span>
                    <span className="text-[9px] text-slate-500">
                      Records
                    </span>
                  </div>
                </div>

                <div className="mt-2 space-y-3">
                  {distributionData.map((item) => (
                    <div
                      key={item.name}
                      className="flex items-center justify-between"
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2 w-2 rounded-full"
                          style={{ background: item.color }}
                        />
                        <span className="text-[10px] text-slate-400">
                          {item.name}
                        </span>
                      </div>
                      <span className="text-[10px] font-medium text-slate-200">
                        {item.value.toLocaleString("en-US")}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="mb-7 grid grid-cols-1 gap-5 xl:grid-cols-2">
              <div className="glass-panel rounded-xl p-5">
                <SectionHeading
                  title="Confusion matrix"
                  description="Held-out test set · threshold 0.25"
                  action="6,000 observations"
                />

                <div className="grid grid-cols-[1fr_1fr_1fr] gap-2 text-center">
                  <div />
                  <p className="text-[9px] text-slate-500">
                    Predicted non-default
                  </p>
                  <p className="text-[9px] text-slate-500">
                    Predicted default
                  </p>

                  {confusionData.map((row) => (
                    <div key={row.name} className="contents">
                      <div className="flex items-center text-left text-[9px] text-slate-500">
                        {row.name}
                      </div>
                      <div className="rounded-lg border border-amber-300/10 bg-amber-300/[0.08] py-5">
                        <p className="text-[21px] font-semibold text-amber-300">
                          {row.nonDefault.toLocaleString("en-US")}
                        </p>
                        <p className="mt-1 text-[9px] text-slate-500">
                          {row.name === "Actual non-default" ? "True negative" : "False negative"}
                        </p>
                      </div>
                      <div className="rounded-lg border border-rose-300/10 bg-rose-300/[0.07] py-5">
                        <p className="text-[21px] font-semibold text-rose-300">
                          {row.default.toLocaleString("en-US")}
                        </p>
                        <p className="mt-1 text-[9px] text-slate-500">
                          {row.name === "Actual non-default" ? "False positive" : "True positive"}
                        </p>
                      </div>
                    </div>
                  ))}
                </div>
                <p className="mt-4 text-[9px] leading-5 text-slate-500">
                  Rows represent actual classes; columns represent predicted
                  classes. Counts are from the final evaluation.
                </p>
              </div>

              <div className="glass-panel rounded-xl p-5">
                <SectionHeading
                  title="Model configuration"
                  description="Final production candidate"
                  action="Model details"
                />

                <div className="space-y-0">
                  {[
                    ["Algorithm", "XGBoost"],
                    ["Calibration", "Platt Scaling"],
                    ["Decision threshold", "0.25"],
                    ["Training records", "24,000"],
                    ["Test records", "6,000"],
                    ["Input features", "42"],
                    ["Validation strategy", "Stratified Group K-Fold"],
                    ["Cross-validation", "5 folds"],
                  ].map(([label, value]) => (
                    <div
                      key={label}
                      className="flex items-center justify-between gap-3 border-b border-white/[0.05] py-3 last:border-0"
                    >
                      <span className="text-[10px] text-slate-500">
                        {label}
                      </span>
                      <span className="text-right text-[10px] font-medium text-slate-200">
                        {value}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="glass-panel rounded-xl p-5">
              <SectionHeading
                title="Recent model activity"
                description="Completed machine learning workflow"
                action="3 completed stages"
              />

              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {activities.map((item, index) => {
                  const Icon = item.icon;

                  return (
                    <motion.div
                      key={item.title}
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: 0.2 + index * 0.1 }}
                      className="flex gap-3 rounded-lg border border-white/[0.06] bg-white/[0.015] p-4"
                    >
                      <div className={`mt-0.5 ${item.color}`}>
                        <Icon size={18} />
                      </div>
                      <div>
                        <p className="text-[10px] font-medium text-slate-200">
                          {item.title}
                        </p>
                        <p className="mt-1 text-[9px] leading-5 text-slate-500">
                          {item.description}
                        </p>
                        <p className="mt-2 text-[9px] text-slate-600">
                          {item.time}
                        </p>
                      </div>
                    </motion.div>
                  );
                })}
              </div>
            </div>

            <footer className="mt-8 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] py-5">
              <p className="text-[9px] text-slate-600">
                © 2026 CreditLens · Credit Risk Intelligence Platform
              </p>
              <p className="text-[9px] text-slate-600">
                Analytical predictions are not credit approval decisions.
              </p>
            </footer>
          </div>
          ) : active === "Risk Assessment" ? (
            <RiskAssessment />
          ) : active === "Explainability" ? (
            <Explainability />
          ) : active === "Customer Analytics" ? (
            <CustomerAnalytics />
          ) : active === "Model Performance" ? (
            <ModelPerformance />
          ) : active === "Dataset Explorer" ? (
            <DatasetExplorer />
          ) : (
            <ComingSoon section={active} />
          )}
        </div>
      </main>
    </div>
  );
}
