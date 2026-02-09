"use client";

import { FormEvent, useEffect, useRef, useState } from "react";

type Prediction = {
  churn_probability: number;
  churn_prediction: number;
  decision_threshold: number;
};

type Metrics = {
  roc_auc: number;
  tuned_threshold_metrics: {
    threshold: number;
    precision: number;
    recall: number;
    f1: number;
    confusion_matrix: {
      tp: number;
      fp: number;
      fn: number;
      tn: number;
    };
  };
};

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

function isMetrics(value: unknown): value is Metrics {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Record<string, unknown>;
  return (
    typeof candidate.roc_auc === "number" &&
    typeof candidate.tuned_threshold_metrics === "object" &&
    candidate.tuned_threshold_metrics !== null
  );
}

export default function Page() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function loadMetrics() {
      try {
        const res = await fetch(`${apiBase}/metrics`);
        if (!res.ok) {
          return;
        }
        const data: unknown = await res.json();
        if (isMetrics(data)) {
          setMetrics(data);
        }
      } catch {
        setMetrics(null);
      }
    }
    loadMetrics();
  }, []);

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    const form = new FormData(e.currentTarget);
    const payload = {
      tenure_months: Number(form.get("tenure_months")),
      monthly_charges: Number(form.get("monthly_charges")),
      total_charges: Number(form.get("total_charges")),
      contract_type: Number(form.get("contract_type")),
      internet_service: Number(form.get("internet_service")),
      tech_support: Number(form.get("tech_support")),
      online_security: Number(form.get("online_security"))
    };

    try {
      const res = await fetch(`${apiBase}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) {
        throw new Error(`Request failed with ${res.status}`);
      }
      const data: Prediction = await res.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="screen">
      <header className="hero">
        <p className="eyebrow">Live Churn Intelligence</p>
        <h1>Churn Command Center</h1>
        <p className="subtle">Predict the probability that a customer will leave using account and service details.</p>
      </header>

      <section className="layout">
        <article className="panel form-panel">
          <h2>Customer Inputs</h2>
          <form onSubmit={handleSubmit}>
            <div className="grid">
              <Field name="tenure_months" label="Tenure (months)" type="number" defaultValue={12} />
              <Field name="monthly_charges" label="Monthly Charges" type="number" step="0.01" defaultValue={75} />
              <Field name="total_charges" label="Total Charges" type="number" step="0.01" defaultValue={900} />
              <SelectField
                name="contract_type"
                label="Contract"
                options={[
                  { label: "Month-to-month", value: "0" },
                  { label: "One year", value: "1" },
                  { label: "Two year", value: "2" }
                ]}
              />
              <SelectField
                name="internet_service"
                label="Internet Service"
                options={[
                  { label: "None", value: "0" },
                  { label: "DSL", value: "1" },
                  { label: "Fiber", value: "2" }
                ]}
              />
              <SelectField
                name="tech_support"
                label="Tech Support"
                options={[
                  { label: "No", value: "0" },
                  { label: "Yes", value: "1" }
                ]}
              />
              <SelectField
                name="online_security"
                label="Online Security"
                options={[
                  { label: "No", value: "0" },
                  { label: "Yes", value: "1" }
                ]}
              />
            </div>
            <button type="submit" className="predict-btn" disabled={loading}>
              {loading ? "Running inference..." : "Predict churn risk"}
            </button>
          </form>
        </article>

        <article className="panel insight-panel">
          <h2>Prediction Output</h2>
          <div className="kpi-row">
            <div className="kpi">
              <span>Churn Probability</span>
              <strong>{result ? `${(result.churn_probability * 100).toFixed(1)}%` : "--"}</strong>
            </div>
            <div className="kpi">
              <span>Model Decision</span>
              <strong>{result ? (result.churn_prediction === 1 ? "Likely churn" : "Likely stay") : "--"}</strong>
            </div>
          </div>
          <p className="threshold-note">
            Model cutoff (internal):{" "}
            {result ? result.decision_threshold.toFixed(2) : metrics?.tuned_threshold_metrics.threshold ?? "--"}
          </p>
          {error ? <p className="status error">Error: {error}</p> : null}

          <div className="metrics-card">
            <h3>Validation Snapshot</h3>
            <div className="metrics-grid">
              <Metric label="ROC-AUC" value={metrics ? metrics.roc_auc.toFixed(3) : "--"} />
              <Metric label="Precision" value={metrics ? metrics.tuned_threshold_metrics.precision.toFixed(3) : "--"} />
              <Metric label="Recall" value={metrics ? metrics.tuned_threshold_metrics.recall.toFixed(3) : "--"} />
              <Metric label="F1" value={metrics ? metrics.tuned_threshold_metrics.f1.toFixed(3) : "--"} />
            </div>
            <p className="cm-line">
              Confusion matrix (TP/FP/FN/TN):{" "}
              {metrics
                ? `${metrics.tuned_threshold_metrics.confusion_matrix.tp}/${metrics.tuned_threshold_metrics.confusion_matrix.fp}/${metrics.tuned_threshold_metrics.confusion_matrix.fn}/${metrics.tuned_threshold_metrics.confusion_matrix.tn}`
                : "--"}
            </p>
          </div>
        </article>
      </section>

      <section className="panel project-notes">
        <p className="notes-title">How this model is used</p>
        <p className="notes-copy">
          We built a model to predict the probability that someone will leave (churn) given the following customer
          account and service information.
        </p>
        <div className="param-grid">
          <Param name="tenure_months" desc="Customer lifetime in months" />
          <Param name="monthly_charges" desc="Current monthly bill amount" />
          <Param name="total_charges" desc="Cumulative billed amount" />
          <Param name="contract_type" desc="0 month-to-month, 1 one-year, 2 two-year" />
          <Param name="internet_service" desc="0 none, 1 DSL, 2 fiber" />
          <Param name="tech_support" desc="0 no, 1 yes" />
          <Param name="online_security" desc="0 no, 1 yes" />
        </div>
      </section>
    </main>
  );
}

function Field(props: {
  name: string;
  label: string;
  type: string;
  defaultValue?: string | number;
  step?: string;
}) {
  return (
    <div>
      <label htmlFor={props.name}>{props.label}</label>
      <input
        id={props.name}
        name={props.name}
        type={props.type}
        defaultValue={props.defaultValue}
        step={props.step}
        required
      />
    </div>
  );
}

function SelectField(props: {
  name: string;
  label: string;
  options: { label: string; value: string }[];
}) {
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState(props.options[0].value);
  const rootRef = useRef<HTMLDivElement>(null);
  const selected = props.options.find((option) => option.value === value) ?? props.options[0];

  useEffect(() => {
    function onDocClick(event: MouseEvent) {
      if (!rootRef.current?.contains(event.target as Node)) {
        setOpen(false);
      }
    }

    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  return (
    <div className="select-field" ref={rootRef}>
      <label htmlFor={props.name}>{props.label}</label>
      <input type="hidden" name={props.name} value={value} />
      <button
        id={props.name}
        type="button"
        className={`select-trigger${open ? " open" : ""}`}
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
      >
        <span>{selected.label}</span>
        <span className="select-arrow">▾</span>
      </button>
      {open ? (
        <div className="select-menu" role="listbox" aria-label={props.label}>
          {props.options.map((option) => (
            <button
              key={option.value}
              type="button"
              className={`select-option${value === option.value ? " active" : ""}`}
              onClick={() => {
                setValue(option.value);
                setOpen(false);
              }}
            >
              {option.label}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function Metric(props: { label: string; value: string }) {
  return (
    <div className="metric">
      <span>{props.label}</span>
      <strong>{props.value}</strong>
    </div>
  );
}

function Param(props: { name: string; desc: string }) {
  return (
    <div className="param">
      <p>
        <span>{props.name}</span> - {props.desc}
      </p>
    </div>
  );
}
