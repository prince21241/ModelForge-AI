import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import type { BenchmarkLibrary, CompareStatus } from "./types";

const DISABLED: CompareStatus = {
  feature_enabled: false,
  available: false,
  api_key_configured: false,
  teacher_model: "gpt-4o-mini",
  pricing_configured: false,
  student_pricing_configured: false,
  max_requests: 20,
  budget_usd: null,
  public_deployment: false,
  budget_scope: "process-local",
  detail: "Live teacher comparison is off. Opening this screen does not call the teacher.",
};

const LIBRARY: BenchmarkLibrary = {
  source: "phase4-saved-reports",
  rescored: false,
  reports: [
    {
      available: true,
      filename: "phase4_teacher_test.json",
      model_role: "teacher",
      split: "test",
      detail: null,
      report: {
        status: "completed",
        model_role: "teacher",
        model_id: "gpt-4o-mini",
        split: "test",
        documents_in_split: 5,
        documents_scored: 5,
        unscored_document_ids: [],
        json_valid_count: 5,
        schema_valid_count: 5,
        malformed_json_count: 0,
        exact_match_count: 5,
        exact_match_accuracy: 1,
        end_to_end_exact_match_accuracy: 1,
        field_metrics: [{ field: "vendor", correct: 5, scored: 5, accuracy: 1, missing: 0, hallucinated: 0, incorrect: 0 }],
        missing_field_count: 0,
        hallucinated_field_count: 0,
        incorrect_field_count: 0,
        latency_ms_avg: 3000,
        latency_ms_median: 1052,
        latency_ms_p95: 8892,
        warmup_excluded: true,
        input_tokens: 3215,
        output_tokens: 201,
        api_calls: 5,
        api_failure_count: 0,
        pricing_configured: false,
        estimated_cost_usd: null,
        cost_assumption: "Teacher price was not configured.",
        rows: [],
      },
    },
    {
      available: true,
      filename: "phase4_student_test.json",
      model_role: "student",
      split: "test",
      detail: null,
      report: {
        status: "completed",
        model_role: "student",
        model_id: "google/flan-t5-small",
        split: "test",
        documents_in_split: 5,
        documents_scored: 5,
        unscored_document_ids: [],
        json_valid_count: 5,
        schema_valid_count: 5,
        malformed_json_count: 0,
        exact_match_count: 3,
        exact_match_accuracy: 0.6,
        end_to_end_exact_match_accuracy: 0.6,
        field_metrics: [{ field: "vendor", correct: 4, scored: 5, accuracy: 0.8, missing: 0, hallucinated: 0, incorrect: 1 }],
        missing_field_count: 0,
        hallucinated_field_count: 0,
        incorrect_field_count: 3,
        latency_ms_avg: 1233,
        latency_ms_median: 1239,
        latency_ms_p95: 1333,
        warmup_excluded: true,
        input_tokens: 0,
        output_tokens: 0,
        api_calls: 0,
        api_failure_count: 0,
        pricing_configured: false,
        estimated_cost_usd: null,
        cost_assumption: "Student price was not configured.",
        rows: [],
      },
    },
  ],
};

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

function mockBackend() {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/health")) {
        return jsonResponse({
          status: "ok",
          service: "distillops",
          student_checkpoint: "C:/models/student/flan-t5-small-dated12/epoch-30",
          student_loaded: false,
        });
      }
      if (url.endsWith("/api/models")) {
        return jsonResponse({
          models: [
            {
              name: "student",
              identifier: "google/flan-t5-small",
              checkpoint: "models/student/flan-t5-small-dated12/epoch-30",
              available: true,
              loaded: false,
            },
          ],
        });
      }
      if (url.endsWith("/api/benchmarks")) {
        return jsonResponse(LIBRARY);
      }
      if (url.endsWith("/api/compare/status")) {
        return jsonResponse(DISABLED);
      }
      if (init?.method === "POST") {
        throw new Error(`unexpected post ${url}`);
      }
      throw new Error(`unexpected url ${url}`);
    }),
  );
}

describe("portfolio screens", () => {
  it("shows saved locked-test scores on the overview", async () => {
    mockBackend();
    render(<App />);
    expect(screen.getByRole("heading", { name: "Overview" })).toBeInTheDocument();
    expect(await screen.findByTestId("overview-teacher-exact")).toHaveTextContent("100%");
    expect(screen.getByTestId("overview-teacher-exact")).toHaveTextContent("5 / 5");
    expect(screen.getByTestId("overview-student-exact")).toHaveTextContent("60%");
    expect(screen.getByTestId("overview-student-exact")).toHaveTextContent("3 / 5");
    expect(screen.getByTestId("overview-sample-size")).toHaveTextContent("Locked test: 5 synthetic invoices");
    expect(screen.getByText(/too small for reliable production accuracy/)).toBeInTheDocument();
    expect(screen.queryByText(/recent activity/i)).not.toBeInTheDocument();
    expect(vi.mocked(fetch).mock.calls.some((call) => String(call[0]).endsWith("/api/extract"))).toBe(false);
    expect(vi.mocked(fetch).mock.calls.some((call) => String(call[0]).endsWith("/api/compare") && call[1]?.method === "POST")).toBe(false);
  });

  it("navigates across the portfolio pages", async () => {
    mockBackend();
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Extract Invoice" }));
    expect(screen.getByRole("heading", { name: "Extract Invoice" })).toBeInTheDocument();
    expect(screen.getByTestId("extract-workspace")).toHaveClass("lg:grid-cols-2");
    expect(screen.getByRole("button", { name: "Copy JSON" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Clear" })).toBeEnabled();
    await user.click(screen.getByRole("tab", { name: "Upload invoice file" }));
    expect(screen.getByRole("region", { name: "Upload invoice" })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Model Information" }));
    expect(screen.getByRole("heading", { name: "Model Information" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Model Information" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByText("google/flan-t5-small")).toBeInTheDocument();
    expect(screen.getByText("gpt-4o-mini")).toBeInTheDocument();
    expect(screen.getByText("72 examples, 30 epochs")).toBeInTheDocument();
    expect(
      screen.getByText((_, element) => {
        const value = "models/student/flan-t5-small-dated12/epoch-30";
        return element?.textContent === value && !Array.from(element.children).some((child) => child.textContent === value);
      }),
    ).toBeInTheDocument();
    expect(screen.getByText("Teacher 5/5 exact. Student 3/5 exact.")).toBeInTheDocument();
    expect(screen.getByText(/not a production accuracy claim/i)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Architecture" }));
    expect(screen.getByRole("heading", { name: "Architecture" })).toBeInTheDocument();
    for (const step of ["Document upload", "PDF parsing / OCR", "FastAPI backend", "Student inference", "Structured JSON", "Human review"]) {
      expect(screen.getByText(step)).toBeInTheDocument();
    }
    expect(screen.getByRole("complementary", { name: "Consent-gated teacher branch" })).toHaveTextContent("does not call OpenAI");

    await user.click(screen.getByRole("button", { name: "Model Comparison" }));
    expect(await screen.findByTestId("kpi-teacher-exact")).toHaveTextContent("100%");
    expect(screen.getByTestId("kpi-student-exact")).toHaveTextContent("60%");
    await user.click(screen.getByRole("tab", { name: "Live comparison" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Live teacher comparison is off");
    expect(screen.getByRole("button", { name: "Compare models" })).toBeDisabled();
    expect(vi.mocked(fetch).mock.calls.some((call) => String(call[0]).endsWith("/api/compare") && call[1]?.method === "POST")).toBe(false);
  });
});
