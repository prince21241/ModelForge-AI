import { useEffect, useState } from "react";
import { ApiRequestError, fetchBenchmarks } from "./api";
import type { BenchmarkLibrary, SavedReportBody } from "./types";

export function useBenchmarks() {
  const [library, setLibrary] = useState<BenchmarkLibrary | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchBenchmarks()
      .then((next) => {
        if (!cancelled) {
          setLibrary(next);
        }
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setError(caught instanceof ApiRequestError ? caught.message : "Backend unavailable.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return { library, error };
}

export function testReport(library: BenchmarkLibrary | null, role: string): SavedReportBody | null {
  return library?.reports.find((item) => item.model_role === role && item.split === "test")?.report ?? null;
}
