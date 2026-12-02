import axios from "axios";

// Set VITE_API_BASE_URL in a .env file (or the host platform's env config)
// to point at a deployed backend; defaults to the local dev server.
const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

const api = axios.create({
  baseURL: API_BASE_URL,
});

export const uploadCsv = async (formData) => {
  try {
    const { data } = await api.post("/upload", formData, {
      headers: { "Content-Type": "multipart/form-data" },
    });
    return data;
  } catch (error) {
    console.error("Upload error:", error.response?.data || error.message);
    throw error;
  }
};

export const runForecast = async (
  filename,
  date_col,
  target_col,
  forecast_horizon = 30,
  group_col = null,
  group_value = null,
  country = null,
  session_id = null,
  onProgress = null
) => {
  const payload = {
    filename,
    date_col,
    target_col,
    forecast_horizon,
    ...(group_col ? { group_col, group_value } : {}),
    ...(country ? { country } : {}),
    ...(session_id ? { session_id } : {}),
  };

  // Start the forecast as a background job, then poll its real progress
  // (stage states and per-model completion) until it succeeds or fails.
  const { data: started } = await api.post("/forecast/start", payload);
  const jobId = started.job_id;

  const POLL_MS = 1000;
  const MAX_WAIT_MS = 30 * 60 * 1000;
  const t0 = Date.now();

  while (true) {
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
    const { data: job } = await api.get(`/forecast/status/${jobId}`);
    onProgress?.(job);

    if (job.state === "success") return job.result;
    if (job.state === "error") {
      const message = job.error || "Forecast failed.";
      throw Object.assign(new Error(message), { response: { data: { detail: message } } });
    }
    if (Date.now() - t0 > MAX_WAIT_MS) {
      throw new Error("Forecast is taking too long. Please try again with a smaller dataset or horizon.");
    }
  }
};

export const getLatestForecast = async (session_id = null) => {
  const { data } = await api.get("/forecast/latest", {
    params: session_id ? { session_id } : {},
  });
  return data;
};

export const getProductSummary = async (filename, date_col, target_col, group_col, top_n = 50) => {
  const { data } = await api.post("/forecast/product-summary", {
    filename,
    date_col,
    target_col,
    group_col,
    top_n,
  });
  return data;
};

export const generateInsightsReport = async (
  filename,
  date_col,
  target_col,
  group_col,
  forecast_result,
  product_summary
) => {
  const { data } = await api.post("/api/insights/generate", {
    filename,
    date_col,
    target_col,
    group_col: group_col || null,
    forecast_result,
    product_summary: product_summary || null,
  });
  return data;
};
