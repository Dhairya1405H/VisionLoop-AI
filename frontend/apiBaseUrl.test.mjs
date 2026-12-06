import test from "node:test";
import assert from "node:assert/strict";
import { normalizeApiBaseUrl } from "./src/apiBaseUrl.ts";

test("strips query parameters, hashes, and trailing slashes from VITE_API_BASE_URL", () => {
  assert.equal(
    normalizeApiBaseUrl("https://visionloop-ai-backend.onrender.com?utm_source=chatgpt.com"),
    "https://visionloop-ai-backend.onrender.com",
  );
  assert.equal(
    normalizeApiBaseUrl("https://visionloop-ai-backend.onrender.com/?utm_source=chatgpt.com#top"),
    "https://visionloop-ai-backend.onrender.com",
  );
  assert.equal(
    normalizeApiBaseUrl("https://visionloop-ai-backend.onrender.com/"),
    "https://visionloop-ai-backend.onrender.com",
  );
});

test("falls back to local backend when VITE_API_BASE_URL is undefined or blank", () => {
  assert.equal(normalizeApiBaseUrl(undefined), "http://127.0.0.1:8001");
  assert.equal(normalizeApiBaseUrl(""), "http://127.0.0.1:8001");
  assert.equal(normalizeApiBaseUrl("   "), "http://127.0.0.1:8001");
});
