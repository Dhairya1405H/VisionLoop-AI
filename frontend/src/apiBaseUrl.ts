export function normalizeApiBaseUrl(rawUrl: string | undefined): string {
  const trimmed = (rawUrl ?? "").trim();
  if (!trimmed) {
    return "http://127.0.0.1:8001";
  }
  try {
    const parsed = new URL(trimmed);
    const cleanPath = parsed.pathname.replace(/\/+$/, "");
    return `${parsed.origin}${cleanPath}`;
  } catch {
    return trimmed.split(/[?#]/, 1)[0].replace(/\/+$/, "");
  }
}
