// Small DOM helpers for values inserted into legacy HTML-template panels.
// Catalog/live modules already use textContent; keep user-controlled names and
// server error text inert in the older template-based views as well.
const ESCAPES = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ESCAPES[char]);
}
