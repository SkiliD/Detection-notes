// The page's one `{key}` substitution for sentences that carry numbers.
// Strings come from `strings.json`; this module only fills their named slots.

export function fill(template, values) {
  return template.replace(/\{(\w+)\}/g, (_, key) => values[key] ?? "");
}
