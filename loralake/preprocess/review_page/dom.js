export const $ = id => document.getElementById(id);

export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name === "class") node.className = value;
    else if (name === "html") node.innerHTML = value;
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name in node) node[name] = value;
    else node.setAttribute(name, value);
  }
  node.append(...children.flat().filter(child => child !== null && child !== undefined && child !== false));
  return node;
}

const icon = (paths, size = 14, width = 2.4) =>
  `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor"`
  + ` stroke-width="${width}">${paths}</svg>`;

export const ICON = {
  check: icon('<path d="M5 13l4 4L19 7"/>', 13, 3),
  plus: icon('<path d="M12 5v14M5 12h14"/>', 13, 2.6),
  trash: icon('<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>'),
  restore: icon('<path d="M4 12a8 8 0 1 0 3-6.2M4 4v5h5"/>', 14, 2.6),
  reject: icon('<path d="M6 6l12 12M18 6 6 18"/>', 14, 2.8),
  grid: icon('<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/>'
             + '<rect x="3" y="14" width="7" height="7" rx="1"/>'
             + '<rect x="14" y="14" width="7" height="7" rx="1"/>', 56, 1.2),
};

export const emptyView = symbol => el("div", {class: "empty-view"}, symbol);
