import {S, emit, images} from "./store.js";
import {paintTile, tileOf} from "./tiles.js";

export function setSelection(keys, focus) {
  const before = new Set([...S.selected, S.focus]);
  S.selected = new Set(keys);
  S.focus = focus ?? keys[keys.length - 1] ?? null;
  for (const key of new Set([...before, ...S.selected])) if (key) paintTile(key);
  if (S.focus) tileOf(S.focus)?.scrollIntoView({block: "nearest"});
  S.expandTags = false;
  emit("selectionChanged");
}

export function keepSelectionWithin(visible) {
  S.visible = visible;
  const shown = new Set(visible);
  S.selected = new Set([...S.selected].filter(key => shown.has(key)));
  if (S.focus && !shown.has(S.focus)) S.focus = null;
  if (S.anchor && !shown.has(S.anchor)) S.anchor = null;
  for (const key of S.selected) paintTile(key);
  if (S.focus) paintTile(S.focus);
  emit("selectionChanged");
}

function between(anchor, key) {
  const [first, last] = [S.visible.indexOf(anchor), S.visible.indexOf(key)].sort((a, b) => a - b);
  return S.visible.slice(first, last + 1);
}

export function clickSelect(key, event) {
  const adding = event.ctrlKey || event.metaKey;
  if (event.shiftKey && S.anchor && S.visible.includes(S.anchor)) {
    const range = between(S.anchor, key);
    setSelection(adding ? [...new Set([...S.selected, ...range])] : range, key);
  } else if (adding) {
    const next = new Set(S.selected);
    if (next.has(key)) next.delete(key); else next.add(key);
    S.anchor = key;
    setSelection([...next], next.has(key) ? key : [...next].pop());
  } else {
    S.anchor = key;
    setSelection([key], key);
  }
}

export function moveTo(index, extend) {
  if (!S.visible.length) return;
  const key = S.visible[Math.max(0, Math.min(S.visible.length - 1, index))];
  if (extend && S.anchor) {
    setSelection(between(S.anchor, key), key);
  } else {
    S.anchor = key;
    setSelection([key], key);
  }
}

export function move(delta, extend) {
  const current = S.focus ? S.visible.indexOf(S.focus) : -1;
  moveTo(current < 0 ? 0 : current + delta, extend);
}

export function selectAll() {
  if (!S.visible.length) return;
  S.anchor = S.visible[0];
  setSelection([...S.visible], S.focus && S.visible.includes(S.focus) ? S.focus : S.visible[0]);
}

export function invertSelection() {
  const next = S.visible.filter(key => !S.selected.has(key));
  S.anchor = next[0] ?? null;
  setSelection(next, next[0] ?? null);
}

export function clearSelection() {
  S.anchor = null;
  setSelection([], null);
}

export function selectMatching(predicate) {
  const matched = S.visible.filter(key => predicate(images.get(key)));
  S.anchor = matched[0] ?? null;
  setSelection(matched, matched[0] ?? null);
}
