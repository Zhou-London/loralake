import {S, emit, finalSamples, images, persistStaged} from "./store.js";
import {paintTile, tileOf} from "./tiles.js";

const isKnownKey = key => Boolean(key && (images.has(key) || finalSamples.has(key)));

function between(anchor, key) {
  const [first, last] = [S.visible.indexOf(anchor), S.visible.indexOf(key)].sort((a, b) => a - b);
  return S.visible.slice(first, last + 1);
}

export function setFocus(key, {anchor = true} = {}) {
  const prev = S.focus;
  S.focus = isKnownKey(key) ? key : null;
  if (anchor) S.anchor = S.focus;
  S.panelMode = "focus";
  S.expandTags = false;
  if (prev && prev !== S.focus) paintTile(prev);
  if (S.focus) {
    paintTile(S.focus);
    tileOf(S.focus)?.scrollIntoView({block: "nearest"});
  }
  emit("focusChanged");
}

export function clearFocus() {
  setFocus(null);
}

export function syncVisible(visible) {
  S.visible = visible;
  const shown = new Set(visible);
  if (S.focus && !shown.has(S.focus)) S.focus = null;
  if (S.anchor && !shown.has(S.anchor)) S.anchor = null;
  for (const key of visible) {
    if (S.staged.has(key)) paintTile(key);
  }
  if (S.focus) paintTile(S.focus);
  emit("visibleChanged");
  emit("focusChanged");
}

export function stageKeys(keys) {
  const added = [];
  for (const key of keys) {
    if (!isKnownKey(key) || S.staged.has(key)) continue;
    S.staged.add(key);
    added.push(key);
  }
  if (!added.length) return 0;
  persistStaged();
  for (const key of added) paintTile(key);
  emit("stagedChanged", added);
  return added.length;
}

export function unstageKeys(keys) {
  const removed = [];
  for (const key of keys) {
    if (!S.staged.delete(key)) continue;
    removed.push(key);
  }
  if (!removed.length) return 0;
  persistStaged();
  for (const key of removed) paintTile(key);
  emit("stagedChanged", removed);
  return removed.length;
}

export function toggleStage(key, {shift = false} = {}) {
  if (!isKnownKey(key)) return;
  if (shift && S.anchor && S.visible.includes(S.anchor) && S.visible.includes(key)) {
    stageKeys(between(S.anchor, key));
    setFocus(key, {anchor: false});
    return;
  }
  if (S.staged.has(key)) unstageKeys([key]);
  else stageKeys([key]);
  setFocus(key);
}

export function clearStaged() {
  if (!S.staged.size) return [];
  const previous = [...S.staged];
  S.staged.clear();
  if (S.panelMode === "staged") S.panelMode = "focus";
  persistStaged();
  for (const key of previous) paintTile(key);
  emit("stagedChanged", previous);
  return previous;
}

export function stageVisible() {
  return stageKeys(S.visible);
}

export function unstageVisible() {
  return unstageKeys(S.visible);
}

export function stageMatching(predicate) {
  return stageKeys(S.visible.filter(key => predicate(images.get(key))));
}

export function clickTile(key, event) {
  if (event.shiftKey && S.anchor && S.visible.includes(S.anchor) && S.visible.includes(key)) {
    stageKeys(between(S.anchor, key));
    setFocus(key, {anchor: false});
  } else if (event.ctrlKey || event.metaKey) {
    toggleStage(key);
  } else {
    setFocus(key);
  }
}

export function moveTo(index, extend) {
  if (!S.visible.length) return;
  const key = S.visible[Math.max(0, Math.min(S.visible.length - 1, index))];
  if (extend && S.anchor && S.visible.includes(S.anchor)) {
    stageKeys(between(S.anchor, key));
    setFocus(key, {anchor: false});
  } else {
    setFocus(key);
  }
}

export function move(delta, extend) {
  const current = S.focus ? S.visible.indexOf(S.focus) : -1;
  moveTo(current < 0 ? 0 : current + delta, extend);
}
