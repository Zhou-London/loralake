import {api, offerUndo} from "./server.js";
import {move} from "./selector.js";
import {applyBuckets, applyDelta, applyGroups, emit, images} from "./store.js";
import {canonical, rebuildTagIndex} from "./tags.js";

function quoteToken(value) {
  const text = String(value);
  return /^[a-zA-Z0-9_.,:/@+-]+$/.test(text) ? text : JSON.stringify(text);
}

function keysFlag(keys) {
  return `--keys ${[...new Set(keys)].join(",")}`;
}

function normalizeTagArgs(tags) {
  return [...new Set(tags.map(canonical).filter(Boolean))];
}

function finishDelta(reply, toastLabel) {
  applyDelta(reply);
  rebuildTagIndex();
  emit("imagesChanged", Object.keys(reply.images ?? {}));
  if (toastLabel && reply.actions?.canUndo) {
    offerUndo(toastLabel, () => undo());
  }
  return reply;
}

export async function runCommand(command, toastLabel = null) {
  const reply = await api("/api/act", {command});
  return finishDelta(reply, toastLabel);
}

export async function runCommands(commands, toastLabel = null) {
  if (!commands.length) return null;
  const reply = await api("/api/act", {commands});
  return finishDelta(reply, toastLabel);
}

export async function excludeKeys(keys, reason = "") {
  if (!keys.length) return null;
  const reasonPart = reason ? ` --reason ${quoteToken(reason)}` : "";
  const label = keys.length > 1 ? `已排除 ${keys.length} 张` : null;
  return runCommand(`exclude${reasonPart} ${keysFlag(keys)}`, label);
}

export async function keepKeys(keys) {
  if (!keys.length) return null;
  const label = keys.length > 1 ? `已保留 ${keys.length} 张` : null;
  return runCommand(`keep ${keysFlag(keys)}`, label);
}

export async function toggleExclude(keys, advance, reason = "") {
  if (!keys.length) return null;
  const shouldExclude = keys.some(key => !images.get(key).excluded);
  const reply = shouldExclude ? await excludeKeys(keys, reason) : await keepKeys(keys);
  if (advance && keys.length === 1) move(1, false);
  return reply;
}

export async function addTags(keys, tags, category = "general") {
  const normalized = normalizeTagArgs(tags);
  if (!keys.length || !normalized.length) return null;
  const catPart = category && category !== "general" ? ` --category ${category}` : "";
  const label = keys.length > 1 ? `已为 ${keys.length} 张添加 ${normalized.join(", ")}` : null;
  return runCommand(`add-tag ${quoteToken(normalized.join(","))}${catPart} ${keysFlag(keys)}`, label);
}

export async function removeTags(keys, tags) {
  const normalized = normalizeTagArgs(tags);
  if (!keys.length || !normalized.length) return null;
  const label = keys.length > 1 ? `已从 ${keys.length} 张移除 ${normalized.join(", ")}` : null;
  return runCommand(`remove-tag ${quoteToken(normalized.join(","))} ${keysFlag(keys)}`, label);
}

export async function setQuality(keys, value) {
  if (!keys.length) return null;
  const arg = value === null || value === "auto" ? "auto" : quoteToken(value);
  const label = keys.length > 1 ? `已更新 ${keys.length} 张的质量词` : null;
  return runCommand(`set-quality ${arg} ${keysFlag(keys)}`, label);
}

export async function setWhiteBg(keys, mode) {
  if (!keys.length) return null;
  const arg = mode === true || mode === "on" ? "on" : mode === false || mode === "off" ? "off" : "auto";
  const label = keys.length > 1 ? `已更新 ${keys.length} 张的白底设置` : null;
  return runCommand(`set-white-bg ${arg} ${keysFlag(keys)}`, label);
}

async function runHistory(body) {
  const reply = await api("/api/history", body);
  applyDelta(reply);
  rebuildTagIndex();
  emit("viewChanged");
  return reply;
}

export const undo = () => runHistory({op: "undo"});
export const redo = () => runHistory({op: "redo"});
export const removeAction = index => runHistory({op: "remove", index});
export const clearActions = () => runHistory({op: "clear"});

export async function confirmGroup(index) {
  const reply = await api("/api/confirm", {group: index});
  applyGroups(reply.groups);
  applyBuckets(reply.buckets);
  emit("imagesChanged", []);
  return reply;
}

export async function configureBuckets(body, undoLabel, undoBody) {
  const reply = await api("/api/buckets", body);
  applyBuckets(reply.buckets);
  if (undoLabel && undoBody) offerUndo(undoLabel, () => configureBuckets(undoBody));
}
