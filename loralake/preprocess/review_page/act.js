import {api, offerUndo} from "./server.js";
import {move, moveTo} from "./selector.js";
import {S, applyBuckets, applyDelta, applyFinalPreview, applyGroups, emit, finalSamples, hasSpawnedCrops, images} from "./store.js";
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

function finishDelta(reply, toastLabel, {rebuildTags = true} = {}) {
  const changedKeys = Object.keys(reply.images ?? {});
  if (rebuildTags && changedKeys.length) {
    applyDelta(reply, {silentImages: true});
    rebuildTagIndex();
    emit("imagesChanged", changedKeys);
  } else {
    applyDelta(reply);
  }
  if (toastLabel && reply.actions?.canUndo) {
    offerUndo(toastLabel, () => undo());
  }
  return reply;
}

export async function runCommand(command, toastLabel = null, options = undefined) {
  const reply = await api("/api/act", {command});
  return finishDelta(reply, toastLabel, options);
}

export async function runCommands(commands, toastLabel = null, options = undefined) {
  if (!commands.length) return null;
  const reply = await api("/api/act", {commands});
  return finishDelta(reply, toastLabel, options);
}

export async function excludeKeys(keys, reason = "") {
  if (!keys.length) return null;
  const label = keys.length > 1 ? `已排除 ${keys.length} 张` : null;
  if (reason === "final") {
    const originalOnly = keys.filter(key => !finalSamples.get(key)?.isSubjectCrop && hasSpawnedCrops(key));
    const originalSet = new Set(originalOnly);
    const normal = keys.filter(key => !originalSet.has(key));
    const commands = [];
    if (originalOnly.length) commands.push(`exclude --reason original ${keysFlag(originalOnly)}`);
    if (normal.length) commands.push(`exclude ${keysFlag(normal)}`);
    return commands.length === 1
      ? runCommand(commands[0], label, {rebuildTags: false})
      : runCommands(commands, label, {rebuildTags: false});
  }
  const reasonPart = reason ? ` --reason ${quoteToken(reason)}` : "";
  return runCommand(`exclude${reasonPart} ${keysFlag(keys)}`, label, {rebuildTags: false});
}

export async function keepKeys(keys) {
  if (!keys.length) return null;
  const label = keys.length > 1 ? `已保留 ${keys.length} 张` : null;
  return runCommand(`keep ${keysFlag(keys)}`, label, {rebuildTags: false});
}

export async function toggleExclude(keys, advance, reason = "") {
  if (!keys.length) return null;
  const prevIdx = advance && keys.length === 1 ? S.visible.indexOf(keys[0]) : -1;
  const isItemExcluded = key => Boolean((images.get(key) ?? finalSamples.get(key))?.excluded);
  const shouldExclude = keys.some(key => !isItemExcluded(key));
  const reply = shouldExclude ? await excludeKeys(keys, reason) : await keepKeys(keys);
  if (advance && keys.length === 1) {
    if (S.focus) move(1, false);
    else if (prevIdx >= 0 && S.visible.length) moveTo(Math.min(prevIdx, S.visible.length - 1), false);
  }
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

export async function computePreview() {
  const reply = await api("/api/compute-preview", {});
  if (reply.finalPreview) applyFinalPreview(reply.finalPreview);
  return reply;
}

export async function configureBuckets(body, undoLabel, undoBody) {
  const reply = await api("/api/buckets", body);
  applyBuckets(reply.buckets);
  if (reply.finalPreview) applyFinalPreview(reply.finalPreview);
  if (undoLabel && undoBody) offerUndo(undoLabel, () => configureBuckets(undoBody));
}
