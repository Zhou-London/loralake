import {api} from "./server.js";
import {move} from "./selection.js";
import {images, emit} from "./state.js";
import {rebuildTagIndex} from "./tags.js";

export async function setDropped(keys, dropped) {
  keys = keys.filter(key => images.get(key).dropped !== dropped);
  if (!keys.length) return;
  const apply = value => {
    for (const key of keys) images.get(key).dropped = value;
    emit("imagesChanged", keys);
  };
  apply(dropped);
  try { await api("/api/drop", {keys, dropped}); } catch { apply(!dropped); }
}

export function toggleDrop(keys, advance) {
  setDropped(keys, keys.some(key => !images.get(key).dropped));
  if (advance && keys.length === 1) move(1, false);
}

function applyTags(reply) {
  for (const [key, state] of Object.entries(reply.images)) Object.assign(images.get(key), state);
  rebuildTagIndex();
  emit("imagesChanged", Object.keys(reply.images));
}

export async function editTags(keys, change) {
  const edits = {};
  for (const key of keys) {
    const before = JSON.stringify(images.get(key).tags);
    const tags = structuredClone(images.get(key).tags);
    change(tags);
    if (JSON.stringify(tags) !== before) edits[key] = tags;
  }
  if (Object.keys(edits).length) applyTags(await api("/api/tags", {tags: edits}));
}

export async function revertTags(keys) {
  applyTags(await api("/api/tags", {revert: keys.filter(key => images.get(key).edited)}));
}

export const removeTag = tag => tags => {
  for (const category in tags) tags[category] = tags[category].filter(existing => existing !== tag);
};

export const addTag = (category, tag) => tags => {
  if (Object.values(tags).some(list => list.includes(tag))) return;
  (tags[category] ??= []).push(tag);
};

export async function setRejected(keys, tags, rejected) {
  keys = keys.filter(key => tags.some(tag => tag in (images.get(key).suggested ?? {})
                                             && images.get(key).rejected.includes(tag) !== rejected));
  if (keys.length) applyTags(await api("/api/suggestions", {keys, tags, rejected}));
}
