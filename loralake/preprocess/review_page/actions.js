import {api, offerUndo} from "./server.js";
import {move} from "./selection.js";
import {DATA, images, emit, isKept} from "./state.js";
import {rebuildTagIndex} from "./tags.js";

function applyBuckets(buckets) {
  if (buckets.revision <= DATA.buckets.revision) return;
  DATA.buckets = buckets;
  emit("bucketsChanged");
}

export async function setDropped(keys, dropped) {
  keys = keys.filter(key => images.get(key).dropped !== dropped);
  if (!keys.length) return;
  const apply = value => {
    for (const key of keys) images.get(key).dropped = value;
    emit("imagesChanged", keys);
  };
  apply(dropped);
  let reply;
  try { reply = await api("/api/drop", {keys, dropped}); } catch { return apply(!dropped); }
  applyBuckets(reply.buckets);
}

export async function keepOnly(keys) {
  const chosen = new Set(keys);
  const others = DATA.images.filter(image => isKept(image) && !chosen.has(image.key)).map(image => image.key);
  const restored = keys.filter(key => images.get(key).dropped);
  await Promise.all([setDropped(others, true), setDropped(restored, false)]);
  offerUndo(`丢弃 ${others.length} 张`, () => Promise.all([setDropped(others, false), setDropped(restored, true)]));
}

export function toggleDrop(keys, advance) {
  setDropped(keys, keys.some(key => !images.get(key).dropped));
  if (advance && keys.length === 1) move(1, false);
}

function applyTags(reply) {
  for (const [key, state] of Object.entries(reply.images)) Object.assign(images.get(key), state);
  rebuildTagIndex();
  emit("imagesChanged", Object.keys(reply.images));
  applyBuckets(reply.buckets);
}

export async function setConditions({include = DATA.options.includeImages, exclude = DATA.options.excludeImages}) {
  const reply = await api("/api/conditions", {include, exclude});
  Object.assign(DATA.options, reply.options);
  for (const [key, state] of Object.entries(reply.images)) Object.assign(images.get(key), state);
  applyBuckets(reply.buckets);
  emit("viewChanged");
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
