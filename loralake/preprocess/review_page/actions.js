import {api, offerUndo} from "./server.js";
import {move} from "./selection.js";
import {DATA, S, images, emit} from "./state.js";
import {rebuildTagIndex} from "./tags.js";

function applyBuckets(buckets) {
  if (buckets.revision <= DATA.buckets.revision) return;
  DATA.buckets = buckets;
  emit("bucketsChanged");
}

export async function setDropped(keys, dropped) {
  keys = keys.filter(key => images.get(key).dropped !== dropped);
  if (!keys.length) return;
  const asDuplicates = dropped && S.step.dropsAsDuplicates === true;
  const before = keys.map(key => [images.get(key), images.get(key).duplicate]);
  const apply = (value, duplicateOf) => {
    for (const [image, wasDuplicate] of before) {
      Object.assign(image, {dropped: value, duplicate: duplicateOf(wasDuplicate)});
    }
    emit("imagesChanged", keys);
  };
  apply(dropped, () => asDuplicates);
  let reply;
  try {
    reply = await api("/api/drop", {keys, dropped, asDuplicates});
  } catch {
    return apply(!dropped, wasDuplicate => wasDuplicate);
  }
  applyBuckets(reply.buckets);
}

export async function invert(keys) {
  const kept = keys.filter(key => !images.get(key).dropped);
  const dropped = keys.filter(key => images.get(key).dropped);
  const swap = (drop, restore) => Promise.all([setDropped(drop, true), setDropped(restore, false)])
    .then(() => emit("viewChanged"));
  await swap(kept, dropped);
  offerUndo(`反选 ${keys.length} 张`, () => swap(dropped, kept));
}

export async function restoreAll(keys) {
  const dropped = keys.filter(key => images.get(key).dropped);
  await setDropped(dropped, false);
  emit("viewChanged");
  offerUndo(`恢复 ${dropped.length} 张`, () => setDropped(dropped, true).then(() => emit("viewChanged")));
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

export async function setQuality(keys, tier) {
  keys = tier === null
    ? keys.filter(key => images.get(key).qualityEdited)
    : keys.filter(key => images.get(key).qualityTier !== tier);
  if (!keys.length) return;
  const before = new Map();
  for (const key of keys) {
    const image = images.get(key);
    const prev = image.qualityEdited ? image.qualityTier : null;
    before.set(prev, [...(before.get(prev) ?? []), key]);
  }
  applyTags(await api("/api/quality", {keys, tier}));
  if (keys.length > 1) {
    const label = tier === null ? `还原 ${keys.length} 张的质量词`
                                : `已改 ${keys.length} 张的质量词`;
    offerUndo(label, () => Promise.all(
      [...before.entries()].map(([prev, groupKeys]) =>
        api(
          "/api/quality",
          typeof prev === "number" || prev === null ? {keys: groupKeys, tier: prev} : {keys: groupKeys, quality: prev},
        ).then(applyTags)),
    ));
  }
}

export async function configureBuckets(body, undoLabel, undoBody) {
  const reply = await api("/api/buckets", body);
  applyBuckets(reply.buckets);
  if (undoLabel && undoBody) offerUndo(undoLabel, () => configureBuckets(undoBody));
}
