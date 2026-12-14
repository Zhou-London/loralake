export const DATA = window.DATA;
export const images = new Map(DATA.images.map(image => [image.key, image]));
export const finalSamples = new Map((DATA.finalPreview ?? []).map(sample => [sample.key, sample]));

const STAGED_STORAGE_KEY = "llkStaged:" + DATA.dataset;

function loadStaged() {
  try {
    const raw = JSON.parse(localStorage.getItem(STAGED_STORAGE_KEY) || "[]");
    if (Array.isArray(raw)) {
      return new Set(raw.filter(key => typeof key === "string" && (images.has(key) || finalSamples.has(key))));
    }
  } catch {}
  return new Set();
}

export const isExcluded = image => Boolean(image.excluded);
export const isKept = image => !image.excluded;
export const isDuplicate = image => Boolean(image.duplicate);
export const isEdited = image => Boolean(image.edited || image.qualityEdited || image.whiteBgOverride !== null);
export const hasSpawnedCrops = key =>
  (DATA.finalPreview ?? []).some(sample => sample.isSubjectCrop && sample.parentKey === key);

export const S = {
  step: null,
  query: "",
  staged: loadStaged(),
  panelMode: "focus",
  anchor: null,
  focus: null,
  visible: [],
  expandTags: false,
  showMasks: false,
  compareOriginal: false,
  showCompiled: false,
  drawerOpen: false,
  draftCommand: "",
};

export function persistStaged() {
  try {
    if (S.staged.size) localStorage.setItem(STAGED_STORAGE_KEY, JSON.stringify([...S.staged]));
    else localStorage.removeItem(STAGED_STORAGE_KEY);
  } catch {}
}

const listeners = new Map();

export function on(event, listener) {
  listeners.set(event, [...(listeners.get(event) ?? []), listener]);
}

export function emit(event, detail) {
  for (const listener of listeners.get(event) ?? []) listener(detail);
}

export function stagedInOrder() {
  const ordered = DATA.images.filter(image => S.staged.has(image.key)).map(image => image.key);
  const seen = new Set(ordered);
  for (const sample of DATA.finalPreview ?? []) {
    if (S.staged.has(sample.key) && !seen.has(sample.key)) {
      seen.add(sample.key);
      ordered.push(sample.key);
    }
  }
  return ordered;
}

export const stagedVisibleCount = () => S.visible.filter(key => S.staged.has(key)).length;

export function applyBuckets(buckets) {
  if (!buckets || buckets.revision <= DATA.buckets.revision) return;
  DATA.buckets = buckets;
  emit("bucketsChanged");
}

export function applyGroups(groups) {
  if (!groups) return;
  DATA.groups = groups;
}

export function applyFinalPreview(list) {
  if (!Array.isArray(list)) return;
  DATA.finalPreview = list;
  finalSamples.clear();
  for (const sample of list) finalSamples.set(sample.key, sample);
  let pruned = false;
  for (const key of [...S.staged]) {
    if (!images.has(key) && !finalSamples.has(key)) {
      S.staged.delete(key);
      pruned = true;
    }
  }
  if (pruned) {
    persistStaged();
    emit("stagedChanged", []);
  }
  emit("finalPreviewChanged");
}

export function applyDelta(reply, {silentImages = false} = {}) {
  const changedKeys = Object.keys(reply.images ?? {});
  for (const [key, next] of Object.entries(reply.images ?? {})) {
    const current = images.get(key);
    if (current) Object.assign(current, next);
  }
  if (reply.actions) {
    DATA.actions = reply.actions;
    emit("actionsChanged");
  }
  if (reply.groups) applyGroups(reply.groups);
  if (reply.finalPreview) applyFinalPreview(reply.finalPreview);
  if (changedKeys.length && !silentImages) emit("imagesChanged", changedKeys);
  if (reply.buckets) applyBuckets(reply.buckets);
}
