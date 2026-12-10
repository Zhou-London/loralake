export const DATA = window.DATA;
export const images = new Map(DATA.images.map(image => [image.key, image]));

export const isExcluded = image => Boolean(image.excluded);
export const isKept = image => !image.excluded;
export const isDuplicate = image => Boolean(image.duplicate);
export const isEdited = image => Boolean(image.edited || image.qualityEdited || image.whiteBgOverride !== null);

export const S = {
  step: null,
  query: "",
  selected: new Set(),
  anchor: null,
  focus: null,
  visible: [],
  expandTags: false,
  showMasks: false,
  showCompiled: false,
  drawerOpen: false,
  draftCommand: "",
};

const listeners = new Map();

export function on(event, listener) {
  listeners.set(event, [...(listeners.get(event) ?? []), listener]);
}

export function emit(event, detail) {
  for (const listener of listeners.get(event) ?? []) listener(detail);
}

export const selectedInOrder = () => S.visible.filter(key => S.selected.has(key));

export function applyBuckets(buckets) {
  if (!buckets || buckets.revision <= DATA.buckets.revision) return;
  DATA.buckets = buckets;
  emit("bucketsChanged");
}

export function applyGroups(groups) {
  if (!groups) return;
  DATA.groups = groups;
}

export function applyDelta(reply) {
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
  if (changedKeys.length) emit("imagesChanged", changedKeys);
  if (reply.buckets) applyBuckets(reply.buckets);
}
