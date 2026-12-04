export const DATA = window.DATA;
export const images = new Map(DATA.images.map(image => [image.key, image]));
export const isExcluded = image => image.excluded.length > 0 || image.missing.length > 0;
export const isKept = image => !image.dropped && !isExcluded(image);

export const S = {
  step: null, query: "", selected: new Set(), anchor: null, focus: null, visible: [], expandTags: false,
};

const listeners = new Map();

export function on(event, listener) {
  listeners.set(event, [...(listeners.get(event) ?? []), listener]);
}

export function emit(event, detail) {
  for (const listener of listeners.get(event) ?? []) listener(detail);
}

export const selectedInOrder = () => S.visible.filter(key => S.selected.has(key));
