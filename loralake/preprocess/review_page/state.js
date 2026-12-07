export const DATA = window.DATA;
export const images = new Map(DATA.images.map(image => [image.key, image]));
export const isOutOfConditions = image => image.excluded.length > 0 || image.missing.length > 0;
export const isDuplicate = image => image.dropped && image.duplicate;
// 已排除的图片不在「图片」步骤可选的范围里：不符合条件的，和去重时丢掉的
export const isExcluded = image => isOutOfConditions(image) || isDuplicate(image);
export const isKept = image => !image.dropped && !isOutOfConditions(image);
export const isEdited = image => Boolean(image.edited || image.qualityEdited);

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
