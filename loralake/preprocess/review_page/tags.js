import {DATA} from "./store.js";

export const TAGGER = "tagger";
export const QUALITY = "quality";
export const TYPED_CATEGORIES = ["artist", "copyright", "character", "general", "meta"];
const TYPED_PREFIX = new RegExp(`^(${TYPED_CATEGORIES.join("|")}):(.*)$`);

export const human = tag => tag.replaceAll("_", " ");
export const percent = confidence => Math.round(confidence * 100) + "%";
export const formatScore = score => score == null ? "" : score.toFixed(2);
export const qualityTags = image => image.quality ?? [];
export const qualityNote = image => {
  const tags = qualityTags(image);
  return tags.length ? [...tags.map(human), formatScore(image.qualityScore)].filter(Boolean).join(" · ") : "";
};
export const suggestedTags = image => Object.keys(image.suggested ?? {});
export const isRejected = (image, tag) => image.rejected.includes(tag);
export const addedTags = image => suggestedTags(image).filter(tag => !isRejected(image, tag));
export const rejectedTags = image => suggestedTags(image).filter(tag => isRejected(image, tag));

export const tagsByCategory = image => {
  const added = addedTags(image);
  const existing = new Set([...Object.values(image.tags).flat(), ...added]);
  return {
    ...image.tags,
    [TAGGER]: added,
    [QUALITY]: qualityTags(image).filter(tag => !existing.has(tag)),
  };
};

export const tagSet = image => new Set(Object.values(tagsByCategory(image)).flat());

export let tagIndex = new Map();

export function rebuildTagIndex() {
  tagIndex = new Map();
  for (const image of DATA.images) {
    for (const [category, tags] of Object.entries(tagsByCategory(image))) {
      for (const tag of tags) {
        const entry = tagIndex.get(tag);
        if (entry) entry.n++; else tagIndex.set(tag, {category, n: 1});
      }
    }
  }
}

export function splitTypedCategory(text) {
  const typed = text.match(TYPED_PREFIX);
  return typed ? {category: typed[1], rest: typed[2]} : {category: null, rest: text};
}

export const categoryOfTypedTag = tag => {
  const known = tagIndex.get(tag)?.category;
  return !known || known === TAGGER || known === QUALITY ? "general" : known;
};

const wildcard = text => new RegExp("^" + text.replace(/[.+?^${}()|[\]\\]/g, "\\$&").replaceAll("*", ".*") + "$");
export const isPattern = tag => tag.includes("*");
export const canonical = text => text.trim().toLowerCase().replace(/\s+/g, "_");

export function parseQuery(query) {
  return query.trim().toLowerCase().split(/\s+/).filter(Boolean).map(token => {
    const negated = token.startsWith("-") && token.length > 1;
    const body = negated ? token.slice(1) : token;
    return {negated, pattern: isPattern(body) ? wildcard(body) : null, tag: body};
  });
}

export function queryToActionDraft(query) {
  const terms = parseQuery(query);
  const positive = terms.filter(t => !t.negated).map(t => t.tag);
  const negative = terms.filter(t => t.negated).map(t => t.tag);
  const parts = ["exclude"];
  if (positive.length) parts.push("--tag-all", positive.join(","));
  if (negative.length) parts.push("--tag-none", negative.join(","));
  return parts.join(" ");
}

export function matches(image, terms) {
  if (!terms.length) return true;
  const tags = tagSet(image);
  return terms.every(({negated, pattern, tag}) => {
    const hit = pattern ? [...tags].some(candidate => pattern.test(candidate))
                        : tags.has(tag) || String(image.id) === tag;
    return negated ? !hit : hit;
  });
}
