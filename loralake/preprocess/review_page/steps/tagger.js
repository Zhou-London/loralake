import {addTags, removeTags} from "../act.js";
import {stageVisibleTools} from "../action_bar.js";
import {el, emptyView} from "../dom.js";
import {move} from "../selector.js";
import {DATA, S, emit, images, isKept} from "../store.js";
import {addedTags, human, isRejected, matches, parseQuery, percent, rejectedTags, suggestedTags} from "../tags.js";
import {makeTagList} from "../taglist.js";
import {tile} from "../tiles.js";

const keptImages = () => DATA.images.filter(isKept);

function tagStats() {
  const stats = new Map();
  for (const image of keptImages()) {
    for (const tag of suggestedTags(image)) {
      const entry = stats.get(tag) ?? {suggested: 0, rejected: 0};
      entry.suggested++;
      if (isRejected(image, tag)) entry.rejected++;
      stats.set(tag, entry);
    }
  }
  return [...stats.entries()].sort((a, b) => b[1].suggested - a[1].suggested || a[0].localeCompare(b[0]));
}

const notPredictedYet = () => DATA.options.addMissingTags
  ? keptImages().filter(image => image.suggested === null).length : 0;

function candidates() {
  const tag = step.tag;
  if (!tag) return keptImages().filter(image => suggestedTags(image).length);
  return keptImages().filter(image => tag in (image.suggested ?? {}))
    .sort((a, b) => a.suggested[tag] - b.suggested[tag]);
}

const SHOWN_BY_FILTER = {
  all: () => true,
  added: image => step.tag ? !isRejected(image, step.tag) : addedTags(image).length > 0,
  rejected: image => step.tag ? isRejected(image, step.tag) : rejectedTags(image).length > 0,
};

function selectTag(tag) {
  step.tag = tag;
  emit("viewChanged");
}

const list = makeTagList({
  placeholder: "筛选补上的 tag",
  entries: tagStats,
  selected: () => step.tag,
  select: selectTag,
  details: (tag, {suggested, rejected}) => [rejected ? el("span", {class: "off"}, `−${rejected}`) : null,
                                            el("span", {class: "n"}, suggested)],
});

function notPredictedNote() {
  const missing = notPredictedYet();
  return missing ? el("div", {class: "note"}, `${missing} 张还没预测，重新运行 llk --review 会补上`) : null;
}

function toggleTagOnKeys(keys) {
  const tag = step.tag;
  const shouldReject = keys.some(key => !isRejected(images.get(key), tag));
  return shouldReject ? removeTags(keys, [tag]) : addTags(keys, [tag], "general");
}

const step = {
  id: "tagger",
  label: "补标",
  filter: "all",
  tag: null,

  isOff: () => !DATA.options.addMissingTags,

  count() {
    const waiting = notPredictedYet();
    return waiting ? {images: waiting, needsAttention: true} : null;
  },

  filters() {
    const all = candidates();
    return [["all", "全部"], ["added", "补上的"], ["rejected", "不要的"]]
      .map(([key, label]) => [key, label, all.filter(SHOWN_BY_FILTER[key]).length]);
  },

  tools() {
    const shown = () => [...S.visible];
    return [
      ...(this.tag ? [
        el("button", {class: "btn", onclick: () => removeTags(shown(), [this.tag])}, "这些都不要"),
        el("button", {class: "btn", onclick: () => addTags(shown(), [this.tag], "general")}, "这些都补上"),
      ] : []),
      ...stageVisibleTools(),
    ];
  },

  bufferAction(keys) {
    if (!this.tag) return null;
    const allRejected = keys.every(key => isRejected(images.get(key), this.tag));
    return el("button", {
      class: "ab-btn",
      onclick: () => toggleTagOnKeys(keys),
    }, (allRejected ? "补上 " : "不要 ") + human(this.tag));
  },

  panelAction(keys) {
    if (!this.tag) return null;
    const allRejected = keys.every(key => isRejected(images.get(key), this.tag));
    return el("button", {class: "btn", onclick: () => toggleTagOnKeys(keys)}, allRejected ? "还是补上" : "不要这个 tag",
              el("kbd", {}, "X"));
  },

  decorate(image) {
    if (!step.tag) {
      const added = addedTags(image).length;
      return {badge: added ? `+${added}` : ""};
    }
    const rejected = isRejected(image, step.tag);
    return {badge: percent(image.suggested[step.tag]), off: rejected, corner: {on: rejected, title: "X"}};
  },

  render(main) {
    const terms = parseQuery(S.query);
    const keys = candidates().filter(image => SHOWN_BY_FILTER[this.filter](image) && matches(image, terms))
      .map(image => image.key);
    main.classList.add("split");
    main.replaceChildren(list.render(notPredictedNote()), el("div", {class: "content"},
      keys.length ? el("div", {class: "grid"}, keys.map(tile)) : emptyView("∅")));
    return keys;
  },

  imagesChanged() {
    list.paint();
  },

  onCornerButton(keys) {
    if (!this.tag) return false;
    toggleTagOnKeys(keys);
    return true;
  },

  onKey(event) {
    if (event.key.toLowerCase() !== "x" || !this.tag || !S.focus) return false;
    toggleTagOnKeys([S.focus]);
    move(1, false);
    return true;
  },

  noteInViewer(image) {
    if (!this.tag || !(this.tag in (image.suggested ?? {}))) return "";
    const verdict = isRejected(image, this.tag) ? "不要" : "补上";
    return `${human(this.tag)} · 把握 ${percent(image.suggested[this.tag])} · ${verdict}`;
  },

  goTo({tag}) {
    this.tag = tag ?? null;
    this.filter = "all";
  },
};

export default step;
