import {addTag, editTags, removeTag, revertTags, setRejected, toggleDrop} from "./actions.js";
import {$, el, ICON} from "./dom.js";
import {S, emit, images, on, selectedInOrder} from "./state.js";
import {attachSuggest} from "./suggest.js";
import {TYPED_CATEGORIES, categoryOfTypedTag, human, isRejected, percent, splitTypedCategory,
        suggestedTags} from "./tags.js";
import {full, thumb} from "./tiles.js";

const panel = $("panel");
const MOST_TAGS_SHOWN = 150;
const MOST_THUMBNAILS_STACKED = 8;

function header(shown) {
  if (shown.length > 1) {
    return [
      el("div", {class: "stack"}, shown.slice(0, MOST_THUMBNAILS_STACKED).map(image =>
        el("img", {src: thumb(image.key), class: image.dropped ? "dropped" : "", alt: ""}))),
      el("div", {class: "meta"}, el("span", {class: "count"}, `${shown.length} 张`),
         el("span", {}, `丢弃 ${shown.filter(image => image.dropped).length}`)),
    ];
  }
  const [image] = shown;
  const post = image.url ? el("a", {href: image.url, target: "_blank", rel: "noreferrer"}, "#" + image.id)
                         : el("span", {}, "#" + image.id);
  return [
    el("div", {class: "preview" + (image.dropped ? " dropped" : ""), onclick: () => emit("openViewer")},
       el("img", {src: thumb(image.key), alt: ""})),
    el("div", {class: "meta"}, post, el("span", {}, `${image.w}×${image.h}`), el("span", {}, `${image.kb} KB`),
       el("span", {}, image.rating), el("a", {href: full(image.key), target: "_blank"}, "↗")),
  ];
}

function actions(shown, keys) {
  const kept = shown.filter(image => !image.dropped).length;
  const edited = shown.filter(image => image.edited).length;
  const several = shown.length > 1;
  return el("div", {class: "actions"},
    el("button", {class: "btn " + (kept ? "drop" : "keep"), onclick: () => toggleDrop(keys, false)},
       (kept ? "丢弃" : "恢复") + (several ? ` ${kept || shown.length} 张` : ""), el("kbd", {}, "D")),
    edited ? el("button", {class: "btn", onclick: () => revertTags(keys)},
                "还原 tag" + (several ? ` ${edited} 张` : "")) : null);
}

function postTagRows(shown, keys) {
  const counts = new Map();
  for (const image of shown)
    for (const [category, tags] of Object.entries(image.tags))
      for (const tag of tags) {
        const entry = counts.get(tag);
        if (entry) entry.n++; else counts.set(tag, {category, n: 1});
      }
  let entries = [...counts.entries()];
  if (shown.length > 1) entries.sort((a, b) => b[1].n - a[1].n);
  const hidden = S.expandTags ? 0 : Math.max(0, entries.length - MOST_TAGS_SHOWN);
  if (hidden) entries = entries.slice(0, MOST_TAGS_SHOWN);

  const chip = ([tag, {category, n}]) => {
    const onSome = n < shown.length;
    return el("span", {class: `chip c-${category}` + (onSome ? " partial" : "")},
      el("button", {class: "t", onclick: () => emit("goTo", {step: "images", query: tag})}, human(tag)),
      onSome ? el("span", {class: "n"}, `${n}/${shown.length}`) : null,
      onSome ? el("button", {class: "plus", title: "补到选中的每一张",
                             onclick: () => editTags(keys, addTag(category, tag))}, "+") : null,
      el("button", {class: "x", title: "删除", onclick: () => editTags(keys, removeTag(tag))}, "×"));
  };
  const categories = [...TYPED_CATEGORIES, ...new Set(entries.map(([, entry]) => entry.category))];
  const rows = [...new Set(categories)].map(category => {
    const inCategory = entries.filter(([, entry]) => entry.category === category);
    return inCategory.length ? el("div", {class: `cat c-${category}`}, inCategory.map(chip)) : null;
  });
  const more = hidden ? el("button", {class: "more", onclick: () => { S.expandTags = true; render(); }},
                           `+${hidden}`) : null;
  return [...rows, more];
}

function suggestionRow(shown, keys) {
  const stats = new Map();
  for (const image of shown)
    for (const tag of suggestedTags(image)) {
      const entry = stats.get(tag) ?? {added: 0, rejected: 0, confidence: image.suggested[tag]};
      if (isRejected(image, tag)) entry.rejected++; else entry.added++;
      stats.set(tag, entry);
    }
  if (!stats.size) return [];
  const mostCommonFirst = [...stats.entries()].sort((a, b) => b[1].added - a[1].added);
  const inOrder = shown.length > 1 ? mostCommonFirst : [...stats.entries()];
  const chips = inOrder.map(([tag, {added, rejected, confidence}]) => {
    const allRejected = !added;
    const count = allRejected ? rejected : added;
    return el("span", {class: "chip c-tagger" + (allRejected ? " rejected" : ""),
                       title: shown.length === 1 ? `模型的把握 ${percent(confidence)}` : ""},
      el("button", {class: "t", onclick: () => emit("goTo", {step: "tagger", tag})}, human(tag)),
      shown.length > 1 ? el("span", {class: "n"}, `${count}/${shown.length}`) : null,
      allRejected
        ? el("button", {class: "plus", title: "还是补上", onclick: () => setRejected(keys, [tag], false)}, "↩")
        : el("button", {class: "x", title: "不要这个", onclick: () => setRejected(keys, [tag], true)}, "×"));
  });
  return [el("div", {class: "cat-title"}, "模型补的（点 × 不要）"), el("div", {class: "cat c-tagger"}, chips)];
}

function tagInput(keys) {
  const input = el("input", {placeholder: "+ tag", autocomplete: "off", spellcheck: false});
  const box = el("div", {class: "add"}, input, el("ul", {class: "suggest"}));
  const add = (category, tag) => editTags(keys, addTag(category, tag))
    .then(() => panel.querySelector(".add input")?.focus());
  attachSuggest(input, {
    pick: ({category, tag}) => add(category, tag),
    raw: value => {
      const typed = splitTypedCategory(value.trim().toLowerCase().replace(/\s+/g, "_"));
      if (typed.rest) return add(typed.category || categoryOfTypedTag(typed.rest), typed.rest);
    },
  });
  return box;
}

function render() {
  const keys = selectedInOrder();
  panel.classList.toggle("empty", !keys.length);
  if (!keys.length) {
    panel.replaceChildren(el("div", {html: ICON.grid}));
    return;
  }
  const shown = keys.map(key => images.get(key));
  const typing = panel.contains(document.activeElement) && document.activeElement.closest(".add");
  panel.replaceChildren(...header(shown), actions(shown, keys),
                        el("div", {class: "tags"}, postTagRows(shown, keys), suggestionRow(shown, keys)),
                        tagInput(keys));
  if (typing) panel.querySelector(".add input").focus();
}

on("selectionChanged", render);
on("imagesChanged", render);
