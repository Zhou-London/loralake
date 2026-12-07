import {addTag, editTags, removeTag, revertTags, setQuality, setRejected, toggleDrop} from "./actions.js";
import {$, el, ICON} from "./dom.js";
import {DATA, S, emit, images, isExcluded, on, selectedInOrder} from "./state.js";
import {attachSuggest} from "./suggest.js";
import {TYPED_CATEGORIES, canonical, categoryOfTypedTag, human, isPattern, isRejected, percent,
        qualityTags, splitTypedCategory, suggestedTags} from "./tags.js";
import {full, thumb} from "./tiles.js";

const panel = $("panel");
const MOST_TAGS_SHOWN = 150;
const MOST_THUMBNAILS_STACKED = 8;

function header(shown) {
  if (shown.length > 1) {
    const excluded = shown.filter(isExcluded).length;
    const dropped = shown.filter(image => image.dropped && !isExcluded(image)).length;
    return [
      el("div", {class: "stack"}, shown.slice(0, MOST_THUMBNAILS_STACKED).map(image =>
        el("img", {src: thumb(image.key), class: image.dropped ? "dropped" : "", alt: ""}))),
      el("div", {class: "meta"}, el("span", {class: "count"}, `${shown.length} 张`),
         dropped ? el("span", {}, `丢弃 ${dropped}`) : null, excluded ? el("span", {}, `已排除 ${excluded}`) : null),
    ];
  }
  const [image] = shown;
  const post = image.url ? el("a", {href: image.url, target: "_blank", rel: "noreferrer"}, "#" + image.id)
                         : el("span", {}, "#" + image.id);
  return [
    el("div", {class: "preview" + (image.dropped ? " dropped" : ""), onclick: () => emit("openViewer")},
       el("img", {src: thumb(image.key), alt: ""}), el("kbd", {}, "空格")),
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
    S.step.panelAction?.(keys),
    edited ? el("button", {class: "btn", onclick: () => revertTags(keys)},
                "还原 tag" + (several ? ` ${edited} 张` : "")) : null);
}

function missingTagRow(shown) {
  const lacking = new Map();
  for (const image of shown)
    for (const tag of image.missing) lacking.set(tag, [...(lacking.get(tag) ?? []), image.key]);
  // 选中的图里有的带这个 tag 时，它已经在下面列着、带着「+」
  const onNoneOfThem = [...lacking.entries()].filter(([, keys]) => keys.length === shown.length);
  if (!onNoneOfThem.length) return null;
  return el("div", {class: "cat missing"}, onNoneOfThem.map(([tag, keys]) =>
    el("button", {class: "chip ghost", disabled: isPattern(tag),
                  onclick: () => editTags(keys, addTag(categoryOfTypedTag(tag), tag))}, "+ " + human(tag))));
}

function qualityRow(shown, keys) {
  const choices = DATA.qualityChoices ?? [];
  const hasPresent = shown.some(image => qualityTags(image).length > 0);
  if (!choices.length && !hasPresent) return null;

  const single = shown.length === 1 ? shown[0] : null;
  const editedCount = shown.filter(image => image.qualityEdited).length;
  const hasAnyRaw = shown.some(image => Boolean(image.qualityRaw));
  const allCleared = shown.every(image => image.qualityTier === 0);
  const excluding = new Set(shown.flatMap(image => image.excluded));
  const required = new Set(shown.flatMap(image => image.missing));

  const titleText = single && single.qualityScore != null
    ? `美学评分 ${single.qualityScore.toFixed(3)}`
    : "美学质量词";
  const editedBadge = editedCount
    ? el("span", {
        class: "q-edited",
        title: single ? (single.qualityDefault ? `模型原判：${single.qualityDefault}` : "模型未打分") : "",
      }, single ? "已改" : `已改 ${editedCount}`)
    : null;
  const revertBtn = editedCount
    ? el("button", {
        class: "q-act",
        title: single ? `还原为模型打分（${single.qualityDefault || "不加"}） [0]` : "还原为模型打分 [0]",
        onclick: () => setQuality(keys, null),
      }, "↩ 还原")
    : null;
  const clearBtn = choices.length && (hasAnyRaw || allCleared)
    ? el("button", {
        class: "q-act" + (allCleared ? " on" : ""),
        title: "这张图不加质量词",
        onclick: () => setQuality(keys, 0),
      }, allCleared ? "不加" : "× 不加")
    : null;

  const buttons = choices.map(choice => {
    const label = choice.tags.map(human).join(", ") || choice.raw || "不加词";
    const n = shown.filter(image => image.qualityTier === choice.tier).length;
    const allOn = n === shown.length;
    const someOn = n > 0 && n < shown.length;
    const wasDefault = Boolean(single?.qualityEdited && single.qualityDefaultTier === choice.tier);
    const isExcl = choice.tags.some(tag => excluding.has(tag));
    const isReq = choice.tags.some(tag => required.has(tag));
    const shortcut = choice.tier <= 9 ? String(choice.tier) : "";
    return el("button", {
      class: "q-choice"
        + (allOn ? " on" : someOn ? " partial" : "")
        + (wasDefault ? " was" : "")
        + (isExcl && (allOn || someOn) ? " excluding" : isReq ? " required" : ""),
      title: [
        choice.range ? `分数 ${choice.range}` : "",
        wasDefault ? "模型原判" : "",
        shortcut ? `快捷键 ${shortcut}` : "",
      ].filter(Boolean).join(" · "),
      onclick: () => setQuality(keys, choice.tier),
    },
      shortcut ? el("kbd", {}, shortcut) : null,
      el("span", {class: "t"}, label),
      shown.length > 1 && n > 0 ? el("span", {class: "n"}, `${n}/${shown.length}`) : null);
  });

  return el("div", {class: "cat c-quality quality-box"},
    el("div", {class: "quality-head"},
      el("span", {class: "q-title"}, titleText, editedBadge),
      el("span", {class: "q-actions"}, revertBtn, clearBtn)),
    el("div", {class: "quality-choices"}, buttons));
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
  const excluding = new Set(shown.flatMap(image => image.excluded));
  const required = new Set(shown.flatMap(image => image.missing));
  entries.sort((a, b) => excluding.has(b[0]) - excluding.has(a[0]));
  const hidden = S.expandTags ? 0 : Math.max(0, entries.length - MOST_TAGS_SHOWN);
  if (hidden) entries = entries.slice(0, MOST_TAGS_SHOWN);

  const chip = ([tag, {category, n}]) => {
    const onSome = n < shown.length;
    const marked = excluding.has(tag) ? " excluding" : required.has(tag) ? " required" : "";
    return el("span", {class: `chip c-${category}` + (onSome ? " partial" : "") + marked},
      el("button", {class: "t", onclick: () => emit("goTo", {step: "images", tag})}, human(tag)),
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
  const excluding = new Set(shown.flatMap(image => image.excluded));
  const mostCommonFirst = [...stats.entries()].sort((a, b) => b[1].added - a[1].added);
  const inOrder = shown.length > 1 ? mostCommonFirst : [...stats.entries()];
  const chips = inOrder.map(([tag, {added, rejected, confidence}]) => {
    const allRejected = !added;
    const count = allRejected ? rejected : added;
    return el("span", {class: "chip c-tagger" + (allRejected ? " rejected" : excluding.has(tag) ? " excluding" : ""),
                       title: shown.length === 1 ? `模型的把握 ${percent(confidence)}` : ""},
      el("button", {class: "t", onclick: () => emit("goTo", {step: "tagger", tag})}, human(tag)),
      shown.length > 1 ? el("span", {class: "n"}, `${count}/${shown.length}`) : null,
      allRejected
        ? el("button", {class: "plus", title: "还是补上", onclick: () => setRejected(keys, [tag], false)}, "↩")
        : el("button", {class: "x", title: "不要这个", onclick: () => setRejected(keys, [tag], true)}, "×"));
  });
  return [el("div", {class: "cat c-tagger", title: "模型补的"}, chips)];
}

function tagInput(keys) {
  const input = el("input", {placeholder: "+ tag", autocomplete: "off", spellcheck: false});
  const box = el("div", {class: "add"}, input, el("ul", {class: "suggest"}));
  const add = (category, tag) => editTags(keys, addTag(category, tag))
    .then(() => panel.querySelector(".add input")?.focus());
  attachSuggest(input, {
    pick: ({category, tag}) => add(category, tag),
    raw: value => {
      const typed = splitTypedCategory(canonical(value));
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
                        el("div", {class: "tags"}, missingTagRow(shown), qualityRow(shown, keys),
                           postTagRows(shown, keys), suggestionRow(shown, keys)),
                        tagInput(keys));
  if (typing) panel.querySelector(".add input").focus();
}

on("selectionChanged", render);
on("imagesChanged", render);
