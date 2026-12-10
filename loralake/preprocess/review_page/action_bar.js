import {addTags, excludeKeys, keepKeys, removeTags, setWhiteBg} from "./act.js";
import {$, el} from "./dom.js";
import {clearSelection, invertSelection, selectAll} from "./selector.js";
import {S, images, on, selectedInOrder} from "./store.js";
import {attachSuggest} from "./suggest.js";
import {TYPED_CATEGORIES, canonical, categoryOfTypedTag, splitTypedCategory} from "./tags.js";

const bar = $("actionBar");
let addCategory = "general";

function buildTagBox(placeholder, onSubmit, withCategory = false) {
  const input = el("input", {
    placeholder,
    autocomplete: "off",
    spellcheck: false,
  });
  const submit = () => {
    const raw = input.value.trim();
    if (!raw) return;
    const parts = raw.split(/[,\s]+/).filter(Boolean);
    onSubmit(parts);
    input.value = "";
  };
  let select = null;
  if (withCategory) {
    select = el("select", {
      class: "cat-select",
      title: "Tag 分类",
      onchange: event => { addCategory = event.target.value; },
    }, ...TYPED_CATEGORIES.map(cat =>
      el("option", {value: cat, selected: cat === addCategory}, cat)));
  }
  const box = el("div", {class: "ab-tagbox"},
    select,
    input,
    el("button", {class: "ab-go", onclick: submit}, withCategory ? "+" : "−"),
    el("ul", {class: "suggest"}));

  attachSuggest(input, {
    pick: ({category, tag}) => {
      onSubmit([withCategory ? `${category}:${tag}` : tag]);
      input.value = "";
    },
    raw: value => {
      const parts = value.trim().split(/[,\s]+/).filter(Boolean);
      if (parts.length) onSubmit(parts);
    },
  });
  return box;
}

function render() {
  const keys = selectedInOrder();
  bar.hidden = !keys.length;
  if (!keys.length) {
    bar.replaceChildren();
    return;
  }
  const shown = keys.map(key => images.get(key));
  const keptCount = shown.filter(image => !image.excluded).length;
  const excludedCount = shown.length - keptCount;
  const dedupReason = S.step?.dropsAsDuplicates ? "duplicate" : "";

  const handleBulkAdd = parts => {
    const grouped = new Map();
    for (const part of parts) {
      const typed = splitTypedCategory(canonical(part));
      if (!typed.rest) continue;
      const cat = typed.category || (addCategory !== "general" ? addCategory : categoryOfTypedTag(typed.rest));
      grouped.set(cat, [...(grouped.get(cat) ?? []), typed.rest]);
    }
    for (const [cat, tags] of grouped) addTags(keys, tags, cat);
  };

  const handleBulkRemove = parts => {
    const tags = parts.map(part => splitTypedCategory(canonical(part)).rest).filter(Boolean);
    if (tags.length) removeTags(keys, tags);
  };

  bar.replaceChildren(
    el("div", {class: "ab-group ab-sel"},
      el("span", {class: "ab-count"}, `已选 ${keys.length} 张`),
      el("button", {class: "ab-btn", onclick: selectAll, title: "全选当前视图 (Ctrl+A)"}, "全选"),
      el("button", {class: "ab-btn", onclick: invertSelection, title: "反向选择当前视图"}, "反选"),
      el("button", {class: "ab-btn", onclick: clearSelection, title: "清空选区 (Esc)"}, "清空")),
    el("span", {class: "ab-sep"}),
    el("div", {class: "ab-group"},
      keptCount ? el("button", {
        class: "ab-btn drop",
        onclick: () => excludeKeys(keys, dedupReason),
        title: "从训练中排除选中图片 (D)",
      }, `排除 ${keptCount}`) : null,
      excludedCount ? el("button", {
        class: "ab-btn keep",
        onclick: () => keepKeys(keys),
        title: "保留选中图片（可覆盖 YAML 排除）",
      }, `保留 ${excludedCount}`) : null),
    el("span", {class: "ab-sep"}),
    el("div", {class: "ab-group"},
      buildTagBox("统一加 tag…", handleBulkAdd, true),
      buildTagBox("批量删 tag…", handleBulkRemove, false)),
    el("span", {class: "ab-sep"}),
    el("div", {class: "ab-group"},
      el("span", {class: "ab-label"}, "白底"),
      el("button", {class: "ab-btn", onclick: () => setWhiteBg(keys, "on")}, "开"),
      el("button", {class: "ab-btn", onclick: () => setWhiteBg(keys, "off")}, "关"),
      el("button", {class: "ab-btn", onclick: () => setWhiteBg(keys, "auto")}, "自动")),
  );
}

on("selectionChanged", render);
on("imagesChanged", render);
