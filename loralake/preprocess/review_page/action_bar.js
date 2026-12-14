import {addTags, excludeKeys, keepKeys, removeTags, setQuality, setWhiteBg} from "./act.js";
import {$, el} from "./dom.js";
import {clearStaged, stageKeys, stageVisible, unstageKeys, unstageVisible} from "./selector.js";
import {offerUndo} from "./server.js";
import {DATA, S, emit, finalSamples, images, on, stagedInOrder, stagedVisibleCount} from "./store.js";
import {attachSuggest} from "./suggest.js";
import {TYPED_CATEGORIES, canonical, categoryOfTypedTag, human, splitTypedCategory} from "./tags.js";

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

function buildQualitySelect(keys) {
  const choices = DATA.qualityChoices ?? [];
  if (!choices.length) return null;
  const select = el("select", {
    class: "ab-select",
    title: "批量设置缓冲区图片的质量词",
    onchange: event => {
      const value = event.target.value;
      event.target.value = "";
      if (!value) return;
      if (value === "auto") setQuality(keys, "auto");
      else setQuality(keys, Number(value));
    },
  },
    el("option", {value: ""}, "质量词…"),
    ...choices.map(choice => {
      const label = choice.tags.map(human).join(", ") || choice.raw || "不加词";
      return el("option", {value: String(choice.tier)}, `${choice.tier} · ${label}`);
    }),
    el("option", {value: "0"}, "× 不加质量词"),
    el("option", {value: "auto"}, "↩ 还原模型自动"),
  );
  return el("div", {class: "ab-group"}, select);
}

export function stageVisibleTools() {
  const visibleStaged = stagedVisibleCount();
  const visibleUnstaged = S.visible.length - visibleStaged;
  return [
    el("button", {
      class: "btn",
      disabled: !visibleUnstaged,
      onclick: stageVisible,
      title: "将当前可见图片全部加入缓冲区 (Ctrl+A)",
    }, "加入当前可见", el("b", {}, visibleUnstaged.toLocaleString())),
    visibleStaged ? el("button", {
      class: "btn",
      onclick: unstageVisible,
      title: "从缓冲区移出当前可见图片",
    }, "移出当前可见", el("b", {}, visibleStaged.toLocaleString())) : null,
  ];
}

function render() {
  const keys = stagedInOrder();
  bar.hidden = !keys.length;
  if (!keys.length) {
    bar.replaceChildren();
    return;
  }
  const shown = keys.map(key => images.get(key) ?? finalSamples.get(key)).filter(Boolean);
  const keptCount = shown.filter(item => !item.excluded).length;
  const excludedKeys = shown.filter(item => item.excluded).map(item => item.key);
  const excludedCount = excludedKeys.length;
  const visibleStaged = stagedVisibleCount();
  const excludeReason = S.step?.excludeReason ?? (S.step?.dropsAsDuplicates ? "duplicate" : "");
  const allCropStaged = keys.every(key => !images.has(key) && finalSamples.has(key));
  const bufferStep = allCropStaged ? "final_preview" : "images";
  const viewingBuffer = S.step?.id === bufferStep && S.step.filter === "staged";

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

  const handleClear = () => {
    const previous = clearStaged();
    if (previous.length) {
      offerUndo(`已清空缓冲区（${previous.length} 张）`, () => stageKeys(previous));
    }
  };

  const qualityGroup = buildQualitySelect(keys);
  const stepAction = S.step?.bufferAction?.(keys);

  bar.replaceChildren(
    el("div", {class: "ab-group ab-sel"},
      el("span", {class: "ab-count"}, `缓冲区 ${keys.length} 张`),
      visibleStaged < keys.length
        ? el("span", {class: "ab-sub"}, `当前可见 ${visibleStaged}`)
        : null,
      el("button", {
        class: "ab-btn" + (viewingBuffer ? " active" : ""),
        title: viewingBuffer ? "刷新缓冲区视图" : "查看缓冲区内的全部图片",
        onclick: () => emit("goTo", {step: bufferStep, filter: "staged", query: "", tag: null}),
      }, viewingBuffer ? "刷新缓冲区" : "查看缓冲区"),
      excludedCount
        ? el("button", {
            class: "ab-btn",
            title: "从缓冲区移出已排除的图片",
            onclick: () => unstageKeys(excludedKeys),
          }, `移出已排除 ${excludedCount}`)
        : null,
      el("button", {class: "ab-btn", onclick: handleClear, title: "手动清空缓冲区（可撤销）"}, "清空")),
    el("span", {class: "ab-sep"}),
    el("div", {class: "ab-group"},
      keptCount ? el("button", {
        class: "ab-btn drop",
        onclick: () => excludeKeys(keys, excludeReason),
        title: "排除缓冲区内图片（保留缓冲区以便继续操作）",
      }, `排除 ${keptCount}`) : null,
      excludedCount ? el("button", {
        class: "ab-btn keep",
        onclick: () => keepKeys(keys),
        title: "保留缓冲区内图片（可覆盖 YAML 排除）",
      }, `保留 ${excludedCount}`) : null,
      stepAction),
    el("span", {class: "ab-sep"}),
    el("div", {class: "ab-group"},
      buildTagBox("统一加 tag…", handleBulkAdd, true),
      buildTagBox("批量删 tag…", handleBulkRemove, false)),
    qualityGroup ? el("span", {class: "ab-sep"}) : null,
    qualityGroup,
    el("span", {class: "ab-sep"}),
    el("div", {class: "ab-group"},
      el("span", {class: "ab-label"}, "白底"),
      el("button", {class: "ab-btn", onclick: () => setWhiteBg(keys, "on")}, "开"),
      el("button", {class: "ab-btn", onclick: () => setWhiteBg(keys, "off")}, "关"),
      el("button", {class: "ab-btn", onclick: () => setWhiteBg(keys, "auto")}, "自动")),
  );
}

on("stagedChanged", render);
on("imagesChanged", render);
on("finalPreviewChanged", render);
on("visibleChanged", render);
