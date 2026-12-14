import {addTags, keepKeys, removeTags, setQuality, setWhiteBg, toggleExclude} from "./act.js";
import {$, el, ICON} from "./dom.js";
import {toggleStage} from "./selector.js";
import {DATA, S, emit, finalSamples, images, isExcluded, on, stagedInOrder} from "./store.js";
import {attachSuggest} from "./suggest.js";
import {TYPED_CATEGORIES, canonical, categoryOfTypedTag, human, isRejected, percent,
        qualityTags, splitTypedCategory, suggestedTags} from "./tags.js";
import {finalFull, finalMaskUrl, finalThumb, full, maskUrl, thumb, whyExcluded} from "./tiles.js";

const panel = $("panel");
const MOST_TAGS_SHOWN = 150;
const MOST_THUMBNAILS_STACKED = 8;

function header(shown) {
  if (shown.length > 1) {
    const excluded = shown.filter(isExcluded).length;
    return [
      el("div", {class: "stack"}, shown.slice(0, MOST_THUMBNAILS_STACKED).map(image =>
        el("img", {
          src: image.isCropSample ? finalThumb(image.sample) : thumb(image.key),
          class: image.excluded ? "dropped" : "",
          alt: "",
        }))),
      el("div", {class: "meta"}, el("span", {class: "count"}, `${shown.length} 张`),
         excluded ? el("span", {}, `已排除 ${excluded}`) : null),
    ];
  }
  const [image] = shown;
  const post = image.url ? el("a", {href: image.url, target: "_blank", rel: "noreferrer"}, "#" + image.id)
                         : el("span", {}, "#" + image.id);
  const showMask = S.showMasks && image.hasMask;
  return [
    el("div", {class: "preview" + (image.excluded ? " dropped" : ""), onclick: () => emit("openViewer")},
       el("img", {class: "photo", src: thumb(image.key), alt: ""}),
       showMask ? el("img", {class: "mask-overlay", src: maskUrl(image.key), alt: ""}) : null,
       el("kbd", {}, "空格")),
    el("div", {class: "meta"}, post, el("span", {}, `${image.w}×${image.h}`), el("span", {}, `${image.kb} KB`),
       el("span", {}, image.rating), el("a", {href: full(image.key), target: "_blank"}, "↗")),
  ];
}

function exclusionBanner(shown, keys) {
  const excludedImages = shown.filter(isExcluded);
  if (!excludedImages.length) return null;
  const reasons = [...new Set(excludedImages.flatMap(image => image.excludedReasons ?? []))];
  return el("div", {class: "excl-banner"},
    el("span", {}, reasons.length ? `已排除：${reasons.map(human).join(" · ")}` : "已排除"),
    el("button", {class: "q-act", onclick: () => keepKeys(keys)}, "保留"));
}

function actions(shown, keys, isBufferMode) {
  const kept = shown.filter(image => !image.excluded).length;
  const several = shown.length > 1;
  const excludeReason = S.step?.excludeReason ?? (S.step?.dropsAsDuplicates ? "duplicate" : "");
  const singleKey = !isBufferMode && keys.length === 1 ? keys[0] : null;
  const staged = singleKey ? S.staged.has(singleKey) : false;
  return el("div", {class: "actions"},
    singleKey ? el("button", {
      class: "btn stage-panel-btn" + (staged ? " on" : ""),
      title: staged ? "移出缓冲区 (S)" : "加入缓冲区 (S)",
      onclick: () => toggleStage(singleKey),
    }, staged ? "✓ 已暂存" : "+ 缓冲区", el("kbd", {}, "S")) : null,
    el("button", {
      class: "btn " + (kept ? "drop" : "keep"),
      onclick: () => toggleExclude(keys, false, excludeReason),
    }, (kept ? "排除" : "保留") + (several ? ` ${kept || shown.length} 张` : ""), !isBufferMode ? el("kbd", {}, "D") : null),
    S.step?.panelAction?.(keys));
}

function whiteBgRow(shown, keys) {
  const single = shown.length === 1 ? shown[0] : null;
  const onCount = shown.filter(image => image.whiteBg).length;
  const overriddenCount = shown.filter(image => image.whiteBgOverride !== null).length;
  let statusText = `${onCount}/${shown.length} 张启用`;
  if (single) {
    if (single.whiteBgOverride === true) statusText = "手动开启";
    else if (single.whiteBgOverride === false) statusText = "手动关闭";
    else if (single.hasTransparentBg) statusText = "透明通道（自动）";
    else if (single.whiteBgDetected) statusText = "模型检出（自动）";
    else statusText = "非白底";
  }
  const allOn = shown.every(image => image.whiteBgOverride === true);
  const allOff = shown.every(image => image.whiteBgOverride === false);
  const allAuto = shown.every(image => image.whiteBgOverride === null);

  return el("div", {class: "cat whitebg-box"},
    el("div", {class: "quality-head"},
      el("span", {class: "q-title"}, "白底加权",
         el("span", {class: "wb-status" + (onCount ? " on" : "")}, statusText),
         overriddenCount ? el("span", {class: "q-edited"}, single ? "已覆盖" : `覆盖 ${overriddenCount}`) : null),
      el("span", {class: "q-actions"},
        el("button", {class: "q-act" + (allOn ? " on" : ""), onclick: () => setWhiteBg(keys, "on")}, "开"),
        el("button", {class: "q-act" + (allOff ? " on" : ""), onclick: () => setWhiteBg(keys, "off")}, "关"),
        el("button", {class: "q-act" + (allAuto ? " on" : ""), onclick: () => setWhiteBg(keys, "auto")}, "自动"))));
}

function qualityRow(shown, keys) {
  const choices = DATA.qualityChoices ?? [];
  const hasPresent = shown.some(image => qualityTags(image).length > 0);
  if (!choices.length && !hasPresent) return null;

  const single = shown.length === 1 ? shown[0] : null;
  const editedCount = shown.filter(image => image.qualityEdited).length;
  const hasAnyRaw = shown.some(image => Boolean(image.qualityRaw));
  const allCleared = shown.every(image => image.qualityTier === 0);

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
        onclick: () => setQuality(keys, "auto"),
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
    const shortcut = choice.tier <= 9 ? String(choice.tier) : "";
    return el("button", {
      class: "q-choice" + (allOn ? " on" : someOn ? " partial" : "") + (wasDefault ? " was" : ""),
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
  for (const image of shown) {
    for (const [category, tags] of Object.entries(image.tags)) {
      for (const tag of tags) {
        const entry = counts.get(tag);
        if (entry) entry.n++; else counts.set(tag, {category, n: 1});
      }
    }
  }
  let entries = [...counts.entries()];
  if (shown.length > 1) entries.sort((a, b) => b[1].n - a[1].n);
  const excludedSet = new Set(shown.flatMap(image => image.excludedReasons ?? []));
  entries.sort((a, b) => excludedSet.has(b[0]) - excludedSet.has(a[0]));
  const hidden = S.expandTags ? 0 : Math.max(0, entries.length - MOST_TAGS_SHOWN);
  if (hidden) entries = entries.slice(0, MOST_TAGS_SHOWN);

  const chip = ([tag, {category, n}]) => {
    const onSome = n < shown.length;
    const marked = excludedSet.has(tag) ? " excluding" : "";
    return el("span", {class: `chip c-${category}` + (onSome ? " partial" : "") + marked},
      el("button", {class: "t", onclick: () => emit("goTo", {step: "images", tag})}, human(tag)),
      onSome ? el("span", {class: "n"}, `${n}/${shown.length}`) : null,
      onSome ? el("button", {class: "plus", title: "补到选中的每一张",
                             onclick: () => addTags(keys, [tag], category)}, "+") : null,
      el("button", {class: "x", title: "删除", onclick: () => removeTags(keys, [tag])}, "×"));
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
  for (const image of shown) {
    for (const tag of suggestedTags(image)) {
      const entry = stats.get(tag) ?? {added: 0, rejected: 0, confidence: image.suggested[tag]};
      if (isRejected(image, tag)) entry.rejected++; else entry.added++;
      stats.set(tag, entry);
    }
  }
  if (!stats.size) return [];
  const excludedSet = new Set(shown.flatMap(image => image.excludedReasons ?? []));
  const mostCommonFirst = [...stats.entries()].sort((a, b) => b[1].added - a[1].added);
  const inOrder = shown.length > 1 ? mostCommonFirst : [...stats.entries()];
  const chips = inOrder.map(([tag, {added, rejected, confidence}]) => {
    const allRejected = !added;
    const count = allRejected ? rejected : added;
    return el("span", {class: "chip c-tagger" + (allRejected ? " rejected" : excludedSet.has(tag) ? " excluding" : ""),
                       title: shown.length === 1 ? `模型的把握 ${percent(confidence)}` : ""},
      el("button", {class: "t", onclick: () => emit("goTo", {step: "tagger", tag})}, human(tag)),
      shown.length > 1 ? el("span", {class: "n"}, `${count}/${shown.length}`) : null,
      allRejected
        ? el("button", {class: "plus", title: "恢复补标", onclick: () => addTags(keys, [tag], "general")}, "↩")
        : el("button", {class: "x", title: "不要这个", onclick: () => removeTags(keys, [tag])}, "×"));
  });
  return [el("div", {class: "cat c-tagger", title: "模型补的"}, chips)];
}

function compiledPreview(shown) {
  if (shown.length !== 1 || !shown[0].compiled) return null;
  const {fixed, shufflable, protected: prot, hasLossMask} = shown[0].compiled;
  const protSet = new Set(prot);
  return el("div", {class: "compiled-box"},
    el("button", {
      class: "compiled-toggle",
      onclick: () => { S.showCompiled = !S.showCompiled; render(); },
    },
      el("span", {}, `${S.showCompiled ? "▾" : "▸"} 训练 Caption 预览`),
      el("span", {class: "compiled-meta"},
         `前缀 ${fixed.length} · 保护 ${prot.length} · 可打乱 ${shufflable.length}`
         + (hasLossMask ? " · 软Mask" : ""))),
    S.showCompiled ? el("div", {class: "compiled-body"},
      fixed.length ? el("div", {class: "compiled-sec"},
        el("span", {class: "compiled-lbl"}, "固定前缀"),
        el("div", {class: "compiled-chips"}, fixed.map(tag => el("span", {class: "c-chip fixed"}, tag)))) : null,
      shufflable.length ? el("div", {class: "compiled-sec"},
        el("span", {class: "compiled-lbl"}, "可打乱（高亮为防丢弃锚点）"),
        el("div", {class: "compiled-chips"}, shufflable.map(tag =>
          el("span", {class: "c-chip" + (protSet.has(tag) ? " prot" : "")}, tag)))) : null) : null);
}

function tagInput(keys) {
  const input = el("input", {placeholder: "+ tag（支持 character:name 或逗号分隔）", autocomplete: "off", spellcheck: false});
  const box = el("div", {class: "add"}, input, el("ul", {class: "suggest"}));
  const add = (category, tag) => addTags(keys, [tag], category)
    .then(() => panel.querySelector(".add input")?.focus());
  attachSuggest(input, {
    pick: ({category, tag}) => add(category, tag),
    raw: value => {
      for (const rawPart of value.split(",")) {
        const typed = splitTypedCategory(canonical(rawPart));
        if (typed.rest) add(typed.category || categoryOfTypedTag(typed.rest), typed.rest);
      }
    },
  });
  return box;
}

function panelModeTabs(hasFocus, stagedCount) {
  if (!hasFocus || !stagedCount) return null;
  return el("div", {class: "panel-tabs seg"},
    el("button", {
      class: S.panelMode === "focus" ? "on" : "",
      onclick: () => { S.panelMode = "focus"; S.expandTags = false; render(); },
    }, "当前图"),
    el("button", {
      class: S.panelMode === "staged" ? "on" : "",
      onclick: () => { S.panelMode = "staged"; S.expandTags = false; render(); },
    }, "缓冲区", el("b", {}, stagedCount.toLocaleString())));
}

function finalPanelContent(sample, hasFocus, stagedCount) {
  const transformed = sample.logoCropped || sample.logoInpainted || sample.isSubjectCrop;
  const staged = S.staged.has(sample.key);
  const excluded = Boolean(sample.excluded);
  const showMask = S.showMasks && !S.compareOriginal && sample.hasLossMask;
  const post = sample.url
    ? el("a", {href: sample.url, target: "_blank", rel: "noreferrer"}, "#" + sample.id)
    : el("span", {}, "#" + sample.id);
  const dimsChanged = sample.w !== sample.origW || sample.h !== sample.origH;
  const pills = [
    sample.isSubjectCrop ? ["主体裁切", "accent"] : null,
    sample.logoCropped ? ["Logo 裁切", "accent"] : null,
    sample.logoInpainted ? ["LaMa 修补", "accent"] : null,
    sample.hasLogoMask ? ["Logo 损失 Mask", "warn"] : null,
    sample.whiteBg ? ["白底软 Mask", "teal"] : null,
  ].filter(Boolean);
  const protSet = new Set(sample.protected);

  const copyBtn = el("button", {
    class: "q-act",
    onclick: () => {
      navigator.clipboard?.writeText(sample.caption);
      copyBtn.textContent = "已复制";
      setTimeout(() => { copyBtn.textContent = "复制"; }, 1200);
    },
  }, "复制");

  return [
    panelModeTabs(hasFocus, stagedCount),
    el("div", {class: "preview" + (excluded ? " dropped" : ""), onclick: () => emit("openViewer")},
      el("img", {class: "photo", src: S.compareOriginal ? thumb(sample.parentKey) : finalThumb(sample), alt: ""}),
      showMask ? el("img", {class: "mask-overlay", src: finalMaskUrl(sample), alt: ""}) : null,
      el("kbd", {}, S.compareOriginal && transformed ? "原图" : "空格")),
    el("div", {class: "meta"},
      post,
      el("span", {}, `${sample.w}×${sample.h}` + (dimsChanged ? ` (原 ${sample.origW}×${sample.origH})` : "")),
      sample.bucketSize ? el("span", {}, `分桶 ${sample.bucketSize}`) : null,
      el("a", {href: finalFull(sample), target: "_blank", title: "打开完整最终训练图"}, "↗")),
    pills.length
      ? el("div", {class: "final-pills"}, pills.map(([label, kind]) => el("span", {class: `f-pill ${kind}`}, label)))
      : null,
    excluded
      ? el("div", {class: "excl-banner"},
          el("span", {}, sample.isSubjectCrop ? "已排除此裁切子图（原图未受影响）" : "已排除原图（裁切子图仍保留）"),
          el("button", {class: "q-act", onclick: () => keepKeys([sample.key])}, "恢复"))
      : null,
    el("div", {class: "actions"},
      el("button", {
        class: "btn stage-panel-btn" + (staged ? " on" : ""),
        title: staged ? "移出缓冲区 (S)" : "加入缓冲区 (S)",
        onclick: () => toggleStage(sample.key),
      }, staged ? "✓ 已暂存" : "+ 缓冲区", el("kbd", {}, "S")),
      transformed ? el("button", {
        class: "btn" + (S.compareOriginal ? " active-toggle" : ""),
        title: "切换原图与最终图对比 (O)",
        onclick: () => {
          S.compareOriginal = !S.compareOriginal;
          emit("compareToggled");
        },
      }, S.compareOriginal ? "看最终图" : "对比原图", el("kbd", {}, "O")) : null,
      el("button", {
        class: "btn",
        title: "跳转到图片页查看/编辑原图",
        onclick: () => emit("goTo", {step: "images", filter: "all", query: "", tag: null, focus: sample.parentKey}),
      }, sample.isSubjectCrop ? "查看原图" : "编辑原图"),
      el("button", {
        class: "btn " + (excluded ? "keep" : "drop"),
        title: excluded
          ? (sample.isSubjectCrop ? "恢复此子图 (D)" : "恢复此原图 (D)")
          : (sample.isSubjectCrop ? "仅排除此裁切子图（保留原图） (D)" : "排除此图（保留其裁切子图） (D)"),
        onclick: () => toggleExclude([sample.key], false, "final"),
      }, excluded
        ? (sample.isSubjectCrop ? "恢复子图" : "恢复原图")
        : (sample.isSubjectCrop ? "排除子图" : "排除此图"), el("kbd", {}, "D"))),
    el("div", {class: "final-caption-card"},
      el("div", {class: "final-caption-head"},
        el("span", {}, "最终训练 Caption"),
        el("span", {class: "compiled-meta"},
          `前缀 ${sample.fixed.length} · 保护 ${sample.protected.length} · 可打乱 ${sample.shufflable.length}`),
        copyBtn),
      el("div", {class: "final-caption-text"}, sample.caption || "（空）"),
      el("div", {class: "compiled-body"},
        sample.fixed.length ? el("div", {class: "compiled-sec"},
          el("span", {class: "compiled-lbl"}, "固定前缀"),
          el("div", {class: "compiled-chips"}, sample.fixed.map(tag => el("span", {class: "c-chip fixed"}, tag)))) : null,
        sample.shufflable.length ? el("div", {class: "compiled-sec"},
          el("span", {class: "compiled-lbl"}, "可打乱（高亮为防丢弃锚点）"),
          el("div", {class: "compiled-chips"}, sample.shufflable.map(tag =>
            el("span", {class: "c-chip" + (protSet.has(tag) ? " prot" : "")}, tag)))) : null)),
  ];
}

function panelItemForKey(key) {
  const image = images.get(key);
  if (image) return image;
  const sample = finalSamples.get(key);
  if (!sample) return null;
  return {
    key: sample.key,
    id: sample.id,
    url: sample.url,
    w: sample.w,
    h: sample.h,
    kb: 0,
    rating: "",
    tags: {},
    edited: false,
    suggested: null,
    rejected: [],
    excluded: Boolean(sample.excluded),
    excludedReasons: sample.excluded ? ["manual"] : [],
    quality: [],
    qualityTier: null,
    qualityDefaultTier: null,
    qualityRaw: null,
    qualityDefault: null,
    qualityEdited: false,
    qualityScore: null,
    whiteBg: sample.whiteBg,
    whiteBgDetected: false,
    whiteBgOverride: null,
    hasTransparentBg: false,
    hasMask: sample.hasLossMask,
    compiled: null,
    isCropSample: true,
    sample,
  };
}

function render() {
  const inFinal = S.step?.id === "final_preview";
  const finalSample = inFinal && S.focus ? finalSamples.get(S.focus) : null;
  const hasFocus = Boolean(finalSample || (S.focus && images.has(S.focus)));
  const stagedKeys = stagedInOrder();
  const isBufferMode = Boolean(stagedKeys.length) && (!hasFocus || S.panelMode === "staged");
  if (finalSample && !isBufferMode) {
    panel.classList.toggle("empty", false);
    panel.replaceChildren(...finalPanelContent(finalSample, hasFocus, stagedKeys.length));
    return;
  }
  const keys = isBufferMode ? stagedKeys : (S.focus && images.has(S.focus)) ? [S.focus] : [];
  if (keys.length === 1 && !images.has(keys[0]) && finalSamples.has(keys[0])) {
    panel.classList.toggle("empty", false);
    panel.replaceChildren(...finalPanelContent(finalSamples.get(keys[0]), hasFocus, stagedKeys.length));
    return;
  }
  const shown = keys.map(panelItemForKey).filter(Boolean);
  panel.classList.toggle("empty", !shown.length);
  if (!shown.length) {
    panel.replaceChildren(el("div", {html: ICON.grid}));
    return;
  }
  const activeKeys = shown.map(item => item.key);
  const typing = panel.contains(document.activeElement) && document.activeElement.closest(".add");
  panel.replaceChildren(
    panelModeTabs(hasFocus, stagedKeys.length),
    isBufferMode ? el("div", {class: "staged-banner"}, `缓冲区批量检视（${activeKeys.length} 张）`) : null,
    ...header(shown),
    exclusionBanner(shown, activeKeys),
    actions(shown, activeKeys, isBufferMode),
    el("div", {class: "tags"},
      whiteBgRow(shown, activeKeys),
      qualityRow(shown, activeKeys),
      postTagRows(shown, activeKeys),
      suggestionRow(shown, activeKeys)),
    tagInput(activeKeys),
    compiledPreview(shown),
  );
  if (typing) panel.querySelector(".add input").focus();
}

on("focusChanged", render);
on("stagedChanged", render);
on("imagesChanged", render);
on("finalPreviewChanged", render);
on("masksToggled", render);
on("compareToggled", render);
