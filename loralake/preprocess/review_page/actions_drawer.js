import {clearActions, removeAction, runCommand} from "./act.js";
import {$, el} from "./dom.js";
import {DATA, S, emit, on} from "./store.js";

const drawer = $("actionsDrawer");

function actionRow(entry, isPreset) {
  return el("div", {class: "act-row" + (isPreset ? " preset" : "")},
    el("span", {class: "act-badge"}, isPreset ? `P${entry.index + 1}` : `#${entry.index + 1}`),
    el("code", {class: "act-cmd", title: entry.command}, entry.displayCommand || entry.command),
    el("span", {class: "act-stat"}, entry.summary),
    isPreset ? null : el("button", {
      class: "act-del",
      title: "移除此指令",
      onclick: () => removeAction(entry.index),
    }, "×"));
}

export function openDrawerWithDraft(command) {
  S.drawerOpen = true;
  S.draftCommand = command;
  render();
  const input = drawer.querySelector(".cmd-input");
  if (input) {
    input.focus();
    input.select();
  }
}

export function toggleDrawer() {
  S.drawerOpen = !S.drawerOpen;
  render();
}

function render() {
  const {preset = [], review = [], canUndo = false, canRedo = false} = DATA.actions ?? {};
  $("undoBtn").disabled = !canUndo;
  $("redoBtn").disabled = !canRedo;
  $("actionCount").textContent = String(preset.length + review.length);
  $("drawerBtn").classList.toggle("on", S.drawerOpen);

  drawer.hidden = !S.drawerOpen;
  if (!S.drawerOpen) {
    drawer.replaceChildren();
    return;
  }

  const input = el("input", {
    class: "cmd-input",
    value: S.draftCommand,
    placeholder: "输入 CLI 指令，例如: add-tag elaina_hat --tag-all 1girl,witch_hat",
    autocomplete: "off",
    spellcheck: false,
    oninput: event => { S.draftCommand = event.target.value; },
    onkeydown: event => {
      if (event.key === "Enter") {
        event.preventDefault();
        execute();
      } else if (event.key === "Escape") {
        event.stopPropagation();
        S.drawerOpen = false;
        render();
      }
    },
  });

  const execute = async () => {
    const cmd = input.value.trim();
    if (!cmd) return;
    await runCommand(cmd, `已执行: ${cmd}`);
    S.draftCommand = "";
    emit("viewChanged");
    render();
  };

  drawer.replaceChildren(
    el("div", {class: "drawer-cols"},
      el("div", {class: "drawer-col"},
        el("div", {class: "drawer-head"}, el("span", {}, `YAML 预设指令（${preset.length}，启动时自动执行）`)),
        preset.length
          ? el("div", {class: "act-list"}, preset.map(entry => actionRow(entry, true)))
          : el("div", {class: "act-empty"}, "预设中未配置 preprocess.actions")),
      el("div", {class: "drawer-col"},
        el("div", {class: "drawer-head"},
          el("span", {}, `数据集指令（review.json · ${review.length}）`),
          review.length ? el("button", {class: "q-act", onclick: () => clearActions()}, "清空全部") : null),
        review.length
          ? el("div", {class: "act-list"}, review.map(entry => actionRow(entry, false)))
          : el("div", {class: "act-empty"}, "尚无数据集指令（在页面选图操作或下方直接输入指令）"))),
    el("div", {class: "drawer-run"},
      input,
      el("button", {class: "btn keep run-btn", onclick: execute}, "执行指令")),
  );
}

on("actionsChanged", render);
on("viewChanged", render);
export {render as renderActionsHeader};
