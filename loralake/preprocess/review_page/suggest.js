import {el} from "./dom.js";
import {categoryOfTypedTag, human, splitTypedCategory, tagIndex} from "./tags.js";

const MAX_SUGGESTIONS = 10;

export function attachSuggest(input, {pick, raw, token = value => value, keepText = false}) {
  const list = input.parentElement.querySelector(".suggest");
  let items = [];
  let active = -1;
  const close = () => { list.replaceChildren(); items = []; active = -1; };
  const paint = () => [...list.children].forEach((item, index) => item.classList.toggle("on", index === active));
  const choose = item => { close(); pick(item); };

  input.addEventListener("input", () => {
    const typed = splitTypedCategory(token(input.value).toLowerCase().replace(/\s+/g, "_"));
    if (!typed.rest) return close();
    const found = [];
    for (const [tag, entry] of tagIndex) {
      const at = tag.indexOf(typed.rest);
      if (at >= 0) found.push({tag, n: entry.n, startsWithIt: at === 0});
    }
    found.sort((a, b) => b.startsWithIt - a.startsWithIt || b.n - a.n);
    items = found.slice(0, MAX_SUGGESTIONS).map(({tag, n}) => ({
      tag, n,
      category: typed.category || categoryOfTypedTag(tag),
      color: typed.category || tagIndex.get(tag)?.category || "general",
    }));
    active = -1;
    list.replaceChildren(...items.map(item => el("li", {
      class: `c-${item.color}`, onmousedown: event => { event.preventDefault(); choose(item); },
    }, el("span", {}, human(item.tag)), el("small", {}, item.n))));
  });

  input.addEventListener("keydown", event => {
    const stepping = {ArrowDown: 1, ArrowUp: -1}[event.key];
    if (stepping && items.length) {
      active = (active + stepping + items.length) % items.length;
      paint();
      event.preventDefault();
    } else if ((event.key === "Enter" || event.key === "Tab") && active >= 0) {
      event.preventDefault();
      choose(items[active]);
    } else if (event.key === "Enter") {
      event.preventDefault();
      close();
      raw?.(input.value);
      if (!keepText) input.value = "";
    } else if (event.key === "Escape") {
      if (items.length) close(); else input.blur();
      event.stopPropagation();
    }
  });
  input.addEventListener("blur", () => setTimeout(close, 100));
}
