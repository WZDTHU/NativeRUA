/* Section navigation, episode and ablation tabs, media, and copy controls. */
(() => {
  "use strict";

  function revealInStrip(strip, item) {
    const stripRect = strip.getBoundingClientRect();
    const itemRect = item.getBoundingClientRect();
    const edge = 4;
    if (itemRect.left < stripRect.left + edge) {
      strip.scrollLeft += itemRect.left - stripRect.left - edge;
    } else if (itemRect.right > stripRect.right - edge) {
      strip.scrollLeft += itemRect.right - stripRect.right + edge;
    }
  }

  const toc = document.querySelector(".toc");
  const strip = toc.querySelector(".toc-inner");
  const destinations = [...strip.querySelectorAll("a")].map((link) => ({
    link,
    section: document.getElementById(link.hash.slice(1)),
  }));
  let currentLink;
  let frame = 0;

  function updateToc() {
    frame = 0;
    const readingLine = toc.offsetHeight + 80;
    const atPageEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
    const visible = destinations.filter(({section}) => section.getBoundingClientRect().top <= readingLine);
    const {link} = (atPageEnd ? destinations.at(-1) : visible.at(-1)) ?? destinations[0];
    if (link !== currentLink) {
      currentLink?.removeAttribute("aria-current");
      link.setAttribute("aria-current", "location");
      currentLink = link;
      revealInStrip(strip, link);
    }
  }

  function requestTocUpdate() {
    if (!frame) frame = requestAnimationFrame(updateToc);
  }

  window.addEventListener("scroll", requestTocUpdate, {passive: true});
  window.addEventListener("resize", requestTocUpdate);
  window.addEventListener("hashchange", requestTocUpdate);
  window.addEventListener("load", requestTocUpdate);
  updateToc();

  document.querySelectorAll("[data-tab-group]").forEach((group) => {
    const name = group.dataset.tabGroup;
    const tabs = [...group.querySelectorAll("[role='tab']")];
    const panels = tabs.map((tab) => document.getElementById(tab.getAttribute("aria-controls")));
    const statuses = [...document.querySelectorAll('[data-tab-status="' + name + '"]')];
    const previous = [...document.querySelectorAll('[data-tab-prev="' + name + '"]')];
    const next = [...document.querySelectorAll('[data-tab-next="' + name + '"]')];
    let selected = tabs.findIndex((tab) => tab.getAttribute("aria-selected") === "true");

    function select(index) {
      if (index < 0 || index >= tabs.length) return;
      selected = index;
      tabs.forEach((tab, i) => {
        const active = i === selected;
        tab.setAttribute("aria-selected", String(active));
        tab.tabIndex = active ? 0 : -1;
        panels[i].hidden = !active;
      });
      previous.forEach((button) => { button.disabled = selected === 0; });
      next.forEach((button) => { button.disabled = selected === tabs.length - 1; });
      statuses.forEach((status) => {
        status.textContent = "Turn " + (selected + 1) + " of " + tabs.length;
      });
      revealInStrip(group, tabs[selected]);
      requestTocUpdate();
    }

    tabs.forEach((tab, i) => tab.addEventListener("click", () => select(i)));

    group.addEventListener("keydown", (event) => {
      const keys = {
        ArrowLeft: (selected + tabs.length - 1) % tabs.length,
        ArrowRight: (selected + 1) % tabs.length,
        Home: 0,
        End: tabs.length - 1,
      };
      if (!Object.hasOwn(keys, event.key)) return;
      event.preventDefault();
      select(keys[event.key]);
      tabs[selected].focus({preventScroll: true});
    });

    function bindPager(buttons, step) {
      buttons.forEach((button) => {
        button.addEventListener("click", () => {
          select(selected + step);
          const returnToTabs = Boolean(button.closest("[data-tab-return]"));
          if (returnToTabs || button.disabled) tabs[selected].focus({preventScroll: true});
          if (returnToTabs) group.scrollIntoView({block: "start"});
        });
      });
    }
    bindPager(previous, -1);
    bindPager(next, 1);

    document.querySelectorAll("[data-tab-open]").forEach((link) => {
      const index = tabs.findIndex((tab) => tab.dataset.tab === link.dataset.tabOpen);
      if (index !== -1) link.addEventListener("click", () => select(index));
    });

    select(Math.max(selected, 0));
  });

  const lightbox = document.getElementById("image-lightbox");
  if (typeof lightbox.showModal === "function") {
    const image = lightbox.querySelector("img");
    const caption = lightbox.querySelector("figcaption");
    let sourceLink;
    document.querySelectorAll("a.zoom-picture").forEach((link) => {
      link.addEventListener("click", (event) => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        const preview = link.querySelector("img");
        sourceLink = link;
        image.src = link.href;
        image.alt = preview.alt;
        caption.textContent = preview.alt;
        lightbox.showModal();
      });
    });
    lightbox.addEventListener("click", (event) => {
      if (event.target === lightbox) lightbox.close();
    });
    lightbox.addEventListener("close", () => {
      image.removeAttribute("src");
      sourceLink?.focus({preventScroll: true});
    });
  }

  document.querySelectorAll("[data-copy-target]").forEach((button) => {
    const target = document.getElementById(button.dataset.copyTarget);
    const label = button.textContent;
    let reset;

    button.addEventListener("click", async () => {
      clearTimeout(reset);
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        button.textContent = "Copied";
      } catch {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(target);
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = "Text selected";
      }
      reset = setTimeout(() => { button.textContent = label; }, 1700);
    });
  });
})();

