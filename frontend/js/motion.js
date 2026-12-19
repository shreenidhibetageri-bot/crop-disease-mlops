/*
  CropAI motion library. No dependencies. Needs css/tokens.css and css/motion.css.
  A plain script that defines window.Motion, not a module, so pages still work
  when opened from disk.

  RULES (page scripts overwrite the contents of buttons, [data-i18n] elements and lists)
  1. Never inject children into an element that scripts rewrite. Effects use
     ::before/::after and custom properties (--hold, --progress) on the element.
  2. Buttons are <button class="btn"><span class="btn__label" data-i18n="key">Label</span></button>.
     Scripts and i18n may rewrite only the inner label.
  3. Overlays (backdrop, toasts, hint, expanded panel) are created once, in <body>.
  4. Lists get re-rendered. Listeners are delegated on document, and state lives in
     data attributes. An expanded card is found again by its data-expand-key.
  5. Skeletons never touch a region's contents. They are drawn in a sibling overlay,
     and the region's own loading logic keeps running underneath.
  6. Animate transform, translate, scale and opacity only. Every pattern has a
     reduced-motion version and works from the keyboard.

  ATTRIBUTES                                    API
  data-toggle (on the label)                    none needed
  data-hold-confirm="1200"                      'confirmed' event, Motion.hold.isConfirmed()
    data-hold-hint="text", data-hold-stage
  data-magnetic, data-magnetic="0.35"           none needed
  data-skeleton, data-skeleton="#template"      Motion.skeleton.start / handoff / watch
    data-skeleton-count="7", aria-busy="true|false" drives it without code
  data-progress-button                          Motion.progressButton(btn, promiseOrXhr)
                                                Motion.progress(btn, 0..1 | null)
  data-velocity-tilt                            Motion.velocityTilt(wrapper, map)
  none                                          Motion.pulse(el, color), Motion.shake(el)
  data-expand, data-expand="#template"          Motion.expand.open / close
    data-expand-key, data-expand-width, data-expand-label; data-no-expand on children
    events: 'expand:open' { key, card, detail }, 'expand:close' { key }
  data-rubber-band, data-no-rubber              none needed
  none                                          Motion.stage(el, options) -> { close }
  none                                          Motion.toast(text, options), Motion.feedback(el, text, type)
  html[data-motion]                             Motion.reduced(), Motion.setReducedMotion(true|false|null)
*/
(function () {
  'use strict';

  const doc = document;
  const root = doc.documentElement;
  const DUR = { instant: 90, fast: 160, base: 220, slow: 320 };
  const EASE = {
    out: 'cubic-bezier(.2,.8,.2,1)',
    spring: 'cubic-bezier(.34,1.56,.64,1)',
    inOut: 'cubic-bezier(.65,0,.35,1)'
  };
  const FOCUSABLE = 'a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])';

  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
  const closest = (target, selector) => (target instanceof Element ? target.closest(selector) : null);
  const finished = animation => animation.finished.catch(() => {});

  function el(className, parent) {
    const node = doc.createElement('div');
    node.className = className;
    if (parent) parent.appendChild(node);
    return node;
  }

  function once(create) {
    let node;
    return () => (node && node.isConnected ? node : (node = create()));
  }

  /* ---------- Reduced motion ---------- */
  const motionQuery = matchMedia('(prefers-reduced-motion: reduce)');
  let motionOverride = null;

  const reduced = () => (motionOverride === null ? motionQuery.matches : motionOverride);
  function applyMotionSetting() { root.dataset.motion = reduced() ? 'reduced' : 'full'; }
  function setReducedMotion(value) {
    motionOverride = value === null || value === undefined ? null : Boolean(value);
    applyMotionSetting();
  }
  motionQuery.addEventListener('change', applyMotionSetting);
  applyMotionSetting();

  /* ---------- Screen reader announcements ---------- */
  const liveRegion = once(() => {
    const node = el('m-live', doc.body);
    node.setAttribute('role', 'status');
    return node;
  });
  function announce(text) {
    const node = liveRegion();
    node.textContent = '';
    setTimeout(() => { node.textContent = text; }, 30);
  }

  /* ---------- 7. Pulse to Confirm, and shake ---------- */
  const pulses = new WeakMap();

  function pulse(target, color) {
    if (!target) return Promise.resolve();
    const running = pulses.get(target);
    if (running) running.forEach(a => a.cancel());

    const name = ['lime', 'green', 'coral'].includes(color) ? color : 'lime';
    if (getComputedStyle(target).position === 'static') target.dataset.pulseStatic = '';
    target.style.setProperty('--pulse-color', `var(--${name})`);
    target.dataset.pulse = name;

    const w = target.offsetWidth || 1;
    const h = target.offsetHeight || 1;
    const timing = { duration: DUR.slow, easing: EASE.out };
    const ring = reduced()
      ? [{ opacity: 0 }, { opacity: 1, offset: .2 }, { opacity: 0 }]
      : [{ opacity: 1, scale: '1 1' }, { opacity: 0, scale: `${(w + 28) / w} ${(h + 28) / h}` }];
    const animations = [target.animate(ring, { ...timing, pseudoElement: '::after' })];
    if (!reduced()) animations.push(target.animate([{ scale: 1.04, offset: .35 }], timing));
    pulses.set(target, animations);

    return Promise.all(animations.map(finished)).then(() => {
      if (pulses.get(target) !== animations) return;
      pulses.delete(target);
      delete target.dataset.pulse;
      delete target.dataset.pulseStatic;
      target.style.removeProperty('--pulse-color');
    });
  }

  function shake(target) {
    if (!target || reduced()) return Promise.resolve();
    return finished(target.animate(
      { translate: ['0 0', '-6px 0', '5px 0', '-4px 0', '2px 0', '0 0'] },
      { duration: DUR.slow, easing: 'ease-out' }
    ));
  }

  /* ---------- 10. Stage the Focus ---------- */
  /* The backdrop has a hole cut around the staged element. That works whatever
     stacking context the element is in, and leaves its DOM position alone. */
  const stages = [];
  const backdrop = once(() => {
    const node = el('m-backdrop', doc.body);
    node.addEventListener('click', () => {
      const top = stages[stages.length - 1];
      if (top && top.options.dismiss) top.close();
    });
    // Not passive on purpose: stops the page scrolling behind. Only fires on the backdrop.
    node.addEventListener('wheel', e => e.preventDefault(), { passive: false });
    return node;
  });

  function holePath(target) {
    const r = target.getBoundingClientRect();
    const radius = Math.min(parseFloat(getComputedStyle(target).borderTopLeftRadius) || 0, r.width / 2, r.height / 2);
    const c = radius ? `a${radius} ${radius} 0 0 1 ` : '';
    const arc = (dx, dy) => (radius ? `${c}${dx} ${dy}` : '');
    return `path(evenodd, "M0 0H${innerWidth}V${innerHeight}H0Z` +
      `M${r.left + radius} ${r.top}H${r.right - radius}${arc(radius, radius)}` +
      `V${r.bottom - radius}${arc(-radius, radius)}H${r.left + radius}${arc(-radius, -radius)}` +
      `V${r.top + radius}${arc(radius, -radius)}Z")`;
  }

  function renderStage() {
    const top = stages[stages.length - 1];
    const node = backdrop();
    if (!top) { delete node.dataset.on; return; }
    node.style.zIndex = top.options.raised ? '' : 'var(--z-stage-top)';
    node.style.clipPath = top.options.raised ? '' : holePath(top.target);
    node.dataset.on = '';
  }

  let stageFrame = 0;
  function trackStage() {
    if (!stages.length || stageFrame) return;
    stageFrame = requestAnimationFrame(() => { stageFrame = 0; if (stages.length) renderStage(); });
  }
  addEventListener('scroll', trackStage, { passive: true, capture: true });
  addEventListener('resize', trackStage, { passive: true });

  function stage(target, options) {
    const current = stages.find(s => s.target === target);
    if (current) return current.handle;

    const entry = {
      target,
      options: { dismiss: true, trap: true, lift: true, raised: false, onClose: null, ...options },
      previousFocus: doc.activeElement
    };
    entry.close = () => {
      const index = stages.indexOf(entry);
      if (index < 0) return;
      stages.splice(index, 1);
      if (entry.options.lift) {
        target.dataset.stageLift = 'off';
        setTimeout(() => { if (target.dataset.stageLift === 'off') delete target.dataset.stageLift; }, DUR.fast);
      }
      if (entry.addedTabindex) target.removeAttribute('tabindex');
      renderStage();
      if (entry.options.trap && !entry.options.raised && entry.previousFocus && entry.previousFocus.isConnected) {
        entry.previousFocus.focus({ preventScroll: true });
      }
      if (entry.options.onClose) entry.options.onClose();
    };
    entry.handle = { close: entry.close };
    stages.push(entry);

    if (entry.options.lift) {
      target.dataset.stageLift = 'off';
      target.getBoundingClientRect(); // commit the start value so the lift transitions
      target.dataset.stageLift = 'on';
      setTimeout(trackStage, DUR.fast + 20);
    }
    renderStage();
    if (entry.options.trap && !target.contains(doc.activeElement)) {
      const first = target.matches(FOCUSABLE) ? target : target.querySelector(FOCUSABLE);
      if (!first && !target.hasAttribute('tabindex')) { target.tabIndex = -1; entry.addedTabindex = true; }
      (first || target).focus({ preventScroll: true });
    }
    return entry.handle;
  }

  doc.addEventListener('keydown', e => {
    const top = stages[stages.length - 1];
    if (!top) return;
    if (e.key === 'Escape' && top.options.dismiss) {
      e.preventDefault();
      e.stopPropagation();
      top.close();
    } else if (e.key === 'Tab' && top.options.trap) {
      const items = [...top.target.querySelectorAll(FOCUSABLE)].filter(n => n.getClientRects().length);
      if (top.target.matches(FOCUSABLE)) items.unshift(top.target);
      const first = items[0];
      const last = items[items.length - 1];
      const active = doc.activeElement;
      if (!first) e.preventDefault();
      else if (!items.includes(active)) { e.preventDefault(); (e.shiftKey ? last : first).focus(); }
      else if (e.shiftKey && active === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && active === last) { e.preventDefault(); first.focus(); }
    }
  }, true);

  /* ---------- 1. Toggle Squash ---------- */
  doc.addEventListener('change', e => {
    const label = closest(e.target, '[data-toggle]');
    const track = label && e.target.nextElementSibling;
    if (!track || reduced()) return;
    track.animate(
      [{ scale: '1 1' }, { scale: '1.3 .85', offset: .3 }, { scale: '1 1' }],
      { duration: DUR.slow, easing: EASE.out, pseudoElement: '::before' }
    );
  });

  /* ---------- 2. Hold to Confirm ---------- */
  const HOLD = '[data-hold-confirm]';
  let hold = null;        // the one active hold
  let holdPassing = false; // true only while the confirmed click runs
  let armed = null;       // assistive-tech two-step: { button, until }

  const hintNode = once(() => {
    const node = el('m-hint', doc.body);
    node.setAttribute('aria-hidden', 'true');
    return node;
  });
  const holdText = button => button.dataset.holdHint || 'Hold to confirm';

  function showHint(button) {
    if (button.disabled) return;
    const node = hintNode();
    node.textContent = holdText(button);
    const r = button.getBoundingClientRect();
    const w = node.offsetWidth;
    const h = node.offsetHeight;
    const x = clamp(r.left + r.width / 2 - w / 2, 8, innerWidth - w - 8);
    const y = r.top > h + 16 ? r.top - h - 8 : r.bottom + 8;
    node.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
    node.dataset.on = '';
  }
  function hideHint() { delete hintNode().dataset.on; }

  function startHold(button, input) {
    if (hold || button.disabled || button.dataset.progressState || button.dataset.holdState === 'done') return;
    const duration = Number(button.dataset.holdConfirm) || 1200;
    hold = { button, input, start: performance.now(), duration, stage: null };
    button.dataset.holdState = 'holding';
    showHint(button);
    if ('holdStage' in button.dataset && !stages.length) {
      hold.stage = stage(button, { trap: false, dismiss: false, lift: false });
    }
    requestAnimationFrame(tickHold);
  }

  function tickHold(now) {
    if (!hold) return;
    if (!hold.button.isConnected) { hold.stage && hold.stage.close(); hold = null; hideHint(); return; }
    const progress = clamp((now - hold.start) / hold.duration, 0, 1);
    hold.button.style.setProperty('--hold', progress.toFixed(4));
    if (progress < 1) requestAnimationFrame(tickHold);
    else completeHold();
  }

  function cancelHold() {
    if (!hold) return;
    const { button, stage: staged } = hold;
    hold = null;
    if (staged) staged.close();
    button.dataset.holdState = 'rewinding';
    button.style.setProperty('--hold', '0');
    setTimeout(() => { if (button.dataset.holdState === 'rewinding') delete button.dataset.holdState; }, 180);
  }

  function completeHold() {
    const { button, stage: staged } = hold;
    hold = null;
    button.dataset.holdState = 'done';
    hideHint();
    if (staged) setTimeout(staged.close, DUR.fast);
    pulse(button, 'coral').then(() => {
      button.dataset.holdState = 'leaving';
      setTimeout(() => {
        button.style.removeProperty('--hold');
        delete button.dataset.holdState;
      }, 180);
    });
    confirmHold(button);
  }

  // Fires 'confirmed', then lets the button's existing onclick run. Call
  // preventDefault() on the event to skip that click.
  function confirmHold(button) {
    holdPassing = true;
    try {
      const go = button.dispatchEvent(new CustomEvent('confirmed', { bubbles: true, cancelable: true }));
      if (go && button.isConnected) button.click();
    } finally {
      holdPassing = false;
    }
  }

  doc.addEventListener('pointerdown', e => {
    const button = e.button === 0 && closest(e.target, HOLD);
    if (button) startHold(button, 'pointer');
  });
  ['pointerup', 'pointercancel'].forEach(type => doc.addEventListener(type, () => {
    if (hold && hold.input === 'pointer') cancelHold();
  }));
  addEventListener('blur', cancelHold);

  doc.addEventListener('keydown', e => {
    if (e.key === 'Escape') { cancelHold(); return; }
    const button = (e.key === ' ' || e.key === 'Enter') && closest(e.target, HOLD);
    if (!button) return;
    e.preventDefault();
    if (!e.repeat) startHold(button, 'key');
  });
  doc.addEventListener('keyup', e => {
    if (e.key !== ' ' && e.key !== 'Enter') return;
    if (closest(e.target, HOLD)) e.preventDefault();
    if (hold && hold.input === 'key') cancelHold();
  });

  // Runs before any inline onclick, so a short press never reaches the handler.
  doc.addEventListener('click', e => {
    const button = closest(e.target, HOLD);
    if (!button || holdPassing) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (e.detail !== 0 || button.disabled) return;
    // Screen readers activate with a click that cannot be held: ask for a second one.
    if (armed && armed.button === button && performance.now() < armed.until) {
      armed = null;
      confirmHold(button);
    } else {
      armed = { button, until: performance.now() + 6000 };
      announce('Activate again to confirm');
    }
  }, true);

  doc.addEventListener('pointerover', e => {
    const button = closest(e.target, HOLD);
    if (button && !button.contains(e.relatedTarget)) showHint(button);
  }, { passive: true });
  doc.addEventListener('pointerout', e => {
    const button = closest(e.target, HOLD);
    if (!button || button.contains(e.relatedTarget)) return;
    hideHint();
    if (hold && hold.button === button && hold.input === 'pointer') cancelHold();
  }, { passive: true });
  doc.addEventListener('focusin', e => {
    if (e.target.matches(HOLD) && e.target.matches(':focus-visible')) showHint(e.target);
  });
  doc.addEventListener('focusout', e => {
    if (!closest(e.target, HOLD)) return;
    hideHint();
    if (hold && hold.input === 'key') cancelHold();
  });
  addEventListener('scroll', () => { if (doc.querySelector('.m-hint[data-on]')) hideHint(); }, { passive: true, capture: true });

  /* ---------- 3. Magnetic Button ---------- */
  const MAG = { radius: 120, strength: .35, max: 18, stiffness: 260, damping: 20 };
  let magnets = [];
  let magnetsDirty = true;
  let pointer = null;
  let magFrame = 0;
  let magTime = 0;

  function readMagnets() {
    magnetsDirty = false;
    const old = new Map(magnets.map(m => [m.node, m]));
    magnets = [...doc.querySelectorAll('[data-magnetic]')].map(node => {
      const m = old.get(node) || { node, x: 0, y: 0, vx: 0, vy: 0 };
      const r = node.getBoundingClientRect();
      m.left = r.left - m.x; m.top = r.top - m.y; m.w = r.width; m.h = r.height;
      m.strength = Number(node.dataset.magnetic) || MAG.strength;
      return m;
    });
  }

  function tickMagnets(now) {
    const dt = Math.min((now - magTime) / 1000, 1 / 30);
    magTime = now;
    if (magnetsDirty) readMagnets();
    let moving = false;
    for (const m of magnets) {
      let tx = 0;
      let ty = 0;
      if (pointer && m.w && !m.node.disabled && !reduced()) {
        const dx = pointer.x - clamp(pointer.x, m.left, m.left + m.w);
        const dy = pointer.y - clamp(pointer.y, m.top, m.top + m.h);
        const pull = m.strength * Math.max(0, 1 - Math.hypot(dx, dy) / MAG.radius);
        tx = clamp((pointer.x - m.left - m.w / 2) * pull, -MAG.max, MAG.max);
        ty = clamp((pointer.y - m.top - m.h / 2) * pull, -MAG.max, MAG.max);
      }
      m.vx += ((tx - m.x) * MAG.stiffness - m.vx * MAG.damping) * dt;
      m.vy += ((ty - m.y) * MAG.stiffness - m.vy * MAG.damping) * dt;
      m.x += m.vx * dt;
      m.y += m.vy * dt;
      const settled = Math.abs(tx - m.x) + Math.abs(ty - m.y) < .1 && Math.abs(m.vx) + Math.abs(m.vy) < 2;
      if (settled) { m.x = tx; m.y = ty; m.vx = m.vy = 0; } else moving = true;
      if (m.x || m.y) {
        m.node.dataset.magneticActive = '';
        m.node.style.setProperty('--mag-x', `${m.x.toFixed(2)}px`);
        m.node.style.setProperty('--mag-y', `${m.y.toFixed(2)}px`);
      } else if ('magneticActive' in m.node.dataset) {
        delete m.node.dataset.magneticActive;
        m.node.style.removeProperty('--mag-x');
        m.node.style.removeProperty('--mag-y');
      }
    }
    magFrame = moving ? requestAnimationFrame(tickMagnets) : 0;
  }

  function wakeMagnets() {
    if (magFrame || (!magnets.length && !magnetsDirty)) return;
    magTime = performance.now();
    magFrame = requestAnimationFrame(tickMagnets);
  }
  doc.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse') return;
    pointer = { x: e.clientX, y: e.clientY };
    wakeMagnets();
  }, { passive: true });
  root.addEventListener('pointerleave', () => { pointer = null; wakeMagnets(); }, { passive: true });
  const staleMagnets = () => { magnetsDirty = true; if (magnets.length) wakeMagnets(); };
  addEventListener('scroll', staleMagnets, { passive: true, capture: true });
  addEventListener('resize', staleMagnets, { passive: true });

  /* ---------- 4. Skeleton Handoff ---------- */
  const SKELETON_DELAY = 150;
  const SOLID = 'img,svg,canvas,video,input,button,select,textarea,hr,[data-skeleton-block]';
  const skeletons = new WeakMap();

  const isClear = color => color === 'transparent' || /,\s*0\)$/.test(color);
  const hasBorder = cs => ['Top', 'Right', 'Bottom', 'Left'].some(s => parseFloat(cs[`border${s}Width`]) > 0 && !isClear(cs[`border${s}Color`]));

  function collectBlocks(container, origin) {
    const blocks = [];
    const push = (r, kind, cs, extra) => {
      if (r.width < 1 || r.height < 1) return;
      blocks.push({ x: r.left - origin.left, y: r.top - origin.top, w: r.width, h: r.height, kind, radius: cs ? cs.borderRadius : '6px', ...extra });
    };
    const walk = node => {
      const cs = getComputedStyle(node);
      if (cs.display === 'none') return;
      const rect = node.getBoundingClientRect();
      if (node.matches(SOLID)) { push(rect, 'bar', cs); return; }
      const texts = [...node.childNodes].filter(n => n.nodeType === 3 && n.data.trim());
      const filled = !isClear(cs.backgroundColor);
      if (texts.length && filled) { push(rect, 'bar', cs); return; }
      if (!node.children.length && !texts.length) { if (filled) push(rect, 'bar', cs); return; }
      if (filled || hasBorder(cs)) push(rect, 'surface', cs, { background: cs.backgroundColor, border: cs });
      texts.forEach(text => {
        const range = doc.createRange();
        range.selectNodeContents(text);
        for (const r of range.getClientRects()) {
          const trim = r.height * .14;
          push({ left: r.left, top: r.top + trim, width: r.width, height: r.height - trim * 2 }, 'bar');
        }
      });
      [...node.children].forEach(walk);
    };
    [...container.children].forEach(walk);
    return blocks;
  }

  function buildSkeleton(region, state) {
    if (state.overlay) state.overlay.remove();
    const overlay = state.overlay = el('m-skeleton');
    overlay.setAttribute('aria-hidden', 'true');
    region.after(overlay);

    const source = region.dataset.skeleton;
    const template = source && doc.querySelector(source);
    let measured = region;
    if (template) {
      const ghost = el('m-skeleton__ghost ' + region.className, overlay);
      ghost.style.width = `${region.offsetWidth}px`;
      const count = Number(region.dataset.skeletonCount) || 1;
      for (let i = 0; i < count; i++) ghost.appendChild(template.content.cloneNode(true));
      ghost.querySelectorAll('[id]').forEach(n => n.removeAttribute('id'));
      region.style.minHeight = `${ghost.offsetHeight}px`;
      measured = ghost;
    }

    overlay.style.left = overlay.style.top = '0px';
    const zero = overlay.getBoundingClientRect();
    const rect = region.getBoundingClientRect();
    overlay.style.left = `${rect.left - zero.left}px`;
    overlay.style.top = `${rect.top - zero.top}px`;
    if (!rect.width || !rect.height) { overlay.replaceChildren(); return; }

    const blocks = collectBlocks(measured, measured.getBoundingClientRect());
    if (!blocks.length) {
      blocks.push({ x: 0, y: 0, w: rect.width, h: rect.height, kind: 'bar', radius: getComputedStyle(region).borderRadius });
    }
    const nodes = blocks.map(b => {
      const node = el('m-skeleton__block');
      node.dataset.kind = b.kind;
      Object.assign(node.style, { left: `${b.x}px`, top: `${b.y}px`, width: `${b.w}px`, height: `${b.h}px`, borderRadius: b.radius });
      if (b.kind === 'surface') {
        node.style.background = b.background;
        ['Top', 'Right', 'Bottom', 'Left'].forEach(s => {
          node.style[`border${s}`] = `${b.border[`border${s}Width`]} ${b.border[`border${s}Style`]} ${b.border[`border${s}Color`]}`;
        });
      }
      node.style.setProperty('--sk-delay', `${Math.round(b.x / rect.width * 240)}ms`);
      return node;
    });
    overlay.replaceChildren(...nodes);
  }

  function startSkeleton(region) {
    if (!region || skeletons.has(region)) return;
    const state = { minHeight: region.style.minHeight, overlay: null, observer: null, width: 0 };
    skeletons.set(region, state);
    region.dataset.skeletonState = 'pending';
    region.setAttribute('aria-busy', 'true');
    state.timer = setTimeout(() => {
      if (!region.isConnected) { skeletons.delete(region); return; }
      const cs = getComputedStyle(region);
      const keepsSurface = !region.matches(SOLID) && (!isClear(cs.backgroundColor) || hasBorder(cs));
      region.dataset.skeletonHide = keepsSurface ? 'children' : 'self';
      region.dataset.skeletonState = 'loading';
      buildSkeleton(region, state);
      state.width = region.offsetWidth;
      // Rebuilds on resize, and when a hidden section becomes visible.
      state.observer = new ResizeObserver(() => {
        if (region.offsetWidth === state.width) return;
        state.width = region.offsetWidth;
        buildSkeleton(region, state);
      });
      state.observer.observe(region);
    }, SKELETON_DELAY);
  }

  function handoffItems(region) {
    let items = [region];
    if (region.matches(SOLID)) return items;
    for (;;) {
      const next = items.flatMap(n => [...n.children]).filter(n => n.getClientRects().length);
      if (!next.length) return items;
      items = next;
      if (items.length > 1) return items;
    }
  }

  function handoffSkeleton(region) {
    const state = region && skeletons.get(region);
    if (!state) return Promise.resolve();
    clearTimeout(state.timer);
    skeletons.delete(region);
    if (state.observer) state.observer.disconnect();
    region.style.minHeight = state.minHeight;
    delete region.dataset.skeletonState;
    delete region.dataset.skeletonHide;
    region.setAttribute('aria-busy', 'false');

    const overlay = state.overlay;
    if (!overlay) return Promise.resolve();
    if (!overlay.isConnected || !region.getClientRects().length) { overlay.remove(); return Promise.resolve(); }

    const step = reduced() ? 0 : 10; // the last item still ends within DUR.slow
    const items = handoffItems(region);
    const order = i => Math.min(i, 10) * step;
    const rects = items.map(n => n.getBoundingClientRect());
    const blocks = [...overlay.children];
    const animations = items.map((n, i) => n.animate(
      reduced() ? { opacity: [0, 1] } : { opacity: [0, 1], translate: ['0 6px', '0 0'] },
      { duration: reduced() ? 120 : DUR.base, delay: order(i), easing: EASE.out, fill: 'backwards' }
    ));
    blocks.forEach((node, i) => {
      const r = node.getBoundingClientRect();
      const x = r.left + r.width / 2;
      const y = r.top + r.height / 2;
      let match = rects.findIndex(q => x >= q.left && x <= q.right && y >= q.top && y <= q.bottom);
      if (match < 0) match = Math.floor(i / blocks.length * items.length);
      animations.push(node.animate({ opacity: [1, 0] }, { duration: DUR.fast, delay: order(match), easing: 'linear', fill: 'both' }));
    });
    return Promise.all(animations.map(finished)).then(() => overlay.remove());
  }

  function watchSkeleton(region, work) {
    startSkeleton(region);
    const done = () => handoffSkeleton(region);
    let promise;
    try { promise = Promise.resolve(typeof work === 'function' ? work() : work); } catch (error) { promise = Promise.reject(error); }
    promise.then(done, done);
    return promise;
  }

  /* ---------- 5. Button to Progress ---------- */
  const BAR_HEIGHT = 12;
  const NEUTRAL = {}; // finished, outcome unknown: no check mark

  function luminance(color) {
    const [r, g, b] = (color.match(/[\d.]+/g) || [0, 0, 0]).map(Number);
    return (.2126 * r + .7152 * g + .0722 * b) / 255;
  }

  function setProgress(button, value) {
    if (!button) return;
    if (value === null || value === undefined) {
      button.dataset.progressIndeterminate = '';
      button.style.removeProperty('--progress');
    } else {
      delete button.dataset.progressIndeterminate;
      button.style.setProperty('--progress', clamp(Number(value) || 0, 0, 1).toFixed(4));
    }
  }

  function fromXhr(button, xhr) {
    const fraction = e => { if (e.lengthComputable) setProgress(button, e.loaded / e.total); };
    xhr.upload.addEventListener('progress', fraction);
    // Sent, but the server is still working: no honest percentage from here on.
    xhr.upload.addEventListener('load', () => setProgress(button, null));
    return new Promise((resolve, reject) => {
      const settle = () => (xhr.status >= 200 && xhr.status < 300
        ? resolve(xhr)
        : reject(new Error(xhr.status ? `Request failed (${xhr.status})` : 'Network error')));
      if (xhr.readyState === 4) settle();
      else xhr.addEventListener('loadend', settle);
    });
  }

  const flipPseudo = (button, from, easing) => {
    if (reduced()) return;
    button.animate({ scale: [`${from.x} ${from.y}`, '1 1'] }, { duration: DUR.base, easing, pseudoElement: '::before' });
  };

  function progressButton(button, work) {
    let source;
    try { source = typeof work === 'function' ? work() : work; } catch (error) { source = Promise.reject(error); }
    const isXhr = Boolean(source && source.upload && source.addEventListener);
    if (!button || button.dataset.progressState) return isXhr ? fromXhr(null, source) : Promise.resolve(source);

    setProgress(button, null);
    const promise = isXhr ? fromXhr(button, source) : Promise.resolve(source);
    runProgress(button, promise);
    return promise;
  }

  async function runProgress(button, promise) {
    const outcome = promise.then(value => ({ ok: true, value }), () => ({ ok: false }));
    const cs = getComputedStyle(button);
    const width = button.offsetWidth;
    const height = button.offsetHeight;
    const barWidth = Math.min(120, width);
    const track = isClear(cs.backgroundColor) ? 'rgb(13, 15, 12)' : cs.backgroundColor;
    const bright = luminance(track) > .4;
    const vars = {
      '--pb-width': `${barWidth}px`,
      '--pb-track': track,
      '--pb-fill': bright ? 'var(--ink)' : 'var(--lime)',
      '--pb-line': parseFloat(cs.borderTopWidth) && !isClear(cs.borderTopColor) ? cs.borderTopColor : 'transparent',
      '--pb-error': bright ? 'var(--coral)' : 'var(--coral-dk)'
    };
    const inline = { width: button.style.width, height: button.style.height, boxSizing: button.style.boxSizing };
    const ariaDisabled = button.getAttribute('aria-disabled');
    for (const name in vars) button.style.setProperty(name, vars[name]);
    // Label rewrites must not resize the button while it is a bar.
    Object.assign(button.style, { width: `${width}px`, height: `${height}px`, boxSizing: 'border-box' });
    button.dataset.progressState = 'pending';
    button.setAttribute('aria-busy', 'true');
    button.setAttribute('aria-disabled', 'true');

    const quick = await Promise.race([outcome, sleep(80)]);
    let shown = false;
    if (!quick) {
      shown = true;
      button.dataset.progressState = 'busy';
      flipPseudo(button, { x: width / barWidth, y: height / BAR_HEIGHT }, EASE.out);
    }
    const started = performance.now();
    const result = await outcome;
    if (shown) {
      if (result.ok && !('progressIndeterminate' in button.dataset)) setProgress(button, 1);
      await sleep(Math.max(160, 300 - (performance.now() - started)));
    }

    if (result.ok && result.value !== NEUTRAL) {
      button.dataset.progressState = 'done';
      announce('Done');
      if (shown) flipPseudo(button, { x: barWidth / width, y: BAR_HEIGHT / height }, EASE.spring);
      pulse(button, 'lime');
      await sleep(1200);
      button.dataset.progressState = 'leaving';
      await sleep(180);
    } else if (!result.ok) {
      button.dataset.progressState = 'error';
      announce('Failed');
      shake(button);
      await sleep(DUR.slow + 10);
    }

    delete button.dataset.progressState;
    delete button.dataset.progressIndeterminate;
    Object.assign(button.style, inline);
    for (const name in vars) button.style.removeProperty(name);
    button.style.removeProperty('--progress');
    button.removeAttribute('aria-busy');
    if (ariaDisabled === null) button.removeAttribute('aria-disabled');
    else button.setAttribute('aria-disabled', ariaDisabled);
  }

  // A second click while busy must not start the work again.
  doc.addEventListener('click', e => {
    const button = closest(e.target, '[data-progress-state]');
    if (button) { e.preventDefault(); e.stopImmediatePropagation(); }
  }, true);

  // data-progress-button without code: use event.detail.waitUntil(promise) from
  // 'progressstart', or else follow the handler's own disabled = true / false.
  // Following `disabled` cannot tell success from failure, so it shows no check.
  addEventListener('click', e => {
    const button = closest(e.target, '[data-progress-button]');
    if (!button || button.dataset.progressState) return;
    let work = null;
    button.dispatchEvent(new CustomEvent('progressstart', { bubbles: true, detail: { waitUntil: p => { work = p; } } }));
    if (button.dataset.progressState) return;
    if (work) { progressButton(button, work).catch(() => {}); return; }
    if (!button.disabled) return;
    progressButton(button, new Promise(resolve => {
      const observer = new MutationObserver(() => {
        if (button.disabled && button.isConnected) return;
        observer.disconnect();
        resolve(NEUTRAL);
      });
      observer.observe(button, { attributes: true, attributeFilter: ['disabled'] });
    }));
  });

  /* ---------- 6. Velocity Tilt ---------- */
  const TILT = { max: 6, stiffness: 170, damping: 18 };
  const tilts = new WeakMap();

  function velocityTilt(wrapper, map) {
    if (!wrapper) return { destroy() {} };
    const existing = tilts.get(wrapper);
    if (existing) existing.destroy();

    const s = { x: 0, y: 0, vx: 0, vy: 0, tx: 0, ty: 0 };
    let frame = 0;
    let time = 0;

    function tick(now) {
      const dt = Math.min((now - time) / 1000, 1 / 30);
      time = now;
      const fade = Math.exp(-dt * 9);
      s.tx *= fade;
      s.ty *= fade;
      s.vx += ((s.tx - s.x) * TILT.stiffness - s.vx * TILT.damping) * dt;
      s.vy += ((s.ty - s.y) * TILT.stiffness - s.vy * TILT.damping) * dt;
      s.x = clamp(s.x + s.vx * dt, -TILT.max, TILT.max);
      s.y = clamp(s.y + s.vy * dt, -TILT.max, TILT.max);
      const energy = Math.abs(s.x) + Math.abs(s.y) + Math.abs(s.tx) + Math.abs(s.ty) + (Math.abs(s.vx) + Math.abs(s.vy)) / 10;
      if (energy < .03 || reduced()) {
        s.x = s.y = s.vx = s.vy = s.tx = s.ty = 0;
        wrapper.style.transform = '';
        delete wrapper.dataset.tiltActive;
        frame = 0;
        return;
      }
      wrapper.style.transform = `perspective(1200px) rotateX(${s.x.toFixed(3)}deg) rotateY(${s.y.toFixed(3)}deg)`;
      frame = requestAnimationFrame(tick);
    }

    function kick(x, y) {
      if (reduced()) return;
      s.tx = clamp(s.tx + x, -TILT.max, TILT.max);
      s.ty = clamp(s.ty + y, -TILT.max, TILT.max);
      if (frame) return;
      wrapper.dataset.tiltActive = '';
      time = performance.now();
      frame = requestAnimationFrame(tick);
    }
    // Pixels per millisecond. A fast drag, about 1.5, reaches most of the range.
    const pan = (dx, dy, dt) => kick(-dy / dt * 2.2, dx / dt * 2.2);

    const cleanups = [];
    const listen = (target, type, handler) => {
      // Capture: Leaflet stops these events before they would bubble up here.
      target.addEventListener(type, handler, { passive: true, capture: true });
      cleanups.push(() => target.removeEventListener(type, handler, { capture: true }));
    };

    listen(wrapper, 'wheel', e => kick(clamp(-e.deltaY / 20, -6, 6), 0));

    if (map && typeof map.on === 'function') {
      let zoom = map.getZoom();
      let last = null;
      const point = () => map.project(map.getCenter(), map.getZoom());
      const handlers = {
        zoomstart() { zoom = map.getZoom(); last = null; },
        zoom() { const z = map.getZoom(); kick(clamp((z - zoom) * 3, -4, 4), 0); zoom = z; last = null; },
        move() {
          const now = performance.now();
          const p = point();
          if (last && last.zoom === map.getZoom()) {
            const dx = last.x - p.x;
            const dy = last.y - p.y;
            // Larger jumps are setView() calls, not the user's hand.
            if (Math.hypot(dx, dy) < 300) pan(dx, dy, Math.max(now - last.time, 8));
          }
          last = { x: p.x, y: p.y, time: now, zoom: map.getZoom() };
        },
        moveend() { last = null; }
      };
      map.on(handlers);
      cleanups.push(() => map.off(handlers));
    } else {
      let last = null;
      listen(wrapper, 'pointerdown', e => { last = { x: e.clientX, y: e.clientY, time: e.timeStamp }; });
      listen(doc, 'pointermove', e => {
        if (!last) return;
        pan(e.clientX - last.x, e.clientY - last.y, Math.max(e.timeStamp - last.time, 8));
        last = { x: e.clientX, y: e.clientY, time: e.timeStamp };
      });
      const end = () => { last = null; };
      listen(doc, 'pointerup', end);
      listen(doc, 'pointercancel', end);
    }

    const handle = {
      destroy() {
        cleanups.forEach(fn => fn());
        cancelAnimationFrame(frame);
        wrapper.style.transform = '';
        delete wrapper.dataset.tiltActive;
        tilts.delete(wrapper);
      }
    };
    tilts.set(wrapper, handle);
    return handle;
  }

  /* ---------- 8. Expand in place ---------- */
  const INHERITED = ['color', 'font-family', 'font-size', 'font-weight', 'line-height', 'letter-spacing', 'text-align',
    '--cols', '--ctx-muted', '--ring-outer', '--ring-gap', '--value'];
  const CLOSE_ICON = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>';
  let expandStage = null;
  let expandRun = 0;
  let expandKeys = 0;

  const expandPanel = once(() => {
    const panel = el('m-expand', doc.body);
    panel.hidden = true;
    panel.tabIndex = -1;
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-modal', 'true');
    panel.innerHTML = '<div class="m-expand__surface"></div><div class="m-expand__face" aria-hidden="true" inert></div>' +
      '<div class="m-expand__content"><div class="m-expand__summary"></div><div class="m-expand__detail"></div></div>' +
      `<button class="m-expand__close" type="button" aria-label="Close">${CLOSE_ICON}</button>`;
    panel.querySelector('.m-expand__close').addEventListener('click', closeExpand);
    return panel;
  });
  const part = name => expandPanel().querySelector(`.m-expand__${name}`);
  const cardByKey = key => doc.querySelector(`[data-expand][data-expand-key="${CSS.escape(key)}"]`);

  function cloneCard(card) {
    const copy = card.cloneNode(true);
    [copy, ...copy.querySelectorAll('*')].forEach(n => {
      ['id', 'for', 'data-expand', 'data-expand-key', 'data-expanded', 'aria-expanded', 'aria-haspopup'].forEach(a => n.removeAttribute(a));
    });
    copy.querySelectorAll('template').forEach(n => n.remove());
    const canvases = card.querySelectorAll('canvas');
    copy.querySelectorAll('canvas').forEach((c, i) => {
      if (canvases[i].width && canvases[i].height) c.getContext('2d').drawImage(canvases[i], 0, 0);
    });
    return copy;
  }

  function surfaceColor(node) {
    for (let n = node; n; n = n.parentElement) {
      const color = getComputedStyle(n).backgroundColor;
      if (!isClear(color)) return color;
    }
    return 'var(--surface)';
  }

  const animateTo = (node, keyframes, duration, options) =>
    node.animate(keyframes, { duration, easing: EASE.out, fill: 'both', ...options });

  function clearExpandAnimations() {
    ['surface', 'face', 'content', 'summary', 'detail', 'close'].forEach(name => part(name).getAnimations().forEach(a => a.cancel()));
    expandPanel().getAnimations().forEach(a => a.cancel());
  }

  const rectTransform = (from, box) =>
    `translate(${from.left - box.left}px, ${from.top - box.top}px) scale(${from.width / box.width}, ${from.height / box.height})`;

  function openExpand(card) {
    const panel = expandPanel();
    if (!card || !panel.hidden) return;
    const key = card.dataset.expandKey || (card.dataset.expandKey = `m-${++expandKeys}`);
    const rect = card.getBoundingClientRect();
    const cs = getComputedStyle(card);
    const run = ++expandRun;

    panel.dataset.key = key;
    panel.setAttribute('aria-label', card.dataset.expandLabel || card.innerText.trim().split('\n')[0].slice(0, 80) || 'Details');
    INHERITED.forEach(name => panel.style.setProperty(name, cs.getPropertyValue(name)));
    panel.style.setProperty('--expand-width', `${Number(card.dataset.expandWidth) || 760}px`);

    const face = part('face');
    const background = surfaceColor(card);
    Object.assign(face.style, { width: `${rect.width}px`, height: `${rect.height}px`, background, borderRadius: cs.borderRadius });
    face.replaceChildren(cloneCard(card));
    part('surface').style.background = background;
    part('surface').style.borderColor = isClear(cs.borderTopColor) || !parseFloat(cs.borderTopWidth) ? '' : cs.borderTopColor;

    const pad = parseFloat(cs.paddingLeft) || 0;
    const summary = part('summary');
    summary.className = `m-expand__summary ${card.className}`;
    summary.replaceChildren(...cloneCard(card).childNodes);
    part('content').style.paddingInline = `${Math.max(0, 24 - pad)}px`;
    const detail = part('detail');
    detail.style.paddingInline = `${pad}px`;
    const template = card.dataset.expand ? doc.querySelector(card.dataset.expand) : card.querySelector('template');
    detail.replaceChildren(...(template ? [template.content.cloneNode(true)] : []));

    panel.hidden = false;
    part('content').scrollTop = 0;
    card.dispatchEvent(new CustomEvent('expand:open', { bubbles: true, detail: { key, card, detail } }));
    const box = panel.getBoundingClientRect();

    card.dataset.expanded = 'true';
    card.setAttribute('aria-expanded', 'true');
    expandStage = stage(panel, { raised: true, lift: false, onClose: collapseExpand });
    part('close').focus({ preventScroll: true });

    clearExpandAnimations();
    if (reduced()) { animateTo(panel, { opacity: [0, 1] }, 120, { easing: 'linear' }); return; }
    const T = rectTransform(rect, box);
    const surface = part('surface');
    animateTo(surface, { transform: [T, 'none'] }, DUR.slow);
    animateTo(surface, { opacity: [0, 1] }, DUR.instant, { easing: 'linear' });
    // The face and the summary travel together, so the cross-fade does not double the text.
    const travel = { transform: [`translate(${rect.left - box.left}px, ${rect.top - box.top}px)`, 'none'] };
    panel.dataset.moving = '';
    animateTo(face, travel, DUR.slow);
    animateTo(summary, travel, DUR.slow);
    animateTo(face, { opacity: [1, 0] }, 140, { delay: 60, easing: 'linear' });
    animateTo(summary, { opacity: [0, 1] }, 140, { delay: 60, easing: 'linear' });
    animateTo(detail, { opacity: [0, 1], translate: ['0 6px', '0 0'] }, DUR.base, { delay: 100 });
    const last = animateTo(part('close'), { opacity: [0, 1] }, DUR.fast, { delay: DUR.slow - DUR.fast, easing: 'linear' });
    // Drop the filled animations so nothing is left overriding the page's styles.
    finished(last).then(() => { if (run === expandRun && expandStage) { clearExpandAnimations(); delete panel.dataset.moving; } });
  }

  function closeExpand() { if (expandStage) expandStage.close(); }

  async function collapseExpand() {
    const panel = expandPanel();
    const key = panel.dataset.key;
    const run = ++expandRun;
    expandStage = null;
    // The list may have been re-rendered: look the card up again.
    const card = cardByKey(key);
    const rect = card && card.getBoundingClientRect();
    const onScreen = rect && rect.width && rect.bottom > 0 && rect.top < innerHeight;

    if (onScreen && !reduced()) {
      const surface = part('surface');
      const face = part('face');
      const now = surface.getBoundingClientRect(); // may still be opening
      const box = panel.getBoundingClientRect();
      const opacity = name => Number(getComputedStyle(part(name)).opacity);
      const from = { face: opacity('face'), summary: opacity('summary'), detail: opacity('detail') };
      card.dataset.expanded = 'true';
      face.replaceChildren(cloneCard(card));
      clearExpandAnimations();
      const D = DUR.base;
      animateTo(part('close'), { opacity: [0, 0] }, 1);
      animateTo(part('detail'), { opacity: [from.detail, 0] }, 80, { easing: 'linear' });
      animateTo(part('summary'), { opacity: [from.summary, 0] }, 120, { easing: 'linear' });
      animateTo(face, { opacity: [from.face, 1] }, 120, { easing: 'linear' });
      const travel = { transform: [now, rect].map(r => `translate(${r.left - box.left}px, ${r.top - box.top}px)`) };
      panel.dataset.moving = '';
      animateTo(face, travel, D);
      animateTo(part('summary'), travel, D);
      animateTo(surface, { opacity: [1, 0] }, 60, { delay: D - 60, easing: 'linear' });
      await finished(animateTo(surface, { transform: [rectTransform(now, box), rectTransform(rect, box)] }, D));
    } else {
      await finished(animateTo(panel, { opacity: [1, 0] }, 120, { easing: 'linear' }));
    }
    if (run !== expandRun) return;

    clearExpandAnimations();
    panel.hidden = true;
    delete panel.dataset.moving;
    ['face', 'summary', 'detail'].forEach(name => part(name).replaceChildren());
    const target = cardByKey(key);
    if (target) {
      delete target.dataset.expanded;
      target.setAttribute('aria-expanded', 'false');
      target.focus({ preventScroll: true });
    }
    (target || doc).dispatchEvent(new CustomEvent('expand:close', { bubbles: true, detail: { key } }));
  }

  // Bubble phase on window: a card's own handlers run first and may preventDefault().
  addEventListener('click', e => {
    const card = closest(e.target, '[data-expand]');
    if (!card || e.defaultPrevented) return;
    const control = closest(e.target, 'a,button,input,select,textarea,label,[data-no-expand]');
    if (control && control !== card && card.contains(control)) return;
    if (String(getSelection())) return;
    openExpand(card);
  });
  doc.addEventListener('keydown', e => {
    if ((e.key !== 'Enter' && e.key !== ' ') || e.repeat || !(e.target instanceof Element)) return;
    if (!e.target.matches('[data-expand]') || e.target.matches('button,a')) return;
    e.preventDefault();
    openExpand(e.target);
  });

  /* ---------- 9. Rubber Band overscroll ---------- */
  const RUBBER = { resistance: .35, max: 80, idle: 70, longest: 320 };
  let rubber = null;
  let rubberQuietUntil = 0;

  const scrolls = node => {
    if (node.scrollHeight <= node.clientHeight + 1) return false;
    if (node === doc.scrollingElement) return true;
    return /auto|scroll/.test(getComputedStyle(node).overflowY);
  };
  const canScroll = (node, dy) => (dy < 0 ? node.scrollTop > 0 : node.scrollTop + node.clientHeight < node.scrollHeight - 1);

  // The content to move and what scrolls it, or null if this wheel is not ours.
  function rubberTarget(e) {
    const content = closest(e.target, '[data-rubber-band]');
    if (!content || closest(e.target, '[data-no-rubber],[data-velocity-tilt],.leaflet-container')) return null;
    for (let n = e.target; n && n !== content; n = n.parentElement) if (scrolls(n)) return null;
    if (content !== doc.scrollingElement && scrolls(content)) return { content, scroller: content, mode: 'children' };
    let scroller = content.parentElement;
    while (scroller && !scrolls(scroller)) scroller = scroller.parentElement;
    return scroller && { content, scroller, mode: 'self' };
  }

  // Set on the moved nodes directly: a custom property on the content would be
  // inherited, and restyle everything inside it on every frame.
  function moveRubber(r) {
    r.nodes.forEach(n => { n.style.translate = `0 ${r.offset.toFixed(2)}px`; });
  }

  function releaseRubber() {
    const r = rubber;
    rubber = null;
    cancelAnimationFrame(r.frame);
    delete r.content.dataset.rubberActive;
    r.nodes.forEach(n => {
      n.style.translate = '';
      n.animate({ translate: [`0 ${r.offset.toFixed(2)}px`, '0 0'] }, { duration: DUR.slow, easing: EASE.spring });
    });
  }

  function tickRubber(now) {
    if (!rubber) return;
    if (now - rubber.last > RUBBER.idle || now - rubber.start > RUBBER.longest) {
      rubberQuietUntil = now + 150; // swallow the trackpad's momentum tail
      releaseRubber();
      return;
    }
    const target = clamp(rubber.over * RUBBER.resistance, -RUBBER.max, RUBBER.max);
    rubber.offset += (target - rubber.offset) * .35;
    moveRubber(rubber);
    rubber.frame = requestAnimationFrame(tickRubber);
  }

  addEventListener('wheel', e => {
    if (!e.deltaY || e.ctrlKey || e.shiftKey || e.buttons || e.defaultPrevented || stages.length || reduced()) return;
    if (!(e.target instanceof Element)) return;
    const now = performance.now();
    if (now < rubberQuietUntil) { rubberQuietUntil = now + 150; return; }
    const hit = rubberTarget(e);
    if (!hit || canScroll(hit.scroller, e.deltaY)) { if (rubber) releaseRubber(); return; }
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? innerHeight : 1);
    if (!rubber || rubber.content !== hit.content) {
      if (rubber) releaseRubber();
      const nodes = hit.mode === 'self' ? [hit.content] : [...hit.content.children];
      rubber = { content: hit.content, nodes, over: 0, offset: 0, start: now, last: now };
      hit.content.dataset.rubberActive = hit.mode;
      rubber.frame = requestAnimationFrame(tickRubber);
    }
    rubber.over -= delta;
    rubber.last = now;
  }, { passive: true });

  /* ---------- 11. Toast and inline feedback ---------- */
  const toastRegion = once(() => {
    const node = el('m-toasts', doc.body);
    node.setAttribute('aria-live', 'polite');
    return node;
  });

  function toast(text, options) {
    const { type = 'info', duration = type === 'error' ? 6000 : 3500 } = options || {};
    const region = toastRegion();
    const node = el('m-toast');
    node.dataset.type = type;
    node.setAttribute('role', type === 'error' ? 'alert' : 'status');
    const message = doc.createElement('span');
    message.textContent = text;
    const close = doc.createElement('button');
    close.type = 'button';
    close.className = 'm-toast__close';
    close.setAttribute('aria-label', 'Dismiss');
    close.innerHTML = CLOSE_ICON;
    node.append(message, close);

    const shift = change => {
      const before = new Map([...region.children].map(n => [n, n.getBoundingClientRect().top]));
      change();
      if (reduced()) return;
      before.forEach((top, n) => {
        const dy = n.isConnected ? top - n.getBoundingClientRect().top : 0;
        if (dy) n.animate({ transform: [`translateY(${dy}px)`, 'none'] }, { duration: DUR.base, easing: EASE.out });
      });
    };
    let timer;
    let gone = false;
    const dismiss = async () => {
      if (gone) return;
      gone = true;
      clearTimeout(timer);
      await finished(node.animate({ opacity: [1, 0] }, { duration: DUR.fast, easing: 'linear', fill: 'forwards' }));
      shift(() => node.remove());
    };
    const arm = () => { clearTimeout(timer); if (duration) timer = setTimeout(dismiss, duration); };

    node.motionDismiss = dismiss;
    [...region.children].slice(0, -2).forEach(n => n.motionDismiss());
    shift(() => region.appendChild(node));
    node.animate(
      reduced() ? { opacity: [0, 1] } : { opacity: [0, 1], translate: ['0 12px', '0 0'] },
      { duration: reduced() ? 120 : DUR.base, easing: EASE.out }
    );
    close.addEventListener('click', dismiss);
    ['pointerenter', 'focusin'].forEach(t => node.addEventListener(t, () => clearTimeout(timer)));
    ['pointerleave', 'focusout'].forEach(t => node.addEventListener(t, arm));
    arm();
    return { dismiss };
  }

  function feedback(target, text, type) {
    if (!target) return;
    target.classList.add('m-feedback');
    target.dataset.type = type || 'info';
    target.setAttribute('role', type === 'error' ? 'alert' : 'status');
    target.textContent = text || '';
    if (!text) return;
    target.animate(
      reduced() ? { opacity: [0, 1] } : { opacity: [0, 1], translate: ['0 -4px', '0 0'] },
      { duration: reduced() ? 120 : DUR.base, easing: EASE.out }
    );
  }

  /* ---------- Attribute upgrades, also after re-renders ---------- */
  function enhance() {
    doc.querySelectorAll('[data-toggle] > input[type="checkbox"]:not([role])').forEach(n => n.setAttribute('role', 'switch'));
    doc.querySelectorAll(`${HOLD}:not([aria-description])`).forEach(n => n.setAttribute('aria-description', holdText(n)));
    doc.querySelectorAll('[data-expand]:not([aria-haspopup])').forEach(n => {
      n.setAttribute('aria-haspopup', 'dialog');
      n.setAttribute('aria-expanded', 'false');
      if (n.matches('button,a[href]')) return;
      if (!n.hasAttribute('tabindex')) n.tabIndex = 0;
      if (!n.hasAttribute('role')) n.setAttribute('role', 'button');
    });
    doc.querySelectorAll('[data-velocity-tilt]').forEach(n => { if (!tilts.has(n)) velocityTilt(n); });
    doc.querySelectorAll('[data-skeleton][aria-busy="true"]').forEach(startSkeleton);
    stages.filter(s => !s.target.isConnected).forEach(s => s.close());
    magnetsDirty = true;
  }

  function init() {
    enhance();
    let queued = false;
    new MutationObserver(records => {
      for (const r of records) {
        if (r.type === 'attributes' && r.target.matches('[data-skeleton]')) {
          if (r.target.getAttribute('aria-busy') === 'true') startSkeleton(r.target);
          else handoffSkeleton(r.target);
        }
      }
      if (queued || !records.some(r => r.type === 'childList')) return;
      queued = true;
      requestAnimationFrame(() => { queued = false; enhance(); });
    }).observe(doc.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['aria-busy'] });
  }
  if (doc.readyState === 'loading') doc.addEventListener('DOMContentLoaded', init);
  else init();

  window.Motion = {
    reduced,
    setReducedMotion,
    hold: { isConfirmed: () => holdPassing },
    skeleton: { start: startSkeleton, handoff: handoffSkeleton, watch: watchSkeleton },
    progressButton,
    progress: setProgress,
    velocityTilt,
    pulse,
    shake,
    expand: { open: openExpand, close: closeExpand },
    stage,
    toast,
    feedback
  };
})();
