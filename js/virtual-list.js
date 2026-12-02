/* ==========================================================================
   js/virtual-list.js
   - Dynamic-height Virtual Scroller backed by a Fenwick Tree (Binary Indexed Tree)
   - O(log N) scroll offset lookup & O(log N) dynamic height updates
   - Zero layout thrashing: ResizeObserver updates exact heights lazily
   - Automatic CSS max-height scaling for 100,000+ virtual slices
   ========================================================================== */
(function (global) {
  "use strict";

  const AIStudio = (global.AIStudio = global.AIStudio || {});

  const MAX_CSS_HEIGHT = 12_000_000; // Stay safely under Chrome/Firefox 16.7M px limit

  class FenwickTree {
    constructor(size = 0) {
      this.size = size;
      this.tree = new Float64Array(size + 1);
      this.values = new Float64Array(size);
      this.total = 0;
    }

    /** O(N) linear-time construction */
    reset(heights) {
      const n = heights.length;
      this.size = n;
      this.values = new Float64Array(n);
      this.tree = new Float64Array(n + 1);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const h = heights[i];
        this.values[i] = h;
        sum += h;
        const idx = i + 1;
        this.tree[idx] += h;
        const parent = idx + (idx & -idx);
        if (parent <= n) {
          this.tree[parent] += this.tree[idx];
        }
      }
      this.total = sum;
    }

    /** O(log N) point update */
    set(index, newHeight) {
      if (index < 0 || index >= this.size) return 0;
      const delta = newHeight - this.values[index];
      if (Math.abs(delta) < 0.5) return 0;
      this.values[index] = newHeight;
      this.total += delta;
      for (let i = index + 1; i <= this.size; i += i & -i) {
        this.tree[i] += delta;
      }
      return delta;
    }

    get(index) {
      return this.values[index] || 0;
    }

    /** O(log N) prefix sum of [0 .. index - 1] = top offset of `index` */
    offsetOf(index) {
      let sum = 0;
      for (let i = Math.min(index, this.size); i > 0; i -= i & -i) {
        sum += this.tree[i];
      }
      return sum;
    }

    /** O(log N) binary lifting: largest index whose offsetOf(index) <= target */
    findIndexAtOffset(target) {
      if (this.size === 0 || target <= 0) return 0;
      if (target >= this.total) return this.size - 1;

      let pos = 0;
      let acc = 0;
      let bit = 1;
      while ((bit << 1) <= this.size) bit <<= 1;

      while (bit > 0) {
        const next = pos + bit;
        if (next <= this.size && acc + this.tree[next] <= target) {
          acc += this.tree[next];
          pos = next;
        }
        bit >>= 1;
      }
      return Math.min(pos, this.size - 1);
    }
  }

  class VirtualList {
    constructor(options) {
      this.viewport = options.viewport;
      this.spacer = options.spacer;
      this.layer = options.layer;
      this.estimateHeight = options.estimateHeight;
      this.renderItem = options.renderItem;
      this.updateItem = options.updateItem || null;
      this.onVisibleChange = options.onVisibleChange || null;
      this.overscanPx = options.overscanPx || 600;

      this.items = [];
      this.measuredHeights = new Map(); // key -> measured px
      this.fenwick = new FenwickTree(0);
      this.mounted = new Map(); // key -> { el, index }
      this.visibleRange = { start: 0, end: -1 };
      this.scrollScheduled = false;
      this.stickyBottom = true;

      this._onScroll = this._onScroll.bind(this);
      this._onResize = this._onResize.bind(this);

      this.viewport.addEventListener("scroll", this._onScroll, { passive: true });
      window.addEventListener("resize", this._onResize, { passive: true });

      this.resizeObserver = new ResizeObserver((entries) => {
        this._handleElementResizes(entries);
      });
    }

    setOverscan(px) {
      this.overscanPx = px;
      this.render();
    }

    /** Virtual-to-CSS coordinate scale when total height exceeds browser limit */
    _getScale() {
      const total = this.fenwick.total;
      if (total <= MAX_CSS_HEIGHT) return 1;
      return MAX_CSS_HEIGHT / total;
    }

    _getVirtualScrollTop() {
      const scale = this._getScale();
      if (scale === 1) return this.viewport.scrollTop;
      const maxCssScroll = Math.max(1, MAX_CSS_HEIGHT - this.viewport.clientHeight);
      const maxVirtualScroll = Math.max(1, this.fenwick.total - this.viewport.clientHeight);
      return (this.viewport.scrollTop / maxCssScroll) * maxVirtualScroll;
    }

    _setVirtualScrollTop(virtualTop) {
      const scale = this._getScale();
      if (scale === 1) {
        this.viewport.scrollTop = virtualTop;
        return;
      }
      const maxCssScroll = Math.max(1, MAX_CSS_HEIGHT - this.viewport.clientHeight);
      const maxVirtualScroll = Math.max(1, this.fenwick.total - this.viewport.clientHeight);
      this.viewport.scrollTop = (virtualTop / maxVirtualScroll) * maxCssScroll;
    }

    setItems(items, opts = {}) {
      const wasAtBottom = this.isNearBottom();
      this.items = items;

      const n = items.length;
      const heights = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const item = items[i];
        const cached = this.measuredHeights.get(item.key);
        heights[i] = cached != null ? cached : this.estimateHeight(item);
      }

      // Prune measured heights map if it grows huge
      if (this.measuredHeights.size > 4000) {
        const activeKeys = new Set();
        for (let i = 0; i < n; i++) activeKeys.add(items[i].key);
        for (const k of this.measuredHeights.keys()) {
          if (!activeKeys.has(k)) this.measuredHeights.delete(k);
        }
      }

      this.fenwick.reset(heights);
      this._syncSpacerHeight();

      // Remove mounted nodes whose keys no longer exist
      const validKeys = new Set();
      for (let i = 0; i < n; i++) validKeys.add(items[i].key);
      for (const [key, entry] of this.mounted.entries()) {
        if (!validKeys.has(key)) {
          this.resizeObserver.unobserve(entry.el);
          entry.el.remove();
          this.mounted.delete(key);
        }
      }

      if (opts.scrollToBottom || (opts.preserveStickiness && wasAtBottom)) {
        this.scrollToBottom();
      } else {
        this.render();
      }
    }

    /** Fast O(1) DOM update for active streaming block without rebuilding the list */
    refreshItem(index) {
      const item = this.items[index];
      if (!item) return;
      const entry = this.mounted.get(item.key);
      if (!entry) {
        this.render();
        return;
      }
      if (this.updateItem) {
        this.updateItem(entry.el, item, index);
      }
      // ResizeObserver automatically adjusts Fenwick tree height & sticky bottom
    }

    isNearBottom(threshold = 90) {
      const remaining =
        this.viewport.scrollHeight - (this.viewport.scrollTop + this.viewport.clientHeight);
      return remaining <= threshold;
    }

    scrollToBottom() {
      this._syncSpacerHeight();
      this.stickyBottom = true;
      this.viewport.scrollTop = this.viewport.scrollHeight;
      this.render();
    }

    scrollToTop() {
      this.stickyBottom = false;
      this.viewport.scrollTop = 0;
      this.render();
    }

    scrollToIndex(index, align = "center") {
      if (index < 0 || index >= this.items.length) return;
      this.stickyBottom = false;
      const offset = this.fenwick.offsetOf(index);
      const itemHeight = this.fenwick.get(index);
      const vpHeight = this.viewport.clientHeight;
      let target = offset;
      if (align === "center") {
        target = Math.max(0, offset - (vpHeight - itemHeight) / 2);
      } else if (align === "start") {
        target = Math.max(0, offset - 12);
      }
      this._setVirtualScrollTop(target);
      this.render();
    }

    _syncSpacerHeight() {
      const cssHeight = Math.min(this.fenwick.total, MAX_CSS_HEIGHT);
      this.spacer.style.height = `${Math.max(0, Math.ceil(cssHeight))}px`;
    }

    _onScroll() {
      this.stickyBottom = this.isNearBottom(80);
      if (!this.scrollScheduled) {
        this.scrollScheduled = true;
        requestAnimationFrame(() => {
          this.scrollScheduled = false;
          this.render();
        });
      }
    }

    _onResize() {
      this.render();
    }

    _handleElementResizes(entries) {
      let anchorDelta = 0;
      let changed = false;
      const virtualTop = this._getVirtualScrollTop();

      for (const roEntry of entries) {
        const el = roEntry.target;
        const key = el.dataset.vkey;
        const entry = this.mounted.get(key);
        if (!entry) continue;

        const newH = Math.ceil(roEntry.borderBoxSize?.[0]?.blockSize ?? el.getBoundingClientRect().height);
        if (newH <= 0) continue;

        const oldH = this.fenwick.get(entry.index);
        if (Math.abs(newH - oldH) >= 1) {
          this.measuredHeights.set(key, newH);
          const topBefore = this.fenwick.offsetOf(entry.index);
          const delta = this.fenwick.set(entry.index, newH);
          changed = true;

          // If an item *above* the current viewport changed height while scrolling upward,
          // compensate scrollTop so the visible content stays rock-solid.
          if (!this.stickyBottom && topBefore + oldH < virtualTop) {
            anchorDelta += delta;
          }
        }
      }

      if (changed) {
        this._syncSpacerHeight();
        if (this.stickyBottom) {
          this.viewport.scrollTop = this.viewport.scrollHeight;
        } else if (anchorDelta !== 0 && this._getScale() === 1) {
          this.viewport.scrollTop += anchorDelta;
        }
        this._repositionMounted();
      }
    }

    _repositionMounted() {
      const scale = this._getScale();
      const virtualTop = this._getVirtualScrollTop();
      const cssTop = this.viewport.scrollTop;

      for (const [, entry] of this.mounted.entries()) {
        const vOffset = this.fenwick.offsetOf(entry.index);
        // When scaled, position relative to viewport's cssTop so items render at 1:1 visual spacing!
        const y = scale === 1 ? vOffset : cssTop + (vOffset - virtualTop);
        entry.el.style.transform = `translate3d(0, ${Math.round(y)}px, 0)`;
      }
    }

    render() {
      const n = this.items.length;
      if (n === 0) {
        this.clear();
        if (this.onVisibleChange) {
          this.onVisibleChange({ start: 0, end: -1, mountedCount: 0, totalCount: 0 });
        }
        return;
      }

      const vpHeight = this.viewport.clientHeight || 800;
      const virtualTop = this._getVirtualScrollTop();
      const startPx = Math.max(0, virtualTop - this.overscanPx);
      const endPx = virtualTop + vpHeight + this.overscanPx;

      const startIdx = this.fenwick.findIndexAtOffset(startPx);
      const endIdx = Math.min(n - 1, this.fenwick.findIndexAtOffset(endPx) + 1);

      this.visibleRange.start = startIdx;
      this.visibleRange.end = endIdx;

      const neededKeys = new Set();
      for (let i = startIdx; i <= endIdx; i++) {
        neededKeys.add(this.items[i].key);
      }

      // Unmount out-of-window nodes
      for (const [key, entry] of this.mounted.entries()) {
        if (!neededKeys.has(key)) {
          this.resizeObserver.unobserve(entry.el);
          entry.el.remove();
          this.mounted.delete(key);
        }
      }

      // Mount newly visible nodes in one DocumentFragment batch
      const frag = document.createDocumentFragment();
      const scale = this._getScale();
      const cssTop = this.viewport.scrollTop;

      for (let i = startIdx; i <= endIdx; i++) {
        const item = this.items[i];
        const vOffset = this.fenwick.offsetOf(i);
        const y = scale === 1 ? vOffset : cssTop + (vOffset - virtualTop);

        let entry = this.mounted.get(item.key);
        if (!entry) {
          const el = this.renderItem(item, i);
          el.dataset.vkey = item.key;
          el.style.transform = `translate3d(0, ${Math.round(y)}px, 0)`;
          entry = { el, index: i };
          this.mounted.set(item.key, entry);
          frag.appendChild(el);
          this.resizeObserver.observe(el);
        } else {
          entry.index = i;
          entry.el.style.transform = `translate3d(0, ${Math.round(y)}px, 0)`;
        }
      }

      if (frag.childNodes.length > 0) {
        this.layer.appendChild(frag);
      }

      if (this.onVisibleChange) {
        this.onVisibleChange({
          start: startIdx,
          end: endIdx,
          mountedCount: this.mounted.size,
          totalCount: n,
        });
      }
    }

    clear() {
      for (const [, entry] of this.mounted.entries()) {
        this.resizeObserver.unobserve(entry.el);
        entry.el.remove();
      }
      this.mounted.clear();
      this.items = [];
      this.fenwick.reset([]);
      this.spacer.style.height = "0px";
    }
  }

  AIStudio.FenwickTree = FenwickTree;
  AIStudio.VirtualList = VirtualList;
})(window);
