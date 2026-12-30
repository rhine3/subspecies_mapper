// Makes the subspecies rows in a map's legend interactive. Hovering over one shows only
// the hexagons where that subspecies was reported, shaded by its share of reports.
// Clicking it keeps that view on; clicking it again shows everything.
// Each name's eBird link moves to a small link icon after it. Every map loads this one file.
(function () {
    const MIN_OPACITY = 0.15; // fill for a share close to 0%
    const MAX_OPACITY = 0.85; // fill for a share of 100%
    // Wait (ms) before reacting to the mouse, so that sweeping it down the legend doesn't
    // redraw the map for every square it crosses.
    const HOVER_DELAY = 80;
    // A chain link, drawn in the link's own color
    const LINK_ICON = '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
        'stroke-width="2.5" stroke-linecap="round" style="vertical-align: -1px" aria-hidden="true">' +
        '<path transform="rotate(-45 12 12)" d="M10 7H7a5 5 0 0 0 0 10h3M14 7h3a5 5 0 0 1 0 10h-3M8.5 12h7"/></svg>';

    // Find the legend entry for a subspecies key from the hexagon data. Hybrid names can
    // end with a parent's name ("pandoo x philippensis"), so try the strictest match first.
    function matchLegendName(key, names) {
        const bare = key.replace(/^[\[\]]+|[\[\]]+$/g, '').replace(/^[()]+|[()]+$/g, '');
        const tests = [
            name => name === key || name === bare,
            name => name.endsWith(`(${key})`),
            name => name.endsWith(` ${key}`),
        ];
        for (const test of tests) {
            const index = names.findIndex(test);
            if (index !== -1) return index;
        }
        return -1;
    }

    // Turn a linked name into plain text followed by a small icon that holds the link,
    // so that clicking the name can filter the map instead of leaving it.
    function moveLinkToIcon(link, name) {
        const text = document.createElement('span');
        text.append(...link.childNodes);
        link.replaceWith(text, '\u00a0', link);
        link.innerHTML = LINK_ICON;
        link.title = `${name} on eBird`;
        link.setAttribute('aria-label', link.title);
        link.style.textDecoration = 'none';
    }

    function init() {
        // Folium stores its layers in global variables with random suffixes. Each map has two
        // copies of the hexagons: the colored ones, then invisible ones that show the tooltips.
        const layers = Object.keys(window)
            .filter(name => /^geo_json_[0-9a-f]{32}$/.test(name))
            .map(name => window[name]);
        if (layers.length !== 2) return;
        const [coloredLayer, tooltipLayer] = layers;

        const entries = [...document.querySelectorAll('span[style*="background-color"] + div > a')].map(link => {
            const row = link.parentElement.parentElement;
            const swatch = link.parentElement.previousElementSibling;
            return { row, swatch, link, name: link.textContent.trim(), color: swatch.style.backgroundColor, key: null };
        });
        if (!entries.length) return;

        const keys = new Set();
        coloredLayer.eachLayer(hexagon => {
            Object.keys(hexagon.feature.properties).forEach(key => key !== 'tooltip' && keys.add(key));
        });
        const names = entries.map(entry => entry.name);
        keys.forEach(key => {
            const index = matchLegendName(key, names);
            if (index !== -1) entries[index].key = key;
        });

        let kept = null;  // the entry that was clicked, if any
        let shown = null; // the entry on the map now: the hovered one, or else the kept one
        let hoverTimer = null;

        function setVisible(hexagon, visible) {
            const element = hexagon.getElement();
            if (element) element.style.display = visible ? '' : 'none';
        }

        function drawMap(entry) {
            coloredLayer.eachLayer(hexagon => {
                const share = entry ? hexagon.feature.properties[entry.key] : null;
                setVisible(hexagon, !entry || share > 0);
                if (!entry) {
                    coloredLayer.resetStyle(hexagon);
                } else if (share > 0) {
                    hexagon.setStyle({
                        color: entry.color,
                        fillColor: entry.color,
                        fillOpacity: MIN_OPACITY + (MAX_OPACITY - MIN_OPACITY) * share / 100,
                    });
                }
            });
            tooltipLayer.eachLayer(hexagon => {
                setVisible(hexagon, !entry || hexagon.feature.properties[entry.key] > 0);
            });
        }

        function show(entry) {
            clearTimeout(hoverTimer);
            if (entry !== shown) drawMap(entry);
            shown = entry;
            entries.forEach(other => {
                other.row.style.opacity = !entry || other === entry ? '' : '0.4';
                other.swatch.style.outline = other === kept ? '2px solid #333' : '';
                if (other.key) other.swatch.setAttribute('aria-pressed', other === kept);
            });
        }

        function showSoon(getEntry) {
            clearTimeout(hoverTimer);
            hoverTimer = setTimeout(() => show(getEntry()), HOVER_DELAY);
        }

        entries.forEach(entry => {
            moveLinkToIcon(entry.link, entry.name);
            // Space the rows with padding, so there are no gaps where the hover would drop out
            entry.row.style.paddingTop = entry.row.style.marginTop;
            entry.row.style.marginTop = '0';
            if (!entry.key) {
                entry.swatch.style.opacity = '0.3';
                entry.row.title = `${entry.name}: not reported on this map`;
                return;
            }
            const toggle = () => {
                kept = kept === entry ? null : entry;
                show(kept);
            };
            entry.row.style.cursor = 'pointer';
            entry.row.style.userSelect = 'none';
            entry.row.title = `Show only ${entry.name}`;
            entry.row.addEventListener('click', event => {
                if (!entry.link.contains(event.target)) toggle();
            });
            // Touch screens also send these events on a tap, where only the click should count
            entry.row.addEventListener('pointerenter', event => {
                if (event.pointerType === 'mouse') showSoon(() => entry);
            });
            entry.row.addEventListener('pointerleave', event => {
                if (event.pointerType === 'mouse') showSoon(() => kept);
            });
            // The square stands for the row for keyboards and screen readers
            entry.swatch.tabIndex = 0;
            entry.swatch.setAttribute('role', 'button');
            entry.swatch.setAttribute('aria-label', `Show only ${entry.name}`);
            entry.swatch.addEventListener('keydown', event => {
                if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    toggle();
                }
            });
        });
        show(null);
    }

    init();
})();
