// Makes the subspecies rows in a map's legend interactive. Hovering over one shows only
// the hexagons where that subspecies was reported, shaded by its share of reports.
// Clicking it keeps that view on; clicking it again shows everything.
// Each section can be collapsed, and hidden from the map if there are others.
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

    // Maps of ranges that cross the Pacific turn off Leaflet's worldCopyJump, which assumes a map
    // centered on longitude 0. This does the same around the middle of the range: the world
    // repeats sideways but the hexagons don't, so return to the copy that has them.
    function stayWithHexagons(map, layer) {
        if (!map || map.options.worldCopyJump) return;
        const middle = layer.getBounds().getCenter().lng;
        map.on('moveend', () => {
            const center = map.getCenter();
            const worlds = Math.round((center.lng - middle) / 360);
            if (worlds) map.setView([center.lat, center.lng - 360 * worlds], map.getZoom(), {animate: false});
        });
    }

    function init() {
        // Folium stores its layers in global variables with random suffixes. Each map has two
        // copies of the hexagons: the colored ones, then invisible ones that show the tooltips.
        const layers = Object.keys(window)
            .filter(name => /^geo_json_[0-9a-f]{32}$/.test(name))
            .map(name => window[name]);
        if (layers.length !== 2) return;
        const [coloredLayer, tooltipLayer] = layers;
        stayWithHexagons(coloredLayer._map, coloredLayer);

        // Rows without an eBird link are marked with data-subspecies, or with data-member if
        // they are nested under the group they belong to.
        const entries = [...document.querySelectorAll('span[style*="background-color"] + div')].map(label => {
            const row = label.parentElement;
            const swatch = label.previousElementSibling;
            return {
                row, swatch, link: label.querySelector('a'), member: row.dataset.member,
                name: label.textContent.trim(), color: swatch.style.backgroundColor, key: null, keys: [],
            };
        }).filter(entry => entry.link || entry.member || entry.row.dataset.subspecies
            || entry.row.dataset.group);
        if (!entries.length) return;

        const keys = new Set();
        coloredLayer.eachLayer(hexagon => {
            Object.keys(hexagon.feature.properties).forEach(key => key !== 'tooltip' && keys.add(key));
        });
        const names = entries.map(entry => (entry.member ? '' : entry.name));
        keys.forEach(key => {
            if (/^(member|all):/.test(key)) return;
            // Newer maps store each row's exact name; older ones have only the text shown
            let index = entries.findIndex(entry => entry.row.dataset.subspecies === key);
            if (index === -1) index = matchLegendName(key, names);
            if (index !== -1) entries[index].key = key;
        });
        entries.forEach(entry => {
            // A broad name's row shows everything it can mean
            if (keys.has(entry.row.dataset.group)) entry.key = entry.row.dataset.group;
            if (entry.member && keys.has(`member:${entry.member}`)) entry.key = `member:${entry.member}`;
            // A form's row also shows the subspecies nested under it
            const includes = JSON.parse(entry.row.dataset.includes || '[]').filter(key => keys.has(key));
            entry.keys = [...(entry.key ? [entry.key] : []), ...includes];
        });
        const shareOf = (entry, hexagon) => Math.min(100,
            entry.keys.reduce((sum, key) => sum + (hexagon.feature.properties[key] || 0), 0));

        let kept = null;  // the entry that was clicked, if any
        let shown = null; // the entry on the map now: the hovered one, or else the kept one
        let hoverTimer = null;

        function setVisible(hexagon, visible) {
            const element = hexagon.getElement();
            if (element) element.style.display = visible ? '' : 'none';
        }

        function drawMap(entry) {
            coloredLayer.eachLayer(hexagon => {
                const share = entry ? shareOf(entry, hexagon) : null;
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
                setVisible(hexagon, !entry || shareOf(entry, hexagon) > 0);
            });
        }

        function show(entry) {
            clearTimeout(hoverTimer);
            if (entry !== shown) drawMap(entry);
            shown = entry;
            entries.forEach(other => {
                other.row.style.opacity = !entry || other === entry ? '' : '0.4';
                other.swatch.style.outline = other === kept ? '2px solid #333' : '';
                if (other.keys.length) other.swatch.setAttribute('aria-pressed', other === kept);
            });
        }

        function showSoon(getEntry) {
            clearTimeout(hoverTimer);
            hoverTimer = setTimeout(() => show(getEntry()), HOVER_DELAY);
        }

        entries.forEach(entry => {
            if (entry.link) moveLinkToIcon(entry.link, entry.name);
            // Space the rows with padding, so there are no gaps where the hover would drop out
            entry.row.style.paddingTop = entry.row.style.marginTop;
            entry.row.style.marginTop = '0';
            if (!entry.keys.length) {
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
                if (!entry.link || !entry.link.contains(event.target)) toggle();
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
        setUpSections(entries, coloredLayer, () => {
            kept = null;
            drawMap(null);
            show(null);
        });
        show(null);
    }

    // Mix the colors of the sections still showing, by their share of a hexagon's reports.
    // Each hexagon's usual color already includes everything, so this is only for hiding some.
    function mixColors(properties, entries) {
        const parts = [];
        let parent = null; // [color, share left] of the row that members are nested under
        entries.forEach(entry => {
            if (!entry.key || entry.hidden) return;
            let share = properties[entry.key] || 0;
            if (entry.member) {
                share = parent ? Math.min(share, parent[1]) : 0;
                if (parent) parent[1] -= share;
                parts.push([entry.color, share]);
            } else {
                parent = [entry.color, share];
                parts.push(parent);
            }
        });
        const total = parts.reduce((sum, part) => sum + part[1], 0);
        if (!total) return '#999999';
        const rgb = [0, 0, 0];
        parts.forEach(([color, share]) => color.match(/\d+/g).slice(0, 3).forEach((value, i) => {
            rgb[i] += value * share / total;
        }));
        return `rgb(${rgb.map(Math.round).join(', ')})`;
    }

    // Give each section a triangle that collapses it. With more than one section, each also gets
    // a checkbox that hides it from the map; hiding collapses it and showing expands it.
    function setUpSections(entries, coloredLayer, redraw) {
        const legend = entries[0].row.parentElement;
        const sections = [...legend.children].filter(e => e.children.length === 1 && e.firstElementChild.tagName === 'B')
            .map((heading, i) => {
                const rows = document.createElement('div');
                rows.id = `section-${i}`;
                while (heading.nextElementSibling && heading.nextElementSibling.querySelector('span + div')
                        && entries.some(entry => entry.row === heading.nextElementSibling)) {
                    rows.append(heading.nextElementSibling);
                }
                heading.after(rows);
                return {heading, rows, entries: entries.filter(entry => entry.row.parentElement === rows)};
            });
        const usualStyle = coloredLayer.options.style;

        sections.forEach(section => {
            const {heading, rows} = section;
            const title = heading.textContent;
            const label = document.createElement('label');
            const triangle = document.createElement('button');
            triangle.type = 'button';
            triangle.style.cssText = 'border: 0; background: none; padding: 2px 6px; font-size: 10px; cursor: pointer;';
            triangle.setAttribute('aria-controls', rows.id);
            section.setOpen = open => {
                rows.style.display = open ? '' : 'none';
                triangle.textContent = open ? '\u25BC' : '\u25B6';
                triangle.setAttribute('aria-expanded', open);
                triangle.title = `${open ? 'Collapse' : 'Expand'} ${title}`;
                triangle.setAttribute('aria-label', triangle.title);
            };
            triangle.addEventListener('click', () => section.setOpen(rows.style.display === 'none'));
            if (sections.length > 1) {
                const box = document.createElement('input');
                box.type = 'checkbox';
                box.checked = true;
                box.title = `Show ${title} on the map`;
                box.style.cssText = 'width: 11px; height: 11px; margin: 0 4px 0 0; vertical-align: -1px;';
                box.addEventListener('change', () => {
                    section.entries.forEach(entry => { entry.hidden = !box.checked; });
                    section.setOpen(box.checked);
                    const hiding = entries.some(entry => entry.hidden);
                    coloredLayer.options.style = !hiding ? usualStyle : hexagon => {
                        const color = mixColors(hexagon.properties, entries);
                        return {...usualStyle(hexagon), color, fillColor: color};
                    };
                    redraw();
                });
                label.style.cursor = 'pointer';
                label.append(box);
            }
            label.append(...heading.childNodes);
            heading.append(label, triangle);
            section.setOpen(true);
        });

        // Collapse sections, last ones first, until every heading fits without scrolling. Then
        // reopen any that turn out to fit.
        if (sections.length > 1) {
            const fits = () => legend.scrollHeight <= legend.clientHeight + 1;
            const closed = [];
            [...sections].reverse().forEach(section => {
                if (fits()) return;
                section.setOpen(false);
                closed.unshift(section);
            });
            closed.forEach(section => {
                section.setOpen(true);
                if (!fits()) section.setOpen(false);
            });
        }
    }

    init();
})();
