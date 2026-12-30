// Makes the colored squares in a map's legend clickable: clicking one shows only
// the hexagons where that subspecies was reported, shaded by its share of reports.
// Clicking it again shows everything. Every map loads this one file.
(function () {
    const MIN_OPACITY = 0.15; // fill for a share close to 0%
    const MAX_OPACITY = 0.85; // fill for a share of 100%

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
            return { row, swatch, name: link.textContent.trim(), color: swatch.style.backgroundColor, key: null };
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

        let selected = null;

        function setVisible(hexagon, visible) {
            const element = hexagon.getElement();
            if (element) element.style.display = visible ? '' : 'none';
        }

        function select(entry) {
            selected = entry;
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
            entries.forEach(other => {
                other.row.style.opacity = !entry || other === entry ? '' : '0.4';
                other.swatch.style.outline = other === entry ? '2px solid #333' : '';
                if (other.key) other.swatch.setAttribute('aria-pressed', other === entry);
            });
        }

        entries.forEach(entry => {
            if (!entry.key) {
                entry.swatch.style.opacity = '0.3';
                entry.swatch.title = `${entry.name}: not reported on this map`;
                return;
            }
            const toggle = () => select(selected === entry ? null : entry);
            entry.swatch.style.cursor = 'pointer';
            entry.swatch.title = `Show only ${entry.name}`;
            entry.swatch.tabIndex = 0;
            entry.swatch.setAttribute('role', 'button');
            entry.swatch.setAttribute('aria-label', `Show only ${entry.name}`);
            entry.swatch.addEventListener('click', toggle);
            entry.swatch.addEventListener('keydown', event => {
                if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    toggle();
                }
            });
        });
        select(null);
    }

    init();
})();
