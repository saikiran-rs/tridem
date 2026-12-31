// What has to be known before the first paint: the chosen theme and whether the Details panel is open.
for (const k of ['theme', 'panel']) try { const v = JSON.parse(localStorage.getItem('tridem.' + k)); if (/^(light|dark|open)$/.test(v)) document.documentElement.dataset[k] = v; } catch { /* private mode */ }
