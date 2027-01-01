/* NG-S01 // 64D Foundation Embedding + Sentinel-2 L2A Sector Sweeper & Cadastre Ledger */
(function () {
  "use strict";

  const STAC_URL = "https://earth-search.aws.element84.com/v1/search";
  const SWEEP_INTERVAL_SEC = 15;
  const DATA_POLL_MS = 60000;
  const FEEDBACK_STORAGE_KEY = "ng_s01_site_feedback_v1";
  const CRITICAL_TAGS = new Set([
    "rare_earth_critical",
    "lithium_pegmatite",
    "tin_columbite",
    "gold",
    "lead_zinc_barite",
  ]);

  const COMMODITY_LABELS = {
    rare_earth_critical: "RARE-EARTH/MONAZITE",
    lithium_pegmatite: "LITHIUM",
    tin_columbite: "TIN/COLUMBITE",
    gold: "GOLD",
    lead_zinc_barite: "LEAD/ZINC/BARITE",
    limestone: "LIMESTONE",
    marble_dolomite: "MARBLE/DOLOMITE",
    granite: "GRANITE",
    coal: "COAL",
    iron_laterite: "IRON/LATERITE",
    sand_clay_laterite: "LATERITE/CLAY",
  };

  function loadFeedbackMap() {
    try {
      return JSON.parse(localStorage.getItem(FEEDBACK_STORAGE_KEY) || "{}") || {};
    } catch (_) {
      return {};
    }
  }

  const app = {
    stats: null,
    sitesFeatures: [],
    filteredSites: [],
    licenses: [],
    queue: [],
    ciLog: [],
    metrics: null,
    selectedSiteId: null,
    map: null,
    siteLayer: null,
    reticleLayer: null,
    layerById: new Map(),
    sweepRunning: false,
    sweepIdx: 0,
    sweepCountdown: SWEEP_INTERVAL_SEC,
    sweepPasses: [],
    probeMode: false,
    timerHandle: null,
    lastUpdatedStamp: "",
    feedback: loadFeedbackMap(),
  };

  const TIER_SHORT = {
    tier_4_field_verified: ["VERIFIED", "emerald"],
    tier_3_multi_source_active: ["EYE-AUDITED WORKINGS", "emerald"],
    tier_1_open_satellite_seed: ["OPEN SEED · EYE-AUDITED", "teal"],
    tier_2_ai_detected: ["CANDIDATE · WORKINGS SEEN", "amber"],
  };

  const MATCH_SHORT = {
    title_confirmed: ["TITLE CONFIRMED", "emerald"],
    title_probable: ["TITLE PROBABLE", "teal"],
    candidate_extraction_titles: ["CANDIDATE TITLES", ""],
    unmatched_off_cadastre: ["OFF-GRID", "accent"],
    exploration_only_in_lga: ["EL-ONLY", "accent"],
    revoked_or_expired_match: ["REVOKED/EXP", "accent"],
  };

  function esc(v) {
    return String(v ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function feedbackVerdict(siteId) {
    const fb = app.feedback[siteId];
    return fb && ["confirmed", "rejected", "unsure"].includes(fb.verdict) ? fb.verdict : "";
  }

  function isHiddenByFeedback(siteId) {
    const verdict = feedbackVerdict(siteId);
    // Rejected sites are removed locally. Unsure sites are also withheld
    // from the published map/list until a second reviewer decides.
    return verdict === "rejected" || verdict === "unsure";
  }

  function effectiveTier(p) {
    if (feedbackVerdict(p.site_id) === "confirmed") return "tier_4_field_verified";
    return p.verification_tier;
  }

  function polyStyle(p) {
    const tier = effectiveTier(p);
    const isOffGrid =
      p.license_match_status === "unmatched_off_cadastre" ||
      p.license_match_status === "revoked_or_expired_match";

    if (tier === "tier_4_field_verified" || tier === "tier_3_multi_source_active") {
      const c = isOffGrid ? "#d94e34" : "#10b981";
      return { color: c, weight: 2.8, fillColor: c, fillOpacity: 0.24, dashArray: null };
    }
    if (tier === "tier_1_open_satellite_seed") {
      const c = isOffGrid ? "#d94e34" : "#06b6d4";
      return { color: c, weight: 2.4, fillColor: c, fillOpacity: 0.22, dashArray: null };
    }
    // tier_2_ai_detected: high-contrast dashed Amber Gold (never white!)
    return {
      color: isOffGrid ? "#d94e34" : "#f59e0b",
      weight: 2.4,
      fillColor: "#f59e0b",
      fillOpacity: 0.2,
      dashArray: "6 3",
    };
  }

  function updateFeedbackCounter() {
    const el = document.getElementById("feedback-count");
    if (el) el.textContent = String(Object.keys(app.feedback || {}).length);
  }

  async function recordSiteFeedback(siteId, verdict) {
    if (!["confirmed", "rejected", "unsure"].includes(verdict)) return;
    app.feedback[siteId] = {
      site_id: siteId,
      verdict,
      timestamp_utc: new Date().toISOString(),
    };
    try {
      localStorage.setItem(FEEDBACK_STORAGE_KEY, JSON.stringify(app.feedback));
    } catch (_) {}
    updateFeedbackCounter();

    // Best-effort sync if running against local FastAPI server. That
    // endpoint is binary, so never send "unsure" through it: doing so
    // would misrecord the site as inactive instead of second-review.
    if (verdict !== "unsure") {
      fetch("./api/v1/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          site_id: siteId,
          confirmed_active: verdict === "confirmed",
          notes: verdict === "rejected" ? "user_rejected_false_positive" : "user_confirmed_pit",
        }),
      }).catch(() => {});
    }

    if (verdict === "rejected") {
      document.getElementById("site-drawer").classList.add("hidden");
      app.selectedSiteId = null;
    }
    applySiteFilters();
    renderPriorityList();
    renderTelemetry();
    if (verdict === "confirmed" || verdict === "unsure") {
      // Keep the drawer open for unsure so the vote can be changed; the
      // site itself is already withheld from map/list/telemetry above.
      selectSite(siteId, false);
    }
  }

  function haversineKm(lat1, lon1, lat2, lon2) {
    const R = 6371;
    const dLat = ((lat2 - lat1) * Math.PI) / 180;
    const dLon = ((lon2 - lon1) * Math.PI) / 180;
    const a =
      Math.sin(dLat / 2) ** 2 +
      Math.cos((lat1 * Math.PI) / 180) *
        Math.cos((lat2 * Math.PI) / 180) *
        Math.sin(dLon / 2) ** 2;
    return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(Math.max(0, 1 - a)));
  }


  function initTargetCrosshair(map) {
    const STORAGE_KEY = "ng_s01_target_captures_v1";
    const crosshairEl = document.getElementById("target-crosshair");
    const barEl = document.getElementById("target-bar");
    const coordsEl = document.getElementById("target-coords");
    const zoomEl = document.getElementById("target-zoom");
    const btnCapture = document.getElementById("btn-target-capture");
    const btnGoogle = document.getElementById("btn-target-google");
    const btnCopy = document.getElementById("btn-target-copy");
    const btnList = document.getElementById("btn-target-list");
    const listCountEl = document.getElementById("target-list-n");
    const btnUndo = document.getElementById("btn-target-undo");
    const listEl = document.getElementById("target-list");
    const countEl = document.getElementById("target-count");
    const itemsEl = document.getElementById("target-items");
    const btnCopyAll = document.getElementById("btn-target-copy-all");
    const btnClear = document.getElementById("btn-target-clear");
    const btnClose = document.getElementById("btn-target-close");
    const btnGoto = document.getElementById("btn-target-goto");
    const gotoPanel = document.getElementById("goto-panel");
    const gotoInput = document.getElementById("goto-input");
    const gotoHint = document.getElementById("goto-hint");
    const btnGotoJump = document.getElementById("btn-goto-jump");
    const btnGotoClose = document.getElementById("btn-goto-close");
    if (!coordsEl || !btnCapture) return;

    let captures = [];
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      if (Array.isArray(raw)) captures = raw;
    } catch (_) {}

    let listOpen = false;
    let lastDeleted = null;
    let undoTimer = 0;
    let rafId = 0;
    let flashTimers = new WeakMap();
    const markerLayer = L.layerGroup().addTo(map);

    const fmt = (c) => `${c.lat.toFixed(6)}, ${c.lng.toFixed(6)}`;

    function save() {
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify(captures)); } catch (_) {}
    }

    function copyText(text) {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
      } else {
        fallbackCopy(text);
      }
    }

    function fallbackCopy(text) {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.cssText = "position:fixed;opacity:0;pointer-events:none";
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); } catch (_) {}
      document.body.removeChild(ta);
    }

    function flashEl(el, label, ms = 1100) {
      const orig = el.dataset.origLabel || el.textContent;
      el.dataset.origLabel = orig;
      el.textContent = label;
      clearTimeout(flashTimers.get(el));
      flashTimers.set(el, setTimeout(() => { el.textContent = orig; }, ms));
    }

    function showUndo(snapshot) {
      lastDeleted = snapshot;
      if (btnUndo) btnUndo.classList.remove("hidden");
      clearTimeout(undoTimer);
      undoTimer = setTimeout(() => {
        lastDeleted = null;
        if (btnUndo) btnUndo.classList.add("hidden");
      }, 4000);
    }

    function setListOpen(open) {
      listOpen = open && captures.length > 0;
      listEl.classList.toggle("hidden", !listOpen);
      btnList.setAttribute("aria-expanded", String(listOpen));
    }

    function render() {
      markerLayer.clearLayers();
      const n = captures.length;
      btnList.classList.toggle("hidden", n === 0);
      listCountEl.textContent = String(n);
      countEl.textContent = `CAPTURED ${n}`;
      if (n === 0) setListOpen(false);

      itemsEl.innerHTML = "";
      captures.forEach((cap, idx) => {
        L.circleMarker([cap.lat, cap.lng], {
          radius: 3.5,
          color: "#ffffff",
          weight: 1.5,
          fillColor: "#0a0a0a",
          fillOpacity: 1,
          interactive: true,
        }).bindTooltip(`T${idx + 1} · ${cap.lat.toFixed(6)}, ${cap.lng.toFixed(6)}`, {
          direction: "top",
          offset: [0, -4],
        }).addTo(markerLayer);

        const row = document.createElement("div");
        row.className = "target-row";

        const itemBtn = document.createElement("button");
        itemBtn.type = "button";
        itemBtn.className = "target-item";
        itemBtn.innerHTML = `<b>T${idx + 1}</b><span>${cap.lat.toFixed(6)}, ${cap.lng.toFixed(6)}</span>`;
        itemBtn.addEventListener("click", () => {
          const txt = `${cap.lat.toFixed(6)}, ${cap.lng.toFixed(6)}`;
          copyText(txt);
          map.panTo([cap.lat, cap.lng], { animate: true });
          flashEl(itemBtn.querySelector("span"), "COPIED ✓", 900);
        });

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "target-del";
        delBtn.setAttribute("aria-label", `Delete T${idx + 1}`);
        delBtn.textContent = "×";
        delBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          showUndo(captures.slice());
          captures.splice(idx, 1);
          save();
          render();
        });

        row.appendChild(itemBtn);
        row.appendChild(delBtn);
        itemsEl.appendChild(row);
      });
    }

    function updateCoords() {
      const c = map.getCenter();
      coordsEl.textContent = fmt(c);
      if (zoomEl) zoomEl.textContent = `z${map.getZoom()}`;
    }

    function scheduleUpdate() {
      if (rafId) return;
      rafId = requestAnimationFrame(() => {
        rafId = 0;
        updateCoords();
      });
    }

    map.on("movestart zoomstart", () => {
      if (crosshairEl) crosshairEl.classList.add("is-moving");
      if (barEl) barEl.classList.add("is-moving");
      if (listOpen) setListOpen(false);
      scheduleUpdate();
    });
    map.on("move zoom", scheduleUpdate);
    map.on("moveend zoomend", () => {
      if (crosshairEl) crosshairEl.classList.remove("is-moving");
      if (barEl) barEl.classList.remove("is-moving");
      updateCoords();
    });

    btnCapture.addEventListener("click", () => {
      const c = map.getCenter();
      const entry = {
        lat: Number(c.lat.toFixed(6)),
        lng: Number(c.lng.toFixed(6)),
        zoom: map.getZoom(),
        at: new Date().toISOString(),
      };
      captures.push(entry);
      save();
      setListOpen(false);
      render();
      copyText(fmt(c));
      flashEl(btnCapture, "SAVED ✓");
    });

    if (btnGoogle) {
      btnGoogle.addEventListener("click", () => {
        const c = map.getCenter();
        const z = Math.max(3, Math.min(20, Math.round(map.getZoom())));
        window.open(
          `https://www.google.com/maps/@?api=1&map_action=map&center=${c.lat.toFixed(6)},${c.lng.toFixed(6)}&zoom=${z}&basemap=satellite`,
          "_blank",
          "noopener"
        );
      });
    }

    btnCopy.addEventListener("click", () => {
      const c = map.getCenter();
      copyText(fmt(c));
      flashEl(coordsEl, "COPIED ✓", 900);
    });

    // GO TO: paste coordinates (single, T-list, or Google Maps link) and jump.
    function parseCoords(text) {
      if (!text) return [];
      const out = [];
      // Google Maps links: @lat,lng,17z or ?q=lat,lng or center=lat,lng&zoom=17
      const gm = text.match(/@(-?\d{1,2}(?:\.\d+)?),(-?\d{1,3}(?:\.\d+)?)(?:,(\d+(?:\.\d+)?)z)?/)
        || text.match(/[?&](?:q|center|ll)=(-?\d{1,2}(?:\.\d+)?),(-?\d{1,3}(?:\.\d+)?)/);
      if (gm) {
        const zoomM = text.match(/[?&]zoom=(\d+(?:\.\d+)?)/);
        out.push({ lat: Number(gm[1]), lng: Number(gm[2]), zoom: gm[3] ? Number(gm[3]) : (zoomM ? Number(zoomM[1]) : null) });
        return out;
      }
      // Plain / T-list lines: "6.964924, 3.105400", "T1: 6.964924, 3.105400 (z17)"
      const re = /(-?\d{1,2}\.\d+)\s*[, ]\s*(-?\d{1,3}\.\d+)(?:\s*\(?\s*z\s*(\d+(?:\.\d+)?)\s*\)?)?/g;
      let m;
      while ((m = re.exec(text)) !== null) {
        const lat = Number(m[1]);
        const lng = Number(m[2]);
        if (Math.abs(lat) <= 90 && Math.abs(lng) <= 180 && !(lat === 0 && lng === 0)) {
          out.push({ lat, lng, zoom: m[3] ? Number(m[3]) : null });
        }
      }
      return out;
    }

    function setGotoOpen(open) {
      if (!gotoPanel) return;
      gotoPanel.classList.toggle("hidden", !open);
      if (btnGoto) btnGoto.setAttribute("aria-expanded", String(open));
      if (open && gotoInput) {
        gotoInput.classList.remove("is-error");
        if (gotoHint) {
          gotoHint.classList.remove("is-error");
          gotoHint.textContent = "Accepts lat, lng · T1: lat, lng (z17) · Google Maps link · a whole T-list (jumps to first, adds all to LIST)";
        }
        setTimeout(() => { gotoInput.focus(); gotoInput.select(); }, 30);
      }
    }

    function gotoJump() {
      if (!gotoInput) return;
      const pts = parseCoords(gotoInput.value.trim());
      if (!pts.length) {
        gotoInput.classList.add("is-error");
        if (gotoHint) {
          gotoHint.classList.add("is-error");
          gotoHint.textContent = "NO COORDINATE FOUND — paste like 6.964924, 3.105400";
        }
        return;
      }
      const first = pts[0];
      const z = first.zoom != null && isFinite(first.zoom)
        ? Math.max(3, Math.min(19, first.zoom))
        : Math.max(map.getZoom(), 16);
      map.setView([first.lat, first.lng], z, { animate: true });
      if (pts.length > 1) {
        // Whole list pasted: keep every pin in LIST so none are lost.
        let added = 0;
        pts.forEach((p) => {
          const dup = captures.some((c) => Math.abs(c.lat - p.lat) < 1e-6 && Math.abs(c.lng - p.lng) < 1e-6);
          if (!dup) {
            captures.push({
              lat: Number(p.lat.toFixed(6)),
              lng: Number(p.lng.toFixed(6)),
              zoom: p.zoom != null ? p.zoom : z,
              at: new Date().toISOString(),
            });
            added += 1;
          }
        });
        save();
        render();
        if (btnGoto) flashEl(btnGoto, `+${added} ✓`, 1400);
      } else if (btnGoto) {
        flashEl(btnGoto, "THERE ✓", 1200);
      }
      gotoInput.value = "";
      setGotoOpen(false);
    }

    if (btnGoto) btnGoto.addEventListener("click", () => setGotoOpen(gotoPanel && gotoPanel.classList.contains("hidden")));
    if (btnGotoClose) btnGotoClose.addEventListener("click", () => setGotoOpen(false));
    if (btnGotoJump) btnGotoJump.addEventListener("click", gotoJump);
    if (gotoInput) {
      gotoInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); gotoJump(); }
        if (e.key === "Escape") setGotoOpen(false);
        e.stopPropagation();
      });
      gotoInput.addEventListener("paste", () => {
        // Let the pasted text land, then jump straight away if it parses.
        setTimeout(() => { if (parseCoords(gotoInput.value.trim()).length) gotoJump(); }, 40);
      });
    }

    btnList.addEventListener("click", () => setListOpen(!listOpen));
    if (btnClose) btnClose.addEventListener("click", () => setListOpen(false));

    if (btnCopyAll) {
      btnCopyAll.addEventListener("click", () => {
        const lines = captures.map((c, i) => `T${i + 1}: ${c.lat.toFixed(6)}, ${c.lng.toFixed(6)} (z${c.zoom ?? ""})`);
        copyText(lines.join("\n"));
        flashEl(btnCopyAll, "COPIED ✓");
      });
    }

    if (btnClear) {
      btnClear.addEventListener("click", () => {
        if (!captures.length) return;
        showUndo(captures.slice());
        captures = [];
        save();
        render();
      });
    }

    if (btnUndo) {
      btnUndo.addEventListener("click", () => {
        if (!lastDeleted) return;
        captures = lastDeleted;
        lastDeleted = null;
        clearTimeout(undoTimer);
        btnUndo.classList.add("hidden");
        save();
        render();
      });
    }

    updateCoords();
    render();
  }
  function initMap() {
    const map = L.map("map", {
      zoomControl: true, preferCanvas: true, attributionControl: true,
      zoomSnap: 0.25, zoomDelta: 0.5, wheelPxPerZoomLevel: 90,
      inertia: true, easeLinearity: 0.18, fadeAnimation: true,
      zoomAnimation: true, markerZoomAnimation: true, worldCopyJump: true,
    });
    map.fitBounds([[4.2, 2.6], [13.9, 14.7]], { padding: [12, 12], maxZoom: 6 });
    map.attributionControl.setPrefix(false);
    const tileOpts = { maxZoom: 19, maxNativeZoom: 17, keepBuffer: 4, crossOrigin: true };
    const esriAttr = "Esri, Vantor, Earthstar Geographics, and the GIS User Community";
    const imagery = () => L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { ...tileOpts, attribution: esriAttr }
    );
    const roads = () => L.tileLayer(
      "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}",
      { ...tileOpts, opacity: 0.85 }
    );
    const labels = () => L.tileLayer(
      "https://services.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
      { ...tileOpts, opacity: 0.9 }
    );
    // Legal free basemaps only: Esri World Imagery (attributed), EOX
    // Sentinel-2 cloudless 2025 (CC BY-NC-SA 4.0, in-house non-commercial),
    // Esri World Street Map. No Google/Bing tiles:
    // Google requires billed Maps Platform key and bans scraping/tracing;
    // Bing free keys retired 2025-06-30.
    const basemaps = {
      hybrid: L.layerGroup([imagery(), roads(), labels()]),
      sat: L.layerGroup([imagery()]),
      s2: L.layerGroup([
        L.tileLayer(
          "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2025_3857/default/g/{z}/{y}/{x}.jpg",
          { ...tileOpts, maxNativeZoom: 14,
            attribution: "EOxCloudless https://cloudless.eox.at by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2025)" }
        ),
        labels(),
      ]),
      streets: L.layerGroup([
        L.tileLayer(
          "https://services.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
          { ...tileOpts, attribution: esriAttr }
        ),
      ]),
    };
    let activeBase = "hybrid";
    try {
      const saved = localStorage.getItem("ng_s01_basemap_v1");
      if (saved && basemaps[saved]) activeBase = saved;
    } catch (_) {}
    basemaps[activeBase].addTo(map);
    document.querySelectorAll("[data-basemap]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.basemap === activeBase);
      btn.setAttribute("aria-pressed", String(btn.dataset.basemap === activeBase));
      btn.addEventListener("click", () => {
        const next = btn.dataset.basemap;
        if (!basemaps[next] || next === activeBase) return;
        map.removeLayer(basemaps[activeBase]);
        basemaps[next].addTo(map);
        activeBase = next;
        try { localStorage.setItem("ng_s01_basemap_v1", next); } catch (_) {}
        document.querySelectorAll("[data-basemap]").forEach((b) => {
          b.classList.toggle("active", b.dataset.basemap === next);
          b.setAttribute("aria-pressed", String(b.dataset.basemap === next));
        });
      });
    });

    app.siteLayer = L.geoJSON([], {
      style: (feat) => polyStyle(feat.properties),
      pointToLayer: (feat, latlng) => {
        const s = polyStyle(feat.properties);
        return L.circleMarker(latlng, {
          radius: 4.5, color: s.color, weight: 2,
          fillColor: s.fillColor, fillOpacity: 0.85,
        });
      },
      onEachFeature: (feat, layer) => {
        const sid = feat.properties.site_id;
        app.layerById.set(sid, layer);
        const [tLbl] = TIER_SHORT[effectiveTier(feat.properties)] || ["SITE"];
        layer.bindTooltip(`${sid} · ${tLbl} · ${feat.properties.area_ha} ha`, { sticky: true });
        layer.on("click", (ev) => {
          if (app.probeMode) return;
          L.DomEvent.stopPropagation(ev);
          selectSite(sid, false);
        });
      },
    }).addTo(map);

    // Verified lobe dots: one small marker on every tapped pin of a
    // Mustafa-verified complex. The complex still counts as 1 site;
    // its representative marker sits on the exact medoid tapped pin
    // (never an averaged centroid, which can land on empty forest).
    app.lobeLayer = L.layerGroup().addTo(map);

    app.reticleLayer = L.layerGroup().addTo(map);

    map.on("click", (ev) => {
      if (!app.probeMode) return;
      const { lat, lng } = ev.latlng;
      const pad = 0.045;
      runLiveStacProbe({
        label: `PROBE ${lat.toFixed(3)}, ${lng.toFixed(3)}`,
        state: "MANUAL",
        lga: `${lat.toFixed(3)} / ${lng.toFixed(3)}`,
        bbox: [lng - pad, lat - pad, lng + pad, lat + pad],
        center: [lat, lng],
      });
    });

    app.map = map;
    initTargetCrosshair(map);
  }

  function renderTelemetry() {
    const st = app.stats || {};
    const visibleCount = app.sitesFeatures.filter(
      (f) => !isHiddenByFeedback(f.properties.site_id)
    ).length;
    const siteCount = visibleCount || st.total_sites || 0;
    document.getElementById("kpi-sites").textContent = siteCount.toLocaleString();
    // Bind the update-details summary to the exact same count as
    // 01 / SITES and the hazard banner so they can never drift
    // (299 vs 300 contradiction, 2027-01-01 screenshot).
    const updSummary = document.getElementById("update-summary-count");
    if (updSummary) {
      updSummary.textContent =
        `UPDATE 2027-01-01 // ${siteCount.toLocaleString()} SITES ON MAP · HOLD ACTIVE`;
    }
    const tiers = st.sites_by_tier || {};
    const multiActive =
      st.multi_source_confirmed_sites != null
        ? st.multi_source_confirmed_sites
        : (tiers.tier_3_multi_source_active || 0) + (tiers.tier_4_field_verified || 0);
    document.getElementById("kpi-ai").textContent = (multiActive || 0).toLocaleString();
    document.getElementById("kpi-area").textContent = Math.round(st.total_area_ha || 0).toLocaleString();
    document.getElementById("kpi-lic").textContent = (st.valid_mco_licenses || 0).toLocaleString();
    const m = st.sites_by_match_status || {};
    const anomalies =
      (m.unmatched_off_cadastre || 0) +
      (m.exploration_only_in_lga || 0) +
      (m.revoked_or_expired_match || 0);
    document.getElementById("kpi-unmatched").textContent = anomalies.toLocaleString();
    document.getElementById("kpi-sectors").textContent = `${st.lgas_scanned || 0}/${st.lgas_total || 774}`;
    const aucEl = document.getElementById("kpi-auc");
    if (aucEl) aucEl.textContent = st.model_roc_auc != null ? Number(st.model_roc_auc).toFixed(3) : "—";

    const pct = st.lgas_total ? Math.min(100, Math.round((100 * (st.lgas_scanned || 0)) / st.lgas_total)) : 0;
    document.getElementById("coverage-bar").style.width = `${Math.max(1, pct)}%`;
    document.getElementById("coverage-summary").textContent = `${st.lgas_scanned || 0} / ${st.lgas_total || 774} SECTORS SWEPT (${pct}%)`;
    document.getElementById("ci-log-date").textContent = (st.updated_at_utc || "").slice(0, 16).replace("T", " ") + " UTC";
    if (!app.sweepPasses.length && !app.probeMode) {
      document.getElementById("live-ticker").textContent =
        `UPDATED 2027-01-01 // ${(visibleCount || st.total_sites || 0).toLocaleString()} SITES · HOLD: DETECTOR UNCERTIFIED, NO AI PROMOTION · ${st.lgas_scanned || 0}/${st.lgas_total || 774} SECTORS`;
    }

    const kv = document.getElementById("model-kv");
    if (app.metrics) {
      const aefPct =
        app.metrics.foundation_embedding_coverage_pct != null
          ? `${Number(app.metrics.foundation_embedding_coverage_pct).toFixed(0)}%`
          : `${app.metrics.n_features || 80}D`;
      kv.innerHTML = `
        <div><span class="micro-label">ROC-AUC</span><strong>${Number(app.metrics.roc_auc || 0).toFixed(3)}</strong></div>
        <div><span class="micro-label">PR-AUC</span><strong>${Number(app.metrics.pr_auc || 0).toFixed(3)}</strong></div>
        <div><span class="micro-label">F1</span><strong>${Number(app.metrics.f1 || 0).toFixed(3)}</strong></div>
        <div><span class="micro-label">PREC</span><strong>${Number(app.metrics.precision || 0).toFixed(3)}</strong></div>
        <div><span class="micro-label">AEF-64D</span><strong>${esc(aefPct)}</strong></div>
        <div><span class="micro-label">SAMPLES</span><strong>${Number(app.metrics.total_samples || 0).toLocaleString()}</strong></div>`;
    }
    updateFeedbackCounter();
  }

  function populateStates() {
    const sSel = document.getElementById("site-state");
    const lSel = document.getElementById("lic-state");
    const prevS = sSel.value;
    const prevL = lSel.value;
    sSel.innerHTML = `<option value="">STATE: ALL</option>`;
    lSel.innerHTML = `<option value="">STATE: ALL</option>`;
    [...new Set(app.sitesFeatures.map((f) => f.properties.state).filter(Boolean))].sort().forEach((st) => {
      const o = document.createElement("option");
      o.value = st;
      o.textContent = st.toUpperCase();
      sSel.appendChild(o);
    });
    [...new Set(app.licenses.map((r) => r.s).filter(Boolean))].sort().forEach((st) => {
      const o = document.createElement("option");
      o.value = st;
      o.textContent = st.toUpperCase();
      lSel.appendChild(o);
    });
    sSel.value = prevS;
    lSel.value = prevL;
  }

  function formatCommodityBadges(commodities) {
    const list = (commodities || []).filter((c) => c && c !== "other_solid_mineral");
    return list.slice(0, 2).map((c) => {
      const lbl = COMMODITY_LABELS[c] || c.replaceAll("_", " ").toUpperCase();
      const cls = CRITICAL_TAGS.has(c) ? "accent" : "";
      return `<span class="row-tag ${cls}">${esc(lbl)}</span>`;
    }).join("");
  }

  function applySiteFilters(resetLimit = true) {
    if (resetLimit) app.siteRenderLimit = 150;
    const q = document.getElementById("site-q").value.trim().toLowerCase();
    const stF = document.getElementById("site-state").value;
    const trEl = document.getElementById("site-track");
    const trF = trEl ? trEl.value : "";
    const commF = document.getElementById("site-commodity").value;
    const clsF = document.getElementById("site-class").value;
    const tierF = document.getElementById("site-tier").value;
    const matchF = document.getElementById("site-match").value;
    const minArea = Number(document.getElementById("site-min-area").value || 0);
    document.getElementById("site-min-area-val").textContent = String(minArea);

    app.filteredSites = app.sitesFeatures.filter((f) => {
      const p = f.properties;
      if (isHiddenByFeedback(p.site_id)) return false;

      const tier = effectiveTier(p);
      const track = p.mine_track || "industrial";
      if (stF && p.state !== stF) return false;
      if (trF && track !== trF) return false;
      if (commF) {
        const comms = p.inferred_commodities || [];
        if (commF === "__critical__") {
          if (!comms.some((c) => CRITICAL_TAGS.has(c))) return false;
        } else if (!comms.includes(commF)) {
          return false;
        }
      }
      if (clsF && p.spectral_mineral_class !== clsF) return false;
      if (tierF === "confirmed_only") {
        if (tier === "tier_2_ai_detected") return false;
      } else if (tierF && tier !== tierF) {
        return false;
      }
      if (matchF && p.license_match_status !== matchF) return false;
      if (minArea > 0 && (Number(p.area_ha) || 0) < minArea) return false;
      if (q) {
        const hay = `${p.site_id} ${p.name} ${p.state} ${p.lga} ${track} ${(p.inferred_commodities || []).join(" ")} ${(p.matched_holders || []).join(" ")} ${(p.matched_license_codes || []).join(" ")} ${p.detection_source || p.source || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    app.layerById.clear();
    app.siteLayer.clearLayers();
    app.siteLayer.addData({ type: "FeatureCollection", features: app.filteredSites });

    if (app.lobeLayer) {
      app.lobeLayer.clearLayers();
      app.filteredSites.forEach((f) => {
        const lobes = f.properties.lobe_pins;
        if (!Array.isArray(lobes) || lobes.length < 2) return;
        const s = polyStyle(f.properties);
        lobes.forEach(([lat, lon]) => {
          L.circleMarker([lat, lon], {
            radius: 3.5, color: s.color, weight: 1.5,
            fillColor: s.fillColor, fillOpacity: 0.9,
          })
            .on("click", (ev) => {
              if (app.probeMode) return;
              L.DomEvent.stopPropagation(ev);
              selectSite(f.properties.site_id, false);
            })
            .addTo(app.lobeLayer);
        });
      });
    }

    const renderLimit = app.siteRenderLimit || 150;
    const totalSites = app.filteredSites.length;
    document.getElementById("site-count-label").textContent =
      totalSites > renderLimit
        ? `SHOWING ${renderLimit} OF ${totalSites} SITES`
        : `${totalSites} SITES`;
    const loadAllBtn = document.getElementById("btn-load-all-sites");
    if (loadAllBtn) loadAllBtn.classList.toggle("hidden", totalSites <= renderLimit);
    const list = document.getElementById("site-list");
    list.innerHTML = "";
    app.filteredSites.slice(0, renderLimit).forEach((f) => {
      const p = f.properties;
      const tier = effectiveTier(p);
      const trackLbl = (p.mine_track || "industrial") === "artisanal" ? "ASM" : "IND";
      const [tLbl, tCls] = TIER_SHORT[tier] || ["SITE", ""];
      const [mLbl, mCls] = MATCH_SHORT[p.license_match_status] || ["—", ""];
      const el = document.createElement("div");
      el.className = "row-item" + (p.site_id === app.selectedSiteId ? " selected" : "");
      el.dataset.siteId = p.site_id;
      el.innerHTML = `
        <div class="row-top">
          <span class="row-id">${esc(p.site_id)} · ${esc(p.lga || "—")}, ${esc(p.state || "—")}</span>
          <span class="row-metric">${Number(p.area_ha).toFixed(1)}HA</span>
        </div>
        <div class="row-sub">${p.centroid_lat.toFixed(4)}, ${p.centroid_lon.toFixed(4)} · EYE-AUDITED · P${Math.round(p.priority_score || 0)}</div>
        <div class="row-tags">
          <span class="row-tag">${trackLbl}</span>
          <span class="row-tag ${tCls}">${esc(tLbl)}</span>
          <span class="row-tag ${mCls}">${esc(mLbl)}</span>
          ${formatCommodityBadges(p.inferred_commodities)}
        </div>`;
      el.addEventListener("click", () => selectSite(p.site_id, true));
      list.appendChild(el);
    });
  }

  function applyLicenseFilters() {
    const q = document.getElementById("lic-q").value.trim().toLowerCase();
    const st = document.getElementById("lic-state").value;
    const tt = document.getElementById("lic-type").value;
    const comm = document.getElementById("lic-commodity").value;
    const indOnly = document.getElementById("lic-ind-only").checked;

    const hits = app.licenses.filter((r) => {
      if (st && r.s !== st) return false;
      if (tt && r.t !== tt) return false;
      if (indOnly && !r.p) return false;
      if (comm && !(r.c || []).includes(comm) && !(r.m || "").toLowerCase().includes(comm)) return false;
      if (q) {
        const hay = `${r.id} ${r.h} ${r.m} ${r.s} ${r.l}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    document.getElementById("lic-count-label").textContent = `${Math.min(150, hits.length)} / ${hits.length.toLocaleString()} TITLES`;
    const list = document.getElementById("lic-list");
    list.innerHTML = "";
    hits.slice(0, 150).forEach((r) => {
      const el = document.createElement("div");
      el.className = "row-item";
      el.innerHTML = `
        <div class="row-top">
          <span class="row-loc">${esc(r.h)}</span>
          <span class="row-metric">${esc(r.id)}</span>
        </div>
        <div class="row-sub">${esc(r.s)} / ${esc(r.l)} · ${Number(r.a || 0).toFixed(2)} KM² (${r.cu || 0} CU)</div>
        <div class="row-tags">
          <span class="row-tag ${r.st === "valid" ? "solid" : "accent"}">${esc(r.st)}</span>
          <span class="row-tag">${esc(r.m)}</span>
          ${r.e ? `<span class="row-tag">EXP ${esc(r.e)}</span>` : ""}
        </div>`;
      el.addEventListener("click", () => {
        document.getElementById("site-q").value = r.l || r.s || "";
        document.getElementById("site-state").value = r.s || "";
        switchTab("sites");
        applySiteFilters();
      });
      list.appendChild(el);
    });
  }

  function renderPriorityList() {
    const list = document.getElementById("priority-list");
    list.innerHTML = "";
    app.sitesFeatures
      .filter((f) => !isHiddenByFeedback(f.properties.site_id))
      .slice(0, 60)
      .forEach((f) => {
        const p = f.properties;
        const [tLbl, tCls] = TIER_SHORT[effectiveTier(p)] || ["SITE", ""];
        const [mLbl, mCls] = MATCH_SHORT[p.license_match_status] || ["—", ""];
        const el = document.createElement("div");
        el.className = "row-item";
        el.innerHTML = `
          <div class="row-top">
            <span class="row-id">${esc(p.site_id)} · ${esc(p.lga)}, ${esc(p.state)}</span>
            <span class="row-metric">P${Math.round(p.priority_score || 0)}</span>
          </div>
          <div class="row-sub">${Number(p.area_ha).toFixed(1)} HA · ${p.centroid_lat.toFixed(4)}, ${p.centroid_lon.toFixed(4)}</div>
          <div class="row-tags">
            <span class="row-tag ${tCls}">${esc(tLbl)}</span>
            <span class="row-tag ${mCls}">${esc(mLbl)}</span>
            ${formatCommodityBadges(p.inferred_commodities)}
          </div>`;
        el.addEventListener("click", () => selectSite(p.site_id, true));
        list.appendChild(el);
      });
  }

  function renderCiLog() {
    const box = document.getElementById("ci-log");
    box.innerHTML = "";
    (app.ciLog || []).slice(0, 40).forEach((e) => {
      const el = document.createElement("div");
      el.className = "row-item";
      el.innerHTML = `
        <div class="row-top">
          <span class="row-id">${esc(e.lga || e.aoi)}, ${esc(e.state || "")}</span>
          <span class="row-metric">${e.detections || 0} PITS</span>
        </div>
        <div class="row-sub">${esc(e.status)} · ${esc(e.scene_date || "—")} · CLOUD ${e.cloud_cover != null ? e.cloud_cover + "%" : "—"}</div>`;
      box.appendChild(el);
    });
  }

  function drawReticle(bbox, label) {
    app.reticleLayer.clearLayers();
    const bounds = [
      [bbox[1], bbox[0]],
      [bbox[3], bbox[2]],
    ];
    L.rectangle(bounds, {
      color: "#d94e34",
      weight: 2,
      dashArray: "6 4",
      fillColor: "#d94e34",
      fillOpacity: 0.08,
    })
      .bindTooltip(label, { permanent: false, sticky: true })
      .addTo(app.reticleLayer);
  }

  async function runLiveStacProbe(target, syncMap) {
    const ts = new Date().toISOString().slice(11, 19);
    document.getElementById("active-sector-name").textContent = target.label.toUpperCase();
    document.getElementById("live-ticker").textContent = `[${ts}Z] LATEST SCENE CHECK // ${target.label.toUpperCase()}...`;
    drawReticle(target.bbox, target.label);
    const drawerHidden = document.getElementById("site-drawer").classList.contains("hidden");
    if (syncMap && drawerHidden && app.map && target.center) {
      app.map.setView(target.center, Math.max(app.map.getZoom(), 11), { animate: true });
    }

    const localSites = app.sitesFeatures.filter((f) => {
      const p = f.properties;
      return (
        !isHiddenByFeedback(p.site_id) &&
        haversineKm(target.center[0], target.center[1], p.centroid_lat, p.centroid_lon) <= 12
      );
    }).length;

    try {
      const resp = await fetch(STAC_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          collections: ["sentinel-2-l2a"],
          bbox: target.bbox.map((x) => Number(x.toFixed(5))),
          datetime: "2025-11-01T00:00:00Z/2026-12-31T23:59:59Z",
          query: { "eo:cloud_cover": { lt: 35 } },
          limit: 1,
          sortby: [{ field: "properties.datetime", direction: "desc" }],
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const feat = (data.features || [])[0];
      const entry = {
        time: ts,
        label: target.label,
        state: target.state,
        lga: target.lga,
        sceneId: feat ? feat.id : "NO CLEAR PASS",
        date: feat ? String(feat.properties.datetime || "").slice(0, 10) : "—",
        cloud: feat ? Number(feat.properties["eo:cloud_cover"] || 0).toFixed(1) + "%" : "—",
        localSites,
        thumb: feat && feat.assets && feat.assets.thumbnail ? feat.assets.thumbnail.href : null,
      };
      app.sweepPasses.unshift(entry);
      if (app.sweepPasses.length > 50) app.sweepPasses.pop();

      document.getElementById("live-ticker").textContent =
        `[${entry.time}Z] LATEST SCENE CHECK · ${entry.label.toUpperCase()} · ${entry.date} · CLOUD ${entry.cloud} · ${localSites} INDEXED SITE(S) NEARBY`;

      if (entry.thumb) {
        document.getElementById("stac-preview-box").classList.remove("hidden");
        document.getElementById("stac-preview-img").src = entry.thumb;
        document.getElementById("stac-preview-meta").innerHTML =
          `<b>${esc(entry.label)}</b><br/>${esc(entry.sceneId)}<br/>DATE: ${esc(entry.date)} · CLOUD: ${esc(entry.cloud)}<br/>INDEXED SITES NEARBY: ${localSites}`;
      }
      renderSweepLog();
    } catch (_err) {
      document.getElementById("live-ticker").textContent =
        `[${ts}Z] LATEST SCENE CHECK · ${target.label.toUpperCase()} · IMAGERY CATALOG TEMPORARILY UNAVAILABLE`;
    }
  }

  function renderSweepLog() {
    const n = app.sweepPasses.length;
    document.getElementById("sweep-pass-count").textContent = `${n} ${n === 1 ? "CHECK" : "CHECKS"}`;
    const box = document.getElementById("sweep-log");
    box.innerHTML = "";
    app.sweepPasses.forEach((e) => {
      const el = document.createElement("div");
      el.className = "row-item";
      el.innerHTML = `
        <div class="row-top">
          <span class="row-id">[${esc(e.time)}Z] ${esc(e.label)}</span>
          <span class="row-metric">${e.localSites} SITE(S)</span>
        </div>
        <div class="row-sub">${esc(e.sceneId)} · ${esc(e.date)} · CLOUD ${esc(e.cloud)}</div>`;
      box.appendChild(el);
    });
  }

  function stepNextSector(syncMap) {
    if (!app.queue.length) return;
    const q = app.queue[app.sweepIdx % app.queue.length];
    app.sweepIdx = (app.sweepIdx + 1) % app.queue.length;
    const pad = 0.045;
    runLiveStacProbe(
      {
        label: `${q.lga_name}, ${q.state_name}`,
        state: q.state_name,
        lga: q.lga_name,
        bbox: [q.centroid_lon - pad, q.centroid_lat - pad, q.centroid_lon + pad, q.centroid_lat + pad],
        center: [q.centroid_lat, q.centroid_lon],
      },
      Boolean(syncMap)
    );
  }

  function startSweepTimer() {
    if (app.timerHandle) clearInterval(app.timerHandle);
    app.timerHandle = setInterval(() => {
      if (!app.sweepRunning) return;
      app.sweepCountdown -= 1;
      if (app.sweepCountdown <= 0) {
        app.sweepCountdown = SWEEP_INTERVAL_SEC;
        stepNextSector(true);
      }
      document.getElementById("sweep-clock").innerHTML =
        `00:${String(app.sweepCountdown).padStart(2, "0")}<sup>S</sup>`;
    }, 1000);
  }

  function buildSingleKml(feat) {
    const p = feat.properties;
    const g = feat.geometry || {};
    let ring = [];
    if (g.type === "Polygon" && g.coordinates) ring = g.coordinates[0];
    else if (g.type === "MultiPolygon" && g.coordinates) ring = g.coordinates[0][0];
    const coords = ring.map((pt) => `${pt[0].toFixed(5)},${pt[1].toFixed(5)},0`).join(" ");
    const polyXml = ring.length >= 3
      ? `<Placemark><name>${esc(p.site_id)} Perimeter</name><Polygon><outerBoundaryIs><LinearRing><coordinates>${coords}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>`
      : "";
    return `<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>${esc(p.name)}</name><Placemark><name>${esc(p.site_id)}</name><Point><coordinates>${p.centroid_lon},${p.centroid_lat},0</coordinates></Point></Placemark>${polyXml}</Document></kml>`;
  }

  function selectSite(siteId, zoomTo) {
    const feat = app.sitesFeatures.find((f) => f.properties.site_id === siteId);
    if (!feat) return;
    app.selectedSiteId = siteId;
    document.querySelectorAll("#site-list .row-item").forEach((el) => {
      el.classList.toggle("selected", el.dataset.siteId === siteId);
    });
    const p = feat.properties;
    const layer = app.layerById.get(siteId);
    if (layer && zoomTo) {
      app.map.fitBounds(layer.getBounds().pad(0.45), { maxZoom: 16 });
      if (app.map.getZoom() < 15) {
        app.map.setView([p.centroid_lat, p.centroid_lon], 15);
      }
    } else if (zoomTo) {
      app.map.setView([p.centroid_lat, p.centroid_lon], 16);
    }

    const tier = effectiveTier(p);
    const [tLbl, tCls] = TIER_SHORT[tier] || ["SITE", ""];
    const [mLbl, mCls] = MATCH_SHORT[p.license_match_status] || ["—", ""];
    const gmaps = `https://www.google.com/maps/@?api=1&map_action=map&center=${p.centroid_lat},${p.centroid_lon}&zoom=16&basemap=satellite`;
    const provText = (p.detection_source || p.source || "unknown").replaceAll("_", " ").toUpperCase();
    const activityText =
      tier === "tier_4_field_verified"
        ? "FIELD VERIFIED"
        : tier === "tier_3_multi_source_active"
          ? "EYE-AUDITED WORKINGS (SPOIL/BENCH/HAUL)"
          : tier === "tier_2_ai_detected"
            ? "UNVERIFIED CANDIDATE"
            : p.is_active
              ? "ACTIVE (AUDITED SEED)"
              : "ARCHIVAL SEED (UNAUDITED)";
    const matchConfPct = p.match_confidence == null ? null : Math.round(p.match_confidence * 100);
    const matchBasis = (p.match_basis || "lga_attribute_rank").replaceAll("_", " ").toUpperCase();
    const poolSize = Number(p.candidate_pool_size || 0);
    const cuCount = Number(p.cu_count_est || 0);
    const licsHtml =
      (p.matched_license_details || [])
        .map(
          (l, idx) => `
      <div class="sheet-lic ${l.status !== "valid" ? "alert" : ""}">
        <strong>#${idx + 1} ${esc(l.id)}</strong> [${esc(l.status.toUpperCase())}${l.pool_basis && l.pool_basis !== "same_lga" ? " · " + esc(l.pool_basis.replaceAll("_", " ").toUpperCase()) : ""}] — ${esc(l.holder)}<br/>
        <span class="micro-label" style="margin-top:2px">${esc(l.mineral)} · ${Number(l.area_sqkm || 0).toFixed(2)} KM² ${l.expiry ? "· EXP " + esc(l.expiry) : ""}${l.rank_score != null ? " · RANK " + Number(l.rank_score).toFixed(1) : ""}</span>
      </div>`
        )
        .join("") || `<div class="sheet-lic alert">NO CANDIDATE TITLE RECORDED IN ${esc(p.lga || "SECTOR")}.</div>`;

    const compTag = p.component_class
      ? `<span class="row-tag">${esc(String(p.component_class).toUpperCase())}</span>`
      : "";
    const voteVerdict = feedbackVerdict(p.site_id);
    const voteStatus =
      voteVerdict === "unsure"
        ? "YOUR VOTE: UNSURE — SECOND REVIEWER · NOT PUBLISHED"
        : voteVerdict === "confirmed"
          ? "YOUR VOTE: CONFIRMED PIT"
          : voteVerdict === "rejected"
            ? "YOUR VOTE: REJECTED SITE"
            : "VOTE: CONFIRM PIT · UNSURE · REJECT SITE";
    document.getElementById("site-drawer").classList.remove("hidden");
    document.getElementById("drawer-body").innerHTML = `
      <div class="row-tags" style="margin-top:0">
        <span class="row-tag ${tCls}">${esc(tLbl)}</span>
        <span class="row-tag ${mCls}">${esc(mLbl)}</span>
        ${compTag}
        ${formatCommodityBadges(p.inferred_commodities)}
      </div>
      <div class="sheet-title">${esc(p.name || p.lga || "—")}</div><div class="micro-label">${esc(p.lga || "—")}, ${esc(p.state || "—")}</div>
      <div class="micro-label">${esc(p.site_id)} · ${p.centroid_lat.toFixed(5)}, ${p.centroid_lon.toFixed(5)}</div>
      ${p.town_nearest ? `<div class="micro-label" style="margin-top:2px">NEAREST TOWN: ${esc(p.town_nearest)} (${(Number(p.town_distance_m || 0) / 1000).toFixed(1)} KM, OPENSTREETMAP)</div>` : ""}
      ${p.holder_witness ? `<div class="micro-label" style="margin-top:2px">HOLDER WITNESS (${esc((p.holder_witness_strength || "weak").toUpperCase())}, NOT GEOMETRY-VERIFIED): ${esc(p.holder_witness)} (${(Number(p.holder_witness_distance_m || 0) / 1000).toFixed(1)} KM)</div>` : ""}
      ${p.component_note ? `<div class="micro-label" style="margin-top:2px">${esc(p.component_note)}</div>` : ""}
      <div class="micro-label" style="margin-top:2px">SOURCE: ${esc(provText)} · STATUS: ${esc(activityText)}</div>
      <div class="sheet-grid">
        <div><span class="micro-label">AREA / CU EST</span><strong>${Number(p.area_ha).toFixed(2)} HA (${cuCount} CU)</strong></div>
        <div><span class="micro-label">PRIORITY</span><strong>${Math.round(p.priority_score || 0)} / 100</strong></div>
        <div><span class="micro-label">EYE AUDIT</span><strong>${p.verified_eye ? "WORKINGS SEEN" : "UNVERIFIED"}</strong></div>
        <div><span class="micro-label">CANDIDATE TITLES</span><strong>${poolSize} IN LGA (NOT GEOMETRY-VERIFIED)</strong></div>
        <div><span class="micro-label">21→26 CLEARED</span><strong>${Number(p.expansion_2021_2026_pct || 0).toFixed(1)}%</strong></div>
        <div><span class="micro-label">LAST PASS</span><strong>${esc(p.last_observed || "—")}</strong></div>
      </div>
      <div class="vote-status" id="vote-status">${esc(voteStatus)}</div>
      <div class="export-actions vote-actions" style="margin-bottom:6px">
        <button type="button" class="action-btn${voteVerdict === "confirmed" ? " vote-active" : ""}" id="btn-confirm-site" aria-pressed="${voteVerdict === "confirmed"}" title="Confirm pit — saved locally in your browser">CONFIRM PIT</button>
        <button type="button" class="action-btn${voteVerdict === "unsure" ? " vote-active" : ""}" id="btn-unsure-site" aria-pressed="${voteVerdict === "unsure"}" title="Unsure — saved locally, withheld from the published map/list for a second reviewer">UNSURE</button>
        <button type="button" class="action-btn primary${voteVerdict === "rejected" ? " vote-active" : ""}" id="btn-reject-site" aria-pressed="${voteVerdict === "rejected"}" title="Reject site — saved locally, hides site">REJECT SITE</button>
      </div>
      <div class="export-actions" style="margin-bottom:8px">
        <button class="action-btn" id="btn-dl-kml">KML</button>
        <button class="action-btn" id="btn-copy-gps">COPY GPS</button>
        <a class="action-btn" href="${gmaps}" target="_blank" rel="noopener">MAPS</a>
      </div>
      <div class="micro-label">RANKED CANDIDATE TITLES (${esc(matchBasis)} — NOT GEOMETRY-VERIFIED)</div>
      ${licsHtml}
    `;

    document.getElementById("btn-confirm-site").onclick = () => recordSiteFeedback(p.site_id, "confirmed");
    document.getElementById("btn-unsure-site").onclick = () => recordSiteFeedback(p.site_id, "unsure");
    document.getElementById("btn-reject-site").onclick = () => recordSiteFeedback(p.site_id, "rejected");
    document.getElementById("btn-copy-gps").onclick = () => {
      navigator.clipboard?.writeText(`${p.centroid_lat.toFixed(5)}, ${p.centroid_lon.toFixed(5)}`);
      document.getElementById("btn-copy-gps").textContent = "COPIED";
    };
    document.getElementById("btn-dl-kml").onclick = () => {
      const blob = new Blob([buildSingleKml(feat)], { type: "application/vnd.google-earth.kml+xml" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${p.site_id}.kml`;
      a.click();
      URL.revokeObjectURL(url);
    };
  }

  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${name}`));
  }

  async function loadAllData(isPoll) {
    const bust = `?t=${Date.now()}`;
    const stResp = await fetch(`./data/stats.json${bust}`);
    const st = await stResp.json();
    if (isPoll && st.updated_at_utc === app.lastUpdatedStamp) return;
    app.lastUpdatedStamp = st.updated_at_utc || "";
    app.stats = st;

    const [sitesResp, licResp, qResp, logResp, mResp] = await Promise.all([
      fetch(`./data/sites.geojson${bust}`),
      fetch(`./data/licenses_registry.json${bust}`),
      fetch(`./data/lga_priority_queue.json${bust}`),
      fetch(`./data/last_scan_log.json${bust}`),
      fetch(`./data/model_metrics.json${bust}`),
    ]);
    app.sitesFeatures = (await sitesResp.json()).features || [];
    app.licenses = await licResp.json();
    app.queue = await qResp.json();
    app.ciLog = await logResp.json();
    app.metrics = await mResp.json();

    renderTelemetry();
    populateStates();
    applySiteFilters();
    applyLicenseFilters();
    renderPriorityList();
    renderCiLog();

    // Keep the initial Nigeria fitBounds framing on first load;
    // FIT button still frames all filtered sites on demand.
  }

  async function boot() {
    initMap();
    document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
    document.getElementById("drawer-close").addEventListener("click", () => {
      document.getElementById("site-drawer").classList.add("hidden");
    });
    document.getElementById("btn-fit-sites").addEventListener("click", () => {
      if (app.siteLayer.getLayers().length) app.map.fitBounds(app.siteLayer.getBounds().pad(0.06));
    });
    document.getElementById("btn-theme-toggle").addEventListener("click", () => {
      const root = document.documentElement;
      root.dataset.theme = root.dataset.theme === "paper" ? "carbon" : "paper";
    });
    document.getElementById("btn-sweep-toggle").addEventListener("click", (ev) => {
      app.sweepRunning = !app.sweepRunning;
      ev.currentTarget.classList.toggle("active", app.sweepRunning);
      ev.currentTarget.textContent = app.sweepRunning ? "STOP" : "AUTO";
      document.getElementById("sweep-state-label").textContent = app.sweepRunning
        ? "SCENE CHECK: AUTO"
        : "SCENE CHECK: MANUAL";
      if (app.sweepRunning) {
        app.sweepCountdown = SWEEP_INTERVAL_SEC;
        document.getElementById("sweep-clock").innerHTML = `00:${String(app.sweepCountdown).padStart(2, "0")}<sup>S</sup>`;
        stepNextSector(true);
      } else {
        document.getElementById("sweep-clock").textContent = "IDLE";
      }
    });
    document.getElementById("btn-probe-mode").addEventListener("click", (ev) => {
      app.probeMode = !app.probeMode;
      ev.currentTarget.classList.toggle("active", app.probeMode);
      document.getElementById("map").classList.toggle("probe-cursor", app.probeMode);
      document.getElementById("live-ticker").textContent = app.probeMode
        ? "PROBE MODE ACTIVE // CLICK ANY COORDINATE ON MAP FOR LATEST SENTINEL-2 SCENE CHECK"
        : "PROBE MODE OFF // CLICK ANY SITE OR USE [03 / SCENES] FOR LATEST SENTINEL-2 SCENE CHECK";
    });
    document.getElementById("btn-step-sweep").addEventListener("click", () => {
      app.sweepCountdown = SWEEP_INTERVAL_SEC;
      stepNextSector(true);
    });

    document.getElementById("btn-export-feedback").addEventListener("click", () => {
      const labels = Object.values(app.feedback || {})
        .filter((row) => row && ["confirmed", "rejected", "unsure"].includes(row.verdict))
        .sort(
          (a, b) =>
            String(a.timestamp_utc || "").localeCompare(String(b.timestamp_utc || "")) ||
            String(a.site_id || "").localeCompare(String(b.site_id || ""))
        );
      const payload = JSON.stringify(labels, null, 2);
      const blob = new Blob([payload], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "ng_s01_active_learning_labels.json";
      a.click();
      URL.revokeObjectURL(url);
    });

    document.getElementById("btn-reset-feedback").addEventListener("click", () => {
      app.feedback = {};
      try {
        localStorage.removeItem(FEEDBACK_STORAGE_KEY);
      } catch (_) {}
      updateFeedbackCounter();
      renderTelemetry();
      applySiteFilters();
      renderPriorityList();
    });

    ["site-q", "site-state", "site-track", "site-commodity", "site-class", "site-tier", "site-match", "site-min-area"].forEach((id) => {
      document.getElementById(id).addEventListener(id === "site-q" || id === "site-min-area" ? "input" : "change", () => applySiteFilters(true));
    });
    const loadAllBtn = document.getElementById("btn-load-all-sites");
    if (loadAllBtn) {
      loadAllBtn.addEventListener("click", () => {
        app.siteRenderLimit = Number.MAX_SAFE_INTEGER;
        applySiteFilters(false);
      });
    }
    const filtersCollapse = document.getElementById("site-filters-collapse");
    if (filtersCollapse && window.matchMedia("(max-width: 640px)").matches) {
      filtersCollapse.removeAttribute("open");
    }
    ["lic-q", "lic-state", "lic-type", "lic-commodity", "lic-ind-only"].forEach((id) => {
      document.getElementById(id).addEventListener(id === "lic-q" ? "input" : "change", applyLicenseFilters);
    });

    await loadAllData(false);
    startSweepTimer();
    setInterval(() => loadAllData(true).catch(() => {}), DATA_POLL_MS);
  }

  boot().catch(() => {
    document.getElementById("live-ticker").textContent = "INDEX DATA TEMPORARILY UNAVAILABLE — RETRY SHORTLY";
  });
})();
