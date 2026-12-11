/* ------------------------------------------------------------------ */
/* Virtual Try-On Mirror — frontend logic                             */
/* ------------------------------------------------------------------ */

(function () {
  "use strict";

  var FOLDER_MAP = {
    hat: "hats",
    glasses: "glasses",
    necklace: "necklaces",
  };

  var selected = { hat: null, glasses: null, necklace: null };

  /* ---------------------------------------------------------------- */
  /* Collapsible sections                                             */
  /* ---------------------------------------------------------------- */

  document.querySelectorAll(".acc-toggle").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var expanded = btn.getAttribute("aria-expanded") === "true";
      btn.setAttribute("aria-expanded", String(!expanded));
      btn.nextElementSibling.classList.toggle("collapsed", expanded);
    });
  });

  /* ---------------------------------------------------------------- */
  /* Load accessories                                                 */
  /* ---------------------------------------------------------------- */

  function loadAccessories() {
    fetch("/accessories")
      .then(function (r) { return r.json(); })
      .then(function (data) {
        Object.keys(data).forEach(function (category) {
          var grid = document.getElementById("grid-" + category);
          if (!grid) return;
          grid.innerHTML = "";
          var files = data[category];
          if (!files.length) {
            grid.innerHTML = '<span class="thumb-label">No items</span>';
            return;
          }
          files.forEach(function (filename) {
            var thumb = document.createElement("div");
            thumb.className = "acc-thumb";
            var src = "/accessories/" + FOLDER_MAP[category] + "/" + filename;
            var label = filename.replace(".png", "").replace(/_/g, " ");
            thumb.innerHTML =
              '<img src="' + src + '" alt="' + label + '">' +
              '<span class="thumb-label">' + label + "</span>";
            if (selected[category] === filename) thumb.classList.add("selected");
            thumb.addEventListener("click", function () {
              selectAccessory(category, filename, thumb);
            });
            grid.appendChild(thumb);
          });
        });
      })
      .catch(function (e) { console.error("Failed to load accessories:", e); });
  }

  /* ---------------------------------------------------------------- */
  /* Select / deselect                                                */
  /* ---------------------------------------------------------------- */

  function selectAccessory(category, filename, el) {
    fetch("/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: category, filename: filename }),
    })
      .then(function (r) { return r.json(); })
      .then(function (state) {
        if (state.error) return;
        var active = state[category] !== null;
        selected[category] = active ? filename : null;
        var grid = document.getElementById("grid-" + category);
        grid.querySelectorAll(".acc-thumb").forEach(function (t) {
          t.classList.remove("selected");
        });
        if (active) el.classList.add("selected");
      })
      .catch(function (e) { console.error("Select failed:", e); });
  }

  /* ---------------------------------------------------------------- */
  /* Snapshot                                                         */
  /* ---------------------------------------------------------------- */

  var snapBtn = document.getElementById("btn-snapshot");

  snapBtn.addEventListener("click", function () {
    snapBtn.disabled = true;
    snapBtn.textContent = "Saving\u2026";
    fetch("/snapshot", { method: "POST" })
      .then(function (r) { return r.json(); })
      .then(function (d) { if (d.filename) addSnapshot(d.filename); })
      .catch(function (e) { console.error("Snapshot failed:", e); })
      .finally(function () {
        snapBtn.disabled = false;
        snapBtn.textContent = "Take Snapshot";
      });
  });

  /* ---------------------------------------------------------------- */
  /* Gallery                                                          */
  /* ---------------------------------------------------------------- */

  var gallery = document.getElementById("gallery");
  var known = {};

  function addSnapshot(filename) {
    if (known[filename]) return;
    known[filename] = true;
    var a = document.createElement("a");
    a.href = "/snapshots/" + filename;
    a.target = "_blank";
    var img = document.createElement("img");
    img.src = "/snapshots/" + filename;
    img.alt = filename;
    a.appendChild(img);
    gallery.prepend(a);
  }

  function refreshGallery() {
    fetch("/snapshots-list")
      .then(function (r) { return r.json(); })
      .then(function (files) { files.forEach(addSnapshot); })
      .catch(function () {});
  }

  setInterval(refreshGallery, 5000);

  /* ---------------------------------------------------------------- */
  /* FPS counter (approximate from MJPEG refresh)                     */
  /* ---------------------------------------------------------------- */

  var fpsEl = document.getElementById("fps-counter");
  var frameCount = 0;
  var lastTime = performance.now();

  var stream = document.getElementById("video-stream");
  if (stream) {
    stream.addEventListener("load", function () {
      frameCount++;
      var now = performance.now();
      if (now - lastTime >= 1000) {
        fpsEl.textContent = frameCount + " fps";
        frameCount = 0;
        lastTime = now;
      }
    });
  }

  /* ---------------------------------------------------------------- */
  /* Init                                                             */
  /* ---------------------------------------------------------------- */

  loadAccessories();
  refreshGallery();
})();
