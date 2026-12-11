/* ------------------------------------------------------------------ */
/* Virtual Try-On Mirror — Frontend logic                             */
/* ------------------------------------------------------------------ */

(function () {
  "use strict";

  /* Folder names that map to each category key */
  const FOLDER_MAP = {
    hat: "hats",
    glasses: "glasses",
    necklace: "necklaces",
  };

  /* Track which accessory is currently selected per category */
  const selected = { hat: null, glasses: null, necklace: null };

  /* ---------------------------------------------------------------- */
  /* Collapsible sidebar sections                                     */
  /* ---------------------------------------------------------------- */

  document.querySelectorAll(".acc-toggle").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var expanded = btn.getAttribute("aria-expanded") === "true";
      btn.setAttribute("aria-expanded", String(!expanded));
      var grid = btn.nextElementSibling;
      grid.classList.toggle("collapsed", expanded);
    });
  });

  /* ---------------------------------------------------------------- */
  /* Fetch accessories and populate thumbnail grids                   */
  /* ---------------------------------------------------------------- */

  function loadAccessories() {
    fetch("/accessories")
      .then(function (res) { return res.json(); })
      .then(function (data) {
        Object.keys(data).forEach(function (category) {
          var grid = document.getElementById("grid-" + category);
          if (!grid) return;
          grid.innerHTML = "";

          var files = data[category];
          if (files.length === 0) {
            grid.innerHTML = '<span class="thumb-label">No items</span>';
            return;
          }

          files.forEach(function (filename) {
            var thumb = document.createElement("div");
            thumb.className = "acc-thumb";
            thumb.dataset.category = category;
            thumb.dataset.filename = filename;

            /* Use the backend route to serve accessory images */
            var imgSrc = "/accessories/" + FOLDER_MAP[category] + "/" + filename;
            thumb.innerHTML =
              '<img src="' + imgSrc + '" alt="' + filename + '">' +
              '<span class="thumb-label">' + filename.replace(".png", "") + "</span>";

            /* Restore selected state if it matches */
            if (selected[category] === filename) {
              thumb.classList.add("selected");
            }

            thumb.addEventListener("click", function () {
              onThumbClick(category, filename, thumb);
            });

            grid.appendChild(thumb);
          });
        });
      })
      .catch(function (err) {
        console.error("Failed to load accessories:", err);
      });
  }

  /* ---------------------------------------------------------------- */
  /* Select / deselect an accessory                                   */
  /* ---------------------------------------------------------------- */

  function onThumbClick(category, filename, thumbEl) {
    fetch("/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: category, filename: filename }),
    })
      .then(function (res) { return res.json(); })
      .then(function (state) {
        if (state.error) {
          console.error("Select error:", state.error);
          return;
        }

        /* Determine if this category is now active or deselected */
        var isActive = state[category] !== null;

        /* Update local tracking */
        selected[category] = isActive ? filename : null;

        /* Toggle selected class on all thumbs in this category */
        var grid = document.getElementById("grid-" + category);
        grid.querySelectorAll(".acc-thumb").forEach(function (el) {
          el.classList.remove("selected");
        });
        if (isActive) {
          thumbEl.classList.add("selected");
        }
      })
      .catch(function (err) {
        console.error("Select request failed:", err);
      });
  }

  /* ---------------------------------------------------------------- */
  /* Snapshot                                                         */
  /* ---------------------------------------------------------------- */

  var snapshotBtn = document.getElementById("btn-snapshot");

  snapshotBtn.addEventListener("click", function () {
    snapshotBtn.disabled = true;
    snapshotBtn.textContent = "Saving\u2026";

    fetch("/snapshot", { method: "POST" })
      .then(function (res) { return res.json(); })
      .then(function (data) {
        if (data.filename) {
          addSnapshotToGallery(data.filename);
        }
      })
      .catch(function (err) {
        console.error("Snapshot failed:", err);
      })
      .finally(function () {
        snapshotBtn.disabled = false;
        snapshotBtn.textContent = "Take Snapshot";
      });
  });

  /* ---------------------------------------------------------------- */
  /* Gallery                                                          */
  /* ---------------------------------------------------------------- */

  var gallery = document.getElementById("gallery");

  /* Set of filenames already shown so we don't duplicate */
  var knownSnapshots = {};

  function addSnapshotToGallery(filename) {
    if (knownSnapshots[filename]) return;
    knownSnapshots[filename] = true;

    var link = document.createElement("a");
    link.href = "/snapshots/" + filename;
    link.target = "_blank";

    var img = document.createElement("img");
    img.src = "/snapshots/" + filename;
    img.alt = filename;

    link.appendChild(img);

    /* Newest first */
    gallery.prepend(link);
  }

  function refreshGallery() {
    fetch("/snapshots-list")
      .then(function (res) { return res.json(); })
      .then(function (files) {
        files.forEach(function (filename) {
          addSnapshotToGallery(filename);
        });
      })
      .catch(function () {
        /* Silently ignore — gallery stays as-is */
      });
  }

  /* Auto-refresh gallery every 5 seconds (adds any new snapshots taken
     from other clients or sessions, if a listing endpoint is added later) */
  setInterval(refreshGallery, 5000);

  /* ---------------------------------------------------------------- */
  /* Init                                                             */
  /* ---------------------------------------------------------------- */

  loadAccessories();
})();
