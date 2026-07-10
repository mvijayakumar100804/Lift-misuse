const state = {
  cameras: Array.isArray(window.__INITIAL_CAMERAS__) ? window.__INITIAL_CAMERAS__ : [],
  refreshTimer: null,
  messageTimer: null,
  roi: {
    cameraId: null,
    points: [],
    mapping: null,
    originalFrameWidth: null,
    originalFrameHeight: null,
    imageLoaded: false,
  },
};

const cameraTableBody = document.getElementById("camera-table-body");
const cameraCount = document.getElementById("camera-count");
const refreshButton = document.getElementById("refresh-button");
const messageBar = document.getElementById("message-bar");
const viewerModal = document.getElementById("viewer-modal");
const viewerTitle = document.getElementById("viewer-title");
const viewerImage = document.getElementById("viewer-image");
const roiModal = document.getElementById("roi-modal");
const roiTitle = document.getElementById("roi-title");
const roiImage = document.getElementById("roi-image");
const roiCanvas = document.getElementById("roi-canvas");
const roiPointCount = document.getElementById("roi-point-count");
const clearRoiButton = document.getElementById("clear-roi-button");
const saveRoiButton = document.getElementById("save-roi-button");
const roiContext = roiCanvas.getContext("2d");

function showMessage(text, isError = false) {
  messageBar.textContent = text;
  messageBar.classList.remove("hidden", "error");
  if (isError) {
    messageBar.classList.add("error");
  }
  window.clearTimeout(state.messageTimer);
  state.messageTimer = window.setTimeout(() => {
    messageBar.classList.add("hidden");
  }, 3200);
}

function cameraStatusClass(camera) {
  return camera.running ? "status-running" : "status-idle";
}

function renderTable() {
  cameraTableBody.innerHTML = state.cameras.map((camera) => `
    <tr data-camera-id="${camera.camera_id}">
      <td>${camera.camera_id}</td>
      <td class="wrap">${camera.source}</td>
      <td class="wrap">${camera.roi_path}</td>
      <td>
        <span class="status-pill ${cameraStatusClass(camera)}">${camera.status}</span>
        ${camera.last_error ? `<div class="row-meta">${camera.last_error}</div>` : ""}
      </td>
      <td><button class="action-button" data-action="view" data-camera-id="${camera.camera_id}" type="button">View</button></td>
      <td><button class="danger-button" data-action="remove" data-camera-id="${camera.camera_id}" type="button">Remove</button></td>
      <td><button class="secondary-button" data-action="roi" data-camera-id="${camera.camera_id}" type="button">Draw New ROI</button></td>
    </tr>
  `).join("");
  cameraCount.textContent = String(state.cameras.length);
}

async function refreshCameras() {
  const response = await fetch("/api/cameras", { cache: "no-store" });
  if (!response.ok) {
    throw new Error("Failed to load cameras.");
  }
  const payload = await response.json();
  state.cameras = Array.isArray(payload.cameras) ? payload.cameras : [];
  renderTable();
}

async function removeCamera(cameraId) {
  const confirmed = window.confirm(`Remove ${cameraId}?`);
  if (!confirmed) {
    return;
  }
  const response = await fetch(`/api/cameras/${encodeURIComponent(cameraId)}/remove`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  });
  if (!response.ok) {
    throw new Error(`Could not remove ${cameraId}.`);
  }
  await refreshCameras();
  showMessage(`${cameraId} removed.`);
}

function openViewer(cameraId) {
  viewerTitle.textContent = `Live Preview: ${cameraId}`;
  viewerImage.src = `/cameras/${encodeURIComponent(cameraId)}/stream`;
  viewerModal.showModal();
}

function closeViewer() {
  viewerImage.src = "";
  if (viewerModal.open) {
    viewerModal.close();
  }
}

function syncCanvasSize() {
  const width = roiImage.clientWidth;
  const height = roiImage.clientHeight;
  roiCanvas.width = width;
  roiCanvas.height = height;
  roiCanvas.style.width = `${width}px`;
  roiCanvas.style.height = `${height}px`;
  drawRoi();
}

function drawRoi() {
  roiContext.clearRect(0, 0, roiCanvas.width, roiCanvas.height);
  if (!state.roi.points.length) {
    roiPointCount.textContent = "0 points";
    return;
  }

  roiContext.strokeStyle = "#fbbf24";
  roiContext.fillStyle = "#fbbf24";
  roiContext.lineWidth = 3;
  roiContext.beginPath();
  state.roi.points.forEach(([x, y], index) => {
    if (index === 0) {
      roiContext.moveTo(x, y);
    } else {
      roiContext.lineTo(x, y);
    }
  });
  if (state.roi.points.length >= 3) {
    roiContext.closePath();
  }
  roiContext.stroke();

  state.roi.points.forEach(([x, y]) => {
    roiContext.beginPath();
    roiContext.arc(x, y, 5, 0, Math.PI * 2);
    roiContext.fill();
  });
  roiPointCount.textContent = `${state.roi.points.length} point${state.roi.points.length === 1 ? "" : "s"}`;
}

async function openRoiEditor(cameraId) {
  const response = await fetch(`/api/cameras/${encodeURIComponent(cameraId)}/roi-editor`, { cache: "no-store" });
  const payload = await response.json();
  if (!response.ok || !payload.ok) {
    throw new Error(payload.error || "Could not open ROI editor.");
  }
  state.roi.cameraId = cameraId;
  state.roi.points = Array.isArray(payload.points) ? payload.points : [];
  state.roi.mapping = payload.mapping;
  state.roi.originalFrameWidth = payload.original_frame_width;
  state.roi.originalFrameHeight = payload.original_frame_height;
  state.roi.imageLoaded = false;

  roiTitle.textContent = `Draw ROI: ${cameraId}`;
  roiImage.onload = () => {
    state.roi.imageLoaded = true;
    syncCanvasSize();
  };
  roiImage.src = payload.image_url;
  roiModal.showModal();
}

async function saveRoi() {
  if (!state.roi.cameraId) {
    return;
  }
  if (state.roi.points.length < 3) {
    throw new Error("At least 3 ROI points are required.");
  }

  const response = await fetch(`/api/cameras/${encodeURIComponent(state.roi.cameraId)}/roi`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      points: state.roi.points,
      mapping: state.roi.mapping,
      original_frame_width: state.roi.originalFrameWidth,
      original_frame_height: state.roi.originalFrameHeight,
    }),
  });
  const payload = await response.json();
  if (!response.ok || !payload.ok) {
    throw new Error(payload.error || "Could not save ROI.");
  }
  showMessage(`ROI saved for ${state.roi.cameraId}.`);
  closeRoiModal();
}

function closeRoiModal() {
  state.roi.cameraId = null;
  state.roi.points = [];
  state.roi.mapping = null;
  state.roi.originalFrameWidth = null;
  state.roi.originalFrameHeight = null;
  state.roi.imageLoaded = false;
  roiImage.src = "";
  if (roiModal.open) {
    roiModal.close();
  }
  drawRoi();
}

cameraTableBody.addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-action]");
  if (!button) {
    return;
  }
  const cameraId = button.dataset.cameraId;
  const action = button.dataset.action;
  try {
    if (action === "view") {
      openViewer(cameraId);
    } else if (action === "remove") {
      await removeCamera(cameraId);
    } else if (action === "roi") {
      await openRoiEditor(cameraId);
    }
  } catch (error) {
    showMessage(error.message || "Action failed.", true);
  }
});

refreshButton.addEventListener("click", async () => {
  try {
    await refreshCameras();
    showMessage("Camera list refreshed.");
  } catch (error) {
    showMessage(error.message || "Refresh failed.", true);
  }
});

document.querySelectorAll("[data-close='viewer-modal']").forEach((button) => {
  button.addEventListener("click", closeViewer);
});

document.querySelectorAll("[data-close='roi-modal']").forEach((button) => {
  button.addEventListener("click", closeRoiModal);
});

clearRoiButton.addEventListener("click", () => {
  state.roi.points = [];
  drawRoi();
});

saveRoiButton.addEventListener("click", async () => {
  try {
    await saveRoi();
    await refreshCameras();
  } catch (error) {
    showMessage(error.message || "Save failed.", true);
  }
});

roiCanvas.addEventListener("click", (event) => {
  if (!state.roi.imageLoaded) {
    return;
  }
  const rect = roiCanvas.getBoundingClientRect();
  const scaleX = roiCanvas.width / rect.width;
  const scaleY = roiCanvas.height / rect.height;
  const x = Math.round((event.clientX - rect.left) * scaleX);
  const y = Math.round((event.clientY - rect.top) * scaleY);
  state.roi.points.push([x, y]);
  drawRoi();
});

window.addEventListener("resize", () => {
  if (roiModal.open && state.roi.imageLoaded) {
    syncCanvasSize();
  }
});

window.setInterval(async () => {
  try {
    await refreshCameras();
  } catch (error) {
    showMessage(error.message || "Auto-refresh failed.", true);
  }
}, 1000);

renderTable();
